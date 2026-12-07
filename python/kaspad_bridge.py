#!/usr/bin/env python3
"""
Kaspa JSON-wRPC -> kaspa-epmt-sidecar ingestion bridge.

Connects to an unmodified `kaspad` JSON-wRPC endpoint (`ws://127.0.0.1:18110` on mainnet,
`ws://127.0.0.1:18210` on testnet), subscribes with method `subscribe` and params
`{"VirtualChainChanged": {"include_accepted_transaction_ids": true}}` (kaspad v2.0.1), and
reconstructs each added chain block's canonical
mergeset UTXO diff from `acceptedTransactionIds` (matching rusty-kaspa 68cf8a5
`consensus/src/pipeline/virtual_processor/utxo_validation.rs::calculate_utxo_state`),
tracks selected-chain reorgs via `removedChainBlockHashes`, sends `parent_block_hash`,
and matches JSON-RPC responses by `id`.

Failure policy: a chain block is posted only when every accepted txid in its mergeset has been
resolved. Block fetches and transient sidecar POST failures (connection errors, timeouts,
HTTP 5xx) are retried a bounded number of times with backoff. On a persistent failure, or on
any HTTP 4xx, the bridge stops forwarding and exits non-zero, naming the block. It never posts
a child block across a gap.

Requirements: `pip install websockets` (standard library `urllib` handles sidecar HTTP POSTs).
The sidecar must be started with `--simulate=false --enable-ingest` (and optionally
`--ingest-secret <secret>`).

Start point: the sidecar starts from a fixed genesis at blue score 0 with an empty set. On a
running network use `--start-point live`: the bridge subtracts a multiple of the sidecar's epoch
width from every posted blue score, so epochs stay aligned with `blue_score / E` and the first
block does not jump several epochs, and it drops spends of coins created before the start. The
sidecar's root then covers only UTXOs created since the start point, not the network's UTXO set.
`--start-point genesis` (the default) posts real blue scores and every spend, for a sidecar that
has followed the chain from its genesis.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import urllib.error
import urllib.request
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_WRPC_PORTS = {
    "mainnet": 18110,
    "testnet": 18210,
}
DEFAULT_SIDECAR_URL = "http://127.0.0.1:18310"
COINBASE_SUBNETWORK_ID = "0100000000000000000000000000000000000000"
# Bounded retry policy for block fetches and sidecar POSTs (attempts include the first try).
MAX_ATTEMPTS = 5
BACKOFF_BASE_S = 0.5
BACKOFF_MAX_S = 8.0


class UnresolvedAcceptedTxids(Exception):
    """Accepted txids that are absent from the fetched mergeset blocks."""

    def __init__(self, txids: Sequence[str]) -> None:
        self.txids: List[str] = list(txids)
        super().__init__(
            f"{len(self.txids)} accepted txid(s) unresolved, first={self.txids[0][:12]}.."
        )


class BridgeGapError(RuntimeError):
    """A chain block could not be forwarded; forwarding must stop so no child is posted across the gap."""

    def __init__(self, block_hash: str, reason: str) -> None:
        self.block_hash = block_hash
        super().__init__(f"cannot forward chain block {block_hash}: {reason}")


def backoff_delay(attempt: int) -> float:
    """Delay in seconds before retry number `attempt` (1-based)."""
    return min(BACKOFF_MAX_S, BACKOFF_BASE_S * (2 ** (attempt - 1)))


def default_wrpc_url(network: str) -> str:
    port = DEFAULT_WRPC_PORTS[network]
    return f"ws://127.0.0.1:{port}"


def post_json(
    url: str,
    payload: Dict[str, Any],
    ingest_secret: Optional[str] = None,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if ingest_secret:
        headers["X-Epmt-Ingest-Secret"] = ingest_secret
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class BlockCache:
    """Bounded LRU cache for fetched kaspad blocks."""

    def __init__(self, capacity: int = 2048) -> None:
        self.capacity = max(16, capacity)
        self._store: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def get(self, block_hash: str) -> Optional[Dict[str, Any]]:
        blk = self._store.get(block_hash)
        if blk is not None:
            self._store.move_to_end(block_hash)
        return blk

    def put(self, block_hash: str, blk: Dict[str, Any]) -> None:
        self._store[block_hash] = blk
        self._store.move_to_end(block_hash)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)


class WrpcClient:
    """Async JSON-wRPC client that multiplexes responses by `id` and queues notifications."""

    def __init__(self, ws: Any) -> None:
        self.ws = ws
        self._next_id = 1
        self._pending: Dict[int, asyncio.Future[Dict[str, Any]]] = {}
        self.notifications: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue()
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._closed_exc: Optional[BaseException] = None

    def start(self) -> None:
        self._reader_task = asyncio.create_task(self._read_loop())

    async def close(self) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass

    async def _read_loop(self) -> None:
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if "id" in msg and msg["id"] is not None and "method" not in msg:
                    rid = int(msg["id"])
                    fut = self._pending.pop(rid, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
                elif "id" in msg and msg["id"] in self._pending:
                    rid = int(msg["id"])
                    fut = self._pending.pop(rid)
                    if not fut.done():
                        fut.set_result(msg)
                else:
                    await self.notifications.put(msg)
        except BaseException as exc:
            self._closed_exc = exc
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(exc)
            self._pending.clear()
            await self.notifications.put({"_closed": True, "error": str(exc)})

    async def call(self, method: str, params: Dict[str, Any], timeout: float = 15.0) -> Dict[str, Any]:
        if self._closed_exc is not None:
            raise RuntimeError(f"wRPC connection closed: {self._closed_exc}")
        rid = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Dict[str, Any]] = loop.create_future()
        self._pending[rid] = fut
        await self.ws.send(json.dumps({"id": rid, "method": method, "params": params}))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(rid, None)


class SelectedChainTracker:
    """Tracks the active selected-chain stack across virtual-chain reorgs."""

    def __init__(self, max_depth: int = 4096) -> None:
        self.chain: List[str] = []
        self.max_depth = max_depth

    def apply_removed(self, removed_hashes: Sequence[str]) -> Optional[str]:
        """Truncates `self.chain` at the earliest removed hash and returns the surviving tip."""
        if not removed_hashes or not self.chain:
            return self.tip()
        removed_set: Set[str] = set(removed_hashes)
        cut_idx: Optional[int] = None
        for idx, h in enumerate(self.chain):
            if h in removed_set:
                cut_idx = idx
                break
        if cut_idx is not None:
            del self.chain[cut_idx:]
        return self.tip()

    def tip(self) -> Optional[str]:
        return self.chain[-1] if self.chain else None

    def truncate_to(self, block_hash: str) -> None:
        """Drops every tracked block above `block_hash`, which must be tracked."""
        idx = self.chain.index(block_hash)
        del self.chain[idx + 1 :]

    def push(self, block_hash: str) -> None:
        self.chain.append(block_hash)
        if len(self.chain) > self.max_depth:
            del self.chain[: len(self.chain) - self.max_depth]


_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _require_hash_hex(value: Any, what: str) -> str:
    """Returns `value` if it is a 64-hex-character string, else raises `ValueError`."""
    if not isinstance(value, str) or len(value) != 64 or not set(value) <= _HEX_DIGITS:
        raise ValueError(f"{what} is missing or not 64 hex characters: {str(value)[:80]!r}")
    return value


def _require_uint(obj: Dict[str, Any], field: str, bits: int, what: str) -> int:
    """Returns `obj[field]` as an unsigned integer below 2^bits. Accepts a JSON number or a decimal
    string; raises `ValueError` if the field is missing or anything else."""
    if field not in obj:
        raise ValueError(f"{what}: field {field!r} is missing")
    v = obj[field]
    if isinstance(v, bool) or not (isinstance(v, int) or (isinstance(v, str) and v.isascii() and v.isdigit())):
        raise ValueError(f"{what}: field {field!r} is not an unsigned integer: {str(v)[:40]!r}")
    n = int(v)
    if not 0 <= n < (1 << bits):
        raise ValueError(f"{what}: field {field!r} is out of range: {n}")
    return n


def selected_parent_hash(blk: Dict[str, Any]) -> str:
    """The block's selected parent (`verboseData.selectedParentHash`); raises `ValueError` if
    it is missing or malformed."""
    verbose = blk.get("verboseData")
    if not isinstance(verbose, dict):
        raise ValueError("block verboseData is missing")
    return _require_hash_hex(verbose.get("selectedParentHash"), "verboseData.selectedParentHash")


def _is_coinbase_tx(tx: Dict[str, Any]) -> bool:
    subnetwork = tx.get("subnetworkId", "")
    if subnetwork == COINBASE_SUBNETWORK_ID:
        return True
    return len(tx.get("inputs", [])) == 0


def output_fields(out: Dict[str, Any]) -> Tuple[int, str, Optional[str]]:
    """
    Returns `(spk_version, script_hex, covenant_id_hex)` for a wRPC transaction output in either
    shape. kaspad v2.0.1 (rusty-kaspa v2.0.1 `consensus/core/src/tx/script_public_key.rs`,
    `impl Serialize for ScriptPublicKey`; `rpc/core/src/model/tx.rs`, `RpcTransactionOutput`;
    `consensus/core/src/tx.rs`, `CovenantBinding`) sends `scriptPublicKey` as one hex string, the
    big-endian u16 version (4 hex digits) then the script, and `covenant` as null or
    `{"authorizingInput": n, "covenantId": hex}`. The older shape is
    `{"version": n, "scriptPublicKey": hex}` with an optional `covenantId` hex string.
    Raises `ValueError` on anything else, so a malformed output never reaches the sidecar.
    """
    spk = out.get("scriptPublicKey", {})
    if isinstance(spk, str):
        if len(spk) < 4 or len(spk) % 2:
            raise ValueError(f"malformed scriptPublicKey hex: {spk[:40]!r}")
        version, script = int(spk[:4], 16), spk[4:]
        bytes.fromhex(script)
    elif isinstance(spk, dict):
        version, script = int(spk.get("version", 0)), spk.get("scriptPublicKey", "")
    else:
        raise ValueError(f"unrecognised scriptPublicKey shape: {str(spk)[:120]}")
    cov_id = out.get("covenantId")
    cov = out.get("covenant")
    if cov is not None:
        if not isinstance(cov, dict) or not isinstance(cov.get("covenantId"), str):
            raise ValueError(f"unrecognised covenant shape: {str(cov)[:120]}")
        if cov_id is not None and cov_id != cov["covenantId"]:
            raise ValueError("covenant.covenantId and covenantId disagree")
        cov_id = cov["covenantId"]
    return version, script, cov_id


def build_mergeset_utxo_diff(
    accepting_block: Dict[str, Any],
    mergeset_blocks: Iterable[Dict[str, Any]],
    accepted_txids: Sequence[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Computes the reduced per-chain-block UTXO diff `(removals, additions)` strictly from
    `accepted_txids` across `accepting_block`'s mergeset (blues + reds + accepting block),
    cancelling intra-mergeset spend-after-create pairs so `removals` and `additions` are disjoint.
    Raises `UnresolvedAcceptedTxids` if any accepted txid is absent from the supplied blocks, so
    a partial diff is never returned, and `ValueError` if a field the diff needs (the accepting
    header's `daaScore`, an input's previous outpoint, an output's value) is missing or malformed:
    no default is ever substituted.
    """
    hdr = accepting_block.get("header")
    if not isinstance(hdr, dict):
        raise ValueError("accepting block header is missing")
    daa_score = _require_uint(hdr, "daaScore", 64, "accepting block header")

    tx_by_id: Dict[str, Dict[str, Any]] = {}
    for blk in [accepting_block, *mergeset_blocks]:
        for tx in blk.get("transactions", []):
            txid = tx.get("verboseData", {}).get("transactionId", "")
            if len(txid) == 64 and txid not in tx_by_id:
                tx_by_id[txid] = tx

    unresolved = [txid for txid in accepted_txids if txid not in tx_by_id]
    if unresolved:
        raise UnresolvedAcceptedTxids(unresolved)

    removals_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    additions_map: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for txid in accepted_txids:
        tx = tx_by_id[txid]
        is_cb = _is_coinbase_tx(tx)

        for inp in tx.get("inputs", []):
            prev = inp.get("previousOutpoint")
            if not isinstance(prev, dict):
                raise ValueError(f"tx {txid[:12]}..: input without previousOutpoint")
            ptx = _require_hash_hex(prev.get("transactionId"), f"tx {txid[:12]}..: previous txid")
            key = (ptx, _require_uint(prev, "index", 32, f"tx {txid[:12]}..: previous outpoint"))
            if key in additions_map:
                # Created and spent within the same chain block's mergeset: net zero change.
                del additions_map[key]
            else:
                removals_map[key] = {"txid": key[0], "index": key[1]}

        for out_idx, out in enumerate(tx.get("outputs", [])):
            spk_version, script_hex, covenant_id_hex = output_fields(out)
            key = (txid, out_idx)
            additions_map[key] = {
                "txid": txid,
                "index": out_idx,
                "amount": _require_uint(out, "value", 64, f"tx {txid[:12]}.. output {out_idx}"),
                "block_daa_score": daa_score,
                "is_coinbase": is_cb,
                "spk_version": spk_version,
                "covenant_id_hex": covenant_id_hex,
                "script_hex": script_hex,
            }

    removals = [removals_map[k] for k in sorted(removals_map.keys())]
    additions = [additions_map[k] for k in sorted(additions_map.keys())]
    return removals, additions


def _extract_accepted_txids_map(params: Dict[str, Any]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for entry in params.get("acceptedTransactionIds", []):
        abh = entry.get("acceptingBlockHash")
        txids = entry.get("acceptedTransactionIds", [])
        if abh:
            out[abh] = list(txids)
    return out


async def fetch_block_cached(
    client: WrpcClient, cache: BlockCache, block_hash: str, refresh: bool = False
) -> Optional[Dict[str, Any]]:
    cached = None if refresh else cache.get(block_hash)
    if cached is not None:
        return cached
    resp = await client.call(
        "getBlock", {"hash": block_hash, "includeTransactions": True}
    )
    blk = resp.get("params", {}).get("block") or resp.get("result", {}).get("block")
    if blk is not None:
        cache.put(block_hash, blk)
    return blk


async def process_virtual_chain_notification(
    client: WrpcClient,
    cache: BlockCache,
    tracker: SelectedChainTracker,
    params: Dict[str, Any],
    ingest_endpoint: str,
    ingest_secret: Optional[str] = None,
    post_fn: Any = post_json,
    max_attempts: int = MAX_ATTEMPTS,
    sleep_fn: Any = asyncio.sleep,
) -> int:
    """
    Forwards each added chain block to the sidecar in order. Raises `BridgeGapError` naming the
    first block that cannot be resolved or posted; blocks after it are not posted.
    """
    removed_hashes: List[str] = params.get("removedChainBlockHashes", [])
    if removed_hashes:
        surviving_tip = tracker.apply_removed(removed_hashes)
        print(
            f"reorg: removed={len(removed_hashes)} chain blocks, rollback parent={surviving_tip[:12] + '..' if surviving_tip else 'none'}"
        )

    added_hashes: List[str] = params.get("addedChainBlockHashes", [])
    accepted_by_block = _extract_accepted_txids_map(params)
    ingested_count = 0

    for bh in added_hashes:
        if bh not in accepted_by_block:
            raise BridgeGapError(bh, "missing acceptedTransactionIds in notification")
        accepted_txids = accepted_by_block[bh]

        # Resolve the full mergeset diff first. Nothing is posted until every accepted txid resolves.
        blk: Optional[Dict[str, Any]] = None
        selected_parent = ""
        blue_score = 0
        removals: List[Dict[str, Any]] = []
        additions: List[Dict[str, Any]] = []
        last_reason = ""
        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                await sleep_fn(backoff_delay(attempt - 1))
            # After a failed attempt, refetch instead of trusting cached copies.
            refresh = attempt > 1
            try:
                blk = await fetch_block_cached(client, cache, bh, refresh=refresh)
                if not blk:
                    raise RuntimeError(f"getBlock({bh[:12]}..) returned no block")
                verbose = blk.get("verboseData", {})
                mergeset_hashes: List[str] = list(
                    verbose.get("mergeSetBluesHashes", [])
                ) + list(verbose.get("mergeSetRedsHashes", []))
                mergeset_blocks: List[Dict[str, Any]] = []
                for mh in mergeset_hashes:
                    if mh == bh:
                        continue
                    mblk = await fetch_block_cached(client, cache, mh, refresh=refresh)
                    if not mblk:
                        raise RuntimeError(f"mergeset getBlock({mh[:12]}..) returned no block")
                    mergeset_blocks.append(mblk)
                removals, additions = build_mergeset_utxo_diff(
                    blk, mergeset_blocks, accepted_txids
                )
                selected_parent = selected_parent_hash(blk)
                blue_score = _require_uint(blk.get("header", {}), "blueScore", 64, "block header")
                last_reason = ""
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_reason = f"{type(exc).__name__}: {exc}"
                print(
                    f"warn: resolving chain block {bh[:12]}.. failed "
                    f"(attempt {attempt}/{max_attempts}): {last_reason}",
                    file=sys.stderr,
                )
        if last_reason or blk is None:
            raise BridgeGapError(
                bh, f"mergeset diff unresolved after {max_attempts} attempts ({last_reason})"
            )

        payload: Dict[str, Any] = {
            "block_hash": bh,
            "blue_score": blue_score,
            "removals": removals,
            "additions": additions,
        }
        parent_bh = tracker.tip()
        if parent_bh is not None and parent_bh != selected_parent:
            # The block does not extend the tracked tip. If its selected parent is tracked, a
            # reorg was not reported: roll back to it. Otherwise posting would leave a gap.
            if selected_parent not in tracker.chain:
                raise BridgeGapError(
                    bh,
                    f"selected parent {selected_parent[:12]}.. is not on the tracked chain "
                    f"(tracked tip {parent_bh[:12]}..)",
                )
            tracker.truncate_to(selected_parent)
            print(
                f"reorg: selected parent {selected_parent[:12]}.. is below the tracked tip "
                f"{parent_bh[:12]}..; rolled back to it"
            )
            parent_bh = selected_parent
        if parent_bh is not None:
            payload["parent_block_hash"] = parent_bh

        res: Optional[Dict[str, Any]] = None
        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                await sleep_fn(backoff_delay(attempt - 1))
            try:
                res = post_fn(ingest_endpoint, payload, ingest_secret)
                break
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                last_reason = f"HTTP {exc.code}: {body}"
                if exc.code < 500:
                    # A 4xx is a rejection of this block, not a transient fault: stop here.
                    raise BridgeGapError(bh, f"sidecar rejected it with {last_reason}")
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_reason = f"{type(exc).__name__}: {exc}"
            print(
                f"warn: sidecar POST failed for {bh[:12]}.. "
                f"(attempt {attempt}/{max_attempts}): {last_reason}",
                file=sys.stderr,
            )
        if res is None:
            raise BridgeGapError(
                bh, f"sidecar POST failed after {max_attempts} attempts ({last_reason})"
            )

        tracker.push(bh)
        ingested_count += 1
        print(
            f"block={bh[:12]}.. parent={(parent_bh[:12] + '..') if parent_bh else 'genesis'} "
            f"bs={blue_score} accepted_txs={len(accepted_txids)} "
            f"rem={len(removals)} add={len(additions)} "
            f"commit={res.get('utxo_commitment', '')[:12]}.. ({res.get('elapsed_us', 0):.0f} us)"
        )

    return ingested_count


VCC_SUBSCRIBE_PARAMS = {"VirtualChainChanged": {"include_accepted_transaction_ids": True}}


async def subscribe_virtual_chain(client: Any) -> None:
    """Subscribes to virtual-chain changes (kaspad v2.0.1 form). Raises if kaspad refuses: the
    older `notifyVirtualChainChanged` is answered "method not found" by v2.0.1, and an ignored
    refusal leaves the bridge waiting for notifications that never come."""
    resp = await client.call("subscribe", VCC_SUBSCRIBE_PARAMS)
    if resp.get("error") is not None:
        raise RuntimeError(f"kaspad refused the VirtualChainChanged subscription: {resp['error']}")


def notification_params(msg: Dict[str, Any]) -> Dict[str, Any]:
    """kaspad v2.0.1 wraps notification params in `VirtualChainChanged`; older nodes do not."""
    params = msg.get("params", {})
    return params.get("VirtualChainChanged", params)


class LiveStartRebaser:
    """
    `--start-point live`: wraps the sidecar POST. The first posted block fixes
    `offset = floor(blue_score / E) * E` (one epoch lower if that would post blue score 0, which
    the sidecar's genesis at 0 rejects), and every posted blue score is `real - offset`, so the
    epoch of every block is unchanged relative to its neighbours. Only keys created since the
    start are tracked; a removal of any other key is dropped and counted in
    `pre_start_removals`. Tracking follows the selected chain through `parent_block_hash` and is
    committed only after the sidecar accepts the block. If a reorg removes every block posted so
    far, the start block included, the next block's selected parent is older than the start: it
    is posted on the sidecar's genesis (`genesis_hash`) and tracking starts again from it. Every
    block with no tracked parent, the first one included, names `genesis_hash` as its parent, so
    a block posted again after the chain returns to it matches its first post (the sidecar
    refuses a re-post that differs in parent, blue score or diff).
    """

    def __init__(
        self, epoch_width: int, genesis_hash: str, post_fn: Any = post_json, max_depth: int = 4096
    ) -> None:
        if epoch_width <= 0:
            raise ValueError("epoch_width must be > 0")
        self.epoch_width = epoch_width
        self.genesis_hash = genesis_hash
        self.post_fn = post_fn
        self.max_depth = max_depth
        self.offset: Optional[int] = None
        self.live: Set[Tuple[str, int]] = set()
        self.stack: List[Tuple[str, List[Tuple[str, int]], List[Tuple[str, int]]]] = []
        self.pre_start_removals = 0

    def _rollback_to(self, parent: str) -> None:
        if not any(h == parent for h, _, _ in self.stack):
            raise RuntimeError(f"rollback parent {parent[:12]}.. is not on the tracked chain")
        while self.stack[-1][0] != parent:
            _, added, removed = self.stack.pop()
            self.live.difference_update(added)
            self.live.update(removed)

    def post(self, url: str, payload: Dict[str, Any], secret: Optional[str]) -> Dict[str, Any]:
        parent = payload.get("parent_block_hash")
        # No parent after the start means the reorg removed every tracked block (the start block
        # included), so the block replaces the start block on the sidecar's genesis.
        restart = parent is None and self.offset is not None
        if parent is not None and self.stack and self.stack[-1][0] != parent:
            self._rollback_to(parent)
        live = set() if restart else self.live
        real_bs = int(payload["blue_score"])
        offset = self.offset
        if offset is None:
            offset = (real_bs // self.epoch_width) * self.epoch_width
            if real_bs == offset:
                offset -= self.epoch_width
        kept = [r for r in payload["removals"] if (r["txid"], int(r["index"])) in live]
        out = dict(payload)
        out["removals"] = kept
        out["blue_score"] = real_bs - offset
        if parent is None:
            out["parent_block_hash"] = self.genesis_hash
        res = self.post_fn(url, out, secret)
        if restart:
            self.live = set()
            self.stack = []
        if self.offset is None:
            self.offset = offset
            print(
                f"start point: live, first blue score {real_bs}, offset {offset} (E={self.epoch_width}); "
                "the sidecar root covers only UTXOs created since this block"
            )
        self.pre_start_removals += len(payload["removals"]) - len(kept)
        added = [(a["txid"], int(a["index"])) for a in payload["additions"]]
        removed = [(r["txid"], int(r["index"])) for r in kept]
        self.live.difference_update(removed)
        self.live.update(added)
        self.stack.append((payload["block_hash"], added, removed))
        if len(self.stack) > self.max_depth:
            del self.stack[: len(self.stack) - self.max_depth]
        return res


def sidecar_live_start(sidecar_url: str) -> Tuple[int, str]:
    """Returns `(epoch_width, genesis_hash)` of a sidecar that has not ingested any block yet."""
    with urllib.request.urlopen(sidecar_url.rstrip("/") + "/v1/status", timeout=10.0) as resp:
        status = json.loads(resp.read().decode("utf-8"))
    if int(status["blocks_processed"]) != 0 or int(status["blue_score"]) != 0:
        raise RuntimeError("--start-point live needs a sidecar that has not ingested any block")
    return int(status["epoch_width"]), str(status["base_block_hash"])


async def run_bridge(
    wrpc_url: str,
    sidecar_url: str,
    ingest_secret: Optional[str] = None,
    start_point: str = "genesis",
) -> None:
    try:
        import websockets  # type: ignore
    except ImportError:
        print("Install websockets first: pip install websockets", file=sys.stderr)
        sys.exit(1)

    ingest_endpoint = sidecar_url.rstrip("/") + "/v1/ingest/block"
    cache = BlockCache()
    tracker = SelectedChainTracker()
    post_fn: Any = post_json
    if start_point == "live":
        post_fn = LiveStartRebaser(*sidecar_live_start(sidecar_url)).post
    elif start_point != "genesis":
        raise ValueError(f"unknown start point {start_point!r}")

    async with websockets.connect(wrpc_url, max_size=32 * 1024 * 1024) as ws:
        client = WrpcClient(ws)
        client.start()
        try:
            await subscribe_virtual_chain(client)
            print(f"Subscribed to {wrpc_url} -> forwarding mergeset diffs to {ingest_endpoint}")

            while True:
                msg = await client.notifications.get()
                if msg.get("_closed"):
                    raise RuntimeError(f"wRPC stream closed: {msg.get('error')}")
                if msg.get("method") != "virtualChainChangedNotification":
                    continue
                await process_virtual_chain_notification(
                    client,
                    cache,
                    tracker,
                    notification_params(msg),
                    ingest_endpoint,
                    ingest_secret=ingest_secret,
                    post_fn=post_fn,
                )
        finally:
            await client.close()


async def _run_self_tests() -> None:
    import io

    async def no_sleep(_delay: float) -> None:
        return None

    # 1. Port defaults match kaspad JSON-wRPC ports and avoid sidecar port collision
    assert default_wrpc_url("mainnet") == "ws://127.0.0.1:18110"
    assert default_wrpc_url("testnet") == "ws://127.0.0.1:18210"
    assert DEFAULT_SIDECAR_URL == "http://127.0.0.1:18310"

    # 2. Interleaved notification + response-by-id matching + mergeset accepted tx filtering
    #    + intra-mergeset cancellation + reorg handling + stop-on-gap failure policy
    b0 = "10" * 32  # b1's selected parent, never tracked
    b1 = "11" * 32
    b2 = "22" * 32
    b2_fork = "33" * 32
    m_blue = "44" * 32
    tx_prev = "aa" * 32
    tx_m1 = "bb" * 32
    tx_m2 = "cc" * 32
    tx_unaccepted = "dd" * 32
    tx_cb = "ee" * 32

    blocks_db: Dict[str, Dict[str, Any]] = {
        b1: {
            "header": {"blueScore": 10, "daaScore": 10},
            "verboseData": {"selectedParentHash": b0, "mergeSetBluesHashes": [m_blue], "mergeSetRedsHashes": []},
            "transactions": [
                {
                    "subnetworkId": COINBASE_SUBNETWORK_ID,
                    "verboseData": {"transactionId": tx_cb},
                    "inputs": [],
                    "outputs": [{"value": 500, "scriptPublicKey": {"version": 0, "scriptPublicKey": "51"}}],
                },
                {
                    "verboseData": {"transactionId": tx_unaccepted},
                    "inputs": [{"previousOutpoint": {"transactionId": tx_prev, "index": 9}}],
                    "outputs": [{"value": 1, "scriptPublicKey": {"version": 0, "scriptPublicKey": "52"}}],
                },
            ],
        },
        m_blue: {
            "header": {"blueScore": 9, "daaScore": 9},
            "verboseData": {"selectedParentHash": b0, "mergeSetBluesHashes": [], "mergeSetRedsHashes": []},
            "transactions": [
                {
                    "verboseData": {"transactionId": tx_m1},
                    "inputs": [{"previousOutpoint": {"transactionId": tx_prev, "index": 0}}],
                    "outputs": [
                        {"value": 100, "scriptPublicKey": {"version": 0, "scriptPublicKey": "aa"}},
                        {"value": 200, "scriptPublicKey": {"version": 0, "scriptPublicKey": "bb"}},
                    ],
                },
                {
                    # Spends tx_m1 output 0 in the same mergeset -> cancels!
                    "verboseData": {"transactionId": tx_m2},
                    "inputs": [{"previousOutpoint": {"transactionId": tx_m1, "index": 0}}],
                    "outputs": [{"value": 90, "scriptPublicKey": {"version": 0, "scriptPublicKey": "cc"}}],
                },
            ],
        },
        b2: {
            "header": {"blueScore": 11, "daaScore": 11},
            "verboseData": {"selectedParentHash": b1, "mergeSetBluesHashes": [], "mergeSetRedsHashes": []},
            "transactions": [],
        },
        b2_fork: {
            "header": {"blueScore": 11, "daaScore": 11},
            "verboseData": {"selectedParentHash": b1, "mergeSetBluesHashes": [], "mergeSetRedsHashes": []},
            "transactions": [],
        },
    }

    class FakeWs:
        def __init__(self) -> None:
            self.incoming: "asyncio.Queue[str]" = asyncio.Queue()

        async def send(self, raw: str) -> None:
            req = json.loads(raw)
            rid = req["id"]
            if req["method"] == "getBlock":
                # Deliberately inject an unrelated notification BEFORE the RPC reply
                await self.incoming.put(json.dumps({"method": "blockAddedNotification", "params": {}}))
                bh = req["params"]["hash"]
                await self.incoming.put(json.dumps({"id": rid, "params": {"block": blocks_db[bh]}}))
            else:
                await self.incoming.put(json.dumps({"id": rid, "params": {}}))

        def __aiter__(self) -> "FakeWs":
            return self

        async def __anext__(self) -> str:
            return await self.incoming.get()

    ws = FakeWs()
    client = WrpcClient(ws)
    client.start()
    cache = BlockCache()
    tracker = SelectedChainTracker()
    posted: List[Tuple[Dict[str, Any], Optional[str]]] = []
    b2_attempts = 0

    def fake_post(url: str, payload: Dict[str, Any], secret: Optional[str]) -> Dict[str, Any]:
        nonlocal b2_attempts
        if payload["block_hash"] == b2:
            b2_attempts += 1
            if b2_attempts == 1:
                # Transient HTTP 503 on the first attempt for b2: retried, then accepted.
                raise urllib.error.HTTPError(
                    url, 503, "Service Unavailable", hdrs=None, fp=io.BytesIO(b"simulated 503")  # type: ignore[arg-type]
                )
        posted.append((payload, secret))
        return {"accepted": True, "utxo_commitment": "ff" * 32, "elapsed_us": 12.0}

    # 2a. build_mergeset_utxo_diff reports unresolved accepted txids instead of dropping them.
    tx_missing = "99" * 32
    try:
        build_mergeset_utxo_diff(blocks_db[b1], [blocks_db[m_blue]], [tx_cb, tx_missing, tx_m1])
        raise AssertionError("unresolved accepted txid must raise")
    except UnresolvedAcceptedTxids as exc:
        assert exc.txids == [tx_missing]

    try:
        # 2b. Unresolved accepted txid: bounded retries, error raised naming the block, no post,
        #     and the following chain block (b2) is not posted across the gap.
        sleeps: List[float] = []

        async def record_sleep(delay: float) -> None:
            sleeps.append(delay)

        try:
            await process_virtual_chain_notification(
                client,
                cache,
                tracker,
                {
                    "removedChainBlockHashes": [],
                    "addedChainBlockHashes": [b1, b2],
                    "acceptedTransactionIds": [
                        {"acceptingBlockHash": b1, "acceptedTransactionIds": [tx_cb, tx_missing]},
                        {"acceptingBlockHash": b2, "acceptedTransactionIds": []},
                    ],
                },
                DEFAULT_SIDECAR_URL + "/v1/ingest/block",
                ingest_secret="s3cr3t",
                post_fn=fake_post,
                max_attempts=3,
                sleep_fn=record_sleep,
            )
            raise AssertionError("unresolved accepted txid must stop the bridge")
        except BridgeGapError as exc:
            assert exc.block_hash == b1 and b1 in str(exc)
        assert posted == [] and b2_attempts == 0
        assert tracker.tip() is None
        assert sleeps == [backoff_delay(1), backoff_delay(2)]

        # Notification 1: adds b1 (mergeset includes m_blue; tx_unaccepted omitted) and b2
        # (transient HTTP 503 once, then success: posted exactly once and the chain continues).
        n1 = await process_virtual_chain_notification(
            client,
            cache,
            tracker,
            {
                "removedChainBlockHashes": [],
                "addedChainBlockHashes": [b1, b2],
                "acceptedTransactionIds": [
                    {"acceptingBlockHash": b1, "acceptedTransactionIds": [tx_cb, tx_m1, tx_m2]},
                    {"acceptingBlockHash": b2, "acceptedTransactionIds": []},
                ],
            },
            DEFAULT_SIDECAR_URL + "/v1/ingest/block",
            ingest_secret="s3cr3t",
            post_fn=fake_post,
            sleep_fn=no_sleep,
        )
        assert n1 == 2
        assert b2_attempts == 2
        assert [p["block_hash"] for p, _ in posted] == [b1, b2]
        p1, sec1 = posted[0]
        assert sec1 == "s3cr3t"
        assert "parent_block_hash" not in p1
        assert p1["removals"] == [{"txid": tx_prev, "index": 0}]
        added_outpoints = {(a["txid"], a["index"]) for a in p1["additions"]}
        assert added_outpoints == {(tx_cb, 0), (tx_m1, 1), (tx_m2, 0)}
        assert (tx_unaccepted, 0) not in added_outpoints
        assert (tx_m1, 0) not in added_outpoints  # cancelled within mergeset

        # b2 chained onto b1; then reorg b2 -> b2_fork and verify parent_block_hash == b1.
        assert posted[1][0]["parent_block_hash"] == b1
        assert tracker.tip() == b2

        n3 = await process_virtual_chain_notification(
            client,
            cache,
            tracker,
            {
                "removedChainBlockHashes": [b2],
                "addedChainBlockHashes": [b2_fork],
                "acceptedTransactionIds": [{"acceptingBlockHash": b2_fork, "acceptedTransactionIds": []}],
            },
            DEFAULT_SIDECAR_URL + "/v1/ingest/block",
            ingest_secret="s3cr3t",
            post_fn=fake_post,
        )
        assert n3 == 1
        assert posted[2][0]["block_hash"] == b2_fork
        assert posted[2][0]["parent_block_hash"] == b1

        # 2c. Persistent HTTP 4xx: stop at once (no retry), and post nothing after it.
        b3 = "55" * 32
        b4 = "66" * 32
        for h, sp in ((b3, b2_fork), (b4, b3)):
            blocks_db[h] = {
                "header": {"blueScore": 12, "daaScore": 12},
                "verboseData": {"selectedParentHash": sp, "mergeSetBluesHashes": [], "mergeSetRedsHashes": []},
                "transactions": [],
            }
        attempts_4xx: List[str] = []

        def reject_post(url: str, payload: Dict[str, Any], secret: Optional[str]) -> Dict[str, Any]:
            attempts_4xx.append(payload["block_hash"])
            raise urllib.error.HTTPError(
                url, 400, "Bad Request", hdrs=None, fp=io.BytesIO(b"simulated 400")  # type: ignore[arg-type]
            )

        try:
            await process_virtual_chain_notification(
                client,
                cache,
                tracker,
                {
                    "removedChainBlockHashes": [],
                    "addedChainBlockHashes": [b3, b4],
                    "acceptedTransactionIds": [
                        {"acceptingBlockHash": b3, "acceptedTransactionIds": []},
                        {"acceptingBlockHash": b4, "acceptedTransactionIds": []},
                    ],
                },
                DEFAULT_SIDECAR_URL + "/v1/ingest/block",
                ingest_secret="s3cr3t",
                post_fn=reject_post,
                sleep_fn=no_sleep,
            )
            raise AssertionError("HTTP 4xx must stop the bridge")
        except BridgeGapError as exc:
            assert exc.block_hash == b3 and "HTTP 400" in str(exc)
        assert attempts_4xx == [b3]
        assert len(posted) == 3 and tracker.tip() == b2_fork

        # 2d. Persistent transient failure (connection error): bounded retries, then stop.
        attempts_conn: List[str] = []

        def down_post(url: str, payload: Dict[str, Any], secret: Optional[str]) -> Dict[str, Any]:
            attempts_conn.append(payload["block_hash"])
            raise urllib.error.URLError("connection refused")

        try:
            await process_virtual_chain_notification(
                client,
                cache,
                tracker,
                {
                    "removedChainBlockHashes": [],
                    "addedChainBlockHashes": [b3, b4],
                    "acceptedTransactionIds": [
                        {"acceptingBlockHash": b3, "acceptedTransactionIds": []},
                        {"acceptingBlockHash": b4, "acceptedTransactionIds": []},
                    ],
                },
                DEFAULT_SIDECAR_URL + "/v1/ingest/block",
                post_fn=down_post,
                max_attempts=3,
                sleep_fn=no_sleep,
            )
            raise AssertionError("persistent POST failure must stop the bridge")
        except BridgeGapError as exc:
            assert exc.block_hash == b3
        assert attempts_conn == [b3, b3, b3]
        assert len(posted) == 3 and tracker.tip() == b2_fork

        # 2e. Selected parent check. A block whose selected parent is tracked below the tip
        #     (an unreported reorg) rolls the tracker back and names that parent.
        b5 = "77" * 32
        blocks_db[b5] = {
            "header": {"blueScore": 11, "daaScore": 11},
            "verboseData": {"selectedParentHash": b1, "mergeSetBluesHashes": [], "mergeSetRedsHashes": []},
            "transactions": [],
        }

        def one_block(h: str) -> Dict[str, Any]:
            return {
                "removedChainBlockHashes": [],
                "addedChainBlockHashes": [h],
                "acceptedTransactionIds": [{"acceptingBlockHash": h, "acceptedTransactionIds": []}],
            }

        assert tracker.chain[-2:] == [b1, b2_fork]
        await process_virtual_chain_notification(
            client, cache, tracker, one_block(b5), "u", post_fn=fake_post, sleep_fn=no_sleep
        )
        assert posted[-1][0]["block_hash"] == b5 and posted[-1][0]["parent_block_hash"] == b1
        assert tracker.chain[-2:] == [b1, b5]
        #     A selected parent that is not tracked at all stops the bridge, posting nothing.
        b6 = "88" * 32
        blocks_db[b6] = {
            "header": {"blueScore": 13, "daaScore": 13},
            "verboseData": {"selectedParentHash": "99" * 32, "mergeSetBluesHashes": [], "mergeSetRedsHashes": []},
            "transactions": [],
        }
        n_posted = len(posted)
        try:
            await process_virtual_chain_notification(
                client, cache, tracker, one_block(b6), "u", post_fn=fake_post, sleep_fn=no_sleep
            )
            raise AssertionError("an untracked selected parent must stop the bridge")
        except BridgeGapError as exc:
            assert exc.block_hash == b6 and "not on the tracked chain" in str(exc)
        assert len(posted) == n_posted and tracker.tip() == b5
        #     A block without a selected parent hash is malformed: bounded retries, then stop.
        b7 = "8a" * 32
        blocks_db[b7] = {
            "header": {"blueScore": 12, "daaScore": 12},
            "verboseData": {"mergeSetBluesHashes": [], "mergeSetRedsHashes": []},
            "transactions": [],
        }
        try:
            await process_virtual_chain_notification(
                client, cache, tracker, one_block(b7), "u", post_fn=fake_post, max_attempts=2,
                sleep_fn=no_sleep,
            )
            raise AssertionError("a block without selectedParentHash must stop the bridge")
        except BridgeGapError as exc:
            assert exc.block_hash == b7 and "selectedParentHash" in str(exc)
        assert len(posted) == n_posted
    finally:
        await client.close()

    # 2f. Missing or malformed RPC fields stop the diff; no default is substituted.
    def mutated(h: str, fn: Any) -> Dict[str, Any]:
        blk = json.loads(json.dumps(blocks_db[h]))
        fn(blk)
        return blk

    def prev_out(b: Dict[str, Any]) -> Dict[str, Any]:
        return b["transactions"][0]["inputs"][0]["previousOutpoint"]

    accepted = [tx_cb, tx_m1, tx_m2]
    good = build_mergeset_utxo_diff(blocks_db[b1], [blocks_db[m_blue]], accepted)
    assert good[0] == [{"txid": tx_prev, "index": 0}]
    header_cases: Dict[str, Any] = {
        "header missing": lambda b: b.pop("header"),
        "daaScore missing": lambda b: b["header"].pop("daaScore"),
        "daaScore not a number": lambda b: b["header"].update(daaScore="ten"),
    }
    mergeset_cases: Dict[str, Any] = {
        "previousOutpoint missing": lambda b: b["transactions"][0]["inputs"][0].pop("previousOutpoint"),
        "previous txid missing": lambda b: prev_out(b).pop("transactionId"),
        "previous txid short": lambda b: prev_out(b).update(transactionId="aa" * 31),
        "previous txid not hex": lambda b: prev_out(b).update(transactionId="zz" * 32),
        "index missing": lambda b: prev_out(b).pop("index"),
        "index negative": lambda b: prev_out(b).update(index=-1),
        "index over u32": lambda b: prev_out(b).update(index=1 << 32),
        "index boolean": lambda b: prev_out(b).update(index=True),
        "value missing": lambda b: b["transactions"][0]["outputs"][0].pop("value"),
        "value fractional": lambda b: b["transactions"][0]["outputs"][0].update(value=1.5),
        "value negative": lambda b: b["transactions"][0]["outputs"][0].update(value=-5),
    }
    cases = [(n, mutated(b1, fn), [blocks_db[m_blue]]) for n, fn in header_cases.items()]
    cases += [(n, blocks_db[b1], [mutated(m_blue, fn)]) for n, fn in mergeset_cases.items()]
    for name, accepting, merged in cases:
        try:
            build_mergeset_utxo_diff(accepting, merged, accepted)
            raise AssertionError(f"malformed field accepted: {name}")
        except ValueError:
            pass
    # Decimal strings, as some RPC encoders send large integers, are still read exactly.
    as_string = mutated(m_blue, lambda b: b["transactions"][0]["outputs"][1].update(value="200"))
    assert build_mergeset_utxo_diff(blocks_db[b1], [as_string], accepted) == good

    # 3. kaspad v2.0.1 fixes (v0.9.5).
    # 3a. Subscription: `subscribe` with the VirtualChainChanged params; a refusal raises.
    class FakeCaller:
        def __init__(self, reply: Dict[str, Any]) -> None:
            self.reply = reply
            self.calls: List[Tuple[str, Dict[str, Any]]] = []

        async def call(self, method: str, params: Dict[str, Any], timeout: float = 15.0) -> Dict[str, Any]:
            self.calls.append((method, params))
            return self.reply

    ok_caller = FakeCaller({"id": 1, "params": {}})
    await subscribe_virtual_chain(ok_caller)
    assert ok_caller.calls == [
        ("subscribe", {"VirtualChainChanged": {"include_accepted_transaction_ids": True}})
    ]
    try:
        await subscribe_virtual_chain(FakeCaller({"id": 1, "error": "RPC method not found"}))
        raise AssertionError("a refused subscription must raise")
    except RuntimeError as exc:
        assert "method not found" in str(exc)
    inner = {"addedChainBlockHashes": [b1], "removedChainBlockHashes": []}
    assert notification_params({"params": {"VirtualChainChanged": inner}}) == inner
    assert notification_params({"params": inner}) == inner

    # 3b. Outputs: v2.0.1 hex-string scriptPublicKey and `covenant` object, and the older shape.
    cov = "c0" * 32
    assert output_fields({"scriptPublicKey": "000020" + "ab" * 32 + "ac"}) == (0, "20" + "ab" * 32 + "ac", None)
    assert output_fields({"scriptPublicKey": "0001aa", "covenant": {"authorizingInput": 0, "covenantId": cov}}) == (1, "aa", cov)
    assert output_fields({"scriptPublicKey": {"version": 0, "scriptPublicKey": "51"}, "covenantId": cov}) == (0, "51", cov)
    for bad in (
        {"scriptPublicKey": "000"},
        {"scriptPublicKey": "0000zz"},
        {"scriptPublicKey": 7},
        {"scriptPublicKey": "0000", "covenant": {"authorizingInput": 0}},
        {"scriptPublicKey": "0000", "covenant": {"covenantId": cov}, "covenantId": "d0" * 32},
    ):
        try:
            output_fields(bad)
            raise AssertionError(f"malformed output accepted: {bad}")
        except ValueError:
            pass
    old_shape = blocks_db[b1]
    new_shape = json.loads(json.dumps(old_shape))
    for tx in new_shape["transactions"]:
        for o in tx["outputs"]:
            spk = o["scriptPublicKey"]
            o["scriptPublicKey"] = "%04x" % spk["version"] + spk["scriptPublicKey"]
    accepted = [tx_cb, tx_m1, tx_m2]
    assert build_mergeset_utxo_diff(new_shape, [blocks_db[m_blue]], accepted) == build_mergeset_utxo_diff(
        old_shape, [blocks_db[m_blue]], accepted
    )

    # 3c. Start point `live`: blue scores rebased by a multiple of E, pre-start spends dropped,
    #     tracking rolled back on a reorg.
    sent: List[Dict[str, Any]] = []

    def rec_post(url: str, payload: Dict[str, Any], secret: Optional[str]) -> Dict[str, Any]:
        sent.append(payload)
        return {"accepted": True}

    def add(t: str, i: int = 0) -> Dict[str, Any]:
        return {"txid": t, "index": i, "amount": 1, "block_daa_score": 1, "is_coinbase": False,
                "spk_version": 0, "covenant_id_hex": None, "script_hex": "51"}

    gen = "00" * 32
    reb = LiveStartRebaser(1000, gen, post_fn=rec_post)
    first = 630_866_940
    reb.post("u", {"block_hash": "01" * 32, "blue_score": first, "removals": [{"txid": "f0" * 32, "index": 3}],
                   "additions": [add("a1" * 32)]}, None)
    reb.post("u", {"block_hash": "02" * 32, "blue_score": first + 70, "parent_block_hash": "01" * 32,
                   "removals": [{"txid": "a1" * 32, "index": 0}], "additions": [add("a2" * 32)]}, None)
    assert reb.offset == 630_866_000 and [p["blue_score"] for p in sent] == [940, 1010]
    assert sent[0]["blue_score"] // 1000 == 0 and sent[1]["blue_score"] // 1000 == 1  # boundary kept
    assert sent[0]["removals"] == [] and sent[1]["removals"] == [{"txid": "a1" * 32, "index": 0}]
    assert reb.pre_start_removals == 1 and reb.live == {("a2" * 32, 0)}
    # Reorg: a sibling of block 02 on block 01 sees a1 unspent again and a2 gone.
    reb.post("u", {"block_hash": "03" * 32, "blue_score": first + 70, "parent_block_hash": "01" * 32,
                   "removals": [{"txid": "a2" * 32, "index": 0}], "additions": []}, None)
    assert sent[2]["removals"] == [] and reb.live == {("a1" * 32, 0)} and reb.pre_start_removals == 2
    try:
        reb.post("u", {"block_hash": "04" * 32, "blue_score": first + 90, "parent_block_hash": "ee" * 32,
                       "removals": [], "additions": []}, None)
        raise AssertionError("an untracked parent must raise")
    except RuntimeError:
        pass
    on_boundary = LiveStartRebaser(1000, gen, post_fn=rec_post)
    on_boundary.post("u", {"block_hash": "05" * 32, "blue_score": 7_000, "removals": [], "additions": []}, None)
    assert sent[-1]["blue_score"] == 1000  # never 0: the sidecar genesis sits at blue score 0
    # A reorg that removes the start block: the replacement has no tracked parent, so it is posted
    # on the sidecar genesis, and tracking restarts (a spend of the removed block's coin is dropped).
    restart = LiveStartRebaser(1000, gen, post_fn=rec_post)
    restart.post("u", {"block_hash": "06" * 32, "blue_score": 7_100, "removals": [],
                       "additions": [add("b1" * 32)]}, None)
    first_06 = sent[-1]
    assert first_06["parent_block_hash"] == gen
    restart.post("u", {"block_hash": "07" * 32, "blue_score": 7_100, "removals": [{"txid": "b1" * 32, "index": 0}],
                       "additions": [add("b2" * 32)]}, None)
    assert sent[-1]["parent_block_hash"] == gen and sent[-1]["blue_score"] == 100
    assert sent[-1]["removals"] == [] and restart.live == {("b2" * 32, 0)}
    assert [h for h, _, _ in restart.stack] == ["07" * 32] and restart.pre_start_removals == 1
    # The chain returns to the start block: its second post must equal its first, or the sidecar
    # refuses it (HTTP 409, found by gate 7 against Testnet-10).
    restart.post("u", {"block_hash": "06" * 32, "blue_score": 7_100, "removals": [],
                       "additions": [add("b1" * 32)]}, None)
    assert sent[-1] == first_06 and restart.live == {("b1" * 32, 0)}

    print(
        "kaspad_bridge.py self-tests PASSED (mergeset diff, id-matching, reorg parent, unresolved txid stop, "
        "5xx retry, 4xx stop, selected parent, strict RPC fields, v2.0.1 subscribe, v2.0.1 outputs, "
        "live start point)"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Kaspa JSON-wRPC -> kaspa-epmt-sidecar live bridge")
    p.add_argument(
        "--network",
        choices=("mainnet", "testnet"),
        default="mainnet",
        help="Kaspa network used for default kaspad JSON-wRPC port (mainnet=18110, testnet=18210)",
    )
    p.add_argument(
        "--kaspad-wrpc",
        default=None,
        help="kaspad JSON-wRPC WebSocket URL (defaults to network JSON port: 18110 mainnet / 18210 testnet)",
    )
    p.add_argument(
        "--sidecar-url",
        default=DEFAULT_SIDECAR_URL,
        help=f"kaspa-epmt-sidecar HTTP base URL (default {DEFAULT_SIDECAR_URL})",
    )
    p.add_argument(
        "--ingest-secret",
        default=None,
        help="Optional shared secret sent in X-Epmt-Ingest-Secret (falls back to EPMT_INGEST_SECRET)",
    )
    p.add_argument(
        "--start-point",
        choices=("genesis", "live"),
        default="genesis",
        help="genesis: post real blue scores and every spend (sidecar followed the chain from genesis); "
        "live: rebase blue scores by a multiple of E and drop spends of pre-start coins (running network)",
    )
    p.add_argument("--self-test", action="store_true", help="Run built-in unit tests and exit")
    args = p.parse_args()

    if args.self_test:
        asyncio.run(_run_self_tests())
        return

    wrpc_url = args.kaspad_wrpc or default_wrpc_url(args.network)
    secret = args.ingest_secret or os.environ.get("EPMT_INGEST_SECRET") or None
    try:
        asyncio.run(
            run_bridge(wrpc_url, args.sidecar_url, ingest_secret=secret, start_point=args.start_point)
        )
    except BridgeGapError as exc:
        print(f"fatal: {exc}; forwarding stopped to avoid a gap", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
