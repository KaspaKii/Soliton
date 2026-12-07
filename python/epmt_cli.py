#!/usr/bin/env python3
"""
E-PMT v2.4 Operator CLI & Networked HTTP Snapshot Sync Client (zero external dependencies).

Talks to any running `kaspa-epmt-sidecar` over HTTP:
  - status                      Show commitment, epoch, base snapshot, and timing summary
  - metrics [--prometheus]      Show JSON `/v1/metrics` or Prometheus `/metrics`
  - prove <txid>:<index>        Fetch `/v1/proof/{txid}/{index}` and verify locally via `epmt.py`
  - delta-prove <txid>:<index>  Fetch `/v1/delta-proof/{txid}/{index}` and verify locally
  - sync                        Perform a full networked top-down HTTP snapshot sync against
                                `/v1/epoch/opening`, `/v1/snapshot/expand/{hash}`, and
                                `/v1/snapshot/records/{hash}`, verifying every edge & leaf hash
  - --self-test                 Run an end-to-end loopback TCP HTTP test of `prove`, `delta-prove`,
                                and `sync` against an in-process Spec v2.4 sidecar mock
"""

from __future__ import annotations

import argparse
import http.server
import json
import sys
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import epmt  # noqa: E402


# Largest HTTP response body the CLI reads. The largest honest one is a snapshot records
# response: at most 4,096 records and 1 MiB of entries, hex-encoded in JSON (about 2.7 MB).
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
# Wall-clock limit for one whole HTTP request, including reading the body.
REQUEST_DEADLINE_S = 60.0


def _read_capped(url: str, timeout: float, cap: int = MAX_RESPONSE_BYTES) -> bytes:
    """GETs `url` and returns its body; raises `ValueError` if the body exceeds `cap` bytes and
    `TimeoutError` if the whole request takes longer than `REQUEST_DEADLINE_S`."""
    deadline = time.monotonic() + REQUEST_DEADLINE_S
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        declared = resp.headers.get("Content-Length")
        if declared is not None and declared.isdigit() and int(declared) > cap:
            raise ValueError(f"response from {url} declares {declared} bytes, over the {cap}-byte cap")
        chunks: List[bytes] = []
        total = 0
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(f"response from {url} took longer than {REQUEST_DEADLINE_S} s")
            chunk = resp.read(min(65_536, cap + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > cap:
                raise ValueError(f"response from {url} exceeds the {cap}-byte cap")
        return b"".join(chunks)


class HttpSnapshotPeer:
    """Networked `snapshot_sync` peer talking to `kaspa-epmt-sidecar` over HTTP."""

    def __init__(self, base_url: str, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _get_json(self, path: str) -> Any:
        return json.loads(_read_capped(f"{self.base_url}{path}", self.timeout).decode("utf-8"))

    def get_opening(self) -> bytes:
        dto = self._get_json("/v1/epoch/opening")
        return bytes.fromhex(dto["opening_hex"])

    def expand(
        self, node_hash: bytes, max_levels: int, count_cap: int, byte_cap: int
    ) -> List[Tuple[bytes, int, int, int, bytes, int, int, bytes]]:
        edges = self._get_json(f"/v1/snapshot/expand/{node_hash.hex()}")
        return [
            (
                bytes.fromhex(e["parent_hash"]),
                int(e["d"]),
                int(e["c_left"]),
                int(e["b_left"]),
                bytes.fromhex(e["h_left"]),
                int(e["c_right"]),
                int(e["b_right"]),
                bytes.fromhex(e["h_right"]),
            )
            for e in edges
        ]

    def get_records(self, node_hash: bytes) -> List[Tuple[bytes, bytes]]:
        dto = self._get_json(f"/v1/snapshot/records/{node_hash.hex()}")
        return [(bytes.fromhex(k), bytes.fromhex(e)) for k, e in dto["records"]]


def _get_json(base_url: str, path: str, timeout: float = 15.0) -> Any:
    return json.loads(_read_capped(f"{base_url.rstrip('/')}{path}", timeout).decode("utf-8"))


def _get_text(base_url: str, path: str, timeout: float = 15.0) -> str:
    return _read_capped(f"{base_url.rstrip('/')}{path}", timeout).decode("utf-8")


def _parse_outpoint(spec: str) -> Tuple[str, int]:
    if ":" not in spec:
        raise ValueError("outpoint must be formatted as <64-hex-txid>:<vout>")
    txid, idx_s = spec.split(":", 1)
    if len(txid) != 64:
        raise ValueError("txid must be 64 hex characters")
    bytes.fromhex(txid)
    return txid.lower(), int(idx_s)


def cmd_status(base_url: str) -> None:
    st = _get_json(base_url, "/v1/status")
    print(json.dumps(st, indent=2))


def cmd_metrics(base_url: str, prometheus: bool) -> None:
    if prometheus:
        print(_get_text(base_url, "/metrics").rstrip())
    else:
        print(json.dumps(_get_json(base_url, "/v1/metrics"), indent=2))


def cmd_prove(base_url: str, outpoint: str) -> None:
    txid, idx = _parse_outpoint(outpoint)
    dto = _get_json(base_url, f"/v1/proof/{txid}/{idx}")
    key = epmt.make_key(bytes.fromhex(txid), idx)
    is_mem, entry, base_bh, base_bs = epmt.verify_proof(
        bytes.fromhex(dto["header_commitment"]),
        int(dto["header_blue_score"]),
        int(dto["epoch_width"]),
        key,
        bytes.fromhex(dto["proof_hex"]),
    )
    print(
        json.dumps(
            {
                "verified_against": "sidecar commitment (not anchored to a header)",
                "is_member": is_mem,
                "proof_bytes": dto["proof_bytes"],
                "base_block_hash": base_bh.hex(),
                "base_blue_score": base_bs,
                "entry_len": len(entry) if entry is not None else None,
            },
            indent=2,
        )
    )


def cmd_delta_prove(base_url: str, outpoint: str) -> None:
    txid, idx = _parse_outpoint(outpoint)
    dto = _get_json(base_url, f"/v1/delta-proof/{txid}/{idx}")
    key = epmt.make_key(bytes.fromhex(txid), idx)
    slot, kind, bh, bbs, entry = epmt.verify_delta_event_proof(
        bytes.fromhex(dto["header_commitment"]),
        int(dto["header_blue_score"]),
        int(dto["epoch_width"]),
        key,
        bytes.fromhex(dto["proof_hex"]),
    )
    print(
        json.dumps(
            {
                "verified_against": "sidecar commitment (not anchored to a header)",
                "epoch_slot": "delta_curr" if slot == 1 else "delta_prev",
                "event_kind": "addition" if kind == 1 else "removal",
                "block_hash": bh.hex(),
                "block_blue_score": bbs,
                "proof_bytes": dto["proof_bytes"],
                "entry_len": len(entry) if entry is not None else None,
            },
            indent=2,
        )
    )


def cmd_sync(base_url: str, count_cap: int = 64, byte_cap: int = 65536) -> epmt.SnapshotStats:
    st = _get_json(base_url, "/v1/status")
    hdr = bytes.fromhex(st["utxo_commitment"])
    bs = int(st["blue_score"])
    ew = int(st["epoch_width"])
    expected_base_bh = bytes.fromhex(st["base_block_hash"])
    t0 = time.perf_counter()
    peer = HttpSnapshotPeer(base_url)
    stats = epmt.snapshot_sync(
        hdr,
        bs,
        ew,
        peers=[peer],
        count_cap=count_cap,
        byte_cap=byte_cap,
        expand_levels=4,
        expected_base_block_hash=expected_base_bh,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(
        json.dumps(
            {
                "verified_network_sync": True,
                "recovered_coins": len(stats.recovered),
                "base_block_hash": stats.base_block_hash.hex(),
                "base_blue_score": stats.base_blue_score,
                "expansion_rpcs": stats.expansion_rpcs,
                "record_rpcs": stats.record_rpcs,
                "peak_frontier_entries": stats.peak_frontier_entries,
                "payload_bytes": stats.payload_bytes,
                "elapsed_ms": round(dt_ms, 2),
            },
            indent=2,
        )
    )
    return stats


def _run_self_test() -> None:
    import hashlib
    import random

    rng = random.Random(20261207)
    utxos: Dict[bytes, bytes] = {}
    for i in range(180):
        txid = rng.randbytes(32)
        entry = epmt.encode_entry(
            rng.randint(1, 10**10), 0, i == 0, 0, rng.randbytes(34), covenant_id=(rng.randbytes(32) if i % 4 == 0 else None)
        )
        utxos[epmt.make_key(txid, 0)] = entry

    gen_bh = hashlib.blake2b(b"cli-http-gen", digest_size=32).digest()
    state = epmt.EPMTState.from_genesis(
        utxos, gen_bh, 0, epoch_width=20, ghostdag_k=4, finality_depth=epmt.KASPA_FINALITY_DEPTH_10BPS
    )
    # Apply one intra-epoch block so delta-prove also works
    spent_key = sorted(utxos.keys())[0]
    add_txid = rng.randbytes(32)
    add_key = epmt.make_key(add_txid, 0)
    add_entry = epmt.encode_entry(777_000, 1, False, 0, rng.randbytes(34))
    blk1_bh = hashlib.blake2b(b"cli-http-blk1", digest_size=32).digest()
    state = state.advance_block(blk1_bh, 1, [spent_key], [(add_key, add_entry)])

    honest = epmt.HonestSnapshotPeer(state, utxos)
    base_root, base_count, base_bytes = epmt.root_triple(state.base_tree)
    all_adds = {add_key: add_entry}

    class MockSidecarHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/v1/status":
                self._send_json(
                    {
                        "version": "0.9.10",
                        "spec_version": "2.4",
                        "epoch_width": state.epoch_width,
                        "blue_score": state.last_blue_score,
                        "base_block_hash": state.base_block_hash.hex(),
                        "base_blue_score": state.base_blue_score,
                        "utxo_commitment": state.utxo_commitment.hex(),
                        "base_root": base_root.hex(),
                        "base_count": base_count,
                        "base_bytes": base_bytes,
                    }
                )
            elif self.path == "/v1/epoch/opening":
                op = honest.get_opening()
                self._send_json({"opening_hex": op.hex(), "opening_bytes": len(op)})
            elif self.path.startswith("/v1/snapshot/expand/"):
                h = bytes.fromhex(self.path.split("/")[-1])
                edges = honest.expand(h, 4, 32, 65536)
                self._send_json(
                    [
                        {
                            "parent_hash": e[0].hex(),
                            "d": e[1],
                            "c_left": e[2],
                            "b_left": e[3],
                            "h_left": e[4].hex(),
                            "c_right": e[5],
                            "b_right": e[6],
                            "h_right": e[7].hex(),
                        }
                        for e in edges
                    ]
                )
            elif self.path.startswith("/v1/snapshot/records/"):
                h = bytes.fromhex(self.path.split("/")[-1])
                recs = honest.get_records(h)
                self._send_json(
                    {"node_hash": h.hex(), "count": len(recs), "records": [[k.hex(), e.hex()] for k, e in recs]}
                )
            elif self.path.startswith("/v1/proof/"):
                parts = self.path.split("/")
                txid_h, vout = parts[3], int(parts[4])
                k = epmt.make_key(bytes.fromhex(txid_h), vout)
                p = epmt.generate_proof(state, k, utxos)
                self._send_json(
                    {
                        "header_commitment": state.utxo_commitment.hex(),
                        "header_blue_score": state.last_blue_score,
                        "epoch_width": state.epoch_width,
                        "proof_bytes": len(p),
                        "proof_hex": p.hex(),
                    }
                )
            elif self.path.startswith("/v1/delta-proof/"):
                parts = self.path.split("/")
                txid_h, vout = parts[3], int(parts[4])
                k = epmt.make_key(bytes.fromhex(txid_h), vout)
                p = epmt.generate_delta_event_proof(state, 1, k, 1, all_adds)
                self._send_json(
                    {
                        "header_commitment": state.utxo_commitment.hex(),
                        "header_blue_score": state.last_blue_score,
                        "epoch_width": state.epoch_width,
                        "proof_bytes": len(p),
                        "proof_hex": p.hex(),
                    }
                )
            elif self.path.startswith("/test/big"):
                body = b"x" * 5_000
                self.send_response(200)
                if self.path == "/test/big":
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockSidecarHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        stats = cmd_sync(base_url, count_cap=32, byte_cap=65536)
        assert stats.recovered == utxos
        assert stats.expansion_rpcs >= 1 and stats.record_rpcs >= 2

        # Verify base proof & delta proof over loopback HTTP
        probe_key = sorted(utxos.keys())[10]
        cmd_prove(base_url, f"{probe_key[:32].hex()}:0")
        cmd_delta_prove(base_url, f"{add_txid.hex()}:0")

        # Response bodies over the cap are refused, with or without a Content-Length header.
        for path in ("/test/big", "/test/big-no-length"):
            assert len(_read_capped(base_url + path, 15.0, cap=5_000)) == 5_000
            try:
                _read_capped(base_url + path, 15.0, cap=4_999)
                raise AssertionError("oversized response accepted")
            except ValueError:
                pass
    finally:
        srv.shutdown()
        srv.server_close()

    print(
        f"epmt_cli.py self-tests PASSED | HTTP snapshot sync recovered {len(utxos)} coins "
        f"({stats.expansion_rpcs} expand + {stats.record_rpcs} record RPCs) | HTTP base & delta proof verification OK"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="E-PMT v2.4 Operator CLI & HTTP Snapshot Sync Client")
    p.add_argument("--sidecar-url", default="http://127.0.0.1:18310", help="Sidecar HTTP base URL")
    p.add_argument("--self-test", action="store_true", help="Run loopback HTTP sync & proof self-test")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("status", help="Fetch /v1/status")
    pm = sub.add_parser("metrics", help="Fetch /v1/metrics or Prometheus /metrics")
    pm.add_argument("--prometheus", action="store_true")
    pp = sub.add_parser("prove", help="Fetch and locally verify a base proof")
    pp.add_argument("outpoint", help="<64-hex-txid>:<vout>")
    pd = sub.add_parser("delta-prove", help="Fetch and locally verify a sub-epoch delta proof")
    pd.add_argument("outpoint", help="<64-hex-txid>:<vout>")
    ps = sub.add_parser("sync", help="Run a verified top-down HTTP snapshot sync")
    ps.add_argument("--count-cap", type=int, default=64)
    ps.add_argument("--byte-cap", type=int, default=65536)

    args = p.parse_args()
    if args.self_test:
        _run_self_test()
        return
    if args.cmd == "status":
        cmd_status(args.sidecar_url)
    elif args.cmd == "metrics":
        cmd_metrics(args.sidecar_url, args.prometheus)
    elif args.cmd == "prove":
        cmd_prove(args.sidecar_url, args.outpoint)
    elif args.cmd == "delta-prove":
        cmd_delta_prove(args.sidecar_url, args.outpoint)
    elif args.cmd == "sync":
        cmd_sync(args.sidecar_url, count_cap=args.count_cap, byte_cap=args.byte_cap)
    else:
        p.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
