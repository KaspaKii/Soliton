#!/usr/bin/env python3
"""
Standalone E-PMT v2.4 (v0.8, Merkleized 16-Event Diff Pages + MMR) Python Benchmark: verifies single-pass leaf savings
and exact bg_comp parity between In-RAM and Incremental Hybrid.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from epmt import (
    D_EMPTY,
    DeltaChunk,
    EPMTState,
    FoldOp,
    HonestSnapshotPeer,
    IncrementalHybridPMT,
    KASPA_FINALITY_DEPTH_10BPS,
    Meter,
    MmrState,
    batch_fold,
    build_pmt_from_dict,
    compute_base_id,
    compute_base_id_from_triple,
    compute_epoch_anchor,
    compute_header_commitment,
    compute_leaf_hash,
    encode_entry,
    hash_block_diff,
    make_key,
    net_delta_log,
    snapshot_sync,
    validate_epoch_width,
)


class PerBlockPMT:
    def __init__(self, initial_utxos: Dict[bytes, bytes], meter: Meter) -> None:
        self.meter = meter
        self.tree = build_pmt_from_dict(initial_utxos, meter, phase="bg")

    def apply_block(
        self,
        removals: Sequence[bytes],
        additions: Sequence[Tuple[bytes, bytes]],
    ) -> bytes:
        ops: List[FoldOp] = [FoldOp(key=k, is_add=False) for k in removals]
        for k, e in additions:
            lh = compute_leaf_hash(k, e, self.meter, phase="crit")
            ops.append(FoldOp(key=k, is_add=True, entry_len=len(e), leaf_hash=lh))
        ops.sort(key=lambda o: o.key)
        self.tree = batch_fold(self.tree, ops, self.meter, phase="crit")
        return compute_base_id(self.tree, self.meter, phase="crit")


class HybridDriver:
    def __init__(
        self,
        initial_utxos: Dict[bytes, bytes],
        block_hash: bytes,
        blue_score: int,
        epoch_width: int,
        pin_depth: int,
        meter: Meter,
    ) -> None:
        self.epoch_width = epoch_width
        self.epoch_id = blue_score // epoch_width
        self.hyb = IncrementalHybridPMT(pin_depth=pin_depth)
        init_ops = sorted(
            [
                FoldOp(
                    key=k,
                    is_add=True,
                    entry_len=len(e),
                    leaf_hash=compute_leaf_hash(k, e, meter, "bg"),
                )
                for k, e in initial_utxos.items()
            ],
            key=lambda o: o.key,
        )
        bh, bc, bb = self.hyb.apply_ops(self.epoch_id, init_ops, meter, "bg", record_undo=False)
        self.base_block_hash = block_hash
        self.base_blue_score = blue_score
        self.base_id = compute_base_id_from_triple(bh, bc, bb, meter, "bg")
        self.opening_hash = block_hash
        self.opening_bs = blue_score
        self.delta_prev_mmr = MmrState()
        self.delta_curr_mmr = MmrState()
        self.delta_prev_log: Optional[DeltaChunk] = None
        self.delta_curr_log: Optional[DeltaChunk] = None
        self.epoch_anchor = compute_epoch_anchor(
            self.epoch_id, block_hash, blue_score, self.base_id, D_EMPTY, meter, "bg"
        )
        self.utxo_commitment = compute_header_commitment(self.epoch_anchor, D_EMPTY, meter, "bg")

    def advance_block(
        self,
        block_hash: bytes,
        blue_score: int,
        removals: Sequence[bytes],
        additions: Sequence[Tuple[bytes, bytes]],
        meter: Meter,
    ) -> bytes:
        new_epoch = blue_score // self.epoch_width
        de = new_epoch - self.epoch_id
        if de < 0 or de >= 2:
            raise ValueError(f"invalid epoch step de={de}")
        diff_root, rems_s, hashed_adds = hash_block_diff(removals, additions, meter)
        if diff_root is not None:
            self.delta_curr_mmr = self.delta_curr_mmr.append(block_hash, blue_score, diff_root, meter, "crit")
            self.delta_curr_log = DeltaChunk(
                parent=self.delta_curr_log,
                block_hash=block_hash,
                blue_score=blue_score,
                diff_root=diff_root,
                removals=tuple(rems_s),
                hashed_adds=tuple(hashed_adds),
            )
        if de == 1:
            if self.delta_prev_log is not None:
                ops, _ = net_delta_log(self.delta_prev_log)
                bh, bc, bb = self.hyb.apply_ops(new_epoch, ops, meter, "bg")
                self.base_id = compute_base_id_from_triple(bh, bc, bb, meter, "bg")
            self.base_block_hash = self.opening_hash
            self.base_blue_score = self.opening_bs
            self.delta_prev_mmr = self.delta_curr_mmr
            self.delta_prev_log = self.delta_curr_log
            self.opening_hash = block_hash
            self.opening_bs = blue_score
            self.delta_curr_mmr = MmrState()
            self.delta_curr_log = None
            self.epoch_anchor = compute_epoch_anchor(
                new_epoch,
                self.base_block_hash,
                self.base_blue_score,
                self.base_id,
                self.delta_prev_mmr.root,
                meter,
                "bg",
            )
            self.epoch_id = new_epoch

        self.utxo_commitment = compute_header_commitment(
            self.epoch_anchor, self.delta_curr_mmr.root, meter, "crit"
        )
        return self.utxo_commitment


def run_benchmark(
    n_coins: int,
    n_blocks: int,
    epoch_width: int,
    muts_per_block: int,
    recent_prob: float,
    pin_depth: int,
    seed: int,
) -> None:
    validate_epoch_width(epoch_width, 0, KASPA_FINALITY_DEPTH_10BPS)
    rng = random.Random(seed)

    def make_utxo(daa: int, txid: Optional[bytes] = None, idx: int = 0) -> Tuple[bytes, bytes]:
        t = txid if txid is not None else rng.randbytes(32)
        cov = rng.randbytes(32) if (idx == 0 and rng.random() < 0.2) else None
        e = encode_entry(rng.randint(1, 10**11), daa, False, 0, rng.randbytes(34), covenant_id=cov)
        return make_key(t, idx), e

    print(
        f"Initializing {n_coins:,} coins | blocks={n_blocks} | E={epoch_width} "
        f"| ~{muts_per_block} mut/blk | recent={recent_prob:.0%} | pin_depth={pin_depth}"
    )
    t0 = time.perf_counter()
    init_utxos: Dict[bytes, bytes] = dict(make_utxo(0) for _ in range(n_coins))

    gen_bh = hashlib.blake2b(b"bench-v22-gen", digest_size=32).digest()
    m_pmt, m_epmt, m_hyb = Meter(), Meter(), Meter()

    pmt_blk = PerBlockPMT(init_utxos, meter=m_pmt)
    epmt = EPMTState.from_genesis(
        init_utxos, gen_bh, blue_score=0, epoch_width=epoch_width, ghostdag_k=0,
        finality_depth=KASPA_FINALITY_DEPTH_10BPS, meter=m_epmt
    )
    hyb = HybridDriver(init_utxos, gen_bh, blue_score=0, epoch_width=epoch_width, pin_depth=pin_depth, meter=m_hyb)
    assert epmt.utxo_commitment == hyb.utxo_commitment

    for m in (m_pmt, m_epmt, m_hyb):
        m.reset()

    live = dict(init_utxos)
    live_list = list(live.keys())
    key_pos = {k: i for i, k in enumerate(live_list)}
    recent_ring: Deque[bytes] = deque(maxlen=max(4096, muts_per_block * epoch_width))
    total_spends = 0
    total_creates = 0

    for b in range(1, n_blocks + 1):
        bh = hashlib.blake2b(f"bench-v22-{b}".encode(), digest_size=32).digest()
        n_spends = muts_per_block // 2
        n_creates = muts_per_block - n_spends
        rem_keys: List[bytes] = []
        chosen = set()
        while len(rem_keys) < n_spends and len(chosen) < len(live_list):
            k = None
            if recent_ring and rng.random() < recent_prob:
                cand = recent_ring[rng.randrange(len(recent_ring))]
                if cand in live and cand not in chosen:
                    k = cand
            if k is None:
                cand = live_list[rng.randrange(len(live_list))]
                if cand not in chosen:
                    k = cand
            if k is None:
                continue
            chosen.add(k)
            rem_keys.append(k)

        add_pairs: List[Tuple[bytes, bytes]] = []
        for i in range(0, n_creates, 2):
            txid = rng.randbytes(32)
            for out_idx in range(min(2, n_creates - i)):
                add_pairs.append(make_utxo(b, txid=txid, idx=out_idx))

        for k in rem_keys:
            del live[k]
            pos = key_pos.pop(k)
            last = live_list.pop()
            if pos < len(live_list):
                live_list[pos] = last
                key_pos[last] = pos
        for k, e in add_pairs:
            live[k] = e
            key_pos[k] = len(live_list)
            live_list.append(k)
            recent_ring.append(k)

        total_spends += len(rem_keys)
        total_creates += len(add_pairs)

        pmt_blk.apply_block(rem_keys, add_pairs)
        epmt = epmt.advance_block(bh, b, rem_keys, add_pairs, meter=m_epmt)
        hyb_c = hyb.advance_block(bh, b, rem_keys, add_pairs, meter=m_hyb)
        assert epmt.utxo_commitment == hyb_c

    cur_ep = n_blocks // epoch_width
    for step in (1, 2):
        fbs = (cur_ep + step) * epoch_width
        fbh = hashlib.blake2b(f"flush-{step}".encode(), digest_size=32).digest()
        epmt = epmt.advance_block(fbh, fbs, [], [], meter=m_epmt)
        hyb_c = hyb.advance_block(fbh, fbs, [], [], meter=m_hyb)
        assert epmt.utxo_commitment == hyb_c

    final_bs = (cur_ep + 2) * epoch_width
    epmt_snap = snapshot_sync(
        epmt.utxo_commitment,
        final_bs,
        epoch_width,
        peers=[HonestSnapshotPeer(epmt, live)],
        count_cap=64,
        byte_cap=65536,
        expand_levels=4,
        expected_base_block_hash=epmt.base_block_hash,
    )
    assert len(epmt_snap.recovered) == len(live)

    total_muts = total_spends + total_creates
    elapsed = time.perf_counter() - t0
    print(f"\nCompleted {total_muts:,} mutations in {elapsed:.1f}s | cancelled: {epmt.cancelled_total:,} ({epmt.cancelled_total / max(1, total_spends):.1%})\n")
    hdr = f"{'Commitment':<28} | {'Crit/mut':>8} | {'Bg/mut':>8} | {'Total/mut':>9} | {'Page bytes':>10}"
    print(hdr)
    print("-" * len(hdr))
    page_bytes = sum(len(b) for b in hyb.hyb.pages.values())
    for name, m in [
        ("PMT (Per-Block)", m_pmt),
        ("E-PMT (In-RAM Pipelined)", m_epmt),
        (f"E-PMT (Hybrid Incr. L={pin_depth})", m_hyb),
    ]:
        crit = m.crit_comp / total_muts
        bg = m.bg_comp / total_muts
        print(f"{name:<28} | {crit:>8.2f} | {bg:>8.2f} | {crit + bg:>9.2f} | {page_bytes / 1024:>7.1f} KB")

    assert m_epmt.crit_comp == m_hyb.crit_comp
    assert m_epmt.bg_comp == m_hyb.bg_comp
    print(f"\nEXACT hash-count parity verified: In-RAM bg_comp == Hybrid bg_comp == {m_hyb.bg_comp:,}")


def main() -> None:
    p = argparse.ArgumentParser(description="Standalone E-PMT v2.4 Benchmark")
    p.add_argument("--coins", type=int, default=20_000)
    p.add_argument("--blocks", type=int, default=120)
    p.add_argument("--epoch-width", type=int, default=30)
    p.add_argument("--muts", type=int, default=200)
    p.add_argument("--recent-prob", type=float, default=0.70)
    p.add_argument("--pin-depth", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261206)
    args = p.parse_args()
    run_benchmark(
        n_coins=args.coins,
        n_blocks=args.blocks,
        epoch_width=args.epoch_width,
        muts_per_block=args.muts,
        recent_prob=args.recent_prob,
        pin_depth=args.pin_depth,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
