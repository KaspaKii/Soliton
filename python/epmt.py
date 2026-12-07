#!/usr/bin/env python3
"""
E-PMT v2.4 / Crate v0.9.10 (Epoch-Pipelined Patricia-Merkle Tree) reference implementation.
Standalone BLAKE2b-only UTXO commitment for Kaspa (1..32 BPS defined in rusty-kaspa; higher rates projected).

Spec v2.4 Overview:
  - Merkleized 16-event per-block diff pages:
      dnode(level, L, R) = H[KUTXO/dnode](u8(level) || L[48] || R[48])  (97 B = 1 comp)
      diff_root = H[KUTXO/droot](u32le(n_rems) || u32le(n_adds) || page_merkle_root[48])  (56 B = 1 comp)
    O(log m + log E) inclusion-only sub-epoch DeltaEventProofs (1,197 B rem / 2,083 B add in the 10k-mut self-test).
    Note: a DeltaEventProof shows an event occurred in a block; it does not show an added coin is still unspent.
  - Deduplicated Multi-Key Batch Base Proofs (`generate_batch_proof` / `verify_batch_proof`):
    Shared 148 B preamble + canonical pre-order partial trie (55.7% savings on 50 keys at 5,000 coins).
  - Per-epoch Merkle Mountain Range (MMR) over `delta_curr` & `delta_prev`:
      mmr_leaf = H[KUTXO/mmr_l](u64le(i) || block_hash[32] || u64le(blue_score) || diff_root[48])
      mmr_node = H[KUTXO/mmr_n](u8(height) || left_peak[48] || right_peak[48])
      mmr_root = H[KUTXO/mmr_r](u64le(leaf_count) || peaks_msb_to_lsb...)
  - Single-pass inline leaf hashing (<= 88 B in 1 BLAKE2b comp), rate-derived E = 100 * BPS,
    KIP-20 covenant_id entry encoding, and IncrementalHybridPMT with zero-rehash cold reopen.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

MAX_U48 = (1 << 48) - 1
KEY_LEN = 36
PAGE_SIZE = 16  # Spec v2.4: 16-event Merkleized diff pages
INLINE_LEAF_MAX_LEN = 88
MAX_DIFF_PAGES = 262_144
MAX_BATCH_KEYS = 4_096

ENTRY_VERSION = 0x01
FLAG_IS_COINBASE = 0x01
FLAG_HAS_COVENANT_ID = 0x02
FLAGS_VALID_MASK = FLAG_IS_COINBASE | FLAG_HAS_COVENANT_ID

EPOCH_SECONDS_TARGET = 100
FINALITY_SECONDS_BASE = 43_200
DEFAULT_BPS = 10
DEFAULT_GHOSTDAG_K = 124
DEFAULT_EPOCH_WIDTH = EPOCH_SECONDS_TARGET * DEFAULT_BPS  # 1,000
KASPA_FINALITY_DEPTH_10BPS = FINALITY_SECONDS_BASE * DEFAULT_BPS  # 432,000
DEFAULT_MAX_UNDO_EPOCHS = 8

TAG_REC = b"KUTXO/rec"
TAG_LEAF_IN = b"KUTXO/leaf_in"
TAG_LEAF_H = b"KUTXO/leaf_h"
TAG_NODE = b"KUTXO/node"
TAG_EMPTY = b"KUTXO/empty"
TAG_BASE = b"KUTXO/base"
TAG_DPAGE = b"KUTXO/dpage"
TAG_DNODE = b"KUTXO/dnode"
TAG_DROOT = b"KUTXO/droot"
TAG_MMR_L = b"KUTXO/mmr_l"
TAG_MMR_N = b"KUTXO/mmr_n"
TAG_MMR_R = b"KUTXO/mmr_r"
TAG_DEMPTY = b"KUTXO/dempty"
TAG_EPOCH = b"KUTXO/epoch"
TAG_HDR = b"KUTXO/hdr"


class Meter:
    """Counts exact 128-byte BLAKE2b compressions."""

    __slots__ = ("crit_comp", "bg_comp", "crit_hashes", "bg_hashes")

    def __init__(self) -> None:
        self.crit_comp = 0
        self.bg_comp = 0
        self.crit_hashes = 0
        self.bg_hashes = 0

    def reset(self) -> None:
        self.crit_comp = 0
        self.bg_comp = 0
        self.crit_hashes = 0
        self.bg_hashes = 0

    def _charge(self, nbytes: int, phase: str) -> None:
        comps = 1 if nbytes == 0 else ((nbytes + 127) >> 7)
        if phase == "crit":
            self.crit_comp += comps
            self.crit_hashes += 1
        elif phase == "bg":
            self.bg_comp += comps
            self.bg_hashes += 1

    def h48(self, tag: bytes, data: bytes, phase: str = "crit") -> bytes:
        self._charge(len(data), phase)
        return hashlib.blake2b(data, digest_size=48, person=tag).digest()

    def h32(self, tag: bytes, data: bytes, phase: str = "crit") -> bytes:
        self._charge(len(data), phase)
        return hashlib.blake2b(data, digest_size=32, person=tag).digest()


_NULL_METER = Meter()
T_EMPTY = hashlib.blake2b(b"", digest_size=48, person=TAG_EMPTY).digest()
D_EMPTY = hashlib.blake2b(b"", digest_size=48, person=TAG_DEMPTY).digest()


def epoch_width_for_bps(bps: int) -> int:
    if bps <= 0:
        raise ValueError("bps must be > 0")
    return EPOCH_SECONDS_TARGET * bps


def finality_depth_for_bps(bps: int) -> int:
    if bps <= 0:
        raise ValueError("bps must be > 0")
    return FINALITY_SECONDS_BASE * bps


def validate_epoch_width(
    epoch_width: int,
    ghostdag_k: int,
    finality_depth: int,
) -> None:
    if epoch_width <= ghostdag_k + 1:
        raise ValueError(
            f"epoch_width ({epoch_width}) must be > ghostdag_k + 1 ({ghostdag_k + 1})"
        )
    if finality_depth == 0 or finality_depth % epoch_width != 0:
        raise ValueError(
            f"epoch_width ({epoch_width}) must divide finality_depth ({finality_depth})"
        )


# ---------------------------------------------------------------------------
# Consensus Epoch Schedule (piecewise epoch width across BPS hard forks)
# ---------------------------------------------------------------------------


class ScheduleError(ValueError):
    """Typed epoch schedule rejection (mirrors Rust `ScheduleError`)."""


@dataclass(frozen=True)
class EpochSegment:
    start_blue_score: int
    start_epoch_id: int
    epoch_width: int


@dataclass(frozen=True)
class SegmentParams:
    """Node-side parameters of one segment: `ghostdag_k` is the largest k in force for any block
    whose blue score falls in the segment; the width must divide `finality_depth`."""

    start_blue_score: int
    epoch_width: int
    ghostdag_k: int
    finality_depth: int


def _next_start_epoch_id(prev: EpochSegment, start_blue_score: int, index: int) -> int:
    if start_blue_score <= prev.start_blue_score:
        raise ScheduleError(f"segment {index}: start_blue_score not strictly increasing")
    span = start_blue_score - prev.start_blue_score
    if span % prev.epoch_width != 0:
        raise ScheduleError(
            f"segment {index}: start_blue_score not aligned to the previous epoch width"
        )
    return prev.start_epoch_id + span // prev.epoch_width


class EpochSchedule:
    """Static consensus schedule: epoch_id(b) = e_j + (b - B_j) // E_j for the last B_j <= b.
    Build with `single`, `new` (node side, full checks) or `from_segments` (verifier side)."""

    def __init__(self, segments: Sequence[EpochSegment]) -> None:
        self.segments: Tuple[EpochSegment, ...] = tuple(segments)

    @classmethod
    def single(cls, epoch_width: int) -> "EpochSchedule":
        return cls.from_segments([EpochSegment(0, 0, epoch_width)])

    @classmethod
    def new(cls, params: Sequence[SegmentParams]) -> "EpochSchedule":
        if not params:
            raise ScheduleError("no segments")
        if params[0].start_blue_score != 0:
            raise ScheduleError("segment 0 must start at blue score 0 and epoch 0")
        segs: List[EpochSegment] = []
        for i, p in enumerate(params):
            if p.epoch_width <= p.ghostdag_k + 1:
                raise ScheduleError(
                    f"segment {i}: epoch_width {p.epoch_width} must be > ghostdag_k + 1 ({p.ghostdag_k} + 1)"
                )
            if p.finality_depth == 0 or p.finality_depth % p.epoch_width != 0:
                raise ScheduleError(
                    f"segment {i}: epoch_width {p.epoch_width} does not divide finality_depth {p.finality_depth}"
                )
            if i == 0:
                start_epoch_id = 0
            else:
                if p.epoch_width <= params[i - 1].ghostdag_k + 1:
                    raise ScheduleError(
                        f"segment {i}: epoch_width {p.epoch_width} must be > previous ghostdag_k + 1"
                    )
                if params[i - 1].epoch_width <= p.ghostdag_k + 1:
                    raise ScheduleError(
                        f"segment {i}: previous epoch_width {params[i - 1].epoch_width} "
                        f"must be > ghostdag_k + 1 ({p.ghostdag_k} + 1)"
                    )
                start_epoch_id = _next_start_epoch_id(segs[i - 1], p.start_blue_score, i)
            segs.append(EpochSegment(p.start_blue_score, start_epoch_id, p.epoch_width))
        return cls(segs)

    @classmethod
    def from_segments(cls, segments: Sequence[EpochSegment]) -> "EpochSchedule":
        if not segments:
            raise ScheduleError("no segments")
        if segments[0].start_blue_score != 0 or segments[0].start_epoch_id != 0:
            raise ScheduleError("segment 0 must start at blue score 0 and epoch 0")
        for i, s in enumerate(segments):
            if s.epoch_width <= 0:
                raise ScheduleError(f"segment {i}: epoch_width is 0")
            if i > 0:
                expected = _next_start_epoch_id(segments[i - 1], s.start_blue_score, i)
                if s.start_epoch_id != expected:
                    raise ScheduleError(
                        f"segment {i}: start_epoch_id {s.start_epoch_id} != derived {expected}"
                    )
        return cls(segments)

    def segment_at(self, blue_score: int) -> EpochSegment:
        for s in reversed(self.segments):
            if s.start_blue_score <= blue_score:
                return s
        return self.segments[0]

    def epoch_id(self, blue_score: int) -> int:
        s = self.segment_at(blue_score)
        return s.start_epoch_id + (blue_score - s.start_blue_score) // s.epoch_width

    def epoch_width_at(self, blue_score: int) -> int:
        return self.segment_at(blue_score).epoch_width

    def epoch_start_blue_score(self, blue_score: int) -> int:
        s = self.segment_at(blue_score)
        return s.start_blue_score + ((blue_score - s.start_blue_score) // s.epoch_width) * s.epoch_width

    def triples(self) -> List[List[int]]:
        return [[s.start_blue_score, s.start_epoch_id, s.epoch_width] for s in self.segments]


def _epoch_fn(epoch_width) -> Callable[[int], int]:
    """Verifier helper: an int width (single segment) or an EpochSchedule."""
    if isinstance(epoch_width, EpochSchedule):
        return epoch_width.epoch_id
    return lambda b: b // epoch_width


def pack_u48(val: int) -> bytes:
    if not (0 <= val <= MAX_U48):
        raise ValueError(f"u48 out of range: {val}")
    return val.to_bytes(6, "little")


def unpack_u48(buf: bytes) -> int:
    if len(buf) != 6:
        raise ValueError("expected 6 bytes for u48")
    return int.from_bytes(buf, "little")


def make_key(txid: bytes, index: int) -> bytes:
    if len(txid) != 32:
        raise ValueError("txid must be 32 bytes")
    return txid + struct.pack(">I", index)


def encode_entry(
    amount: int,
    block_daa_score: int,
    is_coinbase: bool,
    spk_version: int,
    script: bytes,
    covenant_id: Optional[bytes] = None,
) -> bytes:
    flags = (FLAG_IS_COINBASE if is_coinbase else 0) | (
        FLAG_HAS_COVENANT_ID if covenant_id is not None else 0
    )
    hdr = struct.pack("<BBQQH", ENTRY_VERSION, flags, amount, block_daa_score, spk_version)
    if covenant_id is not None:
        if len(covenant_id) != 32:
            raise ValueError("covenant_id must be 32 bytes")
        return hdr + covenant_id + script
    return hdr + script


def validate_entry(data: bytes) -> None:
    """Section 4.2 validity without decoding: 20-byte header, version 0x01, reserved flag bits
    zero, and 32 covenant_id bytes when that flag is set. Engines reject a block with an invalid
    entry, and verifiers reject a proof that would return one."""
    if len(data) < 20:
        raise ValueError("truncated UTXO entry")
    if data[0] != ENTRY_VERSION:
        raise ValueError(f"unsupported entry version {data[0]}")
    flags = data[1]
    if (flags & ~FLAGS_VALID_MASK) != 0:
        raise ValueError(f"reserved entry flags set: {flags:#x}")
    if flags & FLAG_HAS_COVENANT_ID and len(data) < 52:
        raise ValueError("truncated covenant_id in UTXO entry")


def decode_entry(data: bytes) -> Tuple[int, int, bool, int, Optional[bytes], bytes]:
    validate_entry(data)
    _ver, flags, amount, block_daa_score, spk_version = struct.unpack("<BBQQH", data[:20])
    is_coinbase = bool(flags & FLAG_IS_COINBASE)
    pos = 20
    covenant_id: Optional[bytes] = None
    if flags & FLAG_HAS_COVENANT_ID:
        covenant_id = data[20:52]
        pos = 52
    return amount, block_daa_score, is_coinbase, spk_version, covenant_id, data[pos:]


def compute_leaf_hash(key: bytes, entry: bytes, meter: Meter, phase: str) -> bytes:
    if len(key) != KEY_LEN:
        raise ValueError("key must be 36 bytes")
    elen = len(entry)
    if elen > 0xFFFFFFFF:
        raise ValueError("entry exceeds u32 length")
    if elen <= INLINE_LEAF_MAX_LEN:
        return meter.h48(TAG_LEAF_IN, key + struct.pack("<I", elen) + entry, phase)
    v = meter.h48(TAG_REC, entry, phase)
    return meter.h48(TAG_LEAF_H, key + struct.pack("<I", elen) + v, phase)


def get_bit(key: bytes, d: int) -> int:
    return (key[d >> 3] >> (7 - (d & 7))) & 1


def first_diff_bit(k1: bytes, k2: bytes) -> int:
    for i in range(KEY_LEN):
        x = k1[i] ^ k2[i]
        if x:
            return (i << 3) + (8 - x.bit_length())
    return -1


def top_bits(key: bytes, pin_depth: int) -> int:
    v = int.from_bytes(key[:4], "big")
    return v >> (32 - pin_depth)


# ---------------------------------------------------------------------------
# Balanced Binary Merkle Tree over Per-Block Diff Pages (Spec v2.4)
# ---------------------------------------------------------------------------


def hash_diff_node(level: int, left: bytes, right: bytes, meter: Meter, phase: str) -> bytes:
    if not (1 <= level <= 32) or len(left) != 48 or len(right) != 48:
        raise ValueError("invalid diff merkle node fields")
    pre = bytes([level]) + left + right
    assert len(pre) == 97
    return meter.h48(TAG_DNODE, pre, phase)


def diff_merkle_root(page_hashes: Sequence[bytes], meter: Meter, phase: str) -> bytes:
    if not page_hashes:
        raise ValueError("cannot build diff merkle root from empty page list")
    level_nodes = list(page_hashes)
    lvl = 1
    while len(level_nodes) > 1:
        nxt: List[bytes] = []
        n = len(level_nodes)
        i = 0
        while i < n:
            if i + 1 < n:
                nxt.append(hash_diff_node(lvl, level_nodes[i], level_nodes[i + 1], meter, phase))
            else:
                nxt.append(level_nodes[i])
            i += 2
        level_nodes = nxt
        lvl += 1
    return level_nodes[0]


def diff_merkle_sibling_count(total_pages: int, leaf_index: int) -> int:
    if total_pages == 0 or not (0 <= leaf_index < total_pages):
        raise ValueError("diff page index out of bounds")
    cnt = 0
    idx = leaf_index
    n = total_pages
    while n > 1:
        if not ((idx & 1) == 0 and idx + 1 == n):
            cnt += 1
        idx >>= 1
        n = (n + 1) >> 1
    return cnt


def build_diff_merkle_proof(page_hashes: Sequence[bytes], leaf_index: int) -> List[bytes]:
    n = len(page_hashes)
    if n == 0 or not (0 <= leaf_index < n):
        raise ValueError("diff page index out of bounds")
    level_nodes = list(page_hashes)
    idx = leaf_index
    lvl = 1
    siblings: List[bytes] = []
    while len(level_nodes) > 1:
        m = len(level_nodes)
        if not ((idx & 1) == 0 and idx + 1 == m):
            siblings.append(level_nodes[idx ^ 1])
        nxt: List[bytes] = []
        i = 0
        while i < m:
            if i + 1 < m:
                nxt.append(hash_diff_node(lvl, level_nodes[i], level_nodes[i + 1], _NULL_METER, "none"))
            else:
                nxt.append(level_nodes[i])
            i += 2
        level_nodes = nxt
        idx >>= 1
        lvl += 1
    assert len(siblings) == diff_merkle_sibling_count(n, leaf_index)
    return siblings


# ---------------------------------------------------------------------------
# Per-Epoch Merkle Mountain Range (MMR) over Non-Empty Block Diffs (Spec v2.3/v2.4)
# ---------------------------------------------------------------------------


def hash_mmr_leaf(
    leaf_index: int,
    block_hash: bytes,
    blue_score: int,
    diff_root: bytes,
    meter: Meter,
    phase: str,
) -> bytes:
    if len(block_hash) != 32 or len(diff_root) != 48:
        raise ValueError("invalid mmr leaf field width")
    pre = struct.pack("<Q", leaf_index) + block_hash + struct.pack("<Q", blue_score) + diff_root
    assert len(pre) == 96
    return meter.h48(TAG_MMR_L, pre, phase)


def hash_mmr_node(height: int, left: bytes, right: bytes, meter: Meter, phase: str) -> bytes:
    if not (1 <= height <= 63) or len(left) != 48 or len(right) != 48:
        raise ValueError("invalid mmr node fields")
    pre = bytes([height]) + left + right
    assert len(pre) == 97
    return meter.h48(TAG_MMR_N, pre, phase)


def hash_mmr_root(leaf_count: int, peaks: Sequence[bytes], meter: Meter, phase: str) -> bytes:
    if leaf_count == 0:
        return D_EMPTY
    if len(peaks) != leaf_count.bit_count():
        raise ValueError("peak count mismatch")
    pre = struct.pack("<Q", leaf_count) + b"".join(peaks)
    return meter.h48(TAG_MMR_R, pre, phase)


def mmr_peak_location(leaf_count: int, leaf_index: int) -> Tuple[int, int, int, int]:
    if leaf_count == 0 or not (0 <= leaf_index < leaf_count):
        raise ValueError("leaf_index out of MMR range")
    heights = [h for h in range(leaf_count.bit_length() - 1, -1, -1) if (leaf_count >> h) & 1]
    offset = 0
    for slot, h in enumerate(heights):
        span = 1 << h
        if leaf_index < offset + span:
            return slot, len(heights), h, leaf_index - offset
        offset += span
    raise ValueError("unreachable MMR peak location")


@dataclass(frozen=True, slots=True)
class MmrState:
    leaf_count: int = 0
    peaks: Tuple[Tuple[int, bytes], ...] = ()
    root: bytes = D_EMPTY

    def append(
        self,
        block_hash: bytes,
        blue_score: int,
        diff_root: bytes,
        meter: Meter,
        phase: str = "crit",
    ) -> "MmrState":
        idx = self.leaf_count
        cur = hash_mmr_leaf(idx, block_hash, blue_score, diff_root, meter, phase)
        h = 0
        peaks_list = list(self.peaks)
        while peaks_list and peaks_list[-1][0] == h:
            _, left_h = peaks_list.pop()
            h += 1
            cur = hash_mmr_node(h, left_h, cur, meter, phase)
        peaks_list.append((h, cur))
        new_count = idx + 1
        new_root = hash_mmr_root(new_count, [p[1] for p in peaks_list], meter, phase)
        return MmrState(leaf_count=new_count, peaks=tuple(peaks_list), root=new_root)


def build_mmr_inclusion_proof(
    leaves: Sequence[bytes], leaf_index: int
) -> Tuple[List[bytes], List[bytes]]:
    leaf_count = len(leaves)
    peak_slot, _, peak_height, local_idx = mmr_peak_location(leaf_count, leaf_index)
    heights = [h for h in range(leaf_count.bit_length() - 1, -1, -1) if (leaf_count >> h) & 1]
    offset = 0
    all_peaks: List[bytes] = []
    siblings: List[bytes] = []

    for slot, h in enumerate(heights):
        span = 1 << h
        level = list(leaves[offset : offset + span])
        offset += span
        idx_cur = local_idx
        for lvl in range(h):
            if slot == peak_slot:
                siblings.append(level[idx_cur ^ 1])
                idx_cur >>= 1
            nxt = []
            for j in range(0, len(level), 2):
                nxt.append(hash_mmr_node(lvl + 1, level[j], level[j + 1], _NULL_METER, "none"))
            level = nxt
        assert len(level) == 1
        all_peaks.append(level[0])

    other_peaks = [p for i, p in enumerate(all_peaks) if i != peak_slot]
    assert len(siblings) == peak_height
    return siblings, other_peaks


# ---------------------------------------------------------------------------
# Patricia-Merkle Tree
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Leaf:
    key: bytes
    nbytes: int
    h: bytes

    @property
    def count(self) -> int:
        return 1

    @property
    def sample_key(self) -> bytes:
        return self.key


@dataclass(frozen=True, slots=True)
class Node:
    d: int
    left: "TreeNode"
    right: "TreeNode"
    count: int
    nbytes: int
    h: bytes
    sample_key: bytes


TreeNode = Leaf | Node


def make_leaf_from_hash(key: bytes, entry_len: int, leaf_hash: bytes) -> Leaf:
    if len(key) != KEY_LEN or len(leaf_hash) != 48:
        raise ValueError("invalid leaf field width")
    return Leaf(key=key, nbytes=entry_len, h=leaf_hash)


def make_node(
    d: int, left: TreeNode, right: TreeNode, meter: Meter, phase: str
) -> Node:
    if not (0 <= d < 288):
        raise ValueError(f"invalid split depth {d}")
    count = left.count + right.count
    nbytes = left.nbytes + right.nbytes
    if count > MAX_U48 or nbytes > MAX_U48:
        raise ValueError("tree count/bytes exceeds u48 consensus bound")
    preimage = (
        struct.pack("<H", d)
        + pack_u48(left.count)
        + pack_u48(left.nbytes)
        + pack_u48(right.count)
        + pack_u48(right.nbytes)
        + left.h
        + right.h
    )
    h = meter.h48(TAG_NODE, preimage, phase)
    return Node(
        d=d,
        left=left,
        right=right,
        count=count,
        nbytes=nbytes,
        h=h,
        sample_key=left.sample_key,
    )


def root_triple(tree: Optional[TreeNode]) -> Tuple[bytes, int, int]:
    if tree is None:
        return (T_EMPTY, 0, 0)
    return (tree.h, tree.count, tree.nbytes)


def compute_base_id_from_triple(
    h: bytes, count: int, nbytes: int, meter: Meter, phase: str
) -> bytes:
    return meter.h48(TAG_BASE, h + pack_u48(count) + pack_u48(nbytes), phase)


def compute_base_id(tree: Optional[TreeNode], meter: Meter, phase: str) -> bytes:
    h, count, nbytes = root_triple(tree)
    return compute_base_id_from_triple(h, count, nbytes, meter, phase)


def compute_epoch_anchor(
    epoch_id: int,
    base_block_hash: bytes,
    base_blue_score: int,
    base_id: bytes,
    delta_prev_tail: bytes,
    meter: Meter,
    phase: str,
) -> bytes:
    if len(base_block_hash) != 32 or len(base_id) != 48 or len(delta_prev_tail) != 48:
        raise ValueError("invalid epoch_anchor field width")
    pre = (
        struct.pack("<Q", epoch_id)
        + base_block_hash
        + struct.pack("<Q", base_blue_score)
        + base_id
        + delta_prev_tail
    )
    assert len(pre) == 144
    return meter.h48(TAG_EPOCH, pre, phase)


def compute_header_commitment(
    epoch_anchor: bytes, delta_curr_tail: bytes, meter: Meter, phase: str
) -> bytes:
    return meter.h32(TAG_HDR, epoch_anchor + delta_curr_tail, phase)


def _split_at_bit(items: Sequence, d: int) -> int:
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) >> 1
        if get_bit(items[mid].key, d) == 0:
            lo = mid + 1
        else:
            hi = mid
    return lo


def build_from_sorted_leaves(
    leaves: Sequence[Leaf], meter: Meter, phase: str
) -> Optional[TreeNode]:
    n = len(leaves)
    if n == 0:
        return None
    if n == 1:
        return leaves[0]
    d = first_diff_bit(leaves[0].key, leaves[-1].key)
    if d < 0:
        raise ValueError("duplicate key in sorted leaves")
    mid = _split_at_bit(leaves, d)
    left = build_from_sorted_leaves(leaves[:mid], meter, phase)
    right = build_from_sorted_leaves(leaves[mid:], meter, phase)
    assert left is not None and right is not None
    return make_node(d, left, right, meter, phase)


def build_pmt_from_dict(
    utxos: Dict[bytes, bytes], meter: Optional[Meter] = None, phase: str = "bg"
) -> Optional[TreeNode]:
    m = meter or _NULL_METER
    leaves = []
    for key in sorted(utxos.keys()):
        entry = utxos[key]
        validate_entry(entry)
        lh = compute_leaf_hash(key, entry, m, phase)
        leaves.append(make_leaf_from_hash(key, len(entry), lh))
    return build_from_sorted_leaves(leaves, m, phase)


@dataclass(frozen=True, slots=True)
class FoldOp:
    key: bytes
    is_add: bool
    entry_len: int = 0
    leaf_hash: bytes = b""


def batch_fold(
    tree: Optional[TreeNode],
    ops: Sequence[FoldOp],
    meter: Meter,
    phase: str = "bg",
) -> Optional[TreeNode]:
    if not ops:
        return tree

    if tree is None:
        leaves = []
        for op in ops:
            if not op.is_add:
                raise ValueError("deleting absent key from empty subtree")
            leaves.append(make_leaf_from_hash(op.key, op.entry_len, op.leaf_hash))
        return build_from_sorted_leaves(leaves, meter, phase)

    if isinstance(tree, Leaf):
        leaves: List[Leaf] = []
        inserted_existing = False
        deleted_existing = False
        for op in ops:
            if op.key == tree.key:
                if op.is_add:
                    raise ValueError("inserting already-live key")
                deleted_existing = True
                continue
            if not op.is_add:
                raise ValueError("deleting absent key")
            if not inserted_existing and not deleted_existing and tree.key < op.key:
                leaves.append(tree)
                inserted_existing = True
            leaves.append(make_leaf_from_hash(op.key, op.entry_len, op.leaf_hash))
        if not inserted_existing and not deleted_existing:
            leaves.append(tree)
        return build_from_sorted_leaves(leaves, meter, phase)

    c1 = first_diff_bit(ops[0].key, tree.sample_key)
    c2 = first_diff_bit(ops[-1].key, tree.sample_key)
    c3 = first_diff_bit(ops[0].key, ops[-1].key) if len(ops) > 1 else -1
    cands = [c for c in (c1, c2, c3) if c >= 0]
    d_top = min(cands) if cands else 288

    if d_top < tree.d:
        mid = _split_at_bit(ops, d_top)
        ops0, ops1 = ops[:mid], ops[mid:]
        if get_bit(tree.sample_key, d_top) == 0:
            new_l = batch_fold(tree, ops0, meter, phase)
            new_r = batch_fold(None, ops1, meter, phase)
        else:
            new_l = batch_fold(None, ops0, meter, phase)
            new_r = batch_fold(tree, ops1, meter, phase)
        if new_l is None:
            return new_r
        if new_r is None:
            return new_l
        return make_node(d_top, new_l, new_r, meter, phase)

    mid = _split_at_bit(ops, tree.d)
    ops0, ops1 = ops[:mid], ops[mid:]
    new_l = batch_fold(tree.left, ops0, meter, phase)
    new_r = batch_fold(tree.right, ops1, meter, phase)
    if new_l is None:
        return new_r
    if new_r is None:
        return new_l
    if new_l is tree.left and new_r is tree.right:
        return tree
    return make_node(tree.d, new_l, new_r, meter, phase)


# ---------------------------------------------------------------------------
# Incremental Subtree Page Serialization v3 (89 B Leaves, 71 B Internal Nodes)
# ---------------------------------------------------------------------------

PAGE_MAGIC = 0x4550
PAGE_VERSION = 3


def serialize_incremental_page(tree: TreeNode) -> bytes:
    nodes_bytes = bytearray()
    count = 0

    def emit(n: TreeNode) -> int:
        nonlocal count
        if isinstance(n, Leaf):
            idx = count
            count += 1
            nodes_bytes.append(0x01)
            nodes_bytes.extend(n.key)
            nodes_bytes.extend(struct.pack("<I", n.nbytes))
            nodes_bytes.extend(n.h)
            return idx
        l_idx = emit(n.left)
        r_idx = emit(n.right)
        idx = count
        count += 1
        nodes_bytes.append(0x00)
        nodes_bytes.extend(struct.pack("<HII", n.d, l_idx, r_idx))
        nodes_bytes.extend(pack_u48(n.count))
        nodes_bytes.extend(pack_u48(n.nbytes))
        nodes_bytes.extend(n.h)
        return idx

    root_idx = emit(tree)
    header = struct.pack("<HHII", PAGE_MAGIC, PAGE_VERSION, root_idx, count)
    return header + bytes(nodes_bytes)


def deserialize_incremental_page(blob: bytes) -> TreeNode:
    if len(blob) < 12:
        raise ValueError("truncated page header")
    magic, ver, root_idx, node_count = struct.unpack("<HHII", blob[:12])
    if magic != PAGE_MAGIC or ver != PAGE_VERSION:
        raise ValueError("invalid page magic/version")
    rem = len(blob) - 12
    if node_count == 0 or node_count > rem // 71:
        raise ValueError("node_count exceeds blob capacity")
    nodes: List[TreeNode] = []
    pos = 12
    for _ in range(node_count):
        tag = blob[pos]
        pos += 1
        if tag == 0x01:
            key = blob[pos : pos + 36]
            pos += 36
            elen = struct.unpack("<I", blob[pos : pos + 4])[0]
            pos += 4
            leaf_h = blob[pos : pos + 48]
            pos += 48
            nodes.append(Leaf(key=key, nbytes=elen, h=leaf_h))
        elif tag == 0x00:
            d, l_idx, r_idx = struct.unpack("<HII", blob[pos : pos + 10])
            pos += 10
            cnt = unpack_u48(blob[pos : pos + 6])
            pos += 6
            nb = unpack_u48(blob[pos : pos + 6])
            pos += 6
            nh = blob[pos : pos + 48]
            pos += 48
            left = nodes[l_idx]
            right = nodes[r_idx]
            nodes.append(
                Node(
                    d=d,
                    left=left,
                    right=right,
                    count=cnt,
                    nbytes=nb,
                    h=nh,
                    sample_key=left.sample_key,
                )
            )
        else:
            raise ValueError(f"unknown page node tag {tag}")
    if pos != len(blob) or root_idx >= len(nodes):
        raise ValueError("corrupt incremental page")
    return nodes[root_idx]


def _collect_leaf_map(tree: Optional[TreeNode], out: Dict[bytes, Leaf]) -> None:
    if tree is None:
        return
    if isinstance(tree, Leaf):
        out[tree.key] = tree
    else:
        _collect_leaf_map(tree.left, out)
        _collect_leaf_map(tree.right, out)


class IncrementalHybridPMT:
    def __init__(self, pin_depth: int, max_undo_epochs: int = DEFAULT_MAX_UNDO_EPOCHS) -> None:
        if not (1 <= pin_depth <= 24):
            raise ValueError("pin_depth must be in 1..=24")
        self.pin_depth = pin_depth
        self.max_undo_epochs = max_undo_epochs
        self.pages: Dict[int, bytes] = {}
        self.top_tree: Optional[TreeNode] = None
        self.undo_log: List[Tuple[int, List[FoldOp]]] = []

    @classmethod
    def reopen_from_pages(
        cls, pin_depth: int, pages: Dict[int, bytes]
    ) -> "IncrementalHybridPMT":
        hyb = cls(pin_depth=pin_depth)
        hyb.pages = dict(pages)
        updates = [
            (bid, deserialize_incremental_page(blob))
            for bid, blob in sorted(hyb.pages.items())
        ]
        hyb.top_tree = hyb._fold_top(None, updates, _NULL_METER, "none")
        return hyb

    def apply_ops(
        self,
        epoch_id: int,
        ops: Sequence[FoldOp],
        meter: Meter,
        phase: str = "bg",
        record_undo: bool = True,
    ) -> Tuple[bytes, int, int]:
        if not ops:
            if record_undo:
                self.undo_log.append((epoch_id, []))
                if len(self.undo_log) > self.max_undo_epochs:
                    self.undo_log.pop(0)
            return root_triple(self.top_tree)

        inverse_ops: List[FoldOp] = []
        bucket_updates: List[Tuple[int, Optional[TreeNode]]] = []
        i = 0
        n = len(ops)
        while i < n:
            bid = top_bits(ops[i].key, self.pin_depth)
            j = i + 1
            while j < n and top_bits(ops[j].key, self.pin_depth) == bid:
                j += 1
            old_blob = self.pages.get(bid)
            sub_tree = deserialize_incremental_page(old_blob) if old_blob is not None else None
            if record_undo:
                leaf_map: Dict[bytes, Leaf] = {}
                _collect_leaf_map(sub_tree, leaf_map)
                for op in ops[i:j]:
                    if op.is_add:
                        inverse_ops.append(FoldOp(key=op.key, is_add=False))
                    else:
                        prev_leaf = leaf_map[op.key]
                        inverse_ops.append(
                            FoldOp(
                                key=prev_leaf.key,
                                is_add=True,
                                entry_len=prev_leaf.nbytes,
                                leaf_hash=prev_leaf.h,
                            )
                        )
            new_sub = batch_fold(sub_tree, ops[i:j], meter, phase)
            if new_sub is None:
                self.pages.pop(bid, None)
                bucket_updates.append((bid, None))
            else:
                self.pages[bid] = serialize_incremental_page(new_sub)
                bucket_updates.append((bid, new_sub))
            i = j

        self.top_tree = self._fold_top(self.top_tree, bucket_updates, meter, phase)
        if record_undo:
            self.undo_log.append((epoch_id, inverse_ops))
            if len(self.undo_log) > self.max_undo_epochs:
                self.undo_log.pop(0)
        return root_triple(self.top_tree)

    def rewind_to_before(self, epoch_id: int) -> Tuple[bytes, int, int]:
        while self.undo_log and self.undo_log[-1][0] >= epoch_id:
            ep, inv_ops = self.undo_log.pop()
            self.apply_ops(ep, inv_ops, _NULL_METER, phase="none", record_undo=False)
        return root_triple(self.top_tree)

    def _bucket_bit(self, bid: int, d: int) -> int:
        return (bid >> (self.pin_depth - 1 - d)) & 1

    def _diff_bucket(self, b1: int, b2: int) -> int:
        x = b1 ^ b2
        if x == 0:
            return -1
        return self.pin_depth - x.bit_length()

    def _build_top(
        self, items: Sequence[Tuple[int, TreeNode]], meter: Meter, phase: str
    ) -> Optional[TreeNode]:
        if not items:
            return None
        if len(items) == 1:
            return items[0][1]
        d = self._diff_bucket(items[0][0], items[-1][0])
        lo, hi = 0, len(items)
        while lo < hi:
            mid = (lo + hi) >> 1
            if self._bucket_bit(items[mid][0], d) == 0:
                lo = mid + 1
            else:
                hi = mid
        l = self._build_top(items[:lo], meter, phase)
        r = self._build_top(items[lo:], meter, phase)
        assert l is not None and r is not None
        return make_node(d, l, r, meter, phase)

    def _fold_top(
        self,
        node: Optional[TreeNode],
        updates: Sequence[Tuple[int, Optional[TreeNode]]],
        meter: Meter,
        phase: str,
    ) -> Optional[TreeNode]:
        if not updates:
            return node
        if node is None:
            live = [(bid, t) for bid, t in updates if t is not None]
            return self._build_top(live, meter, phase)

        is_bucket_stub = isinstance(node, Leaf) or node.d >= self.pin_depth
        if is_bucket_stub:
            existing_bid = top_bits(node.sample_key, self.pin_depth)
            merged: List[Tuple[int, TreeNode]] = []
            handled = False
            for bid, opt in updates:
                if not handled and existing_bid < bid:
                    merged.append((existing_bid, node))
                    handled = True
                if bid == existing_bid:
                    handled = True
                    if opt is not None:
                        merged.append((bid, opt))
                elif opt is not None:
                    merged.append((bid, opt))
            if not handled:
                merged.append((existing_bid, node))
            return self._build_top(merged, meter, phase)

        assert isinstance(node, Node)
        sample_bid = top_bits(node.sample_key, self.pin_depth)
        c1 = self._diff_bucket(updates[0][0], sample_bid)
        c2 = self._diff_bucket(updates[-1][0], sample_bid)
        c3 = self._diff_bucket(updates[0][0], updates[-1][0]) if len(updates) > 1 else -1
        cands = [c for c in (c1, c2, c3) if c >= 0]
        d_top = min(cands) if cands else self.pin_depth

        if d_top < node.d:
            lo, hi = 0, len(updates)
            while lo < hi:
                mid = (lo + hi) >> 1
                if self._bucket_bit(updates[mid][0], d_top) == 0:
                    lo = mid + 1
                else:
                    hi = mid
            u0, u1 = updates[:lo], updates[lo:]
            if self._bucket_bit(sample_bid, d_top) == 0:
                nl = self._fold_top(node, u0, meter, phase)
                nr = self._fold_top(None, u1, meter, phase)
            else:
                nl = self._fold_top(None, u0, meter, phase)
                nr = self._fold_top(node, u1, meter, phase)
            if nl is None:
                return nr
            if nr is None:
                return nl
            return make_node(d_top, nl, nr, meter, phase)

        lo, hi = 0, len(updates)
        while lo < hi:
            mid = (lo + hi) >> 1
            if self._bucket_bit(updates[mid][0], node.d) == 0:
                lo = mid + 1
            else:
                hi = mid
        nl = self._fold_top(node.left, updates[:lo], meter, phase)
        nr = self._fold_top(node.right, updates[lo:], meter, phase)
        if nl is None:
            return nr
        if nr is None:
            return nl
        if nl is node.left and nr is node.right:
            return node
        return make_node(node.d, nl, nr, meter, phase)


# ---------------------------------------------------------------------------
# O(1) Critical-Path Diff (Merkleized 16-Event Pages) & Linked DeltaChunk Log
# ---------------------------------------------------------------------------


def encode_rem_page(keys: Sequence[bytes]) -> bytes:
    buf = bytearray([0x00, len(keys)])
    for k in keys:
        buf.append(0x00)
        buf.extend(k)
    return bytes(buf)


def encode_add_page(hashed_adds: Sequence[Tuple[bytes, int, bytes]]) -> bytes:
    buf = bytearray([0x01, len(hashed_adds)])
    for k, elen, lh in hashed_adds:
        buf.append(0x01)
        buf.extend(k)
        buf.extend(struct.pack("<I", elen))
        buf.extend(lh)
    return bytes(buf)


def hash_block_diff(
    removals: Sequence[bytes],
    additions: Sequence[Tuple[bytes, bytes]],
    meter: Meter,
) -> Tuple[Optional[bytes], List[bytes], List[Tuple[bytes, int, bytes]]]:
    rems = sorted(removals)
    adds = sorted(additions, key=lambda kv: kv[0])

    for i in range(1, len(rems)):
        if rems[i] == rems[i - 1]:
            raise ValueError("duplicate key in block removals")
    for i in range(1, len(adds)):
        if adds[i][0] == adds[i - 1][0]:
            raise ValueError("duplicate key in block additions")
    ri, ai = 0, 0
    while ri < len(rems) and ai < len(adds):
        if rems[ri] == adds[ai][0]:
            raise ValueError("key present in both removals and additions")
        elif rems[ri] < adds[ai][0]:
            ri += 1
        else:
            ai += 1

    if not rems and not adds:
        return None, [], []

    # Spec 6 step 4: a diff with more than MAX_DIFF_PAGES pages could be committed but never proven.
    n_pages = -(-len(rems) // PAGE_SIZE) + -(-len(adds) // PAGE_SIZE)
    if n_pages > MAX_DIFF_PAGES:
        raise ValueError(f"block diff has {n_pages} pages, above MAX_DIFF_PAGES ({MAX_DIFF_PAGES})")

    hashed_adds: List[Tuple[bytes, int, bytes]] = []
    for k, entry in adds:
        validate_entry(entry)  # Spec 4.2: only valid entries are committed (in key order)
        lh = compute_leaf_hash(k, entry, meter, "crit")
        hashed_adds.append((k, len(entry), lh))

    rem_pages: List[bytes] = [
        meter.h48(TAG_DPAGE, encode_rem_page(rems[i : i + PAGE_SIZE]), "crit")
        for i in range(0, len(rems), PAGE_SIZE)
    ]
    add_pages: List[bytes] = [
        meter.h48(TAG_DPAGE, encode_add_page(hashed_adds[i : i + PAGE_SIZE]), "crit")
        for i in range(0, len(hashed_adds), PAGE_SIZE)
    ]

    page_root = diff_merkle_root(rem_pages + add_pages, meter, "crit")
    droot_pre = struct.pack("<II", len(rems), len(hashed_adds)) + page_root
    assert len(droot_pre) == 56
    return meter.h48(TAG_DROOT, droot_pre, "crit"), rems, hashed_adds


@dataclass(frozen=True, slots=True)
class DeltaChunk:
    parent: Optional["DeltaChunk"]
    block_hash: bytes
    blue_score: int
    diff_root: bytes
    removals: Tuple[bytes, ...]
    hashed_adds: Tuple[Tuple[bytes, int, bytes], ...]


def collect_delta_chunks(tail: Optional[DeltaChunk]) -> List[DeltaChunk]:
    chain: List[DeltaChunk] = []
    cur = tail
    while cur is not None:
        chain.append(cur)
        cur = cur.parent
    chain.reverse()
    return chain


def net_delta_log(tail: Optional[DeltaChunk]) -> Tuple[List[FoldOp], int]:
    chain = collect_delta_chunks(tail)
    net_map: Dict[bytes, FoldOp] = {}
    cancelled = 0
    for chunk in chain:
        for k in chunk.removals:
            prev = net_map.get(k)
            if prev is not None and prev.is_add:
                del net_map[k]
                cancelled += 1
            else:
                net_map[k] = FoldOp(key=k, is_add=False)
        for k, elen, lh in chunk.hashed_adds:
            prev = net_map.get(k)
            if prev is not None and not prev.is_add:
                raise ValueError("recreating spent outpoint in delta log")
            net_map[k] = FoldOp(key=k, is_add=True, entry_len=elen, leaf_hash=lh)
    return sorted(net_map.values(), key=lambda o: o.key), cancelled


# ---------------------------------------------------------------------------
# E-PMT v2.4 State Machine
# ---------------------------------------------------------------------------


@dataclass
class EPMTState:
    # epoch_width, ghostdag_k, finality_depth: parameters of the segment in force at genesis;
    # schedule maps blue scores to epochs.
    epoch_width: int
    ghostdag_k: int
    finality_depth: int
    schedule: EpochSchedule
    epoch_id: int
    last_blue_score: int
    base_tree: Optional[TreeNode]
    base_block_hash: bytes
    base_blue_score: int
    base_id: bytes
    opening_block_hash: bytes
    opening_blue_score: int
    delta_prev_mmr: MmrState
    delta_curr_mmr: MmrState
    epoch_anchor: bytes
    utxo_commitment: bytes
    delta_prev_log: Optional[DeltaChunk]
    delta_curr_log: Optional[DeltaChunk]
    delta_curr_gross_muts: int
    cancelled_total: int = 0

    @property
    def delta_prev_tail(self) -> bytes:
        return self.delta_prev_mmr.root

    @property
    def delta_curr_tail(self) -> bytes:
        return self.delta_curr_mmr.root

    @classmethod
    def from_genesis(
        cls,
        initial_utxos: Dict[bytes, bytes],
        block_hash: bytes,
        blue_score: int,
        epoch_width: int,
        ghostdag_k: int,
        finality_depth: int,
        meter: Optional[Meter] = None,
    ) -> "EPMTState":
        if len(block_hash) != 32:
            raise ValueError("block_hash must be 32 bytes")
        validate_epoch_width(epoch_width, ghostdag_k, finality_depth)
        return cls._genesis(
            initial_utxos,
            block_hash,
            blue_score,
            EpochSchedule.single(epoch_width),
            SegmentParams(0, epoch_width, ghostdag_k, finality_depth),
            meter,
        )

    @classmethod
    def from_genesis_with_schedule(
        cls,
        initial_utxos: Dict[bytes, bytes],
        block_hash: bytes,
        blue_score: int,
        segments: Sequence[SegmentParams],
        meter: Optional[Meter] = None,
    ) -> "EPMTState":
        if len(block_hash) != 32:
            raise ValueError("block_hash must be 32 bytes")
        schedule = EpochSchedule.new(segments)
        at = [p for p in segments if p.start_blue_score <= blue_score][-1]
        return cls._genesis(
            initial_utxos, block_hash, blue_score, schedule, at, meter
        )

    @classmethod
    def _genesis(
        cls,
        initial_utxos: Dict[bytes, bytes],
        block_hash: bytes,
        blue_score: int,
        schedule: EpochSchedule,
        at: SegmentParams,
        meter: Optional[Meter],
    ) -> "EPMTState":
        m = meter or _NULL_METER
        epoch_id = schedule.epoch_id(blue_score)
        base = build_pmt_from_dict(initial_utxos, m, phase="bg")
        base_id = compute_base_id(base, m, phase="bg")
        empty_mmr = MmrState()
        anchor = compute_epoch_anchor(
            epoch_id, block_hash, blue_score, base_id, empty_mmr.root, m, phase="bg"
        )
        hdr = compute_header_commitment(anchor, empty_mmr.root, m, phase="bg")
        return cls(
            epoch_width=at.epoch_width,
            ghostdag_k=at.ghostdag_k,
            finality_depth=at.finality_depth,
            schedule=schedule,
            epoch_id=epoch_id,
            last_blue_score=blue_score,
            base_tree=base,
            base_block_hash=block_hash,
            base_blue_score=blue_score,
            base_id=base_id,
            opening_block_hash=block_hash,
            opening_blue_score=blue_score,
            delta_prev_mmr=empty_mmr,
            delta_curr_mmr=empty_mmr,
            epoch_anchor=anchor,
            utxo_commitment=hdr,
            delta_prev_log=None,
            delta_curr_log=None,
            delta_curr_gross_muts=0,
        )

    def advance_block(
        self,
        block_hash: bytes,
        blue_score: int,
        removals: Sequence[bytes],
        additions: Sequence[Tuple[bytes, bytes]],
        meter: Optional[Meter] = None,
    ) -> "EPMTState":
        if len(block_hash) != 32:
            raise ValueError("block_hash must be 32 bytes")
        if blue_score <= self.last_blue_score:
            raise ValueError(
                f"blue_score did not advance: {blue_score} <= {self.last_blue_score}"
            )
        m = meter or _NULL_METER
        new_epoch = self.schedule.epoch_id(blue_score)
        if new_epoch < self.epoch_id:
            raise ValueError(
                f"blue_score epoch regressed on selected chain (parent={self.epoch_id}, child={new_epoch})"
            )
        de = new_epoch - self.epoch_id
        if de >= 2:
            raise ValueError(
                f"multi-epoch jump (de={de}) forbidden under E > k + 1 invariant"
            )

        # Non-consensus counter for metrics. There is no epoch mutation cap (Spec Section 8.2): any
        # reachable cap would halt the chain once an epoch reached it.
        next_muts = self.delta_curr_gross_muts + len(removals) + len(additions)

        diff_root, rems_sorted, hashed_adds = hash_block_diff(removals, additions, m)
        delta_curr_mmr = self.delta_curr_mmr
        delta_curr_log = self.delta_curr_log
        if diff_root is not None:
            delta_curr_mmr = delta_curr_mmr.append(block_hash, blue_score, diff_root, m, "crit")
            delta_curr_log = DeltaChunk(
                parent=delta_curr_log,
                block_hash=block_hash,
                blue_score=blue_score,
                diff_root=diff_root,
                removals=tuple(rems_sorted),
                hashed_adds=tuple(hashed_adds),
            )

        if de == 0:
            hdr = compute_header_commitment(self.epoch_anchor, delta_curr_mmr.root, m, phase="crit")
            return EPMTState(
                epoch_width=self.epoch_width,
                ghostdag_k=self.ghostdag_k,
                finality_depth=self.finality_depth,
                schedule=self.schedule,
                epoch_id=new_epoch,
                last_blue_score=blue_score,
                base_tree=self.base_tree,
                base_block_hash=self.base_block_hash,
                base_blue_score=self.base_blue_score,
                base_id=self.base_id,
                opening_block_hash=self.opening_block_hash,
                opening_blue_score=self.opening_blue_score,
                delta_prev_mmr=self.delta_prev_mmr,
                delta_curr_mmr=delta_curr_mmr,
                epoch_anchor=self.epoch_anchor,
                utxo_commitment=hdr,
                delta_prev_log=self.delta_prev_log,
                delta_curr_log=delta_curr_log,
                delta_curr_gross_muts=next_muts,
                cancelled_total=self.cancelled_total,
            )

        if self.delta_prev_log is None:
            new_base, new_base_id, c = self.base_tree, self.base_id, 0
        else:
            ops, c = net_delta_log(self.delta_prev_log)
            new_base = batch_fold(self.base_tree, ops, m, phase="bg")
            new_base_id = compute_base_id(new_base, m, phase="bg")
        empty_mmr = MmrState()
        new_anchor = compute_epoch_anchor(
            new_epoch,
            self.opening_block_hash,
            self.opening_blue_score,
            new_base_id,
            delta_curr_mmr.root,
            m,
            phase="bg",
        )
        hdr = compute_header_commitment(new_anchor, empty_mmr.root, m, phase="crit")
        return EPMTState(
            epoch_width=self.epoch_width,
            ghostdag_k=self.ghostdag_k,
            finality_depth=self.finality_depth,
            schedule=self.schedule,
            epoch_id=new_epoch,
            last_blue_score=blue_score,
            base_tree=new_base,
            base_block_hash=self.opening_block_hash,
            base_blue_score=self.opening_blue_score,
            base_id=new_base_id,
            opening_block_hash=block_hash,
            opening_blue_score=blue_score,
            delta_prev_mmr=delta_curr_mmr,
            delta_curr_mmr=empty_mmr,
            epoch_anchor=new_anchor,
            utxo_commitment=hdr,
            delta_prev_log=delta_curr_log,
            delta_curr_log=None,
            delta_curr_gross_muts=0,
            cancelled_total=self.cancelled_total + c,
        )

    def epoch_opening(self) -> bytes:
        h, count, nbytes = root_triple(self.base_tree)
        out = (
            h
            + pack_u48(count)
            + pack_u48(nbytes)
            + self.base_block_hash
            + struct.pack("<Q", self.base_blue_score)
            + self.delta_prev_tail
            + self.delta_curr_tail
        )
        assert len(out) == 196
        return out


# ---------------------------------------------------------------------------
# Base Proofs (Single-Key & Deduplicated Batch) + O(log m + log E) Delta Proofs
# ---------------------------------------------------------------------------


class _Reader:
    __slots__ = ("data", "pos")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def remaining(self) -> int:
        return len(self.data) - self.pos

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError("truncated proof")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def ensure_eof(self) -> None:
        if self.pos != len(self.data):
            raise ValueError("trailing bytes in proof")


def generate_proof(
    state: EPMTState, key: bytes, base_utxos: Dict[bytes, bytes]
) -> bytes:
    if len(key) != KEY_LEN:
        raise ValueError("key must be 36 bytes")
    _, total_count, total_bytes = root_triple(state.base_tree)
    out = bytearray()
    out.extend(pack_u48(total_count))
    out.extend(pack_u48(total_bytes))
    out.extend(state.base_block_hash)
    out.extend(struct.pack("<Q", state.base_blue_score))
    out.extend(state.delta_prev_tail)
    out.extend(state.delta_curr_tail)

    if state.base_tree is None:
        out.append(0x00)
        out.extend(struct.pack("<H", 0))
        return bytes(out)

    steps: List[Tuple[int, TreeNode]] = []
    cur: TreeNode = state.base_tree
    while isinstance(cur, Node):
        if get_bit(key, cur.d) == 0:
            steps.append((cur.d, cur.right))
            cur = cur.left
        else:
            steps.append((cur.d, cur.left))
            cur = cur.right

    assert isinstance(cur, Leaf)
    if cur.key == key:
        entry = base_utxos[key]
        out.append(0x01)
        out.extend(struct.pack("<I", len(entry)))
        out.extend(entry)
    else:
        entry_p = base_utxos[cur.key]
        out.append(0x02)
        out.extend(cur.key)
        out.extend(struct.pack("<I", len(entry_p)))
        if len(entry_p) <= INLINE_LEAF_MAX_LEN:
            out.extend(entry_p)
        else:
            v_p = _NULL_METER.h48(TAG_REC, entry_p, "none")
            out.extend(v_p)

    steps.reverse()
    out.extend(struct.pack("<H", len(steps)))
    for d, sib in steps:
        out.extend(struct.pack("<H", d))
        out.extend(pack_u48(sib.count))
        out.extend(pack_u48(sib.nbytes))
        out.extend(sib.h)
    return bytes(out)


def carried_parent_blue_scores(
    carrier_blue_score: int, ghostdag_k: int, epoch_width: int | EpochSchedule
) -> List[int]:
    """Light-client rule (Spec Section 8.5), as the Rust `carried_parent_blue_scores`: the one or
    two values to try as `parent_blue_score` when only the carrying block's blue score is known,
    latest first. A selected parent's blue score lies in [carrier - (K + 1), carrier - 1]; each
    value returned is the largest it can be in its epoch. At most one candidate verifies."""
    if carrier_blue_score <= 0:
        raise ValueError("a block at blue score 0 has no selected parent")
    if epoch_width == 0:
        raise ValueError("epoch_width must be > 0")
    epoch_of = _epoch_fn(epoch_width)
    latest = carrier_blue_score - 1
    lowest = max(0, carrier_blue_score - (ghostdag_k + 1))
    if epoch_of(lowest) == epoch_of(latest):
        return [latest]
    if isinstance(epoch_width, EpochSchedule):
        latest_epoch_start = epoch_width.epoch_start_blue_score(latest)
    else:
        latest_epoch_start = (latest // epoch_width) * epoch_width
    earlier = latest_epoch_start - 1
    if earlier < 0 or epoch_of(lowest) != epoch_of(earlier):
        raise ValueError("parent blue score range spans more than two epochs (epoch width must exceed K + 1)")
    return [latest, earlier]


def verify_proof(
    header_commitment: bytes,
    parent_blue_score: int,
    epoch_width: int | EpochSchedule,
    key: bytes,
    proof: bytes,
) -> Tuple[bool, Optional[bytes], bytes, int]:
    if len(key) != KEY_LEN or len(header_commitment) != 32 or epoch_width == 0:
        raise ValueError("invalid verifier argument")
    epoch_of = _epoch_fn(epoch_width)

    r = _Reader(proof)
    total_count = unpack_u48(r.take(6))
    total_bytes = unpack_u48(r.take(6))
    base_block_hash = r.take(32)
    base_blue_score = struct.unpack("<Q", r.take(8))[0]
    delta_prev_tail = r.take(48)
    delta_curr_tail = r.take(48)
    term_tag = r.take(1)[0]

    if base_blue_score > parent_blue_score:
        raise ValueError("base_blue_score exceeds parent_blue_score")

    is_member = False
    entry_out: Optional[bytes] = None
    k_prime: Optional[bytes] = None

    if term_tag == 0x00:
        h, c, b = T_EMPTY, 0, 0
    elif term_tag == 0x01:
        elen = struct.unpack("<I", r.take(4))[0]
        entry = r.take(elen)
        validate_entry(entry)
        h = compute_leaf_hash(key, entry, _NULL_METER, "none")
        c, b = 1, elen
        is_member = True
        entry_out = entry
    elif term_tag == 0x02:
        k_prime = r.take(36)
        if k_prime == key:
            raise ValueError("0x02 non-membership terminal key equals queried key")
        elen = struct.unpack("<I", r.take(4))[0]
        if elen <= INLINE_LEAF_MAX_LEN:
            entry_p = r.take(elen)
            h = _NULL_METER.h48(TAG_LEAF_IN, k_prime + struct.pack("<I", elen) + entry_p, "none")
        else:
            v_prime = r.take(48)
            h = _NULL_METER.h48(TAG_LEAF_H, k_prime + struct.pack("<I", elen) + v_prime, "none")
        c, b = 1, elen
    else:
        raise ValueError(f"unknown terminal tag {term_tag:#x}")

    n_steps = struct.unpack("<H", r.take(2))[0]
    if n_steps > 288:
        raise ValueError("step count exceeds 288")
    if term_tag == 0x00 and (n_steps != 0 or total_count != 0 or total_bytes != 0):
        raise ValueError("non-zero fields on empty-set proof")

    prev_d = 288
    for _ in range(n_steps):
        d = struct.unpack("<H", r.take(2))[0]
        c_sib = unpack_u48(r.take(6))
        b_sib = unpack_u48(r.take(6))
        sib_h = r.take(48)

        if d >= 288 or d >= prev_d:
            raise ValueError("split depth out of bounds or not strictly decreasing")
        if c_sib < 1:
            raise ValueError("sibling count must be >= 1")
        if k_prime is not None and get_bit(k_prime, d) != get_bit(key, d):
            raise ValueError("terminal key disagrees with queried key at split depth")
        if c + c_sib > MAX_U48 or b + b_sib > MAX_U48:
            raise ValueError("accumulated count/bytes overflow u48")

        if get_bit(key, d) == 0:
            cL, bL, hL = c, b, h
            cR, bR, hR = c_sib, b_sib, sib_h
        else:
            cL, bL, hL = c_sib, b_sib, sib_h
            cR, bR, hR = c, b, h

        h = _NULL_METER.h48(
            TAG_NODE,
            struct.pack("<H", d)
            + pack_u48(cL)
            + pack_u48(bL)
            + pack_u48(cR)
            + pack_u48(bR)
            + hL
            + hR,
            "none",
        )
        c = cL + cR
        b = bL + bR
        prev_d = d

    r.ensure_eof()

    if c != total_count or b != total_bytes:
        raise ValueError("accumulated totals mismatch proof totals")

    epoch_id = epoch_of(parent_blue_score)
    base_id = compute_base_id_from_triple(h, c, b, _NULL_METER, "none")
    anchor = compute_epoch_anchor(
        epoch_id, base_block_hash, base_blue_score, base_id, delta_prev_tail, _NULL_METER, "none"
    )
    commit = compute_header_commitment(anchor, delta_curr_tail, _NULL_METER, "none")
    if commit != header_commitment:
        raise ValueError("recomputed header commitment mismatch")

    return is_member, entry_out, base_block_hash, base_blue_score


def generate_batch_proof(
    state: EPMTState, keys: Sequence[bytes], base_utxos: Dict[bytes, bytes]
) -> bytes:
    """
    Spec v2.4 deduplicated multi-key base-snapshot proof for strictly sorted unique `keys`.
    Deduplicates the 148 B epoch preamble and all shared upper-trie internal nodes/siblings.
    """
    if not keys or len(keys) > MAX_BATCH_KEYS:
        raise ValueError("batch key count out of range")
    for i, k in enumerate(keys):
        if len(k) != KEY_LEN:
            raise ValueError("key must be 36 bytes")
        if i > 0 and k <= keys[i - 1]:
            raise ValueError("batch keys must be strictly sorted and unique")

    _, total_count, total_bytes = root_triple(state.base_tree)
    out = bytearray()
    out.extend(pack_u48(total_count))
    out.extend(pack_u48(total_bytes))
    out.extend(state.base_block_hash)
    out.extend(struct.pack("<Q", state.base_blue_score))
    out.extend(state.delta_prev_tail)
    out.extend(state.delta_curr_tail)

    if state.base_tree is None:
        out.append(0x00)
        return bytes(out)

    out.append(0x01)

    def emit_stub(n: TreeNode) -> None:
        out.append(0x03)
        out.extend(pack_u48(n.count))
        out.extend(pack_u48(n.nbytes))
        out.extend(n.h)

    def emit(node: TreeNode, subset: Sequence[bytes]) -> None:
        assert len(subset) > 0
        if isinstance(node, Leaf):
            match_idx = -1
            for i, k in enumerate(subset):
                if k == node.key:
                    match_idx = i
                    break
            if match_idx >= 0:
                entry = base_utxos[node.key]
                out.append(0x01)
                out.extend(struct.pack("<II", match_idx, len(entry)))
                out.extend(entry)
            else:
                entry_p = base_utxos[node.key]
                out.append(0x02)
                out.extend(node.key)
                out.extend(struct.pack("<I", len(entry_p)))
                if len(entry_p) <= INLINE_LEAF_MAX_LEN:
                    out.extend(entry_p)
                else:
                    v_p = _NULL_METER.h48(TAG_REC, entry_p, "none")
                    out.extend(v_p)
            return

        left_sub = [k for k in subset if get_bit(k, node.d) == 0]
        right_sub = [k for k in subset if get_bit(k, node.d) == 1]
        out.append(0x00)
        out.extend(struct.pack("<H", node.d))
        if not left_sub:
            emit_stub(node.left)
        else:
            emit(node.left, left_sub)
        if not right_sub:
            emit_stub(node.right)
        else:
            emit(node.right, right_sub)

    emit(state.base_tree, keys)
    return bytes(out)


def verify_batch_proof(
    header_commitment: bytes,
    parent_blue_score: int,
    epoch_width: int | EpochSchedule,
    keys: Sequence[bytes],
    proof: bytes,
) -> Tuple[List[Optional[bytes]], bytes, int]:
    """
    Strictly verifies a Spec v2.4 deduplicated batch base proof.
    Returns (entries_opt_in_key_order, base_block_hash, base_blue_score), where None = Absent.
    """
    if len(header_commitment) != 32 or epoch_width == 0:
        raise ValueError("invalid verifier argument")
    epoch_of = _epoch_fn(epoch_width)
    if not keys or len(keys) > MAX_BATCH_KEYS:
        raise ValueError("batch key count out of range")
    for i, k in enumerate(keys):
        if len(k) != KEY_LEN:
            raise ValueError("key must be 36 bytes")
        if i > 0 and k <= keys[i - 1]:
            raise ValueError("batch keys must be strictly sorted and unique")

    r = _Reader(proof)
    total_count = unpack_u48(r.take(6))
    total_bytes = unpack_u48(r.take(6))
    base_block_hash = r.take(32)
    base_blue_score = struct.unpack("<Q", r.take(8))[0]
    delta_prev_tail = r.take(48)
    delta_curr_tail = r.take(48)
    root_tag = r.take(1)[0]

    if base_blue_score > parent_blue_score:
        raise ValueError("base_blue_score exceeds parent_blue_score")

    outcomes: List[Optional[bytes]] = [None] * len(keys)

    if root_tag == 0x00:
        if total_count != 0 or total_bytes != 0:
            raise ValueError("non-zero totals on empty batch proof")
        h, c, b = T_EMPTY, 0, 0
    elif root_tag == 0x01:
        def read_stub() -> Tuple[bytes, int, int]:
            if r.take(1)[0] != 0x03:
                raise ValueError("expected 0x03 pruned subtree stub")
            sc = unpack_u48(r.take(6))
            sb = unpack_u48(r.take(6))
            sh = r.take(48)
            if sc < 1:
                raise ValueError("stub count must be >= 1")
            return sh, sc, sb

        def combine(
            d: int, left: Tuple[bytes, int, int], right: Tuple[bytes, int, int]
        ) -> Tuple[bytes, int, int]:
            hL, cL, bL = left
            hR, cR, bR = right
            tot_c = cL + cR
            tot_b = bL + bR
            if tot_c > MAX_U48 or tot_b > MAX_U48:
                raise ValueError("batch proof u48 overflow")
            nh = _NULL_METER.h48(
                TAG_NODE,
                struct.pack("<H", d)
                + pack_u48(cL)
                + pack_u48(bL)
                + pack_u48(cR)
                + pack_u48(bR)
                + hL
                + hR,
                "none",
            )
            return nh, tot_c, tot_b

        # Pre-order read with an explicit stack instead of recursion. The keys routed to a node
        # are order[lo:hi], one index array partitioned in place (stable), so memory is
        # O(|K| + depth). Each pending entry is [d, mid, hi, left], left set once complete.
        order = list(range(len(keys)))
        path: List[list] = []
        lo, hi = 0, len(keys)
        while True:
            tag = r.take(1)[0]
            if tag == 0x00:
                d = struct.unpack("<H", r.take(2))[0]
                if d >= 288 or (path and d <= path[-1][0]):
                    raise ValueError("split depth out of bounds or not strictly increasing")
                zeros = [ix for ix in order[lo:hi] if get_bit(keys[ix], d) == 0]
                ones = [ix for ix in order[lo:hi] if get_bit(keys[ix], d) == 1]
                mid = lo + len(zeros)
                order[lo:hi] = zeros + ones
                if mid == lo:
                    path.append([d, mid, hi, read_stub()])
                    lo = mid
                else:
                    path.append([d, mid, hi, None])
                    hi = mid
                continue

            if tag == 0x01:
                match_idx, elen = struct.unpack("<II", r.take(8))
                if match_idx >= hi - lo:
                    raise ValueError("batch member match_idx out of bounds")
                entry = r.take(elen)
                validate_entry(entry)
                orig_idx = order[lo + match_idx]
                lh = compute_leaf_hash(keys[orig_idx], entry, _NULL_METER, "none")
                outcomes[orig_idx] = entry
                done = (lh, 1, elen)
            elif tag == 0x02:
                k_prime = r.take(36)
                for ix in order[lo:hi]:
                    if k_prime == keys[ix]:
                        raise ValueError("0x02 absence terminal equals queried key")
                # An ancestor constrains bit d to 0 while its left child is read, then to 1.
                for p in path:
                    if get_bit(k_prime, p[0]) != (0 if p[3] is None else 1):
                        raise ValueError("0x02 terminal disagrees with ancestor split bit")
                elen = struct.unpack("<I", r.take(4))[0]
                if elen <= INLINE_LEAF_MAX_LEN:
                    entry_p = r.take(elen)
                    lh = _NULL_METER.h48(
                        TAG_LEAF_IN, k_prime + struct.pack("<I", elen) + entry_p, "none"
                    )
                else:
                    v_prime = r.take(48)
                    lh = _NULL_METER.h48(
                        TAG_LEAF_H, k_prime + struct.pack("<I", elen) + v_prime, "none"
                    )
                done = (lh, 1, elen)
            else:
                raise ValueError(f"unknown batch node tag {tag:#x}")

            # Hand the finished subtree to its parent; climb while parents are complete.
            resume = False
            while path:
                top = path[-1]
                if top[3] is None:
                    top[3] = done
                    if top[1] < top[2]:
                        lo, hi = top[1], top[2]
                        resume = True
                        break
                    done = combine(top[0], done, read_stub())
                else:
                    done = combine(top[0], top[3], done)
                path.pop()
            if not resume:
                break
        h, c, b = done
    else:
        raise ValueError(f"unknown batch root tag {root_tag:#x}")

    r.ensure_eof()

    if c != total_count or b != total_bytes:
        raise ValueError("accumulated totals mismatch proof totals")

    epoch_id = epoch_of(parent_blue_score)
    base_id = compute_base_id_from_triple(h, c, b, _NULL_METER, "none")
    anchor = compute_epoch_anchor(
        epoch_id, base_block_hash, base_blue_score, base_id, delta_prev_tail, _NULL_METER, "none"
    )
    commit = compute_header_commitment(anchor, delta_curr_tail, _NULL_METER, "none")
    if commit != header_commitment:
        raise ValueError("recomputed header commitment mismatch")

    return outcomes, base_block_hash, base_blue_score


def generate_delta_event_proof(
    state: EPMTState,
    epoch_slot: int,
    key: bytes,
    event_kind: int,
    entry_lookup: Optional[Dict[bytes, bytes]] = None,
) -> bytes:
    """
    Spec v2.4 strictly O(log m + log E) sub-epoch DeltaEventProof using Merkleized 16-event diff pages.
    """
    if len(key) != KEY_LEN or epoch_slot not in (0, 1) or event_kind not in (0, 1):
        raise ValueError("invalid delta proof argument")
    tail_log = state.delta_curr_log if epoch_slot == 1 else state.delta_prev_log
    chunks = collect_delta_chunks(tail_log)
    if not chunks:
        raise ValueError("selected delta epoch is empty")

    target_idx = -1
    target_pos = -1
    for i in range(len(chunks) - 1, -1, -1):
        ch = chunks[i]
        if event_kind == 0:
            for j, k in enumerate(ch.removals):
                if k == key:
                    target_idx, target_pos = i, j
                    break
        else:
            for j, (k, _, _) in enumerate(ch.hashed_adds):
                if k == key:
                    target_idx, target_pos = i, j
                    break
        if target_idx >= 0:
            break
    if target_idx < 0:
        raise ValueError("event not found in selected delta epoch")

    leaf_hashes = [
        hash_mmr_leaf(i, ch.block_hash, ch.blue_score, ch.diff_root, _NULL_METER, "none")
        for i, ch in enumerate(chunks)
    ]
    mmr_siblings, other_peaks = build_mmr_inclusion_proof(leaf_hashes, target_idx)

    ch = chunks[target_idx]
    n_rems = len(ch.removals)
    n_adds = len(ch.hashed_adds)
    rem_page_blobs = [encode_rem_page(ch.removals[i : i + PAGE_SIZE]) for i in range(0, n_rems, PAGE_SIZE)]
    add_page_blobs = [encode_add_page(ch.hashed_adds[i : i + PAGE_SIZE]) for i in range(0, n_adds, PAGE_SIZE)]
    rem_page_hashes = [_NULL_METER.h48(TAG_DPAGE, b, "none") for b in rem_page_blobs]
    add_page_hashes = [_NULL_METER.h48(TAG_DPAGE, b, "none") for b in add_page_blobs]
    all_page_hashes = rem_page_hashes + add_page_hashes

    page_index = target_pos // PAGE_SIZE
    event_in_page = target_pos % PAGE_SIZE
    if event_kind == 0:
        opened_page = rem_page_blobs[page_index]
        opened_global_slot = page_index
    else:
        opened_page = add_page_blobs[page_index]
        opened_global_slot = len(rem_page_hashes) + page_index
    diff_siblings = build_diff_merkle_proof(all_page_hashes, opened_global_slot)

    out = bytearray()
    out.append(epoch_slot)
    if epoch_slot == 1:
        out.extend(state.epoch_anchor)
    else:
        out.extend(state.base_block_hash)
        out.extend(struct.pack("<Q", state.base_blue_score))
        out.extend(state.base_id)
        out.extend(state.delta_curr_tail)

    out.extend(struct.pack("<QQ", len(chunks), target_idx))
    out.extend(ch.block_hash)
    out.extend(struct.pack("<Q", ch.blue_score))
    for s in mmr_siblings:
        out.extend(s)
    for p in other_peaks:
        out.extend(p)

    out.append(event_kind)
    out.extend(struct.pack("<III", n_rems, n_adds, page_index))
    out.append(event_in_page)
    out.extend(struct.pack("<I", len(opened_page)))
    out.extend(opened_page)
    for ds in diff_siblings:
        out.extend(ds)

    if event_kind == 1:
        if entry_lookup is None or key not in entry_lookup:
            raise ValueError("missing raw entry for Addition delta proof")
        out.extend(entry_lookup[key])

    return bytes(out)


def verify_delta_event_proof(
    header_commitment: bytes,
    parent_blue_score: int,
    epoch_width: int | EpochSchedule,
    key: bytes,
    proof: bytes,
) -> Tuple[int, int, bytes, int, Optional[bytes]]:
    if len(key) != KEY_LEN or len(header_commitment) != 32 or epoch_width == 0:
        raise ValueError("invalid verifier argument")
    epoch_of = _epoch_fn(epoch_width)
    r = _Reader(proof)
    epoch_slot = r.take(1)[0]
    if epoch_slot == 1:
        epoch_anchor = r.take(48)
        base_bh = b""
        base_bs = 0
        base_id = b""
        delta_curr_tail = b""
    elif epoch_slot == 0:
        epoch_anchor = b""
        base_bh = r.take(32)
        base_bs = struct.unpack("<Q", r.take(8))[0]
        base_id = r.take(48)
        delta_curr_tail = r.take(48)
        if base_bs > parent_blue_score:
            raise ValueError("base_blue_score exceeds parent_blue_score")
    else:
        raise ValueError("unknown epoch_slot")

    leaf_count, leaf_index = struct.unpack("<QQ", r.take(16))
    block_hash = r.take(32)
    block_blue_score = struct.unpack("<Q", r.take(8))[0]

    parent_epoch = epoch_of(parent_blue_score)
    if block_blue_score > parent_blue_score:
        raise ValueError("block_blue_score exceeds parent_blue_score")
    if epoch_slot == 1:
        if epoch_of(block_blue_score) != parent_epoch:
            raise ValueError("DeltaCurr block outside header epoch")
    else:
        if block_blue_score <= base_bs:
            raise ValueError("DeltaPrev block_blue_score <= base_blue_score")
        blk_ep = epoch_of(block_blue_score)
        if blk_ep != parent_epoch and blk_ep + 1 != parent_epoch:
            raise ValueError("DeltaPrev block outside previous/opening epoch")

    peak_slot, total_peaks, peak_height, local_idx = mmr_peak_location(leaf_count, leaf_index)
    other_peak_count = total_peaks - 1
    if r.remaining() < (peak_height + other_peak_count) * 48:
        raise ValueError("truncated MMR proof")
    mmr_siblings = [r.take(48) for _ in range(peak_height)]
    other_peaks = [r.take(48) for _ in range(other_peak_count)]

    event_kind = r.take(1)[0]
    if event_kind not in (0, 1):
        raise ValueError("unknown event_kind")
    n_rems, n_adds, page_index = struct.unpack("<III", r.take(12))
    event_in_page = r.take(1)[0]
    page_len = struct.unpack("<I", r.take(4))[0]
    if page_len > 2 + PAGE_SIZE * 89:
        raise ValueError("opened page exceeds max size")
    opened_page = r.take(page_len)

    n_rem_pages = (n_rems + PAGE_SIZE - 1) // PAGE_SIZE
    n_add_pages = (n_adds + PAGE_SIZE - 1) // PAGE_SIZE
    total_pages = n_rem_pages + n_add_pages
    if total_pages == 0 or total_pages > MAX_DIFF_PAGES:
        raise ValueError("invalid diff page count")

    added_entry_out: Optional[bytes] = None
    if event_kind == 0:
        if n_rems == 0 or page_index >= n_rem_pages:
            raise ValueError("invalid removal page index")
        exp_cnt = PAGE_SIZE if page_index + 1 < n_rem_pages else n_rems - page_index * PAGE_SIZE
        if len(opened_page) != 2 + exp_cnt * 37 or opened_page[0] != 0x00 or opened_page[1] != exp_cnt:
            raise ValueError("malformed removal page")
        if event_in_page >= exp_cnt:
            raise ValueError("event_in_page out of bounds")
        prev_k: Optional[bytes] = None
        for i in range(exp_cnt):
            off = 2 + i * 37
            if opened_page[off] != 0x00:
                raise ValueError("bad removal record tag")
            k_i = opened_page[off + 1 : off + 37]
            if prev_k is not None and k_i <= prev_k:
                raise ValueError("unsorted removal page")
            prev_k = k_i
            if i == event_in_page and k_i != key:
                raise ValueError("queried key mismatch in removal page")
        opened_global_slot = page_index
        exp_entry_len = 0
        exp_leaf_hash = b""
    else:
        if n_adds == 0 or page_index >= n_add_pages:
            raise ValueError("invalid addition page index")
        exp_cnt = PAGE_SIZE if page_index + 1 < n_add_pages else n_adds - page_index * PAGE_SIZE
        if len(opened_page) != 2 + exp_cnt * 89 or opened_page[0] != 0x01 or opened_page[1] != exp_cnt:
            raise ValueError("malformed addition page")
        if event_in_page >= exp_cnt:
            raise ValueError("event_in_page out of bounds")
        prev_k = None
        exp_entry_len = 0
        exp_leaf_hash = b""
        for i in range(exp_cnt):
            off = 2 + i * 89
            if opened_page[off] != 0x01:
                raise ValueError("bad addition record tag")
            k_i = opened_page[off + 1 : off + 37]
            if prev_k is not None and k_i <= prev_k:
                raise ValueError("unsorted addition page")
            prev_k = k_i
            if i == event_in_page:
                if k_i != key:
                    raise ValueError("queried key mismatch in addition page")
                exp_entry_len = struct.unpack("<I", opened_page[off + 37 : off + 41])[0]
                exp_leaf_hash = opened_page[off + 41 : off + 89]
        opened_global_slot = n_rem_pages + page_index

    n_diff_sibs = diff_merkle_sibling_count(total_pages, opened_global_slot)
    if r.remaining() < n_diff_sibs * 48:
        raise ValueError("truncated diff merkle siblings")
    diff_siblings = [r.take(48) for _ in range(n_diff_sibs)]

    if event_kind == 1:
        entry = r.take(exp_entry_len)
        validate_entry(entry)
        if compute_leaf_hash(key, entry, _NULL_METER, "none") != exp_leaf_hash:
            raise ValueError("added entry hash mismatch")
        added_entry_out = entry

    r.ensure_eof()

    # Reconstruct page_merkle_root -> diff_root
    cur_p = _NULL_METER.h48(TAG_DPAGE, opened_page, "none")
    idx_p = opened_global_slot
    n_p = total_pages
    lvl_p = 1
    sib_iter = iter(diff_siblings)
    while n_p > 1:
        if not ((idx_p & 1) == 0 and idx_p + 1 == n_p):
            sib = next(sib_iter)
            if (idx_p & 1) == 0:
                cur_p = hash_diff_node(lvl_p, cur_p, sib, _NULL_METER, "none")
            else:
                cur_p = hash_diff_node(lvl_p, sib, cur_p, _NULL_METER, "none")
        idx_p >>= 1
        n_p = (n_p + 1) >> 1
        lvl_p += 1
    diff_root = _NULL_METER.h48(
        TAG_DROOT, struct.pack("<II", n_rems, n_adds) + cur_p, "none"
    )

    # Reconstruct MMR peak -> root
    cur = hash_mmr_leaf(leaf_index, block_hash, block_blue_score, diff_root, _NULL_METER, "none")
    idx_cur = local_idx
    for lvl, sib in enumerate(mmr_siblings):
        if (idx_cur & 1) == 0:
            cur = hash_mmr_node(lvl + 1, cur, sib, _NULL_METER, "none")
        else:
            cur = hash_mmr_node(lvl + 1, sib, cur, _NULL_METER, "none")
        idx_cur >>= 1
    all_peaks = other_peaks[:peak_slot] + [cur] + other_peaks[peak_slot:]
    mmr_root = hash_mmr_root(leaf_count, all_peaks, _NULL_METER, "none")

    if epoch_slot == 1:
        commit = compute_header_commitment(epoch_anchor, mmr_root, _NULL_METER, "none")
    else:
        anchor = compute_epoch_anchor(
            parent_epoch, base_bh, base_bs, base_id, mmr_root, _NULL_METER, "none"
        )
        commit = compute_header_commitment(anchor, delta_curr_tail, _NULL_METER, "none")

    if commit != header_commitment:
        raise ValueError("recomputed header commitment mismatch")

    return epoch_slot, event_kind, block_hash, block_blue_score, added_entry_out


# ---------------------------------------------------------------------------
# Zero-Replay Top-Down Snapshot Sync (Spec v2.4)
# ---------------------------------------------------------------------------


# Records-response caps a snapshot server enforces (Rust `snapshot::MAX_RECORDS_PER_RESPONSE`,
# `MAX_RECORD_BYTES_PER_RESPONSE`, `MAX_EXPAND_LEVELS`); the sync client clamps its caps to them.
MAX_RECORDS_PER_RESPONSE = 4_096
MAX_RECORD_BYTES_PER_RESPONSE = 1 << 20
MAX_EXPAND_LEVELS = 12


# Wire size of one top-down expansion edge (Spec Section 9.5); equals Rust `ExpansionEdge::WIRE_LEN`.
EXPANSION_EDGE_WIRE_LEN = 170


def records_response_allowed(count: int, nbytes: int) -> bool:
    """Whether a subtree of `count` records and `nbytes` entry bytes fits one records response."""
    return count <= MAX_RECORDS_PER_RESPONSE and (
        count <= 1 or nbytes <= MAX_RECORD_BYTES_PER_RESPONSE
    )


class HonestSnapshotPeer:
    def __init__(self, state: EPMTState, base_utxos: Dict[bytes, bytes]) -> None:
        self.state = state
        self.utxos = base_utxos
        self.by_hash: Dict[bytes, TreeNode] = {}
        self._index(state.base_tree)

    def _index(self, node: Optional[TreeNode]) -> None:
        if node is None:
            return
        self.by_hash[node.h] = node
        if isinstance(node, Node):
            self._index(node.left)
            self._index(node.right)

    def get_opening(self) -> bytes:
        return self.state.epoch_opening()

    def expand(
        self, node_hash: bytes, max_levels: int, count_cap: int, byte_cap: int
    ) -> List[Tuple[bytes, int, int, int, bytes, int, int, bytes]]:
        node = self.by_hash.get(node_hash)
        if not isinstance(node, Node):
            raise ValueError("cannot expand missing or leaf node")
        max_levels = min(max_levels, MAX_EXPAND_LEVELS)
        edges: List[Tuple[bytes, int, int, int, bytes, int, int, bytes]] = []
        queue: Deque[Tuple[Node, int]] = deque([(node, 0)])
        while queue:
            cur, lvl = queue.popleft()
            edges.append(
                (
                    cur.h,
                    cur.d,
                    cur.left.count,
                    cur.left.nbytes,
                    cur.left.h,
                    cur.right.count,
                    cur.right.nbytes,
                    cur.right.h,
                )
            )
            if lvl + 1 < max_levels:
                for child in (cur.left, cur.right):
                    if isinstance(child, Node) and (
                        child.count > count_cap or child.nbytes > byte_cap
                    ):
                        queue.append((child, lvl + 1))
        return edges

    def get_records(self, node_hash: bytes) -> List[Tuple[bytes, bytes]]:
        node = self.by_hash.get(node_hash)
        if node is None:
            raise ValueError("missing subtree")
        if not records_response_allowed(node.count, node.nbytes):
            raise ValueError("subtree exceeds the records response cap")
        out: List[Tuple[bytes, bytes]] = []
        stack: List[TreeNode] = [node]
        while stack:
            cur = stack.pop()
            if isinstance(cur, Leaf):
                out.append((cur.key, self.utxos[cur.key]))
            else:
                stack.append(cur.right)
                stack.append(cur.left)
        return out


@dataclass
class SnapshotStats:
    recovered: Dict[bytes, bytes]
    base_block_hash: bytes
    base_blue_score: int
    expansion_rpcs: int
    record_rpcs: int
    peak_frontier_entries: int
    peak_ram_bytes_est: int
    payload_bytes: int
    faulted_peers: int


def _verify_expansion_ordered(
    root_h: bytes,
    root_c: int,
    root_b: int,
    parent_d: int,
    edges: Sequence[Tuple[bytes, int, int, int, bytes, int, int, bytes]],
    max_edges: int,
) -> List[Tuple[bytes, int, int, int]]:
    """Spec Section 9.5; mirrors Rust `verify_expansion_ordered`. Returns the unexpanded revealed
    nodes `(h, c, b, d)` in left-to-right key order."""
    if not edges or len(edges) > max_edges:
        raise ValueError("invalid expansion edge count")
    local: Dict[bytes, Tuple[int, int, int]] = {root_h: (root_c, root_b, parent_d)}
    children: Dict[bytes, Tuple[bytes, bytes]] = {}
    for ph, d, cL, bL, hL, cR, bR, hR in edges:
        if ph not in local:
            raise ValueError("unlinked expansion edge")
        exp_c, exp_b, pd = local.pop(ph)
        if not (0 <= d < 288) or d <= pd:
            raise ValueError("invalid split depth in expansion")
        if cL < 1 or cR < 1 or cL + cR != exp_c or bL + bR != exp_b:
            raise ValueError("expansion count/bytes mismatch")
        if hL == hR or hL in local or hR in local or hL in children or hR in children:
            raise ValueError("duplicate hash in expansion")
        calc = _NULL_METER.h48(
            TAG_NODE,
            struct.pack("<H", d) + pack_u48(cL) + pack_u48(bL) + pack_u48(cR) + pack_u48(bR) + hL + hR,
            "none",
        )
        if calc != ph:
            raise ValueError("expansion hash mismatch")
        children[ph] = (hL, hR)
        local[hL] = (cL, bL, d)
        local[hR] = (cR, bR, d)
    ordered: List[Tuple[bytes, int, int, int]] = []
    stack = [root_h]
    while stack:
        cur = stack.pop()
        if cur in children:
            hL, hR = children[cur]
            stack.append(hR)
            stack.append(hL)
        elif cur in local:
            c, b, d = local[cur]
            ordered.append((cur, c, b, d))
        else:
            raise ValueError("broken expansion DAG")
    if len(ordered) != len(local):
        raise ValueError("unreachable leaves in expansion")
    return ordered


def _verify_records_chunk(
    recs: Sequence[Tuple[bytes, bytes]],
    h: bytes,
    c: int,
    b: int,
    prev_key: Optional[bytes],
) -> None:
    """Spec Section 9.6 step 4; mirrors Rust `verify_records_chunk`. Sizes and key order are
    checked before any hashing."""
    if len(recs) != c:
        raise ValueError("record count mismatch")
    total_b = 0
    prev_k = prev_key
    for k, e in recs:
        if len(k) != KEY_LEN:
            raise ValueError("bad key width")
        if prev_k is not None and k <= prev_k:
            raise ValueError("records not strictly ascending across chunks")
        prev_k = k
        if len(e) > 0xFFFFFFFF:
            raise ValueError("entry length exceeds u32")
        validate_entry(e)  # Spec 4.2: refused before any hashing
        total_b += len(e)
    if total_b != b:
        raise ValueError("record byte total mismatch")
    leaves = [make_leaf_from_hash(k, len(e), compute_leaf_hash(k, e, _NULL_METER, "none")) for k, e in recs]
    rebuilt = build_from_sorted_leaves(leaves, _NULL_METER, "none")
    if rebuilt is None or rebuilt.h != h:
        raise ValueError("rebuilt subtree hash mismatch")


class _CanonicalJoin:
    """Joins verified records subtrees, in key order, into the canonical root; mirrors Rust
    `CanonicalJoin`. Each subtree's internal split depth must exceed the split depth to each
    neighbour, so it is a subtree of the canonical trie over all records."""

    def __init__(self) -> None:
        self.spine: List[Tuple[Tuple[bytes, int, int], int]] = []
        self.right: Optional[Tuple[Tuple[bytes, int, int], bytes, Optional[int]]] = None

    @staticmethod
    def _join(left: Tuple[bytes, int, int], right: Tuple[bytes, int, int], d: int) -> Tuple[bytes, int, int]:
        c, b = left[1] + right[1], left[2] + right[2]
        h = _NULL_METER.h48(
            TAG_NODE,
            struct.pack("<H", d)
            + pack_u48(left[1])
            + pack_u48(left[2])
            + pack_u48(right[1])
            + pack_u48(right[2])
            + left[0]
            + right[0],
            "none",
        )
        return h, c, b

    def push(self, triple: Tuple[bytes, int, int], first: bytes, last: bytes) -> None:
        internal = None if first == last else first_diff_bit(first, last)
        if self.right is None:
            self.right = (triple, last, internal)
            return
        node, prev_last, prev_internal = self.right
        d = first_diff_bit(prev_last, first)
        if d < 0:
            raise RuntimeError("duplicate key across records subtrees")
        if (prev_internal is not None and prev_internal <= d) or (internal is not None and internal <= d):
            raise RuntimeError("records subtree is not canonical")
        while self.spine and self.spine[-1][1] >= d:
            left, ld = self.spine.pop()
            if ld == d:
                raise RuntimeError("records subtree is not canonical")
            node = self._join(left, node, ld)
        self.spine.append((node, d))
        self.right = (triple, last, internal)

    def finish(self) -> Optional[Tuple[bytes, int, int]]:
        if self.right is None:
            return None
        node = self.right[0]
        while self.spine:
            left, ld = self.spine.pop()
            node = self._join(left, node, ld)
        return node


def snapshot_sync(
    header_commitment: bytes,
    parent_blue_score: int,
    epoch_width: int,
    peers: Sequence,
    count_cap: int = 64,
    byte_cap: int = 65536,
    expand_levels: int = 4,
    max_frontier_entries: int = 65536,
    expected_base_block_hash: Optional[bytes] = None,
) -> SnapshotStats:
    if epoch_width == 0:
        raise ValueError("epoch_width must be > 0")
    # A server refuses records requests above these caps, so never ask for more.
    count_cap = min(count_cap, MAX_RECORDS_PER_RESPONSE)
    byte_cap = min(byte_cap, MAX_RECORD_BYTES_PER_RESPONSE)
    active_peers = list(peers)
    faulted = 0
    opening = None

    while active_peers and opening is None:
        p = active_peers[0]
        try:
            raw = p.get_opening()
            if len(raw) != 196:
                raise ValueError("bad opening size")
            base_h = raw[0:48]
            base_c = unpack_u48(raw[48:54])
            base_b = unpack_u48(raw[54:60])
            base_bh = raw[60:92]
            base_bs = struct.unpack("<Q", raw[92:100])[0]
            dprev = raw[100:148]
            dcurr = raw[148:196]
            if base_bs > parent_blue_score:
                raise ValueError("base_blue_score > parent_blue_score")
            if expected_base_block_hash is not None and base_bh != expected_base_block_hash:
                raise ValueError("opening base_block_hash mismatch")
            epoch_id = parent_blue_score // epoch_width
            base_id = compute_base_id_from_triple(base_h, base_c, base_b, _NULL_METER, "none")
            anchor = compute_epoch_anchor(
                epoch_id, base_bh, base_bs, base_id, dprev, _NULL_METER, "none"
            )
            if compute_header_commitment(anchor, dcurr, _NULL_METER, "none") != header_commitment:
                raise ValueError("opening mismatch")
            if base_c == 0 and (base_b != 0 or base_h != T_EMPTY):
                raise ValueError("malformed empty base")
            opening = (base_h, base_c, base_b, base_bh, base_bs)
        except Exception:
            active_peers.pop(0)
            faulted += 1

    if opening is None:
        raise RuntimeError("all peers failed opening verification")

    base_h, base_c, base_b, base_bh, base_bs = opening
    if base_c == 0:
        return SnapshotStats({}, base_bh, base_bs, 0, 0, 0, 196, 196, faulted)

    max_edges = (1 << min(expand_levels, MAX_EXPAND_LEVELS)) - 1
    # Last element is the leftmost unvisited entry (Spec Section 9.6 step 3).
    frontier: List[Tuple[bytes, int, int, int]] = [(base_h, base_c, base_b, -1)]
    recovered: Dict[bytes, bytes] = {}
    last_seen_key: Optional[bytes] = None
    joined = _CanonicalJoin()
    exp_rpcs = 0
    rec_rpcs = 0
    peak_frontier = 1
    peak_ram = 60
    payload_bytes = 196
    rr = 0

    while frontier:
        peak_frontier = max(peak_frontier, len(frontier))
        if len(frontier) > max_frontier_entries:
            raise RuntimeError("frontier exceeded max_frontier_entries DoS cap")
        h, c, b, parent_d = frontier.pop()
        need_expand = c > 1 and (c > count_cap or b > byte_cap)
        done = False

        while active_peers and not done:
            idx = rr % len(active_peers)
            peer = active_peers[idx]
            recs = None
            try:
                if need_expand:
                    exp_rpcs += 1
                    edges = peer.expand(h, expand_levels, count_cap, byte_cap)
                    ordered = _verify_expansion_ordered(h, c, b, parent_d, edges, max_edges)
                    payload_bytes += len(edges) * EXPANSION_EDGE_WIRE_LEN
                    if len(frontier) + len(ordered) > max_frontier_entries:
                        raise ValueError("expansion would exceed frontier cap")
                    frontier.extend(reversed(ordered))
                    peak_ram = max(peak_ram, len(frontier) * 60 + len(edges) * EXPANSION_EDGE_WIRE_LEN)
                else:
                    rec_rpcs += 1
                    recs = peer.get_records(h)
                    _verify_records_chunk(recs, h, c, b, last_seen_key)
                    chunk_bytes = c * KEY_LEN + b
                    payload_bytes += chunk_bytes
                    peak_ram = max(peak_ram, len(frontier) * 60 + chunk_bytes)
                done = True
                rr += 1
            except Exception:
                active_peers.pop(idx)
                faulted += 1
                continue
            if recs:
                # A failure here means the committed tree itself is not canonical (no peer can
                # change a verified subtree), so the sync stops.
                joined.push((h, c, b), recs[0][0], recs[-1][0])
                last_seen_key = recs[-1][0]
                for k, e in recs:
                    recovered[k] = e

        if not done:
            raise RuntimeError("all peers failed during snapshot sync")

    if joined.finish() != (base_h, base_c, base_b):
        raise RuntimeError("recovered records do not rebuild the opened base root")

    return SnapshotStats(
        recovered=recovered,
        base_block_hash=base_bh,
        base_blue_score=base_bs,
        expansion_rpcs=exp_rpcs,
        record_rpcs=rec_rpcs,
        peak_frontier_entries=peak_frontier,
        peak_ram_bytes_est=peak_ram,
        payload_bytes=payload_bytes,
        faulted_peers=faulted,
    )


class _ScriptedSnapshotPeer:
    """Test peer that serves a fixed opening, expansion batches and records responses."""

    def __init__(self, opening: bytes, expand: Dict[bytes, list], records: Dict[bytes, list]) -> None:
        self.opening, self.expand_map, self.records_map = opening, expand, records
        self.requests: List[Tuple[str, bytes]] = []

    def get_opening(self) -> bytes:
        return self.opening

    def expand(self, h: bytes, max_levels: int, count_cap: int, byte_cap: int) -> list:
        self.requests.append(("expand", h))
        return self.expand_map[h]

    def get_records(self, h: bytes) -> List[Tuple[bytes, bytes]]:
        self.requests.append(("records", h))
        return self.records_map[h]


def _forged_opening(root: TreeNode, base_bh: bytes) -> Tuple[bytes, bytes]:
    """`(opening, header commitment)` for a base tree chosen by the caller (epoch 1, E = 1,000)."""
    h, c, b = root.h, root.count, root.nbytes
    dprev = dcurr = bytes(48)
    base_id = compute_base_id_from_triple(h, c, b, _NULL_METER, "none")
    anchor = compute_epoch_anchor(1, base_bh, 0, base_id, dprev, _NULL_METER, "none")
    commit = compute_header_commitment(anchor, dcurr, _NULL_METER, "none")
    opening = h + pack_u48(c) + pack_u48(b) + base_bh + struct.pack("<Q", 0) + dprev + dcurr
    return opening, commit


def _edge(n: Node) -> Tuple[bytes, int, int, int, bytes, int, int, bytes]:
    return (n.h, n.d, n.left.count, n.left.nbytes, n.left.h, n.right.count, n.right.nbytes, n.right.h)


def _snapshot_sync_self_test() -> None:
    """Server caps, leftmost-first order, cross-response key order, re-expansion and the final
    canonical-root check, against honest and forged trees."""
    bh = bytes([0x5A]) * 32
    utxos: Dict[bytes, bytes] = {}
    for i in range(5_000):
        txid = hashlib.blake2b(struct.pack("<I", i), digest_size=32).digest()
        utxos[make_key(txid, i % 3)] = encode_entry(1 + i, 10, False, 0, b"\x51" * 34)
    st = EPMTState.from_genesis(
        utxos, bh, 1_000, epoch_width=1_000, ghostdag_k=124, finality_depth=KASPA_FINALITY_DEPTH_10BPS
    )
    peer = HonestSnapshotPeer(st, utxos)
    try:
        peer.get_records(st.base_tree.h)
        raise AssertionError("records response above the cap was served")
    except ValueError:
        pass
    k0 = min(utxos)
    leaf0 = make_leaf_from_hash(k0, len(utxos[k0]), compute_leaf_hash(k0, utxos[k0], _NULL_METER, "none"))
    assert peer.get_records(leaf0.h) == [(k0, utxos[k0])]
    for cc in (64, 10**9):
        got = snapshot_sync(st.utxo_commitment, 1_000, 1_000, [peer], count_cap=cc, byte_cap=10**9,
                            expected_base_block_hash=bh)
        assert got.recovered == utxos

    # Leftmost first: records requests arrive in ascending key order.
    small = dict(sorted(utxos.items())[:300])
    sst = EPMTState.from_genesis(
        small, bh, 1_000, epoch_width=1_000, ghostdag_k=124, finality_depth=KASPA_FINALITY_DEPTH_10BPS
    )
    hp = HonestSnapshotPeer(sst, small)
    exp_map = {h: hp.expand(h, 2, 8, 10**9) for h, n in hp.by_hash.items() if isinstance(n, Node)}
    rec_map = {h: [(k, small[k]) for k, _ in hp.get_records(h)] for h in hp.by_hash}
    sp = _ScriptedSnapshotPeer(hp.get_opening(), exp_map, rec_map)
    got = snapshot_sync(sst.utxo_commitment, 1_000, 1_000, [sp], count_cap=8, expand_levels=2)
    assert got.recovered == small
    firsts = [rec_map[h][0][0] for kind, h in sp.requests if kind == "records"]
    assert firsts == sorted(firsts)
    # Payload accounting counts the 196-byte opening, 170 bytes per expansion edge (Section 9.5)
    # and, per records response, a key and the entry bytes for each record, as Rust does.
    edges_served = sum(len(exp_map[h]) for kind, h in sp.requests if kind == "expand")
    records_served = sum(
        KEY_LEN * len(rec_map[h]) + sum(len(e) for _, e in rec_map[h])
        for kind, h in sp.requests if kind == "records"
    )
    assert edges_served > 0
    assert got.payload_bytes == 196 + 170 * edges_served + records_served, got.payload_bytes

    def leaf(first: int, val: int) -> Leaf:
        k = make_key(bytes([first]) + bytes(31), 0)
        e = encode_entry(val, 1, False, 0, b"\x51")
        return make_leaf_from_hash(k, len(e), compute_leaf_hash(k, e, _NULL_METER, "none"))

    def entry_of(lf: Leaf) -> bytes:
        return encode_entry(int.from_bytes(lf.key[:1], "big") + 1, 1, False, 0, b"\x51")

    def forged_sync(root: Node, expand: Dict[bytes, list], leaves: Sequence[Leaf]) -> None:
        opening, commit = _forged_opening(root, bh)
        records = {lf.h: [(lf.key, entry_of(lf))] for lf in leaves}
        snapshot_sync(commit, 1_000, 1_000, [_ScriptedSnapshotPeer(opening, expand, records)],
                      count_cap=1, expand_levels=4, expected_base_block_hash=bh)

    # Descending keys across responses, and a d = 0 split whose keys all have bit 0 = 0.
    for left_first, right_first in ((0x80, 0x00), (0x10, 0x20)):
        a, b2 = leaf(left_first, left_first + 1), leaf(right_first, right_first + 1)
        root = make_node(0, a, b2, _NULL_METER, "none")
        try:
            forged_sync(root, {root.h: [_edge(root)]}, [a, b2])
            raise AssertionError("forged tree accepted")
        except RuntimeError:
            pass

    # A batch that expands an already expanded child again: [R:(L,X)], [L:(A,B)], [X:(L,Y)].
    la, lb, ly = leaf(0x01, 2), leaf(0x02, 3), leaf(0x03, 4)
    node_l = make_node(5, la, lb, _NULL_METER, "none")
    node_x = make_node(3, node_l, ly, _NULL_METER, "none")
    node_r = make_node(0, node_l, node_x, _NULL_METER, "none")
    sp = _ScriptedSnapshotPeer(
        _forged_opening(node_r, bh)[0],
        {node_r.h: [_edge(node_r), _edge(node_l), _edge(node_x)]},
        {lf.h: [(lf.key, entry_of(lf))] for lf in (la, lb, ly)},
    )
    try:
        snapshot_sync(_forged_opening(node_r, bh)[1], 1_000, 1_000, [sp], count_cap=1,
                      expand_levels=4, expected_base_block_hash=bh)
        raise AssertionError("re-expanded child accepted")
    except RuntimeError:
        pass
    assert sp.requests == [("expand", node_r.h)]

    # A records chunk with an entry that fails the Section 4.2 check is refused before hashing,
    # even when the chunk's subtree hash is right for those records.
    good = encode_entry(5, 1, False, 0, b"\x51")
    bad_version = b"\x02" + good[1:]
    reserved = good[:1] + bytes([good[1] | 0x80]) + good[2:]
    short_cov = good[:1] + bytes([good[1] | 0x02]) + good[2:30]
    for bad in (bad_version, reserved, short_cov, b"\x01" * 5, b""):
        recs = [(b"\x01" * KEY_LEN, good), (b"\x02" * KEY_LEN, bad)]
        leaves = [make_leaf_from_hash(k, len(e), compute_leaf_hash(k, e, _NULL_METER, "none")) for k, e in recs]
        root = build_from_sorted_leaves(leaves, _NULL_METER, "none")
        try:
            _verify_records_chunk(recs, root.h, 2, sum(len(e) for _, e in recs), None)
            raise AssertionError("invalid entry accepted in a records chunk")
        except ValueError as exc:
            assert "hash mismatch" not in str(exc), exc
    _verify_records_chunk(
        recs[:1], build_from_sorted_leaves(leaves[:1], _NULL_METER, "none").h, 1, len(good), None
    )


def test_vector_payload() -> Dict[str, Any]:
    """
    Spec v2.4 deterministic cross-language vectors (Annex A) including:
      - Base-snapshot inline (88 B) & hashed (89 B) member/absence proofs
      - Deduplicated Multi-Key BatchProof (mixed inline/hashed members + shared-leaf absences + non-shared absences)
      - Multi-page Merkleized DeltaEventProofs (DeltaCurr & DeltaPrev x Removal & Addition) with odd & even page counts!
    """
    import random

    rng = random.Random(20261206)

    def rand_utxo(
        daa: int,
        is_cb: bool = False,
        with_cov: bool = False,
        script_len: int = 34,
        txid: Optional[bytes] = None,
        idx: Optional[int] = None,
    ) -> Tuple[bytes, bytes]:
        t = txid if txid is not None else rng.randbytes(32)
        i = idx if idx is not None else rng.randint(0, 3)
        cov = rng.randbytes(32) if with_cov else None
        entry = encode_entry(
            rng.randint(1, 10**12), daa, is_cb, 0, rng.randbytes(script_len), covenant_id=cov
        )
        return make_key(t, i), entry

    epoch_width = 5
    ghostdag_k = 3
    genesis_bh = hashlib.blake2b(b"genesis-v2.4", digest_size=32).digest()
    genesis: Dict[bytes, bytes] = dict(
        rand_utxo(0, is_cb=(i == 0), with_cov=(i % 3 == 0), script_len=(96 if i % 4 == 0 else 34))
        for i in range(40)
    )
    k_inline_88, e_inline_88 = rand_utxo(0, with_cov=False, script_len=68, txid=b"\xaa" * 32, idx=0)
    k_hashed_89, e_hashed_89 = rand_utxo(0, with_cov=False, script_len=69, txid=b"\xcc" * 32, idx=0)
    assert len(e_inline_88) == 88 and len(e_hashed_89) == 89
    genesis[k_inline_88] = e_inline_88
    genesis[k_hashed_89] = e_hashed_89

    state = EPMTState.from_genesis(
        genesis,
        genesis_bh,
        blue_score=0,
        epoch_width=epoch_width,
        ghostdag_k=ghostdag_k,
        finality_depth=KASPA_FINALITY_DEPTH_10BPS,
    )

    live = dict(genesis)
    all_entries: Dict[bytes, bytes] = dict(genesis)
    snapshots: Dict[int, Dict[bytes, bytes]] = {0: dict(live)}
    blocks_vec = []

    # Exercise multi-page diff Merkle trees (including odd page counts: e.g. 20 rems = 2 pages + 17 adds = 2 pages; 18 rems + 33 adds = 5 pages!)
    for bs in [1, 2, 4, 5, 6, 9, 10, 11, 13, 15, 16, 17, 18]:
        bh = hashlib.blake2b(f"blk-v24-{bs}".encode(), digest_size=32).digest()
        removable = [k for k in sorted(live.keys()) if k not in (k_inline_88, k_hashed_89)]
        # Make bs=16 (DeltaCurr leaf 0) & bs=15 (DeltaPrev leaf 2) have > 16 removals/additions so diff Merkle tree has multiple levels & odd promotion!
        n_rems_want = 18 if bs in (15, 16) else 2
        n_adds_want = 33 if bs in (15, 18) else 17 if bs == 16 else 4
        rems = removable[: min(n_rems_want, len(removable))]
        adds = [
            rand_utxo(bs, is_cb=(i == 0), with_cov=(i % 3 == 1), script_len=(96 if i % 4 == 2 else 34))
            for i in range(n_adds_want)
        ]
        state = state.advance_block(bh, bs, rems, adds)
        for k in rems:
            del live[k]
        for k, e in adds:
            live[k] = e
            all_entries[k] = e
        snapshots[bs] = dict(live)
        root_h, bc, bb = root_triple(state.base_tree)
        blocks_vec.append(
            {
                "block_hash": bh.hex(),
                "blue_score": bs,
                "removals": [k.hex() for k in rems],
                "additions": [[k.hex(), e.hex()] for k, e in adds],
                "expected_epoch_id": state.epoch_id,
                "expected_base_root": root_h.hex(),
                "expected_base_count": bc,
                "expected_base_bytes": bb,
                "expected_base_block_hash": state.base_block_hash.hex(),
                "expected_base_blue_score": state.base_blue_score,
                "expected_delta_prev_tail": state.delta_prev_tail.hex(),
                "expected_delta_curr_tail": state.delta_curr_tail.hex(),
                "expected_utxo_commitment": state.utxo_commitment.hex(),
                "expected_epoch_opening": state.epoch_opening().hex(),
            }
        )

    assert state.base_blue_score == 10
    base_utxos = snapshots[10]

    mem_inline_proof = generate_proof(state, k_inline_88, base_utxos)
    mem_hashed_proof = generate_proof(state, k_hashed_89, base_utxos)
    absent_inline_k = make_key(b"\xaa" * 32, 1)
    absent_hashed_k = make_key(b"\xcc" * 32, 1)
    abs_inline_proof = generate_proof(state, absent_inline_k, base_utxos)
    abs_hashed_proof = generate_proof(state, absent_hashed_k, base_utxos)

    # Deduplicated Multi-Key Batch Proof:
    # Includes: k_inline_88 (member) + absent_inline_k (shares leaf with k_inline_88!),
    #           k_hashed_89 (member) + absent_hashed_k (shares leaf with k_hashed_89!),
    #           2 extra members, and 2 distinct absent keys (one landing on inline neighbor, one on hashed neighbor).
    other_live = [k for k in sorted(base_utxos.keys()) if k not in (k_inline_88, k_hashed_89)]
    batch_keys = sorted(
        [
            k_inline_88,
            absent_inline_k,
            k_hashed_89,
            absent_hashed_k,
            other_live[0],
            other_live[-1],
            make_key(b"\x00" * 32, 0),
            make_key(b"\xff" * 32, 9),
        ]
    )
    batch_proof = generate_batch_proof(state, batch_keys, base_utxos)
    batch_outcomes, b_bh, b_bs = verify_batch_proof(
        state.utxo_commitment, 18, epoch_width, batch_keys, batch_proof
    )
    assert b_bh == state.base_block_hash and b_bs == 10
    for k, out_e in zip(batch_keys, batch_outcomes):
        assert out_e == base_utxos.get(k)

    # Multi-page Merkleized DeltaEventProofs (testing page > 0 AND odd-promoted last page!)
    curr_chunks = collect_delta_chunks(state.delta_curr_log)
    prev_chunks = collect_delta_chunks(state.delta_prev_log)

    # 1) DeltaCurr Removal: last removal in bs=16 (index 17 -> page 1 of 2 rem pages, 2 add pages -> 4 pages)
    dc_rem_key = curr_chunks[0].removals[-1]
    dc_rem_proof = generate_delta_event_proof(state, 1, dc_rem_key, 0)
    assert verify_delta_event_proof(state.utxo_commitment, 18, epoch_width, dc_rem_key, dc_rem_proof) == (
        1, 0, curr_chunks[0].block_hash, curr_chunks[0].blue_score, None
    )

    # 2) DeltaCurr Addition: last addition in bs=18 (33 adds -> 3 add pages + 1 rem page = 4 pages)
    dc_add_key = curr_chunks[2].hashed_adds[-1][0]
    dc_add_entry = all_entries[dc_add_key]
    dc_add_proof = generate_delta_event_proof(state, 1, dc_add_key, 1, all_entries)
    assert verify_delta_event_proof(state.utxo_commitment, 18, epoch_width, dc_add_key, dc_add_proof) == (
        1, 1, curr_chunks[2].block_hash, curr_chunks[2].blue_score, dc_add_entry
    )

    # 3) DeltaPrev Removal: bs=11
    dp_rem_key = prev_chunks[0].removals[0]
    dp_rem_proof = generate_delta_event_proof(state, 0, dp_rem_key, 0)
    assert verify_delta_event_proof(state.utxo_commitment, 18, epoch_width, dp_rem_key, dp_rem_proof) == (
        0, 0, prev_chunks[0].block_hash, prev_chunks[0].blue_score, None
    )

    # 4) DeltaPrev Addition: last addition in bs=15 (18 rems = 2 pages + 33 adds = 3 pages -> 5 pages: odd promotion!)
    dp_add_key = prev_chunks[2].hashed_adds[-1][0]
    dp_add_entry = all_entries[dp_add_key]
    dp_add_proof = generate_delta_event_proof(state, 0, dp_add_key, 1, all_entries)
    assert verify_delta_event_proof(state.utxo_commitment, 18, epoch_width, dp_add_key, dp_add_proof) == (
        0, 1, prev_chunks[2].block_hash, prev_chunks[2].blue_score, dp_add_entry
    )

    empty_bh = hashlib.blake2b(b"empty-v2.4", digest_size=32).digest()
    empty_state = EPMTState.from_genesis(
        {},
        empty_bh,
        blue_score=0,
        epoch_width=epoch_width,
        ghostdag_k=ghostdag_k,
        finality_depth=KASPA_FINALITY_DEPTH_10BPS,
    )
    empty_proof = generate_proof(empty_state, absent_inline_k, {})
    empty_batch_proof = generate_batch_proof(empty_state, [absent_inline_k, absent_hashed_k], {})
    assert verify_batch_proof(
        empty_state.utxo_commitment, 0, epoch_width, [absent_inline_k, absent_hashed_k], empty_batch_proof
    )[0] == [None, None]

    payload = {
        "spec_version": "2.4",
        "epoch_width": epoch_width,
        "ghostdag_k": ghostdag_k,
        "finality_depth": KASPA_FINALITY_DEPTH_10BPS,
        "t_empty": T_EMPTY.hex(),
        "d_empty": D_EMPTY.hex(),
        "genesis_block_hash": genesis_bh.hex(),
        "genesis_blue_score": 0,
        "genesis_utxos": [[k.hex(), e.hex()] for k, e in sorted(genesis.items())],
        "genesis_commitment": EPMTState.from_genesis(
            genesis, genesis_bh, 0, epoch_width, ghostdag_k, KASPA_FINALITY_DEPTH_10BPS
        ).utxo_commitment.hex(),
        "empty_block_hash": empty_bh.hex(),
        "empty_commitment": empty_state.utxo_commitment.hex(),
        "blocks": blocks_vec,
        "proof_header_blue_score": 18,
        "proof_header_commitment": state.utxo_commitment.hex(),
        "proof_base_block_hash": state.base_block_hash.hex(),
        "proof_base_blue_score": state.base_blue_score,
        "member_inline_key": k_inline_88.hex(),
        "member_inline_entry": e_inline_88.hex(),
        "member_inline_proof": mem_inline_proof.hex(),
        "member_hashed_key": k_hashed_89.hex(),
        "member_hashed_entry": e_hashed_89.hex(),
        "member_hashed_proof": mem_hashed_proof.hex(),
        "absent_inline_key": absent_inline_k.hex(),
        "absent_inline_proof": abs_inline_proof.hex(),
        "absent_hashed_key": absent_hashed_k.hex(),
        "absent_hashed_proof": abs_hashed_proof.hex(),
        "empty_proof": empty_proof.hex(),
        "batch_keys": [k.hex() for k in batch_keys],
        "batch_expected_entries": [
            base_utxos[k].hex() if k in base_utxos else None for k in batch_keys
        ],
        "batch_proof": batch_proof.hex(),
        "empty_batch_proof": empty_batch_proof.hex(),
        "delta_curr_rem_key": dc_rem_key.hex(),
        "delta_curr_rem_block_hash": curr_chunks[0].block_hash.hex(),
        "delta_curr_rem_blue_score": curr_chunks[0].blue_score,
        "delta_curr_rem_proof": dc_rem_proof.hex(),
        "delta_curr_add_key": dc_add_key.hex(),
        "delta_curr_add_entry": dc_add_entry.hex(),
        "delta_curr_add_block_hash": curr_chunks[2].block_hash.hex(),
        "delta_curr_add_blue_score": curr_chunks[2].blue_score,
        "delta_curr_add_proof": dc_add_proof.hex(),
        "delta_prev_rem_key": dp_rem_key.hex(),
        "delta_prev_rem_block_hash": prev_chunks[0].block_hash.hex(),
        "delta_prev_rem_blue_score": prev_chunks[0].blue_score,
        "delta_prev_rem_proof": dp_rem_proof.hex(),
        "delta_prev_add_key": dp_add_key.hex(),
        "delta_prev_add_entry": dp_add_entry.hex(),
        "delta_prev_add_block_hash": prev_chunks[2].block_hash.hex(),
        "delta_prev_add_blue_score": prev_chunks[2].blue_score,
        "delta_prev_add_proof": dp_add_proof.hex(),
    }
    return payload


def export_test_vectors(out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(test_vector_payload(), f, indent=2)


def lag_vector_payload() -> Dict[str, Any]:
    """
    One-block lag vectors (Spec Section 8.5, Annex A): for each block of the Annex A chain, the
    commitment and epoch opening it carries (its selected parent's post-state, the genesis state
    for the first block), the parent's blue score and epoch, and the light-client candidates from
    `carried_parent_blue_scores`. Exactly one candidate has the parent's epoch.
    """
    v = test_vector_payload()
    epoch_width, ghostdag_k = v["epoch_width"], v["ghostdag_k"]
    genesis = {bytes.fromhex(k): bytes.fromhex(e) for k, e in v["genesis_utxos"]}
    genesis_state = EPMTState.from_genesis(
        genesis,
        bytes.fromhex(v["genesis_block_hash"]),
        blue_score=v["genesis_blue_score"],
        epoch_width=epoch_width,
        ghostdag_k=ghostdag_k,
        finality_depth=v["finality_depth"],
    )
    assert genesis_state.utxo_commitment.hex() == v["genesis_commitment"]
    parent = {
        "block_hash": v["genesis_block_hash"],
        "blue_score": v["genesis_blue_score"],
        "utxo_commitment": v["genesis_commitment"],
        "epoch_opening": genesis_state.epoch_opening().hex(),
    }
    carriers = []
    for i, b in enumerate(v["blocks"]):
        candidates = carried_parent_blue_scores(b["blue_score"], ghostdag_k, epoch_width)
        parent_epoch = parent["blue_score"] // epoch_width
        assert [c // epoch_width for c in candidates].count(parent_epoch) == 1
        carriers.append(
            {
                "carrier_index": i,
                "carrier_block_hash": b["block_hash"],
                "carrier_blue_score": b["blue_score"],
                "parent_block_hash": parent["block_hash"],
                "parent_blue_score": parent["blue_score"],
                "parent_epoch_id": parent_epoch,
                "candidate_parent_blue_scores": candidates,
                "carried_utxo_commitment": parent["utxo_commitment"],
                "carried_epoch_opening": parent["epoch_opening"],
            }
        )
        parent = {
            "block_hash": b["block_hash"],
            "blue_score": b["blue_score"],
            "utxo_commitment": b["expected_utxo_commitment"],
            "epoch_opening": b["expected_epoch_opening"],
        }
    return {
        "spec_version": v["spec_version"],
        "source": "epmt_vectors.json",
        "epoch_width": epoch_width,
        "ghostdag_k": ghostdag_k,
        "carriers": carriers,
    }


def export_lag_vectors(out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(lag_vector_payload(), f, indent=2)


# Two-segment schedule vector chain: k = 2, segments (0, 0, 5) and (20, 4, 8). Blue-score steps
# are 1 to 3 (<= k + 1) and the chain crosses the boundary from 19 to 21, so no block sits on 20.
SCHEDULE_VECTOR_PARAMS = (SegmentParams(0, 5, 2, 40), SegmentParams(20, 8, 2, 40))
SCHEDULE_VECTOR_BLUE_SCORES = (
    1, 2, 4, 5, 7, 9, 10, 13, 15, 16, 18, 19, 21, 22, 24, 26, 28, 29, 31, 34, 36, 37,
)
SCHEDULE_VECTOR_SCALAR_WIDTHS = (5, 8)


def _scalar_widths_accepting(verify, *args) -> List[int]:
    """Scalar widths under which `verify(header, header_bs, width, *rest)` still accepts."""
    out = []
    for w in SCHEDULE_VECTOR_SCALAR_WIDTHS:
        try:
            verify(args[0], args[1], w, *args[2:])
            out.append(w)
        except ValueError:
            pass
    return out


def schedule_vector_payload() -> Dict:
    """Deterministic cross-language vectors for a two-segment epoch schedule."""
    import random

    rng = random.Random(20261207)
    schedule = EpochSchedule.new(SCHEDULE_VECTOR_PARAMS)
    assert schedule.triples() == [[0, 0, 5], [20, 4, 8]]

    def rand_utxo(daa: int, script_len: int = 34) -> Tuple[bytes, bytes]:
        key = make_key(rng.randbytes(32), rng.randint(0, 3))
        return key, encode_entry(rng.randint(1, 10**12), daa, False, 0, rng.randbytes(script_len))

    genesis_bh = hashlib.blake2b(b"genesis-sched-v2.4", digest_size=32).digest()
    genesis: Dict[bytes, bytes] = dict(
        rand_utxo(0, 96 if i % 4 == 0 else 34) for i in range(24)
    )
    state = EPMTState.from_genesis_with_schedule(genesis, genesis_bh, 0, SCHEDULE_VECTOR_PARAMS)
    genesis_commitment = state.utxo_commitment
    live = dict(genesis)
    all_entries: Dict[bytes, bytes] = dict(genesis)
    snapshots: Dict[int, Dict[bytes, bytes]] = {0: dict(live)}
    states: Dict[int, EPMTState] = {}
    blocks_vec = []
    for bs in SCHEDULE_VECTOR_BLUE_SCORES:
        bh = hashlib.blake2b(f"sched-blk-{bs}".encode(), digest_size=32).digest()
        rems = sorted(rng.sample(sorted(live), 2))
        adds = [rand_utxo(bs, 96 if i == 0 else 34) for i in range(3)]
        state = state.advance_block(bh, bs, rems, adds)
        assert state.epoch_id == schedule.epoch_id(bs)
        for k in rems:
            del live[k]
        for k, e in adds:
            live[k] = e
            all_entries[k] = e
        snapshots[bs] = dict(live)
        states[bs] = state
        root_h, bc, bb = root_triple(state.base_tree)
        blocks_vec.append(
            {
                "block_hash": bh.hex(),
                "blue_score": bs,
                "removals": [k.hex() for k in rems],
                "additions": [[k.hex(), e.hex()] for k, e in adds],
                "expected_epoch_id": state.epoch_id,
                "expected_base_root": root_h.hex(),
                "expected_base_count": bc,
                "expected_base_bytes": bb,
                "expected_base_block_hash": state.base_block_hash.hex(),
                "expected_base_blue_score": state.base_blue_score,
                "expected_delta_prev_tail": state.delta_prev_tail.hex(),
                "expected_delta_curr_tail": state.delta_curr_tail.hex(),
                "expected_utxo_commitment": state.utxo_commitment.hex(),
                "expected_epoch_opening": state.epoch_opening().hex(),
            }
        )

    def header_vector(hbs: int, delta_specs: Sequence[Tuple[str, int, int, int]]) -> Dict:
        st = states[hbs]
        hdr = st.utxo_commitment
        base_utxos = snapshots[st.base_blue_score]
        ordered = sorted(base_utxos)
        absent_keys = [make_key(b"\xee" * 32, 7), make_key(b"\x01" * 32, 1)]
        assert not any(k in base_utxos for k in absent_keys)
        base_vecs = []
        for k in (ordered[len(ordered) // 2], absent_keys[0]):
            p = generate_proof(st, k, base_utxos)
            res = verify_proof(hdr, hbs, schedule, k, p)
            assert res == (k in base_utxos, base_utxos.get(k), st.base_block_hash, st.base_blue_score)
            base_vecs.append(
                {
                    "key": k.hex(),
                    "expected_entry": base_utxos[k].hex() if k in base_utxos else None,
                    "proof": p.hex(),
                    "scalar_widths_accepting": _scalar_widths_accepting(verify_proof, hdr, hbs, k, p),
                }
            )
        batch_keys = sorted([ordered[0], ordered[-1], absent_keys[0], absent_keys[1]])
        bp = generate_batch_proof(st, batch_keys, base_utxos)
        b_out = verify_batch_proof(hdr, hbs, schedule, batch_keys, bp)
        assert b_out == ([base_utxos.get(k) for k in batch_keys], st.base_block_hash, st.base_blue_score)
        delta_vecs = []
        for label, slot, kind, block_bs in delta_specs:
            chunks = collect_delta_chunks(st.delta_curr_log if slot == 1 else st.delta_prev_log)
            ch = [c for c in chunks if c.blue_score == block_bs][0]
            k = ch.removals[-1] if kind == 0 else ch.hashed_adds[-1][0]
            p = generate_delta_event_proof(st, slot, k, kind, all_entries)
            entry = all_entries[k] if kind == 1 else None
            assert verify_delta_event_proof(hdr, hbs, schedule, k, p) == (
                slot, kind, ch.block_hash, ch.blue_score, entry
            )
            delta_vecs.append(
                {
                    "label": label,
                    "slot": "delta_curr" if slot == 1 else "delta_prev",
                    "kind": "addition" if kind == 1 else "removal",
                    "key": k.hex(),
                    "entry": entry.hex() if entry is not None else None,
                    "block_hash": ch.block_hash.hex(),
                    "block_blue_score": ch.blue_score,
                    "proof": p.hex(),
                    "scalar_widths_accepting": _scalar_widths_accepting(
                        verify_delta_event_proof, hdr, hbs, k, p
                    ),
                }
            )
        return {
            "header_blue_score": hbs,
            "header_epoch_id": schedule.epoch_id(hbs),
            "header_commitment": hdr.hex(),
            "base_block_hash": st.base_block_hash.hex(),
            "base_blue_score": st.base_blue_score,
            "base_proofs": base_vecs,
            "batch_keys": [k.hex() for k in batch_keys],
            "batch_expected_entries": [
                base_utxos[k].hex() if k in base_utxos else None for k in batch_keys
            ],
            "batch_proof": bp.hex(),
            "batch_scalar_widths_accepting": _scalar_widths_accepting(
                verify_batch_proof, hdr, hbs, batch_keys, bp
            ),
            "delta_proofs": delta_vecs,
        }

    # Header 19: epoch 3, width 5 (before the boundary). Header 26: epoch 4, width 8; its
    # DeltaPrev holds blocks 16, 18, 19 (width-5 epoch 3) and the crossing block 21.
    h0 = header_vector(19, [("delta_curr_rem", 1, 0, 18)])
    h1 = header_vector(
        26,
        [
            ("delta_curr_add", 1, 1, 24),
            ("delta_prev_cross_add", 0, 1, 19),
            ("delta_prev_cross_rem", 0, 0, 16),
        ],
    )
    # Before the boundary the schedule agrees with the scalar width 5; after it, neither scalar
    # width reproduces the header epoch, and the cross-width DeltaPrev proofs need the schedule.
    # (A DeltaCurr proof carries the epoch anchor itself, so a scalar width only range-checks it.)
    assert h0["base_proofs"][0]["scalar_widths_accepting"] == [5]
    assert h1["batch_scalar_widths_accepting"] == []
    for p in h1["base_proofs"]:
        assert p["scalar_widths_accepting"] == []
    for p in h1["delta_proofs"]:
        if p["slot"] == "delta_prev":
            assert p["scalar_widths_accepting"] == []
    assert h1["delta_proofs"][1]["block_blue_score"] == 19

    return {
        "spec_version": "2.4",
        "segment_params": [
            {
                "start_blue_score": p.start_blue_score,
                "epoch_width": p.epoch_width,
                "ghostdag_k": p.ghostdag_k,
                "finality_depth": p.finality_depth,
            }
            for p in SCHEDULE_VECTOR_PARAMS
        ],
        "schedule": schedule.triples(),
        "scalar_widths_checked": list(SCHEDULE_VECTOR_SCALAR_WIDTHS),
        "genesis_block_hash": genesis_bh.hex(),
        "genesis_blue_score": 0,
        "genesis_utxos": [[k.hex(), e.hex()] for k, e in sorted(genesis.items())],
        "genesis_commitment": genesis_commitment.hex(),
        "blocks": blocks_vec,
        "headers": [h0, h1],
    }


def export_schedule_vectors(out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(schedule_vector_payload(), f, indent=2)


def _run_self_tests() -> None:
    import random

    rng = random.Random(20261206)

    # 1. Per-epoch MMR accumulator across 1..=35 leaves & inclusion proofs
    mmr = MmrState()
    leaf_hashes: List[bytes] = []
    for i in range(35):
        bh = hashlib.blake2b(f"mmr-b-{i}".encode(), digest_size=32).digest()
        dr = hashlib.blake2b(f"mmr-d-{i}".encode(), digest_size=48).digest()
        mmr = mmr.append(bh, i + 1, dr, _NULL_METER, "none")
        lh = hash_mmr_leaf(i, bh, i + 1, dr, _NULL_METER, "none")
        leaf_hashes.append(lh)
        for q in (0, i // 2, i):
            sibs, others = build_mmr_inclusion_proof(leaf_hashes, q)
            pslot, _, _, lidx = mmr_peak_location(i + 1, q)
            cur = leaf_hashes[q]
            for lvl, s in enumerate(sibs):
                cur = (
                    hash_mmr_node(lvl + 1, cur, s, _NULL_METER, "none")
                    if (lidx & 1) == 0
                    else hash_mmr_node(lvl + 1, s, cur, _NULL_METER, "none")
                )
                lidx >>= 1
            rebuilt_root = hash_mmr_root(
                i + 1, others[:pslot] + [cur] + others[pslot:], _NULL_METER, "none"
            )
            assert rebuilt_root == mmr.root

    # 2. Rate-derived E = 100 * BPS (1..=32 BPS defined; 100 BPS projection)
    #    & single-pass leaf hashing compression boundary (88 B = 1 comp, 89 B = 2 comp)
    for bps in list(range(1, 33)) + [100]:
        assert finality_depth_for_bps(bps) // epoch_width_for_bps(bps) == 432
        assert finality_depth_for_bps(bps) % epoch_width_for_bps(bps) == 0
    k_b = make_key(b"\x11" * 32, 0)
    e88 = encode_entry(1, 1, False, 0, b"\x55" * 68)
    e89 = encode_entry(1, 1, False, 0, b"\x55" * 69)
    assert len(e88) == INLINE_LEAF_MAX_LEN and len(e89) == INLINE_LEAF_MAX_LEN + 1
    m88, m89 = Meter(), Meter()
    compute_leaf_hash(k_b, e88, m88, "crit")
    compute_leaf_hash(k_b, e89, m89, "crit")
    assert m88.crit_comp == 1 and m89.crit_comp == 2

    # 3. End-to-end sub-epoch DeltaEventProof over 12 blocks in an open epoch
    def rand_utxo(daa: int) -> Tuple[bytes, bytes]:
        return make_key(rng.randbytes(32), 0), encode_entry(
            rng.randint(1, 10**11), daa, False, 0, rng.randbytes(34)
        )

    live_12 = dict(rand_utxo(0) for _ in range(50))
    all_e_12 = dict(live_12)
    gen_bh_12 = hashlib.blake2b(b"gen-v23-restored", digest_size=32).digest()
    st_12 = EPMTState.from_genesis(
        live_12, gen_bh_12, 0, epoch_width=20, ghostdag_k=4, finality_depth=KASPA_FINALITY_DEPTH_10BPS
    )
    spent_keys = []
    added_keys = []
    for bs in range(1, 13):
        bh = hashlib.blake2b(f"s-{bs}".encode(), digest_size=32).digest()
        rk = sorted(live_12.keys())[0]
        ak, ae = rand_utxo(bs)
        st_12 = st_12.advance_block(bh, bs, [rk], [(ak, ae)])
        del live_12[rk]
        live_12[ak] = ae
        all_e_12[ak] = ae
        spent_keys.append((rk, bh, bs))
        added_keys.append((ak, ae, bh, bs))

    for rk, bh, bs in (spent_keys[0], spent_keys[5], spent_keys[-1]):
        p = generate_delta_event_proof(st_12, 1, rk, 0)
        assert verify_delta_event_proof(st_12.utxo_commitment, 12, 20, rk, p) == (1, 0, bh, bs, None)
    for ak, ae, bh, bs in (added_keys[0], added_keys[5], added_keys[-1]):
        p = generate_delta_event_proof(st_12, 1, ak, 1, all_e_12)
        assert verify_delta_event_proof(st_12.utxo_commitment, 12, 20, ak, p) == (1, 1, bh, bs, ae)

    # 4. Diff Merkle tree & inclusion proofs across ALL page counts 1..=37 (odd + even)
    for n_pages in range(1, 38):
        phs = [
            hashlib.blake2b(f"p-{n_pages}-{i}".encode(), digest_size=48).digest()
            for i in range(n_pages)
        ]
        root = diff_merkle_root(phs, _NULL_METER, "none")
        for idx in (0, n_pages // 2, n_pages - 1):
            sibs = build_diff_merkle_proof(phs, idx)
            cur = phs[idx]
            i_cur, m_cur, lvl = idx, n_pages, 1
            it = iter(sibs)
            while m_cur > 1:
                if not ((i_cur & 1) == 0 and i_cur + 1 == m_cur):
                    s = next(it)
                    cur = (
                        hash_diff_node(lvl, cur, s, _NULL_METER, "none")
                        if (i_cur & 1) == 0
                        else hash_diff_node(lvl, s, cur, _NULL_METER, "none")
                    )
                i_cur >>= 1
                m_cur = (m_cur + 1) >> 1
                lvl += 1
            assert cur == root

    # 5. Measure 10,000-mutation burst block DeltaEventProof size (5,000 rems + 5,000 adds)
    rng_burst = random.Random(20261206)

    def rand_burst_utxo(daa: int) -> Tuple[bytes, bytes]:
        return make_key(rng_burst.randbytes(32), 0), encode_entry(
            rng_burst.randint(1, 10**11), daa, False, 0, rng_burst.randbytes(34)
        )

    burst_init = dict(rand_burst_utxo(0) for _ in range(5_000))
    gen_bh = hashlib.blake2b(b"burst-gen", digest_size=32).digest()
    st_burst = EPMTState.from_genesis(
        burst_init, gen_bh, 0, epoch_width=1_000, ghostdag_k=124, finality_depth=KASPA_FINALITY_DEPTH_10BPS
    )
    burst_rems = list(burst_init.keys())
    burst_adds = [rand_burst_utxo(1) for _ in range(5_000)]
    burst_lookup = dict(burst_adds)
    st_burst = st_burst.advance_block(
        hashlib.blake2b(b"burst-1", digest_size=32).digest(), 1, burst_rems, burst_adds
    )
    p_rem_burst = generate_delta_event_proof(st_burst, 1, burst_rems[2500], 0)
    p_add_burst = generate_delta_event_proof(st_burst, 1, burst_adds[2500][0], 1, burst_lookup)
    assert verify_delta_event_proof(st_burst.utxo_commitment, 1, 1_000, burst_rems[2500], p_rem_burst)[1] == 0
    assert verify_delta_event_proof(st_burst.utxo_commitment, 1, 1_000, burst_adds[2500][0], p_add_burst)[4] == burst_adds[2500][1]

    # 6. Measure 50-key BatchProof compression vs 50 single-key proofs on 5,000-coin tree
    base_state = EPMTState.from_genesis(
        burst_init, gen_bh, 0, epoch_width=1_000, ghostdag_k=124, finality_depth=KASPA_FINALITY_DEPTH_10BPS
    )
    sample_50 = sorted(
        rng_burst.sample(list(burst_init.keys()), 25)
        + [make_key(rng_burst.randbytes(32), 0) for _ in range(25)]
    )
    single_total = sum(len(generate_proof(base_state, k, burst_init)) for k in sample_50)
    batch_50 = generate_batch_proof(base_state, sample_50, burst_init)
    outs, _, _ = verify_batch_proof(base_state.utxo_commitment, 0, 1_000, sample_50, batch_50)
    for k, o in zip(sample_50, outs):
        assert o == burst_init.get(k)

    # 7. Verify IncrementalHybridPMT cold reopen_from_pages, rewind_to_before & snapshot_sync parity
    hyb = IncrementalHybridPMT(pin_depth=8)
    ops = sorted(
        [
            FoldOp(k, True, len(e), compute_leaf_hash(k, e, _NULL_METER, "none"))
            for k, e in burst_init.items()
        ],
        key=lambda o: o.key,
    )
    t_live = hyb.apply_ops(0, ops, _NULL_METER, "none", record_undo=False)
    hyb_reopened = IncrementalHybridPMT.reopen_from_pages(8, hyb.pages)
    assert root_triple(hyb_reopened.top_tree) == t_live

    ep1_rem = burst_rems[0]
    ep1_add_k, ep1_add_e = rand_burst_utxo(2)
    ep1_ops = sorted(
        [
            FoldOp(ep1_rem, False),
            FoldOp(ep1_add_k, True, len(ep1_add_e), compute_leaf_hash(ep1_add_k, ep1_add_e, _NULL_METER, "none")),
        ],
        key=lambda o: o.key,
    )
    t_ep1 = hyb.apply_ops(1, ep1_ops, _NULL_METER, "none", record_undo=True)
    assert t_ep1 != t_live
    assert hyb.rewind_to_before(1) == t_live

    snap_stats = snapshot_sync(
        base_state.utxo_commitment,
        0,
        1_000,
        [HonestSnapshotPeer(base_state, burst_init)],
        count_cap=64,
        byte_cap=65_536,
        expand_levels=4,
        expected_base_block_hash=gen_bh,
    )
    assert snap_stats.recovered == burst_init
    _snapshot_sync_self_test()

    # 8. Consensus epoch schedule: single(E) == b // E, constructor rejections, and the
    #    two-segment vector chain (schedule accepts cross-width proofs, scalar widths reject).
    for e_w in (1, 5, 8, 1_000):
        sch = EpochSchedule.single(e_w)
        for b in (0, 1, e_w - 1, e_w, 7 * e_w + 3, 10**12 + 17):
            assert sch.epoch_id(b) == b // e_w
    two = EpochSchedule.new(SCHEDULE_VECTOR_PARAMS)
    assert [two.epoch_id(b) for b in (0, 4, 5, 19, 20, 27, 28, 36)] == [0, 0, 1, 3, 4, 4, 5, 6]
    assert EpochSchedule.from_segments(two.segments).triples() == two.triples()
    bad_params = [
        ([], "no segments"),
        ([SegmentParams(1, 5, 2, 40)], "segment 0 must start"),
        ([SegmentParams(0, 3, 2, 40)], "must be > ghostdag_k + 1"),
        ([SegmentParams(0, 5, 2, 42)], "does not divide"),
        ([SegmentParams(0, 5, 2, 0)], "does not divide"),
        ([SegmentParams(0, 5, 2, 40), SegmentParams(0, 8, 2, 40)], "strictly increasing"),
        ([SegmentParams(0, 5, 2, 40), SegmentParams(22, 8, 2, 40)], "not aligned"),
        ([SegmentParams(0, 5, 2, 40), SegmentParams(20, 8, 7, 40)], "must be > ghostdag_k + 1"),
        ([SegmentParams(0, 8, 6, 40), SegmentParams(24, 5, 2, 40)], "previous ghostdag_k"),
        ([SegmentParams(0, 5, 2, 40), SegmentParams(20, 8, 6, 40)], "previous epoch_width 5"),
    ]
    bad_segments = [
        ([EpochSegment(0, 0, 0)], "epoch_width is 0"),
        ([EpochSegment(0, 1, 5)], "segment 0 must start"),
        ([EpochSegment(0, 0, 5), EpochSegment(20, 3, 8)], "!= derived 4"),
        ([EpochSegment(0, 0, 5), EpochSegment(21, 4, 8)], "not aligned"),
        ([EpochSegment(0, 0, 5), EpochSegment(20, 4, 0)], "epoch_width is 0"),
    ]
    for ctor, cases in ((EpochSchedule.new, bad_params), (EpochSchedule.from_segments, bad_segments)):
        for arg, why in cases:
            try:
                ctor(arg)
            except ScheduleError as e:
                assert why in str(e), (arg, str(e))
                continue
            raise AssertionError(f"schedule accepted: {arg}")
    sched_payload = schedule_vector_payload()
    assert len(sched_payload["blocks"]) == len(SCHEDULE_VECTOR_BLUE_SCORES)

    # 9. One-block lag: a post-state commitment covers the block's own hash
    #    through its MMR leaf, so block B carries C(S(SP(B))), and a verifier takes the epoch from
    #    the selected parent's blue score. Mirrors crates/kaspa-epmt/tests/lag_and_cap.rs.
    def _lag_entry(v: int) -> bytes:
        return encode_entry(v, 1, False, 0, b"\x51" * 20)

    lag_g = EPMTState.from_genesis({make_key(b"\x01" * 32, 0): _lag_entry(10)}, b"\x00" * 32, 0, 5, 3, 432_000)
    lag_adds = [(make_key(b"\x02" * 32, 0), _lag_entry(20))]
    assert (
        lag_g.advance_block(b"\xaa" * 32, 1, [], lag_adds).utxo_commitment
        != lag_g.advance_block(b"\xbb" * 32, 1, [], lag_adds).utxo_commitment
    )
    assert (
        lag_g.advance_block(b"\xaa" * 32, 1, [], []).utxo_commitment
        == lag_g.advance_block(b"\xbb" * 32, 1, [], []).utxo_commitment
    )
    lag_genesis = {make_key(b"\x03" * 32, i): _lag_entry(100 + i) for i in range(8)}
    lag_probe = make_key(b"\x03" * 32, 2)
    lag_parent = EPMTState.from_genesis(lag_genesis, b"\x00" * 32, 0, 5, 3, 432_000)
    lag_boundaries = 0
    for i, bs in enumerate([1, 2, 4, 5, 6, 9, 10, 11, 13, 15, 16]):
        if bs // 5 != lag_parent.last_blue_score // 5 and lag_parent.base_block_hash == b"\x00" * 32:
            carried, parent_bs = lag_parent.utxo_commitment, lag_parent.last_blue_score
            lag_proof = generate_proof(lag_parent, lag_probe, lag_genesis)
            ok = verify_proof(carried, parent_bs, 5, lag_probe, lag_proof)
            assert ok[0] and ok[1] == lag_genesis[lag_probe]
            try:
                verify_proof(carried, bs, 5, lag_probe, lag_proof)
            except ValueError:
                pass
            else:
                raise AssertionError("own blue score verified a lagged root")
        if bs // 5 != lag_parent.last_blue_score // 5:
            lag_boundaries += 1
        h = bs.to_bytes(8, "little") + b"\x40" * 24
        lag_parent = lag_parent.advance_block(h, bs, [], [(make_key(b"\x04" * 32, i), _lag_entry(bs))])
    assert lag_boundaries == 3

    # 10. Light-client rule (Spec Section 8.5): with only the carrying block's blue score, try
    #     carried_parent_blue_scores; exactly one candidate verifies. Mirrors the Rust tests in
    #     crates/kaspa-epmt-verify/tests/vectors_verify.rs.
    lc_parent = EPMTState.from_genesis(lag_genesis, b"\x00" * 32, 0, 5, 3, 432_000)
    lc_two = 0
    for i, bs in enumerate([1, 2, 4, 5, 6, 9, 10, 11, 13, 15, 16]):
        cands = carried_parent_blue_scores(bs, 3, 5)
        lc_two += len(cands) == 2
        lc_proof = generate_proof(lc_parent, lag_probe, lag_genesis)
        lc_ok = []
        for c in cands:
            try:
                verify_proof(lc_parent.utxo_commitment, c, 5, lag_probe, lc_proof)
                lc_ok.append(c)
            except ValueError:
                pass
        assert len(lc_ok) == 1 and lc_ok[0] // 5 == lc_parent.last_blue_score // 5, (bs, cands)
        h = bs.to_bytes(8, "little") + b"\x40" * 24
        lc_parent = lc_parent.advance_block(h, bs, [], [(make_key(b"\x04" * 32, i), _lag_entry(bs))])
    assert lc_two == 4
    lc_sched = EpochSchedule.from_segments([EpochSegment(0, 0, 5), EpochSegment(10, 2, 8)])
    assert [carried_parent_blue_scores(b, 3, lc_sched) for b in (10, 11, 14, 19)] == [[9], [10, 9], [13], [18, 17]]
    assert carried_parent_blue_scores(1, 3, 5) == [0]
    assert carried_parent_blue_scores(2_000_000_000, 999_999_998, 1_000_000_000) == [1_999_999_999]
    assert carried_parent_blue_scores(2_000_000_001, 500_000_000, 1_000_000_000) == [2_000_000_000, 1_999_999_999]
    for bad in ((0, 3, 5), (7, 3, 0), (12, 10, 5)):
        try:
            carried_parent_blue_scores(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"carried_parent_blue_scores{bad} must raise")
    lag_vec = lag_vector_payload()
    assert sum(len(c["candidate_parent_blue_scores"]) == 2 for c in lag_vec["carriers"]) == 6

    # Batch proof parser resources: a crafted proof that routes every key of one transaction
    # through 276 levels must not cost keys x depth memory, and a 288-level proof must not
    # need deep recursion.
    def _chain_batch_proof(ks: List[bytes], chain: int) -> bytes:
        stub = b"\x03" + pack_u48(1) + pack_u48(0) + b"\x5a" * 48
        out = bytearray(148) + b"\x01"
        stubs_after = 0
        for d in range(chain):
            out += b"\x00" + struct.pack("<H", d)
            if get_bit(ks[0], d) == 0:
                stubs_after += 1
            else:
                out += stub

        def sub(part: List[bytes], from_d: int) -> None:
            nonlocal out
            if len(part) == 1:
                ent = encode_entry(1, 0, False, 0, b"")
                out += b"\x01" + struct.pack("<II", 0, len(ent)) + ent
                return
            d = next(d for d in range(from_d, 288) if get_bit(part[0], d) != get_bit(part[-1], d))
            split = next(i for i, k in enumerate(part) if get_bit(k, d) == 1)
            out += b"\x00" + struct.pack("<H", d)
            sub(part[:split], d + 1)
            sub(part[split:], d + 1)

        sub(ks, chain)
        out += stub * stubs_after
        return bytes(out)

    import sys
    import tracemalloc

    tx_keys = [make_key(b"\xa7" * 32, i) for i in range(4096)]
    crafted = _chain_batch_proof(tx_keys, 276)
    tracemalloc.start()
    try:
        verify_batch_proof(b"\x00" * 32, 1_000, 1_000, tx_keys, crafted)
    except ValueError as e:
        assert "totals mismatch" in str(e), e
    else:
        raise AssertionError("crafted batch proof must be rejected")
    _, crafted_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert crafted_peak < 2 << 20, crafted_peak
    deep = _chain_batch_proof(tx_keys[:2], 287)
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(100)
    try:
        verify_batch_proof(b"\x00" * 32, 1_000, 1_000, tx_keys[:2], deep)
    except ValueError as e:
        assert "totals mismatch" in str(e), e
    else:
        raise AssertionError("deep batch proof must be rejected")
    finally:
        sys.setrecursionlimit(old_limit)

    # Entry validity (Section 4.2) on every commit and proof path, MAX_DIFF_PAGES on block
    # intake, epoch regression, and a required ghostdag_k.
    import dataclasses

    nm = _NULL_METER
    ok_entry = encode_entry(5, 1, False, 0, b"\x51" * 34)
    bad_version = b"\x02" + ok_entry[1:]
    bad_flags = ok_entry[:1] + b"\x80" + ok_entry[2:]
    short_cov = encode_entry(5, 1, False, 0, b"\x51" * 31)
    short_cov = short_cov[:1] + b"\x02" + short_cov[2:]
    bad_entries = [b"", b"\xff\xff", ok_entry[:19], bad_version, bad_flags, short_cov]
    validate_entry(ok_entry)
    validate_entry(encode_entry(5, 1, True, 0, b"", covenant_id=b"\x77" * 32))
    ev_key = make_key(b"\x11" * 32, 3)
    ev_e, ev_pbs = 10, 25

    def _base_hdr(h: bytes, c: int, b: int) -> Tuple[bytes, bytes]:
        bbh, bbs, prev_t, curr_t = b"\x22" * 32, 20, b"\x33" * 48, b"\x44" * 48
        base_id = compute_base_id_from_triple(h, c, b, nm, "none")
        anchor = compute_epoch_anchor(ev_pbs // ev_e, bbh, bbs, base_id, prev_t, nm, "none")
        hdr = pack_u48(c) + pack_u48(b) + bbh + struct.pack("<Q", bbs) + prev_t + curr_t
        return hdr, compute_header_commitment(anchor, curr_t, nm, "none")

    def _ev_proofs(ent: bytes) -> List[Tuple[str, bytes, bytes]]:
        lh = compute_leaf_hash(ev_key, ent, nm, "none")
        hdr, commit = _base_hdr(lh, 1, len(ent))
        single = hdr + b"\x01" + struct.pack("<I", len(ent)) + ent + struct.pack("<H", 0)
        batch = hdr + b"\x01\x01" + struct.pack("<II", 0, len(ent)) + ent
        page = encode_add_page([(ev_key, len(ent), lh)])
        droot = nm.h48(TAG_DROOT, struct.pack("<II", 0, 1) + nm.h48(TAG_DPAGE, page, "none"), "none")
        bh, bbs, anchor = b"\x66" * 32, ev_pbs - 1, b"\x55" * 48
        mmr_root = hash_mmr_root(1, [hash_mmr_leaf(0, bh, bbs, droot, nm, "none")], nm, "none")
        delta = (
            b"\x01" + anchor + struct.pack("<QQ", 1, 0) + bh + struct.pack("<Q", bbs) + b"\x01"
            + struct.pack("<III", 0, 1, 0) + b"\x00" + struct.pack("<I", len(page)) + page + ent
        )
        delta_commit = compute_header_commitment(anchor, mmr_root, nm, "none")
        return [("single", commit, single), ("batch", commit, batch), ("delta", delta_commit, delta)]

    def _ev_verify(kind: str, commit: bytes, proof: bytes) -> Optional[bytes]:
        if kind == "single":
            return verify_proof(commit, ev_pbs, ev_e, ev_key, proof)[1]
        if kind == "batch":
            return verify_batch_proof(commit, ev_pbs, ev_e, [ev_key], proof)[0][0]
        return verify_delta_event_proof(commit, ev_pbs, ev_e, ev_key, proof)[4]

    for kind, commit, proof in _ev_proofs(ok_entry):
        assert _ev_verify(kind, commit, proof) == ok_entry, kind
    ev_state = EPMTState.from_genesis(
        {make_key(b"\x10" * 32, 0): ok_entry}, b"\x07" * 32, 5, 10, 3, KASPA_FINALITY_DEPTH_10BPS
    )
    for bad in bad_entries:
        for fn in (decode_entry, validate_entry):
            try:
                fn(bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{fn.__name__} accepted {bad.hex()}")
        for kind, commit, proof in _ev_proofs(bad):
            try:
                _ev_verify(kind, commit, proof)
            except ValueError as e:
                assert "entry" in str(e) or "covenant" in str(e), (kind, e)
            else:
                raise AssertionError(f"{kind} proof returned invalid entry {bad.hex()}")
        try:
            ev_state.advance_block(
                b"\x08" * 32, 6, [], [(make_key(b"\x20" * 32, 0), ok_entry), (make_key(b"\x20" * 32, 1), bad)]
            )
        except ValueError as e:
            assert "entry" in str(e) or "covenant" in str(e), e
        else:
            raise AssertionError(f"block with invalid entry {bad.hex()} accepted")
    old_max_pages = MAX_DIFF_PAGES
    globals()["MAX_DIFF_PAGES"] = 2
    try:
        page_rems = [make_key(i.to_bytes(32, "big"), 0) for i in range(2 * PAGE_SIZE + 1)]
        assert hash_block_diff(page_rems[:-1], [], nm)[0] is not None
        try:
            hash_block_diff(page_rems, [], nm)
        except ValueError as e:
            assert "MAX_DIFF_PAGES" in str(e), e
        else:
            raise AssertionError("diff above MAX_DIFF_PAGES accepted")
    finally:
        globals()["MAX_DIFF_PAGES"] = old_max_pages
    regress = dataclasses.replace(
        ev_state, schedule=EpochSchedule([EpochSegment(0, 0, 5), EpochSegment(10, 0, 5)])
    )
    regress = regress.advance_block(b"\x08" * 32, 9, [], [])
    try:
        regress.advance_block(b"\x09" * 32, 10, [], [])
    except ValueError as e:
        assert "epoch regressed" in str(e), e
    else:
        raise AssertionError("epoch regression accepted")
    try:
        EPMTState.from_genesis({}, b"\x07" * 32, 0, 10)  # type: ignore[call-arg]
    except TypeError:
        pass
    else:
        raise AssertionError("from_genesis without ghostdag_k accepted")
    # finality_depth is a required parameter, as in Rust: nothing falls back to a default.
    try:
        EPMTState.from_genesis({}, b"\x07" * 32, 0, 10, 3)  # type: ignore[call-arg]
    except TypeError:
        pass
    else:
        raise AssertionError("from_genesis without finality_depth accepted")
    # Every initial-set entry must satisfy the Section 4.2 validity rules, as block entries do.
    good_g = encode_entry(1, 1, False, 0, b"\x51" * 34)
    bad_cov = bytearray(encode_entry(1, 1, False, 0, b"\x51" * 31))
    bad_cov[1] |= 0x02
    bad_rsv = bytearray(good_g)
    bad_rsv[1] |= 0x80
    bad_ver = bytearray(good_g)
    bad_ver[0] = 0x02
    for bad in (b"", b"\xff\xff", bytes(bad_ver), bytes(bad_rsv), bytes(bad_cov)):
        for ctor in (
            lambda g: EPMTState.from_genesis(g, b"\x07" * 32, 0, 10, 3, 4320),
            lambda g: build_pmt_from_dict(g),
        ):
            try:
                ctor({make_key(b"\x01" * 32, 0): good_g, make_key(b"\x02" * 32, 0): bad})
            except ValueError:
                pass
            else:
                raise AssertionError("genesis accepted an invalid entry")
    try:
        validate_epoch_width(10, 3)  # type: ignore[call-arg]
    except TypeError:
        pass
    else:
        raise AssertionError("validate_epoch_width without finality_depth accepted")

    saving_pct = (1.0 - len(batch_50) / single_total) * 100.0
    print(
        f"epmt.py v2.4 self-tests PASSED | MMR (1..35 leaves) + 88B/89B boundary + 12-blk DeltaProof OK | "
        f"Diff Merkle (1..37 pages) OK | 10k-mut burst DeltaProof: rem={len(p_rem_burst)} B, add={len(p_add_burst)} B | "
        f"50-key BatchProof: {len(batch_50)} B vs {single_total} B single (-{saving_pct:.1f}%) | "
        f"Hybrid reopen/rewind & snapshot_sync OK | Epoch schedule (2 segments, cross-width proofs) OK | "
        f"One-block lag OK | Light-client parent candidates OK"
    )


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--export-vectors":
        export_test_vectors(sys.argv[2])
        print(f"Exported v2.4 vectors to {sys.argv[2]}")
    elif len(sys.argv) == 3 and sys.argv[1] == "--export-schedule-vectors":
        export_schedule_vectors(sys.argv[2])
        print(f"Exported v2.4 epoch schedule vectors to {sys.argv[2]}")
    elif len(sys.argv) == 3 and sys.argv[1] == "--export-lag-vectors":
        export_lag_vectors(sys.argv[2])
        print(f"Exported v2.4 one-block lag vectors to {sys.argv[2]}")
    else:
        _run_self_tests()
