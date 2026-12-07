# E-PMT Specification Delta Note: v2.2 -> v2.3 -> v2.4

Status: Design note on the two consensus-encoding changes from Spec v2.2 to v2.3 and from v2.3 to v2.4.

Status of the figures:
- Measured (deterministic hash counts from the 1,000,000-coin RocksDB bench): critical-path compressions per change of 1.01 for v0.5, v0.6 and v0.7, and 1.10 for Spec v2.4 from v0.8 on, rechecked by the v0.9.9 gates.
- Computed from the encodings (BLAKE2b compresses 128-byte blocks, so an n-byte input costs ceil(n / 128) compressions): every compression count in sections 2 to 4. The per-block counts were rechecked by hand for page sizes 16, 32 and 64.
- Measured by the Python reference self-test: the 1,197 B and 2,083 B burst proofs at `PAGE_SIZE = 16`.
- Modelled: the burst proof sizes for page sizes other than 16.
- Not measured: any wall-clock cost.

## 1. Summary of Consensus Changes

Both v2.3 and v2.4 change the header commitment (`utxo_commitment`) and epoch opening semantics without changing the base Patricia-Merkle trie (`TAG_LEAF_IN`, `TAG_LEAF_H`, `TAG_REC`, `TAG_NODE`, `TAG_BASE`, `TAG_EMPTY`), the KIP-20 UTXO entry encoding, or the v3 hybrid page format (`PAGE_MAGIC = 0x4550`, `PAGE_VERSION = 3`).

| Spec Version | First Crate | Header Commitment Change | Primary Motivation | Critical-Path Cost (1,000-change block) |
|---|---|---|---|---|
| v2.2 | v0.6 | Baseline: 64-event flat diff pages + flat `TAG_DROOT` + linear `TAG_DLINK` hash chain | Single-pass `<= 88 B` inline leaf hashing | 1,011.00 comp (1.011 / change) |
| v2.3 | v0.7 | Replaced linear `TAG_DLINK` chain with per-epoch MMR (`TAG_MMR_L`, `TAG_MMR_N`, `TAG_MMR_R`) for `delta_curr_tail` and `delta_prev_tail` | Enable $O(\log E)$ block-inclusion proofs inside an open epoch without walking up to $E = 1{,}000$ blocks | 1,013.34 comp (+2.34 comp/blk, +0.0023 / change) |
| v2.4 | v0.8 | Reduced `PAGE_SIZE` from 64 to 16; replaced flat `TAG_DROOT` page concatenation with balanced binary Merkle tree (`TAG_DNODE` + 56 B `TAG_DROOT`); added deduplicated batch base proofs (off-chain proof format only) | Bound sub-epoch `DeltaEventProof` size to $O(\log m + \log E)$ even on 10,000-mutation burst blocks | 1,101.34 comp (+90.34 comp/blk vs v2.2, +0.0903 / change) |

Note on off-chain additions: deduplicated multi-key batch base proofs (`generate_batch_proof` / `verify_batch_proof`) were introduced alongside v2.4 but do not alter any consensus hash.

## 2. Exact Delta: Spec v2.2 -> Spec v2.3 (Per-Epoch MMR)

### What Changed
In Spec v2.2, `delta_curr_tail` and `delta_prev_tail` were computed as a linear hash chain over non-empty blocks in the epoch:
```text
tail_i = H[KUTXO/dlink](tail_{i-1}[48] || block_hash[32] || u64le(blue_score) || diff_root[48])
```
In Spec v2.3, the linear chain is replaced by a canonical append-only Merkle Mountain Range (MMR) over non-empty block diffs in the epoch:
```text
mmr_leaf_i = H[KUTXO/mmr_l](u64le(i) || block_hash[32] || u64le(blue_score) || diff_root[48])  (96 B = 1 comp)
mmr_node_h = H[KUTXO/mmr_n](u8(h) || left_peak[48] || right_peak[48])                           (97 B = 1 comp)
mmr_root   = H[KUTXO/mmr_r](u64le(leaf_count) || peaks_msb_to_lsb[48 * popcount(leaf_count)])
```
When `leaf_count == 0`, `mmr_root = D_EMPTY = H[KUTXO/dempty]("")`. `epoch_anchor` and `utxo_commitment` substitute the MMR roots for `delta_prev_tail` and `delta_curr_tail` with unchanged field widths (48 bytes each).

### Why It Was Made
Proving that a recent spend or creation occurred inside `delta_curr` or `delta_prev` under v2.2 required replaying a linear hash chain of up to $E$ blocks (up to 1,000 chain steps at 10 BPS, ~88 KB of intermediate links). With an MMR, proving inclusion of any block $i$ in an epoch of $E = 1{,}000$ blocks takes at most 17 sibling and peak hashes (816 bytes, computed). The MMR state holds at most $\lceil \log_2 E \rceil$ peaks (< 1 KB), preserving $O(1)$ copy-on-write branching.

### Critical-Path Cost of v2.3 Alone
- Linear chain (`v2.2`): 136 B input -> **2.00** BLAKE2b compressions per non-empty block.
- Per-epoch MMR (`v2.3`, exact mean over $E = 1{,}000$ appends):
  - `mmr_leaf`: 1.00 comp/block
  - `mmr_node` merges: 0.994 comp/block (amortized < 1)
  - `mmr_root` peak bagging (mean popcount 4.94 -> 245 B): 2.349 comp/block (computed, not measured)
  - Total MMR append cost: **4.343** compressions per non-empty block.
- **Net delta (v2.3 vs v2.2):** **+2.34 compressions per block** (+0.00234 compressions per change on a 1,000-change block).

## 3. Exact Delta: Spec v2.3 -> Spec v2.4 (16-Event Merkleized Diff Pages)

### What Changed
In Spec v2.2 and v2.3, a block's sorted removals and additions were sliced into 64-event pages (`PAGE_SIZE = 64`), hashed with `TAG_DPAGE`, and concatenated flat into `TAG_DROOT`:
```text
diff_root_v23 = H[KUTXO/droot](u32le(n_rems) || u32le(n_adds) || rem_page_hashes... || add_page_hashes...)
```
Under v2.3, opening a single event in a 10,000-mutation burst block (5,000 removals + 5,000 additions = 158 pages) required transmitting:
- one 64-event addition page (5,698 B), plus
- all 157 sibling page hashes (7,536 B) to reconstruct flat `TAG_DROOT`,
totaling **> 13.5 KB** per event proof (growing linearly as $O(m)$ with block size $m$).

Spec v2.4 makes two coupled changes:
1. Reduces `PAGE_SIZE` from **64** to **16** events per page (max removal page = 594 B; max addition page = 1,426 B).
2. Commits the ordered list `[rem_page_hashes..., add_page_hashes...]` with a balanced binary Merkle tree (promoting an unpaired odd node unchanged at each level; non-malleable because `n_rems` and `n_adds` are explicitly committed in `TAG_DROOT`):
```text
dnode(lvl, L, R) = H[KUTXO/dnode](u8(lvl) || L[48] || R[48])                     (97 B = 1 comp)
diff_root_v24    = H[KUTXO/droot](u32le(n_rems) || u32le(n_adds) || root[48])   (56 B = 1 comp)
```

## 4. Weighing the +0.09 Compressions/Change Critical-Path Tradeoff

In the deterministic 1,000,000-coin RocksDB benchmarks (1,000 changes/block = 500 removals + 500 inline `<= 88 B` additions), critical-path compressions per change rose from **1.01** (measured for v0.5, v0.6 and v0.7, Specs v2.1 to v2.3) to **1.10** (measured for Spec v2.4 from v0.8 on, rechecked by the v0.9.9 gates): an increase of **+0.09 compressions per change** (~90.3 compressions per 1,000-change block).

### Exact Compression Accounting (500 Removals + 500 Inline Additions = 1,000 Changes)

| Component | Spec v2.2 (`PAGE_SIZE=64`, flat `droot`, chain) | Spec v2.4 (`PAGE_SIZE=16`, Merkle `dnode`, MMR) | Delta |
|---|---|---|---|
| Leaf hashing (`KUTXO/leaf_in`) | 500.00 comp | 500.00 comp | 0.00 |
| Removal pages (`KUTXO/dpage`) | 8 pages -> 149.00 comp | 32 pages -> 157.00 comp | +8.00 |
| Addition pages (`KUTXO/dpage`) | 8 pages -> 352.00 comp | 32 pages -> 375.00 comp | +23.00 |
| Diff root (`KUTXO/dnode` + `KUTXO/droot`) | 776 B flat -> 7.00 comp | 63 `dnode` + 1 `droot` -> 64.00 comp | +57.00 |
| Epoch accumulator (`dlink` vs MMR avg) | 2.00 comp | 4.34 comp | +2.34 |
| Header commit (`KUTXO/hdr`) | 1.00 comp | 1.00 comp | 0.00 |
| **Total critical-path compressions / block** | **1,011.00 comp** | **1,101.34 comp** | **+90.34 (+8.9%)** |
| **Critical-path compressions / change** | **1.011** | **1.101** | **+0.090** |

Where the +90.34 compressions come from:
1. **+57.00 comp (+0.057/change):** Binary Merkle tree over 64 diff pages (63 single-compression `KUTXO/dnode` hashes + 1 `KUTXO/droot` vs 7 compressions for flat concatenation).
2. **+31.00 comp (+0.031/change):** 128-byte BLAKE2b block-boundary padding across 64 smaller pages instead of 16 larger pages.
3. **+2.34 comp (+0.002/change):** Per-epoch MMR peak merging and bagging vs linear chain link.

### Sensitivity to `PAGE_SIZE` (500 Rem + 500 Add Block vs 10,000-Mut Burst Proof)

| `PAGE_SIZE` | Total Pages (1k blk) | Crit Comp / Blk | Crit / Change | Delta vs v2.2 | 10k-Burst Proof (Blk 1): Rem / Add |
|---|---|---|---|---|---|
| 4 | 250 | 1,380.3 | 1.380 | +369.3 (+0.369) | 849 B / 1,111 B |
| 8 | 126 | 1,194.3 | 1.194 | +183.3 (+0.183) | 949 B / 1,419 B |
| **16 (v2.4)** | **64** | **1,101.3** | **1.101** | **+90.3 (+0.090)** | **1,197 B / 2,083 B** |
| 32 | 32 | 1,052.3 | 1.052 | +41.3 (+0.041) | 1,741 B / 3,459 B |
| 64 (Merkle) | 16 | 1,022.3 | 1.022 | +11.3 (+0.011) | 2,877 B / 6,259 B |

### Tradeoff Verdict
- **Cost:** +90.3 compressions per 1,000-change block is an 8.9% increase in critical-path BLAKE2b compressions. Costs are given as hash counts and sizes; wall-clock timing is out of scope. As an unmeasured order of magnitude, 90 compressions through 4-way SIMD (`blake2b_simd::many::hash_many`) are expected to take microseconds, against a 100,000 us block interval at 10 BPS. All 64 pages and each Merkle layer parallelize directly across SIMD lanes and Rayon workers.
- **Benefit:** Sub-epoch `DeltaEventProof` verification drops from $O(m + E)$ to $O(\log m + \log E)$, so burst-block proofs grow only with log m: 1.2 to 2.1 KB on the 10,000-mutation self-test block (measured), plus an MMR path and peak list of up to 17 hashes, 816 B, at $E = 1{,}000$ (computed: a leaf in the 512-leaf peak with 9 live peaks, for example at 991 leaves).
- **Alternative:** To halve the critical-path overhead while keeping $O(\log m + \log E)$ proofs, `PAGE_SIZE = 32` cuts the v2.4 delta from **+0.090** down to **+0.041** compressions/change (~41 comp/block) at the expense of growing addition burst proofs from 2.1 KB to 3.5 KB. Spec v2.4 keeps `PAGE_SIZE = 16`.
- **Inclusion-only reminder:** Regardless of `PAGE_SIZE`, a `DeltaEventProof` proves only that a removal or addition occurred in a specific block; it does not prove that an added coin remained unspent in later blocks.
