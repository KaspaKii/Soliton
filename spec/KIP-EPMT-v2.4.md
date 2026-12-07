# Proposal: Epoch-Pipelined Patricia-Merkle Tree (E-PMT) UTXO Commitment

```text
KIP:             None (not submitted to the Kaspa KIP repository)
Title:           Epoch-Pipelined Patricia-Merkle Tree (E-PMT) UTXO Commitment
Spec Version:    2.4
Status:          Draft
Type:            Consensus when enforced (Section 15; shadow mode needs no fork)
Created:         2026-12-06
Author:          KiiLabs
License:         MIT OR Apache-2.0
Requires:        KIP-20 (Covenant IDs)
Revision:        4 (2026-12-07)
Reference Impl:  kaspa-epmt v0.9.10 (Python: python/epmt.py, Rust: crates/kaspa-epmt, Verifier: crates/kaspa-epmt-verify)
Annex A:         vectors/epmt_vectors.json (SHA-256: 6a81e0320e4b6f530355a21fa1d2efb68871e35f73e04bf92bce03f6c1d6c01d)
                 vectors/epmt_lag_vectors.json (SHA-256: adb99ba261abe18b6bd56734071a127dc8d92bcc2f507919f709cc813d91541f)
```

**Status of this document.** Running E-PMT needs no protocol change (shadow mode); enforcing it in consensus would need a soft fork (coinbase commitment) or a hard fork (header replacement), Section 15. The key words MUST, MUST NOT and MAY state what this specification requires of a conforming implementation; they do not imply adoption by Kaspa. Figures are labelled measured (deterministic hash counts and sizes from the benchmark and self-tests of reference implementation v0.9.9 on an Apple M1 Max, 10 cores, 32 GB; the v0.9.10 gates reproduce the 1,000,000-coin figures, and encodings are unchanged), computed (arithmetic from the encoding), or modelled. Costs are given as hash counts and sizes; wall-clock timing is out of scope. Copyright and licence: Section 16.

## 1. Abstract

This document specifies **E-PMT (Spec v2.4)**, a BLAKE2b-only commitment to Kaspa's live UTXO set, which can run beside MuHash3072, carried in a block's coinbase payload, or replace it in the 32-byte block header field `utxo_commitment` (Section 15). Normative text names the 32-byte output `utxo_commitment` whatever its carrier. A chain block carries the commitment to its selected parent's state, not its own (one-block lag, Section 8.5). Block validation hashes each block's UTXO diff into 16-event pages under a balanced Merkle tree and appends the result to a per-epoch Merkle Mountain Range (MMR), at a constant number of BLAKE2b compressions per UTXO change (1.10 measured, on a synthetic workload). Once per integer `blue_score` epoch ($E = 100 \times \text{BPS}$), the netted mutations of the previous epoch are folded into a canonical crit-bit Patricia-Merkle trie, off the block-validation path.

## 2. Motivation

Kaspa's MuHash3072 (`crypto/muhash/src/lib.rs`, applied to UTXOs in `consensus/core/src/muhash.rs`, `rusty-kaspa` `68cf8a5`) relies on the discrete logarithm problem modulo a 3072-bit prime, which Shor's algorithm would solve in polynomial time on a sufficiently large fault-tolerant quantum computer. Block validation checks `header.utxo_commitment` against the MuHash of the block's UTXO state (`consensus/src/pipeline/virtual_processor/utxo_validation.rs`, `verify_expected_utxo_state`), and a pruned node accepts the UTXO set it imports at the pruning point by comparing its MuHash with the pruning point header's `utxo_commitment` (`consensus/src/pipeline/virtual_processor/processor.rs`, `import_pruning_point_utxo_set`, L1526). Checking a hash-based commitment beside MuHash3072, or in its place, means these checks no longer depend on the discrete-logarithm assumption, but can rest on BLAKE2b's collision and preimage resistance. It does not make Kaspa quantum-resistant: the secp256k1 transaction signatures (`consensus/core/src/sign.rs`) would fall to the same adversary. The design also enables:
- membership and non-membership proofs against epoch base snapshots;
- deduplicated multi-key batch base proofs;
- $O(\log m + \log E)$ inclusion-only sub-epoch spend and creation event proofs; and
- top-down verified pruning-point snapshot synchronization without replaying block diffs (Sections 9.5 and 9.6).

## 3. Notation and Cryptographic Primitives

- All multi-byte integers are **little-endian** (`u16le`, `u32le`, `u48le`, `u64le`), EXCEPT the 4-byte outpoint `index` inside a UTXO key, which is **big-endian** (`u32be`) so sibling outputs of a transaction share a 256-bit key prefix.
- `u48le(x)` encodes an unsigned integer $0 \le x \le 2^{48} - 1$ in 6 little-endian bytes. Values exceeding $2^{48} - 1$ are invalid.
- `||` denotes byte-string concatenation.
- `H[tag](m)` denotes **BLAKE2b-384** (BLAKE2b as in RFC 7693, with the personalization parameter of the BLAKE2 specification, Aumasson et al., ACNS 2013, which RFC 7693 does not define; 48-byte digest, unkeyed, zero salt, 16-byte personalization field equal to ASCII `tag` right-padded with `0x00` bytes).
- `H32[tag](m)` denotes **BLAKE2b-256** (as for `H`, with a 32-byte digest, unkeyed, zero salt, 16-byte personalization field equal to ASCII `tag` right-padded with `0x00` bytes).

### 3.1 Normative Personalization Tags

| Constant | ASCII Personalization (`tag`) | Digest Width | Purpose |
|:--|:--|:--|:--|
| `TAG_REC` | `KUTXO/rec` | 48 B | Out-of-line UTXO entry hash (`len(entry) > 88`) |
| `TAG_LEAF_IN` | `KUTXO/leaf_in` | 48 B | Single-pass inline leaf hash (`len(entry) <= 88`) |
| `TAG_LEAF_H` | `KUTXO/leaf_h` | 48 B | Indirect leaf hash (`len(entry) > 88`) |
| `TAG_NODE` | `KUTXO/node` | 48 B | Internal Patricia-Merkle trie node |
| `TAG_EMPTY` | `KUTXO/empty` | 48 B | Empty base tree root (`T_EMPTY = H[TAG_EMPTY]("")`) |
| `TAG_BASE` | `KUTXO/base` | 48 B | Base snapshot triple digest (`base_id`) |
| `TAG_DPAGE` | `KUTXO/dpage` | 48 B | 16-event block diff page |
| `TAG_DNODE` | `KUTXO/dnode` | 48 B | Internal node of per-block diff Merkle tree |
| `TAG_DROOT` | `KUTXO/droot` | 48 B | Per-block diff root |
| `TAG_MMR_L` | `KUTXO/mmr_l` | 48 B | Per-epoch MMR leaf |
| `TAG_MMR_N` | `KUTXO/mmr_n` | 48 B | Per-epoch MMR internal merge node |
| `TAG_MMR_R` | `KUTXO/mmr_r` | 48 B | Per-epoch MMR peak-bagging root |
| `TAG_DEMPTY` | `KUTXO/dempty` | 48 B | Empty epoch MMR root (`D_EMPTY = H[TAG_DEMPTY]("")`) |
| `TAG_EPOCH` | `KUTXO/epoch` | 48 B | Epoch anchor (`epoch_anchor`) |
| `TAG_HDR` | `KUTXO/hdr` | 32 B | Header UTXO commitment (`utxo_commitment`) |

Precomputed normative constants:
- `T_EMPTY = c5d921b79d3b374836859077599ae6c2a3effca49fd3b1eb4a59213d2a7e1c868fad8206ad574211026efef299f70034`
- `D_EMPTY = fe8c25719c830192dc45e26a23d3bf7578e2cca5d7a78eec824b296eb3582a7c597db456795b9c831c72cc9105380f6a`

## 4. Keys, UTXO Entry Encoding, and Single-Pass Leaf Hashing

### 4.1 Outpoint Key (36 Bytes)
```text
key = txid[32] || u32be(output_index)
```
Bit indexing `get_bit(key, d)` for $0 \le d < 288$ is MSB-first:
```text
get_bit(key, d) = (key[d >> 3] >> (7 - (d & 7))) & 1
```

### 4.2 Versioned UTXO Entry Encoding (KIP-20 Conformant)
Covers every consensus field of `rusty-kaspa` (`68cf8a5`) `kaspa_consensus_core::tx::UtxoEntry`:
```text
entry = u8(0x01)
     || u8(flags)
     || u64le(amount)
     || u64le(block_daa_score)
     || u16le(spk_version)
     || [covenant_id[32] if (flags & 0x02) != 0]
     || script_bytes
```
Flag bits:
- Bit 0 (`0x01`): `is_coinbase`
- Bit 1 (`0x02`): `has_covenant_id`
- Bits 2..7 (`0xFC`): MUST be zero; any entry with reserved bits set or version != `0x01` is invalid.

Entry byte length `len(entry)` MUST fit in `u32` ($\le 2^{32} - 1$).

An engine MUST reject a block whose diff adds an invalid entry, a verifier MUST reject a proof whose returned entry is invalid, and a snapshot-sync record MUST pass the same check before it is hashed. An entry returned by a verifier therefore always decodes. The check covers the version, the reserved flag bits and a truncated header or `covenant_id`; it does not look inside `script_bytes`.

### 4.3 Single-Pass Leaf Hash (`INLINE_LEAF_MAX_LEN = 88`)
Let $\ell = \text{len}(\text{entry})$:
- If $\ell \le 88$:
  ```text
  leaf_hash = H[KUTXO/leaf_in](key[36] || u32le(l) || entry[l])        // <= 128 B = 1 compression
  ```
- If $\ell > 88$:
  ```text
  v         = H[KUTXO/rec](entry[l])
  leaf_hash = H[KUTXO/leaf_h](key[36] || u32le(l) || v[48])            // 88 B = 1 compression
  ```

## 5. Canonical Crit-Bit Patricia-Merkle Trie (Base Tree)

The base UTXO set $S$ is committed by a unique, insertion-order-independent binary crit-bit trie over sorted `(key, entry)` pairs:
- Empty set ($|S| = 0$): root triple is `(T_EMPTY, 0, 0)`.
- Singleton ($|S| = 1$): root triple is `(leaf_hash, 1, len(entry))`.
- General ($|S| \ge 2$): let $d \in [0, 287]$ be the smallest bit index where the minimum key and maximum key in the subtree differ. Partition the keys into `left` (`get_bit(k, d) == 0`, non-empty) and `right` (`get_bit(k, d) == 1`, non-empty). Recursively compute triples $(h_L, c_L, b_L)$ and $(h_R, c_R, b_R)$. Check $c = c_L + c_R \le 2^{48} - 1$ and $b = b_L + b_R \le 2^{48} - 1$. Then:
  ```text
  h = H[KUTXO/node](u16le(d) || u48le(c_L) || u48le(b_L) || u48le(c_R) || u48le(b_R) || h_L[48] || h_R[48])
  ```
  (preimage length = 122 bytes = 1 BLAKE2b compression).

The base snapshot digest is:
```text
base_id = H[KUTXO/base](base_root[48] || u48le(base_count) || u48le(base_bytes))   // 60 B = 1 comp
```

## 6. Per-Block Diff Pages and Diff Merkle Tree

For each selected-chain block $B$, let `removals` be the reduced set of spent outpoint keys and `additions` be the reduced set of created `(key, entry)` pairs from $B$'s accepted mergeset UTXO diff:
1. The encoded `removals` and `additions` lists are strictly sorted by `key`, with no duplicate keys in either list and zero overlap between them (intra-block spend-after-create pairs are cancelled prior to commitment). This is a requirement on the encoding: an implementation sorts and reduces the diff itself before hashing, and does not take sortedness as an input it checks.
2. If both `removals` and `additions` are empty, $B$ produces no diff leaf and does not append to the epoch MMR.
3. Otherwise, partition `removals` into contiguous pages of up to `PAGE_SIZE = 16` keys and `additions` (with precomputed `leaf_hash`) into contiguous pages of up to `PAGE_SIZE = 16` items:
   - Removal page ($1 \le c \le 16$):
     ```text
     rem_page = u8(0x00) || u8(c) || repeat_c(u8(0x00) || key[36])
     ```
   - Addition page ($1 \le c \le 16$):
     ```text
     add_page = u8(0x01) || u8(c) || repeat_c(u8(0x01) || key[36] || u32le(entry_len) || leaf_hash[48])
     ```
4. Hash each page with `H[KUTXO/dpage](page_bytes)` and form the ordered list `P = [rem_page_hashes..., add_page_hashes...]` ($1 \le |P| \le \texttt{MAX\_DIFF\_PAGES} = 262{,}144$). An engine MUST reject a block whose page list exceeds `MAX_DIFF_PAGES`, because its events could be committed but never proven. The bound is not yet derived from consensus limits (Section 12, item 3 gives about 215,000 pages at 10 BPS, computed); it is an open item, and at 25 or 32 BPS the same computation exceeds it (Section 12, item 3).
5. Reduce `P` into a single `page_root` using a bottom-up balanced binary Merkle tree starting at `level = 1`:
   - Pair adjacent nodes `(P[2i], P[2i+1])` as `H[KUTXO/dnode](u8(level) || L[48] || R[48])` (97 B = 1 comp).
   - If the current layer has odd length, promote the final node unchanged to the next layer.
   - Increment `level` by 1 after each layer until 1 node remains (`page_root`).
6. Compute the block's diff root:
   ```text
   diff_root = H[KUTXO/droot](u32le(n_rems) || u32le(n_adds) || page_root[48])   // 56 B = 1 comp
   ```

## 7. Per-Epoch Merkle Mountain Range (MMR)

Each epoch maintains an append-only MMR over the non-empty blocks in that epoch (`leaf_count` starting at 0):
1. When appending non-empty block $B$ at zero-based index `i = leaf_count`:
   ```text
   cur = H[KUTXO/mmr_l](u64le(i) || block_hash[32] || u64le(blue_score) || diff_root[48])  // 96 B
   ```
2. Set `h = 0`. While the top peak on the peak stack has height `h`, pop `left_peak`, increment `h += 1`, and set:
   ```text
   cur = H[KUTXO/mmr_n](u8(h) || left_peak[48] || cur[48])                                 // 97 B
   ```
3. Push `(h, cur)` onto the peak stack and increment `leaf_count += 1`.
4. The MMR root is `D_EMPTY` when `leaf_count == 0`, otherwise:
   ```text
   mmr_root = H[KUTXO/mmr_r](u64le(leaf_count) || peaks_msb_to_lsb)
   ```
   where `peaks_msb_to_lsb` concatenates the `popcount(leaf_count)` live peak hashes from highest height to lowest.

Because the leaf holds `block_hash`, the commitment to the state after a non-empty block $B$ depends on $B$'s hash, which covers $B$'s header and its coinbase payload. $B$ therefore cannot carry that commitment; it carries its selected parent's (Section 8.5).

## 8. Epoch Parameters, State Transition, and Header Commitment

### 8.1 Epoch Width and Invariants
For a fixed block rate `BPS` (in `rusty-kaspa` `68cf8a5`, `consensus/core/src/config/bps.rs` tabulates `ghostdag_k` for `1..=32`, and `target_time_per_block` requires BPS to divide 1,000; mainnet runs at 10 BPS, `consensus/core/src/config/params.rs`, `MAINNET_PARAMS`):
```text
E              = 100 * BPS
finality_depth = 43,200 * BPS
```
Consensus MUST enforce:
- $E > \text{ghostdag\_k} + 1$ (for a schedule of several segments, $E_{j+1} > k_j + 1$ and also $E_j > k_{j+1} + 1$, so a block-rate change cannot let a chain block skip an epoch while either width or $k$ is in force; `docs/BPS_HARD_FORK_TRANSITION.md`)
- $\text{finality\_depth} \bmod E = 0$ (432 epochs per finality window)
- `epoch_id(B) = blue_score(B) / E` (for BPS hard-fork transitions, see `docs/BPS_HARD_FORK_TRANSITION.md`).

A chain block's `blue_score` exceeds its selected parent's by the number of its mergeset blues (`consensus/src/processes/ghostdag/protocol.rs`, L153), which is at most `ghostdag_k + 1` (L250). The first invariant therefore ensures that a valid chain block advances `epoch_id` by at most 1.

### 8.2 State Fields and Header Formula
Each selected-chain state carries:
- `epoch_id: u64`, `last_blue_score: u64`
- `base_tree`, `base_id: Hash48`, `base_block_hash: Hash32`, `base_blue_score: u64`
- `opening_block_hash: Hash32`, `opening_blue_score: u64`
- `delta_prev_mmr` (root `delta_prev_tail`), `delta_curr_mmr` (root `delta_curr_tail`)
- `delta_prev_log`, `delta_curr_log` (chronological block diffs since `base_block` / `opening_block`)
- `delta_curr_gross_mutations: u64` (a counter for metrics; no rule depends on it)

There is no epoch mutation cap: a cap that an epoch could reach would halt the chain (Section 12, item 3).

The epoch anchor and 32-byte header commitment are:
```text
epoch_anchor    = H[KUTXO/epoch](u64le(epoch_id) || base_block_hash[32] || u64le(base_blue_score)
                                 || base_id[48] || delta_prev_tail[48])          // 144 B = 2 comp
utxo_commitment = H32[KUTXO/hdr](epoch_anchor[48] || delta_curr_tail[48])        // 96 B = 1 comp
```

### 8.3 Block Transition Rule
Given parent state `S` and child selected-chain block `B` (`block_hash`, `blue_score`, `removals`, `additions`):
1. Reject if `blue_score <= S.last_blue_score` (`BlueScoreRegression`).
2. Compute `new_epoch = blue_score / E` and `de = new_epoch - S.epoch_id`. Reject if `new_epoch < S.epoch_id` (`EpochRegression`) or `de >= 2` (`EpochJumpExceeded`).
3. Hash `(removals, additions)` per Section 6. If non-empty, append `(block_hash, blue_score, diff_root)` to `delta_curr_mmr` and link the chunk onto `delta_curr_log`.
4. **Intra-epoch (`de == 0`):** keep `base_*`, `opening_*`, `delta_prev_*`, and `epoch_anchor` unchanged; update `utxo_commitment = H32[KUTXO/hdr](epoch_anchor || next_delta_curr_tail)` and increment `delta_curr_gross_mutations`.
5. **Epoch boundary (`de == 1`, opening block $O_{k+1}$):**
   - Chronologically net `S.delta_prev_log` (cancelling add-then-remove pairs; rejecting remove-then-add on the same outpoint via `RecreatedSpentKey`) and apply `batch_fold` to `S.base_tree` to obtain `new_base_tree` and `new_base_id`. An implementation MAY compute this fold in the background from the previous opening block $O_k$ onward, but the state after $O_{k+1}$, which $O_{k+1}$'s selected children carry (Section 8.5), cannot be computed until the fold has (Section 12, item 6).
   - Promote `(base_block_hash, base_blue_score) <- (S.opening_block_hash, S.opening_blue_score)`.
   - Set `(opening_block_hash, opening_blue_score) <- (block_hash, blue_score)`.
   - Promote `(delta_prev_mmr, delta_prev_log) <- (next_delta_curr_mmr, next_delta_curr_log)` (note: $O_{k+1}$'s own diff closes $\Delta_{\text{prev}} = (O_k, O_{k+1}]$).
   - Reset `delta_curr_mmr = empty`, `delta_curr_log = None`, `delta_curr_gross_mutations = 0`.
   - Recompute `epoch_anchor` and `utxo_commitment` for `new_epoch`.

Netting of one key's events in chronological order, as every implementation behaves (`net_sorted_bucket` in `crates/kaspa-epmt/src/state.rs`; `net_delta_log` in `python/epmt.py`): each key is absent, added or removed. An addition to an absent or added key leaves it added with the later entry; a removal of an added key returns it to absent; a removal of an absent key leaves it removed, and a removal of a removed key keeps one removal; an addition to a removed key is rejected (`RecreatedSpentKey`). So add, remove, add nets to one addition of the last entry. None of these cases arises on a valid chain, where a created outpoint exists once and is spent once.

### 8.4 Initial State
The reference implementation (`EpmtState::from_genesis` in `crates/kaspa-epmt/src/state.rs`; `EPMTState.from_genesis` in `python/epmt.py`) defines the state at a block with hash `G`, blue score `s0` and UTXO set `S0` as:
- `epoch_id = s0 / E` and `last_blue_score = s0`;
- `base_tree = PMT(S0)` and `base_id` from its root triple (Section 5);
- `(base_block_hash, base_blue_score) = (opening_block_hash, opening_blue_score) = (G, s0)`;
- `delta_prev_mmr` and `delta_curr_mmr` empty (both roots `D_EMPTY`), both logs empty, and `delta_curr_gross_mutations = 0`;
- `epoch_anchor` and `utxo_commitment` computed per Section 8.2.

Annex A's vectors start from such a state. Which block serves as `G`, and so which UTXO set serves as `S0`, at activation on a running chain is not defined by this specification (Sections 12 and 15).

### 8.5 Carried Commitment (One-Block Lag)
Write `S(B)` for the state after chain block $B$ (Section 8.3) and `C(S)` for its `utxo_commitment` (Section 8.2). Kaspa's chain block diffs are non-empty while block rewards are positive (the coinbase drops zero-value outputs: rusty-kaspa 68cf8a5, `consensus/src/processes/coinbase.rs`, L111 and L130; `consensus/src/pipeline/virtual_processor/utxo_validation.rs`, `calculate_utxo_state`), so, while they are, `S(B)`'s MMR holds a leaf with $B$'s own hash (Section 7). That hash covers $B$'s header, including `utxo_commitment` (`consensus/core/src/hashing/header.rs`, L20), and its transactions through `hash_merkle_root` (L18; `consensus/core/src/merkle.rs`, L6), including the coinbase payload (`consensus/core/src/hashing/tx.rs`, L67). No block can therefore carry `C(S(B))` in either place.

The rule (normative for paths 2 and 3 of Section 15):
- A chain block $B$ with selected parent $P$ MUST carry `C(S(P))`, the commitment to its selected parent's state, and validation MUST compare the carried value with `C(S(P))`.
- A verifier given a carried commitment MUST take `epoch_id = blue_score(P) / E` from the selected parent, never from $B$'s own blue score. Section 9 calls this value `parent_blue_score`; every bound stated there against it applies to `blue_score(P)`.
- A verifier that holds $B$'s header but not $P$'s does not know `blue_score(P)`. By Section 8.1 it lies in `[blue_score(B) - (K + 1), blue_score(B) - 1]`, and since every epoch is wider than $K + 1$ that range meets at most two epochs. Such a verifier MAY verify with `parent_blue_score = blue_score(B) - 1` and, if the range crosses an epoch boundary, with the last blue score of the earlier epoch, and accept if either verifies (`carried_parent_blue_scores` in the reference verifiers, with $K$ the largest in force at $B$). Each value is the largest `blue_score(P)` can be in its epoch, so the bounds of Section 9 still hold for honest proofs. Openings and base, batch and `DeltaPrev` proofs recompute `epoch_anchor`, which hashes the epoch (Section 8.2), and a `DeltaCurr` proof's committed `block_blue_score` must lie in the epoch tried (Section 9.4), so at most one value verifies a given proof, and the rule costs at most one extra verification. A $K$ smaller than the one in force can leave out the right value and reject a valid proof; it cannot make an invalid proof verify.

Consequences:
- The carried E-PMT commitment lags the MuHash3072 commitment in the same header by one chain block: MuHash3072 in $B$ covers $B$'s own UTXO state, E-PMT covers $P$'s. $B$'s own state is first carried by its selected children.
- No encoding changes. Annex A lists, for each block, the commitment to the state after that block, which its selected children carry.
- A node holds `C(S(P))` before $B$ arrives, so checking $B$'s carried value hashes nothing of $B$'s diff. Computing `S(B)` still does, and it is needed before any child of $B$ can be checked or built.
- A correct carried value can be copied from any node that computes it, so carrying one shows that a miner had it, not that the miner computed or enforced it.
- In shadow mode no block carries the root: a sidecar's root at block $X$ is `C(S(X))`, and proofs against it are verified with `parent_blue_score = blue_score(X)`.

## 9. Wire Formats and Proof Verification

### 9.1 Epoch Opening (196 Bytes)
```text
opening = base_root[48] || u48le(base_count) || u48le(base_bytes)
       || base_block_hash[32] || u64le(base_blue_score)
       || delta_prev_tail[48] || delta_curr_tail[48]
```
Given a carried `utxo_commitment` and `parent_blue_score`, the blue score of the carrying block's selected parent (Section 8.5), a verifier MUST reject the opening unless all of the following hold (`verify_opening_bytes`, `crates/kaspa-epmt-verify/src/lib.rs`):
- the opening is exactly 196 bytes;
- `base_blue_score <= parent_blue_score`;
- if the caller expects a particular base block (for snapshot sync, the pruning point; Section 9.6), `base_block_hash` equals it;
- `(base_count == 0) => (base_bytes == 0 && base_root == T_EMPTY)`;
- recomputing `base_id`, then `epoch_anchor` with `epoch_id = parent_blue_score / E` (taken from the selected parent, never from the opening or the carrying block), then `utxo_commitment`, gives the carried commitment.

### 9.2 Single-Key Base Proof (`verify_proof`)
Authenticates membership (`Member(entry)`) or non-membership (`Absent`) of `key` in `S(base_block(H))`:
```text
preamble = u48le(total_count) || u48le(total_bytes) || base_block_hash[32]
        || u64le(base_blue_score) || delta_prev_tail[48] || delta_curr_tail[48]  (148 B)
terminal =
  0x00                                                                   (empty tree)
| 0x01 || u32le(elen) || entry[elen]                                     (member)
| 0x02 || k_prime[36] || u32le(elen) || (entry_p[elen] if elen <= 88 else v_prime[48])  (non-member)
steps    = u16le(n_steps) || repeat_{n_steps}(u16le(d) || u48le(c_sib) || u48le(b_sib) || sib_h[48])
```
Verifier MUST enforce: `base_blue_score <= parent_blue_score`, `n_steps <= 288`, strictly decreasing `d < 288`, `c_sib >= 1`, `k_prime != key`, `get_bit(k_prime, d) == get_bit(key, d)` at every step, no `u48` overflow, exact total count/bytes match, exact EOF, and exact match with the carried commitment (epoch from `parent_blue_score`, Section 8.5). For `0x02`, inline vs hashed neighbor format MUST be chosen solely from `elen <= 88`.

### 9.3 Deduplicated Multi-Key Batch Base Proof (`verify_batch_proof`)
Authenticates strictly sorted unique `keys` ($1 \le |K| \le 4{,}096$) against `S(base_block(H))`:
```text
batch_proof = preamble[148] || (0x00 | 0x01 || preorder_partial_trie)
node =
  0x00 || u16le(d) || left_child || right_child                          (internal, strictly increasing d)
| 0x01 || u32le(match_idx) || u32le(elen) || entry[elen]                 (matched member in subset)
| 0x02 || k_prime[36] || u32le(elen) || (entry_p[elen] if elen <= 88 else v_prime[48])  (absence witness)
| 0x03 || u48le(c_stub) || u48le(b_stub) || h_stub[48]                   (pruned subtree stub, c_stub >= 1)
```
Every `0x02` witness MUST differ from all keys in its routed subset and MUST satisfy all ancestor `(d, bit)` path constraints.

### 9.4 Sub-Epoch Delta Event Proof (`verify_delta_event_proof`)
```text
slot_hdr =
  0x01 || epoch_anchor[48]                                               (DeltaCurr)
| 0x00 || base_block_hash[32] || u64le(base_blue_score) || base_id[48] || delta_curr_tail[48]  (DeltaPrev)

body = u64le(leaf_count) || u64le(leaf_index) || block_hash[32] || u64le(block_blue_score)
    || mmr_siblings[48 * peak_height] || other_peaks[48 * (total_peaks - 1)]
    || u8(event_kind: 0=Removal, 1=Addition) || u32le(n_rems) || u32le(n_adds)
    || u32le(page_index) || u8(event_in_page) || u32le(page_len) || opened_page[page_len]
    || diff_siblings[48 * n_diff_sibs]
    || [raw_entry[exp_entry_len] if event_kind == 1]
```

Verification (`verify_delta_event_proof`, `crates/kaspa-epmt-verify/src/lib.rs`). Given a carried `utxo_commitment` and `parent_blue_score` (Section 8.5), `E` and the queried `key`, a verifier MUST reject unless all of the following hold:
- the `slot_hdr` tag is `0x00` or `0x01`; for `DeltaPrev`, `base_blue_score <= parent_blue_score`;
- `block_blue_score <= parent_blue_score`; for `DeltaCurr`, `block_blue_score / E == parent_blue_score / E`; for `DeltaPrev`, `block_blue_score > base_blue_score` and `block_blue_score / E` equals `parent_blue_score / E` or that value minus 1;
- `leaf_index < leaf_count`, and the proof carries exactly `peak_height` MMR siblings and `popcount(leaf_count) - 1` other peaks for that leaf's position (Section 7);
- `event_kind` is 0 or 1; `1 <= ceil(n_rems / 16) + ceil(n_adds / 16) <= MAX_DIFF_PAGES`; `page_index` names an existing removal page (for `Removal`) or addition page (for `Addition`); `page_len <= 2 + 16 * 89`;
- the opened page has the exact Section 6 layout for its kind and position: page tag byte, count byte equal to the expected count (16, or the remainder on the last page), length `2 + count * 37` (removal) or `2 + count * 89` (addition), every record tag correct, keys strictly ascending, and `event_in_page < count`;
- the key at `event_in_page` equals the queried `key`;
- the proof carries exactly the number of diff-tree siblings implied by the page's global position among `total_pages` pages, with odd-node promotion (Section 6, step 5);
- for an `Addition`, the trailing `raw_entry` has the `entry_len` of the page record and `leaf_hash(key, raw_entry)` (Section 4.3) equals the record's `leaf_hash`;
- no bytes remain after the last field;
- recomputing the page hash, `page_root`, `diff_root`, the MMR leaf, its peak and `mmr_root`, and then `utxo_commitment = H32[KUTXO/hdr](epoch_anchor || mmr_root)` (`DeltaCurr`), or `epoch_anchor = H[KUTXO/epoch](u64le(parent_blue_score / E) || base_block_hash || u64le(base_blue_score) || base_id || mmr_root)` and `utxo_commitment = H32[KUTXO/hdr](epoch_anchor || delta_curr_tail)` (`DeltaPrev`), gives the carried commitment.

**Inclusion-only security caveat (Normative):** A verified `DeltaEventProof` proves ONLY that `key` was removed or added in `block_hash` inside `DeltaCurr` or `DeltaPrev`. It does **NOT** prove that an added coin remained unspent in subsequent blocks. Applications requiring current unspent status MUST verify against `base_block(H)` or inspect subsequent blocks.

### 9.5 Top-Down Snapshot Expansion Edge (170 Bytes)
```text
edge = parent_hash[48] || u16le(d) || u48le(c_left) || u48le(b_left) || h_left[48]
    || u48le(c_right) || u48le(b_right) || h_right[48]
batch = u32le(count) || edge[170] * count
```
An edge reveals the two children of the internal node `parent_hash` (Section 5) at crit-bit `d`. A verifier MUST reject a batch unless `count <= MAX_WIRE_EXPANSION_EDGES = 4,096` and the batch is exactly `4 + 170 * count` bytes (`decode_expansion_batch`, `crates/kaspa-epmt-verify/src/lib.rs`).

When expanding a frontier node `(h, c, b)` reached at split depth `pd` (`pd = -1` for the base root), a verifier MUST reject the batch unless all of the following hold (`verify_expansion_ordered`, `crates/kaspa-epmt/src/snapshot.rs`):
- the batch is non-empty and within the local per-request edge limit (Section 9.6);
- for each edge in order, `parent_hash` is `h` or a child revealed by an earlier edge of the batch that has not itself been expanded;
- `d < 288`, and `d` is greater than the split depth at which `parent_hash` was reached;
- `c_left >= 1`, `c_right >= 1`, `c_left + c_right` equals the parent's count and `b_left + b_right` equals the parent's byte total, without overflow, and every count and byte total fits `u48`;
- `h_left != h_right`, and neither child hash equals a hash already revealed or expanded in the batch (including `h`);
- `H[KUTXO/node](u16le(d) || u48le(c_left) || u48le(b_left) || u48le(c_right) || u48le(b_right) || h_left || h_right) == parent_hash`;
- after the last edge, every revealed node is reachable from `h`.

The unexpanded revealed children become frontier entries, in left-to-right key order, each with its count, byte total and split depth `d`.

### 9.6 Pruning-Point Snapshot Synchronization
A node bootstrapping from pruning point `P` proceeds as follows (`run_verified_snapshot_stream`, `crates/kaspa-epmt/src/snapshot.rs`):
1. **Anchor.** Because `E` divides `finality_depth`, every pruning sample, and so every pruning point other than genesis, is an epoch opening block `O_k` (`consensus/src/processes/pruning.rs`, `is_pruning_sample`, L165; `expected_header_pruning_point`). `S(P)` is the base snapshot of every chain header in epoch `k + 1`. The expected base block hash `P` is a required input of the procedure. The node MUST verify the opening (Section 9.1) against the commitment carried by the selected child of a confirmed chain block $X$ in epoch `k + 1`, such as $X = O_{k+1}$, with `parent_blue_score = blue_score(X)` and expected `base_block_hash = P` (Section 8.5). This differs from MuHash3072 sync, which checks the pruning point's own header (Section 14).
2. **Empty set.** If `base_count == 0`, the result is the empty set.
3. **Expansion.** Starting from the frontier `[(base_root, base_count, base_bytes, -1)]`, the node takes the leftmost entry `(h, c, b, pd)`. If `c > 1` and `c` or `b` exceeds the local cap for one record request, it requests an expansion batch for `h` and MUST verify it per Section 9.5.
4. **Records.** Otherwise it requests the subtree's records. A server MUST refuse a records response of more than 4,096 records or more than 1 MiB of entry bytes unless it is a single record. The client MUST reject the response unless exactly `c` records are returned; keys are strictly ascending within the response and greater than the last key accepted from earlier responses; each entry length fits `u32`; entry lengths sum to `b`; each entry passes the check of Section 4.2; and the crit-bit trie rebuilt from the records (Sections 4.3 and 5) has root hash `h`. Once the records are assembled, the client MUST rebuild the canonical tree from them and reject the sync unless it equals the opened base triple.
5. **Peers.** A response that fails any check is discarded and its peer dropped; the request is retried with another peer, and sync fails if none remains.
6. **Local limits.** The frontier entry cap (default 65,536), the per-request edge limit (`2^min(levels, 12) - 1` for `levels` requested), a request budget (applied per peer) and a total coin cap are local denial-of-service limits, not consensus rules.

The accepted records, in key order, are `S(P)`; no block diff is replayed. This procedure has been exercised only in process, against simulated peers (Section 12, item 9). Peer-to-peer message framing and peer selection are not specified.

## 10. Security Considerations

- **Binding and soundness:** the accompanying paper (`paper/epmt_paper.tex`, Security Analysis) sketches a proof that `utxo_commitment` binds the base set, the base block hash and blue score, and the two MMR roots, and proves the soundness of base, batch and delta event proofs and of snapshot sync by reduction to collision resistance of the tagged BLAKE2b functions, given a commitment of an honest state.
- **Quantum scope:** enforced in consensus (Section 15, paths 2 and 3), E-PMT binds the UTXO state without the discrete-logarithm assumption, and only path 3 removes MuHash3072; this concerns the UTXO commitment only. Kaspa's secp256k1 signatures remain exposed to a quantum adversary.
- **Hash security:** Internal nodes and MMR digests use 384-bit BLAKE2b; the 32-byte header commitment fits Kaspa's existing 32-byte header slot. The figures here are generic bounds for an ideal hash of that output size, not a BLAKE2b-specific analysis: collision resistance of about `2^192` classical and `2^128` under the BHT quantum algorithm for 384 bits, and about `2^128` classical and `2^85` BHT for 256 bits. BHT assumes large quantum memory, so it is a conservative bound, not a known practical attack.
- **Prefix grinding:** the critical-path hash count does not depend on any key bit; a fold of `u` netted operations computes at most `min(288 u, |S'| - 1)` node hashes (for the canonical fold; the reference hybrid engine matches its hash count exactly on the benchmark workloads, measured); and a key added and removed within one epoch never reaches the trie (paper, Theorem on grinding).
- **Cold-restart integrity:** An enforcing node reopening a persisted hybrid store MUST supply the expected `base_id` from consensus metadata (`HybridPmt::reopen_from_store(..., Some(&expected_base_id))`) so stale internally valid pages are rejected. In shadow mode no consensus value exists, so the requirement does not apply there, and the reference shadow hook is not an enforcing node: it passes the `base_id` read from the store's own anchor, which detects only pages inconsistent with that anchor, not a store that is internally consistent but wrong. A shadow node can supply an independently obtained `base_id` instead (for example from a peer's anchor or a trusted rebuild); without one, its root is unverified until it matches its peers' roots at the same block. The reference implementation's anchor record (123 bytes: version, block hash, blue score, `base_id`, pin depth and a digest of the epoch parameters) refuses a store written under other parameters, and the engine resumes at the opening block of an epoch `t` three below the sink's, rolling the store back with its undo journal and replaying forward, so that from the opening block of epoch `t + 1` on its commitments match those of a continuously running node (by test, not proof).
- **Shadow mode:** proofs served by a shadow-mode sidecar are anchored only to the sidecar's own root, not to any Kaspa header, and carry no consensus weight.
- **Liveness and reorganizations:** the undo window and the fold deadline are open risks (Section 12, items 5 and 6). There is no epoch mutation cap to halt the chain (Section 12, item 3).

## 11. Annex A: Cross-Language Test Vectors

The test vectors for Spec v2.4, normative for conformance with this specification, are stored in **`vectors/epmt_vectors.json`**.

- **File:** `vectors/epmt_vectors.json`
- **SHA-256:** `6a81e0320e4b6f530355a21fa1d2efb68871e35f73e04bf92bce03f6c1d6c01d`
- **Regeneration command:** `python3 -I python/epmt.py --export-vectors <tmp>` (MUST match byte-for-byte).
- **One-block lag file:** `vectors/epmt_lag_vectors.json` (SHA-256: `adb99ba261abe18b6bd56734071a127dc8d92bcc2f507919f709cc813d91541f`), regenerated by `python3 -I python/epmt.py --export-lag-vectors <tmp>` (MUST match byte-for-byte). It is derived from `epmt_vectors.json` and adds no new commitment.
- **Epoch-schedule file (informative, see `docs/BPS_HARD_FORK_TRANSITION.md`):** `vectors/epmt_schedule_vectors.json` (SHA-256: `db9469b90827e496b774cbee3bba5f65b15f7c12972be05778b6036820f55a92`), regenerated by `python3 -I python/epmt.py --export-schedule-vectors <tmp>` (MUST match byte-for-byte).

### Annex A Coverage
1. **Empty constants & empty state:** `t_empty`, `d_empty`, `empty_block_hash`, `empty_commitment`, `empty_proof`, `empty_batch_proof`.
2. **Initial state (Section 8.4) and 13-block chain (test parameters `E = 5`, `k = 3`; `blue_score` 0..18 across 4 epochs):**
   - `E = 5` and `k = 3` are test parameters, chosen so that several epochs fit in a short chain. They satisfy `E > k + 1` and `finality_depth mod E = 0` (the vectors record `finality_depth = 432,000`) but not `E = 100 * BPS`, and they correspond to no Kaspa network.
   - Expected `epoch_id`, `base_root`, `base_count`, `base_bytes`, `base_block_hash`, `base_blue_score`, `delta_prev_tail`, `delta_curr_tail`, `utxo_commitment`, and 196-byte `epoch_opening` at every block.
   - Multi-page odd/even diff Merkle trees (`bs = 15`: 18 rems + 33 adds = 5 pages; `bs = 16`: 18 rems + 17 adds = 4 pages; `bs = 18`: 2 rems + 33 adds = 4 pages).
   - KIP-20 `covenant_id` present/absent entries and exact 88 B inline vs 89 B hashed boundary entries.
3. **Single-key base proofs (5 cases):** 88 B inline member, 89 B hashed member, inline-neighbor absence, hashed-neighbor absence, empty-tree absence.
4. **Deduplicated batch proofs (2 cases):** 8-key mixed member/shared-leaf-absence/distinct-absence batch proof + empty-tree 2-key batch proof.
5. **Sub-epoch Merkleized MMR `DeltaEventProof`s (4 cases):** `DeltaCurr` removal (`bs = 16`), `DeltaCurr` addition (`bs = 18`), `DeltaPrev` removal (`bs = 11`), `DeltaPrev` addition (`bs = 15`, exercising odd-page promotion).
6. **One-block lag (Section 8.5), in `epmt_lag_vectors.json`:** for each of the 13 blocks, the commitment and epoch opening it carries (its selected parent's, the genesis state's for the first), the parent's blue score and epoch, and the light-client candidates for `k = 3`. Six blocks have two candidates; for every block exactly one candidate, the one in the parent's epoch, verifies the carried opening.

Any conformant implementation MUST reproduce every commitment, opening, and proof byte-for-byte in `vectors/epmt_vectors.json` and MUST accept zero mutated proofs under single-bit flip, truncation, trailing-byte, key-substitution, and cross-epoch replay attacks. The reference verifiers accepted 0 of 55,217 mutated proofs generated by the test suite (measured).

## 12. Open Items

These items are open and are not settled by this document:

1. **BPS hard-fork transition:** this specification assumes one fixed `E` per chain and does not define how `E` changes at a block-rate hard fork. `docs/BPS_HARD_FORK_TRANSITION.md` is a design note with open questions; its activation trigger is open.
2. **Activation and initial state:** the activation path (Section 15), and which block and UTXO set initialize the E-PMT state at activation (Section 8.4).
3. **Mutation cap:** there is none. Every chain block's UTXO diff includes its selected parent's coinbase transaction (`consensus/src/pipeline/virtual_processor/utxo_validation.rs`, `calculate_utxo_state`), which normally creates outputs, so once an epoch reached a cap no further chain block in it would normally be valid and the chain would halt for good. The alternatives were weighed with figures computed from `rusty-kaspa` at `68cf8a5`, not measured: a block holds at most 250,000 transaction bytes (transient mass limit 1,000,000 at 4 per byte, `consensus/core/src/config/params.rs`, L628; `consensus/core/src/constants.rs`, L31), the smallest output is 18 bytes and the smallest input 52 (`consensus/core/src/mass/mod.rs`, L42 to L78), so a merged block adds at most about 13,900 changes; a chain block merges at most 248 blocks at 10 BPS (`consensus/core/src/config/bps.rs`, L78), so its diff holds at most about 3.44 million changes, or about 215,000 pages, inside the verifier's `MAX_DIFF_PAGES = 262,144`. At 25 or 32 BPS the mergeset limit is 512 blocks (`mergeset_size_limit`, the same file, L78 to L88), and the same arithmetic gives about 445,000 pages (computed, per-block mass limits assumed unchanged), above the bound, so the bound must be raised or derived from consensus limits before any block-rate increase. A cap that no valid chain can reach would be about $E \times 248 \times 13{,}900 \approx 3.4 \times 10^9$ at 10 BPS, which bounds no fold that could finish within an epoch; a per-block bound is already implied by the block mass limit. A cap of 4,000,000 gross changes per epoch is not shown to be unreachable: at the transient-mass bound, about 290 full blocks would reach it; whether the storage-mass rule allows such blocks was not determined. An epoch's churn is therefore bounded only by Kaspa's own limits, and a heavy epoch costs fold time (item 6), which delays validation but does not halt the chain.
4. **Epoch width:** $E = 100 \times \text{BPS}$ is a design choice that has not been measured against mainnet churn.
5. **Reorganization depth:** the reference implementation's rewind window is W = 8 epochs (`DEFAULT_MAX_UNDO_EPOCHS`, `crates/kaspa-epmt/src/hybrid.rs`), measured from the tip and unaffected by earlier rewinds, with 2W + 1 epochs of checkpoints and undo records retained: 8,000 blue-score units at 10 BPS, about 13 minutes at the nominal rate (computed), against a finality depth of 432,000 (12 hours, 432 epochs). For a deeper reorganization, `rewind_to_before` returns `UndoWindowUncovered` without changing any page, and the node must rebuild its trie from a verified snapshot (Section 9.6) or resync; there is no automatic recovery. This specification does not state the reorganization depth an implementation must support.
6. **Fold deadline:** the state after `O_{k+1}` cannot be computed until the fold producing `PMT(S(O_k))` completes, so a late fold blocks validation of the blocks that carry that state's commitment, `O_{k+1}`'s selected children (Section 8.5), and any block template on `O_{k+1}`; the one-block lag moves the deadline by one chain block; the reference engine waits for its background fold at the boundary (`HybridEpmtEngine::advance_block`, `crates/kaspa-epmt/src/hybrid.rs`). The fold has about one epoch (100 seconds at the nominal rate, computed) when blocks arrive in real time, and less during catch-up. Fold time at mainnet scale and during catch-up is unmeasured.
7. **Performance:** costs are given as hash counts and sizes; wall-clock timing is out of scope. The hash counts (1.10 critical-path BLAKE2b compressions per change) are measured on a synthetic 1,000,000-coin workload; there is no evaluation at mainnet scale or under mainnet churn.
8. **Shadow integration:** the hook crate and patch in `integrations/rusty-kaspa-shadow/` run E-PMT inside `rusty-kaspa` at `68cf8a5` behind an opt-in flag. A tracker built or resumed in epoch `t` reproduces, from the opening block of epoch `t + 1` on, the commitments of a node running since activation. Errors turn the shadow off or trigger a rebuild, but a panic inside E-PMT stops the node, because `kaspad`'s panic hook exits before unwinding (`core/src/panic.rs`). The path that leaves `kaspad` unmodified is the sidecar plus the bridge over RPC. Proofs served in shadow mode are anchored only to the node's or sidecar's own root.
9. **Snapshot sync:** exercised only in process: against an honest simulated peer at 1,000,000 coins in the reference benchmark, and in tests and a fuzz target against peers that time out, omit or alter records. Peer-to-peer message framing is not specified.
10. **Proofs and review:** the soundness proofs (Section 10) have not been externally reviewed or machine-checked; fuzzing was 30 minutes per target for the 7 targets of implementation v0.9.9 (about 774 million inputs), with no crash, and v0.9.10 has 10 targets with no 30-minute figure claimed for them; and neither the design nor the code has had external review.
11. **Page size:** `PAGE_SIZE = 16` trades critical-path compressions against event-proof size; `docs/SPEC_DELTA_v2.3_v2.4.md` sets out the alternatives.

## 13. Rationale

- **Hash only.** The commitment uses only BLAKE2b, so its security does not rest on discrete logarithms or on the lattice assumptions behind homomorphic hashes such as LtHash.
- **Pipelining.** Updating a canonical trie on every block costs random I/O at Kaspa's block rates. Per block, E-PMT hashes only new leaves, diff pages, the diff tree, one MMR append and the header commitment: 1,101.34 compressions for a block of 500 removals and 500 inline additions (computed), 1.10 per change (measured). The trie is updated once per epoch from netted changes, so a coin created and spent within an epoch never reaches it.
- **One-block lag.** Carrying the selected parent's commitment (Section 8.5) keeps every encoding and test vector. The alternative, an MMR leaf identity derived from the selected parent instead of the block's own hash, would let a block carry the commitment to its own state, at the cost of new encodings and vectors.
- **Two delta slots.** The base snapshot lags by one epoch so its fold can run in the background; `delta_prev` covers the blocks between the base block and the current epoch, and `delta_curr` the current epoch.
- **`E = 100 * BPS`.** About 100 seconds at the nominal rate, an exact 432 epochs per finality window at every integer rate, and `E > ghostdag_k + 1` across the tabulated range, so a chain block crosses at most one epoch boundary (Section 8.1).
- **Crit-bit trie with counts and byte totals.** The trie is a function of the set alone, independent of insertion order, with depth at most 288. Committed counts and byte totals let snapshot sync check every expansion and record batch against the parent's totals, and let proofs be checked against the total count.
- **Digest widths.** Internal 48-byte digests give a generic collision bound of about `2^128` under BHT; the 32-byte header output fits the existing `utxo_commitment` field.
- **88-byte inline threshold.** `36 + 4 + 88 = 128`, so an inline leaf preimage is one BLAKE2b block; Schnorr pay-to-public-key entries (54 B) and the same with a KIP-20 covenant ID (86 B) fit (computed).
- **16-event pages under a Merkle tree.** Event proofs grow with `log m` rather than `m` in block size, for about 0.09 more critical-path compressions per change than the Spec v2.2 layout of flat 64-event pages and a hash chain (computed; `docs/SPEC_DELTA_v2.3_v2.4.md`).

## 14. Backwards Compatibility

- **Shadow mode.** No consensus change: nodes and sidecars compute E-PMT beside MuHash3072, and nothing they compute affects which blocks Kaspa accepts.
- **Coinbase commitment.** The header and MuHash3072 are unchanged. Nodes check the coinbase payload's miner data only for size (`verify_coinbase_transaction`, `consensus/src/pipeline/virtual_processor/utxo_validation.rs`; payload at most 204 bytes, miner script at most 150, `consensus/core/src/config/params.rs`, L613 to L614), so nodes that have not upgraded accept blocks whose extra data carries an E-PMT root. Enforcing the root narrows which blocks may be chain blocks: a non-compliant block is only made ineligible as a selected parent (`consensus/core/src/blockstatus.rs`, L18) and is still merged, so the rule is a soft fork that holds only under an enforcing hashrate majority (Section 15).
- **Header replacement.** The 32-byte `utxo_commitment` field keeps its size and position (`consensus/core/src/header.rs`, L165), but its meaning and the rule that validates it (`verify_expected_utxo_state`) change: it would commit to the selected parent's state (Section 8.5), where MuHash3072 commits to the block's own. Nodes that do not upgrade would disqualify every block carrying an E-PMT commitment from their selected chain (`consensus/src/pipeline/virtual_processor/processor.rs`, L456 to L461), so this path is a consensus hard fork.
- **Pruning-point sync.** `import_pruning_point_utxo_set` (`processor.rs`, L1526) checks the imported set against the pruning point's own header. Under E-PMT, `S(P)` is committed by the values carried by the selected children of chain blocks in the following epoch (Sections 8.5 and 9.6), so that check moves, and the transfer needs peer-to-peer messages for openings, expansion batches and records, which this specification does not define. A node whose pruning point precedes activation would still verify a MuHash3072 commitment, so nodes would need both checks until the pruning point passes activation.
- **Transactions and entries.** Transaction formats, scripts, signatures and `UtxoEntry` are unchanged. The entry encoding (Section 4.2) covers every field `write_utxo` serializes (`consensus/core/src/muhash.rs`, L55), including KIP-20 covenant IDs, and the reference conformance crate fails to compile if `UtxoEntry` gains a field.
- **Block rate.** A change of BPS changes `E`; see Section 8.1 and Section 12, item 1.

## 15. Deployment and Activation

The 32-byte output is the same on every path; only its carrier, and who checks it, differ. This specification defines no activation height, block or signalling for paths 2 and 3.

1. **Shadow mode (no fork).** Computing E-PMT beside MuHash3072 needs no protocol change and nobody's agreement, as a sidecar fed by `python/kaspad_bridge.py`. The opt-in patch in `integrations/rusty-kaspa-shadow/` does the same inside `rusty-kaspa`. The sidecar and bridge have run against a Testnet-10 node (`kaspad` v2.0.1) in short runs, the longest about 72 minutes, with roots that cover only coins created after the start (paper, Evaluation). Proofs are anchored only to the operator's own root and carry no consensus weight. Miners MAY publish the root in coinbase extra data; unenforced, such a root shows only that a miner published it, but the share of blocks carrying a correct one would show how many miners compute it, not that they would enforce it. Shadow mode is also how mainnet churn, fold time and reorganization depth would be measured.
2. **Coinbase commitment (soft fork).** MuHash3072 and the header stay. Each chain block's coinbase extra data carries a tagged E-PMT root of its selected parent's state (Section 8.5), so it lags the MuHash3072 commitment in the same header by one chain block; the root of the block's own state cannot be carried, because that state's MMR leaf holds the block's hash, which covers the coinbase payload. At least 35 bytes of extra data remain with the longest allowed miner script (computed from `params.rs`, L613 to L614); stock `kaspad` already starts the extra data with its version string (`rpc/service/src/service.rs`, L414), so the node, not the pool, places the root at a fixed offset. Upgraded nodes check it beside MuHash3072 in `verify_expected_utxo_state`, against the E-PMT commitment they computed for the selected parent. A failed check makes the block ineligible as a selected parent (`consensus/core/src/blockstatus.rs`, L18); the block is still merged, and its transactions and reward are processed (`calculate_utxo_state`). The rule therefore holds only while enforcing miners have a hashrate majority; otherwise upgraded and other nodes follow different selected chains and can disagree on the virtual UTXO state and on which of two conflicting transactions is accepted (reasoned from the code, not tested). A light client verifies the root through the coinbase transaction of a block it knows to be on the selected chain, by its Merkle path to `hash_merkle_root` (`consensus/core/src/merkle.rs`), and verifies proofs against it with the selected parent's blue score (Section 8.5). Snapshot sync after activation checks the imported set against both commitments, which keeps it bound by BLAKE2b if the rule was enforced by a majority when the committing block was mined. The miner's node needs the root of each template's selected parent, which it computed when it processed that parent, so a late fold blocks compliant templates on an epoch-opening parent. The tag, extra-data layout and activation signal are not defined, and the path is not analysed in full: the hashrate margin it needs, how long nodes that have not upgraded can stay on a divergent chain, and how competing branches crossing an epoch boundary each get their fold in time are open.
3. **Header replacement (hard fork).** At an activation block $A$, the initial state of Section 8.4 is built from $A$'s UTXO set. $A$ still carries MuHash3072; every later chain block carries the E-PMT commitment of its selected parent's state (Section 8.5), so the blocks whose selected parent is $A$ carry `C(S(A))`. This removes the MuHash3072 computation that path 2 keeps.

Paths 2 and 3 need the items of Section 12 resolved first, in particular the initial state, the reorganization depth and the fold deadline, and the choice to have no mutation cap (item 3).

## 16. Copyright

Copyright 2026 Stichting Kii Foundation. Licensed under MIT OR Apache-2.0, at your option.
