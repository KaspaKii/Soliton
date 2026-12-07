# BPS Hard-Fork Transition Design Note

Status: The schedule type and its validation are implemented in the reference implementation (single segment by default); the activation trigger is open (section 5). Spec v2.4 and `vectors/epmt_vectors.json` still describe a single fixed `epoch_width` per chain; the two-segment behaviour is pinned by the separate `vectors/epmt_schedule_vectors.json` (section 6). All figures below that are not quoted from `rusty-kaspa` are computed by arithmetic, not measured.

## 1. Grounding in `rusty-kaspa` (`68cf8a5`)

In `rusty-kaspa` commit `68cf8a5` (`consensus/core/src/config/bps.rs`), GHOSTDAG $k$ and finality depth are defined for integer block rates **1 to 32 BPS only**:
- `1 BPS`: `ghostdag_k = 18`, `finality_depth = 43,200` (12 hours)
- `10 BPS` (current mainnet): `ghostdag_k = 124`, `finality_depth = 432,000` (12 hours)
- `25 BPS`: `ghostdag_k = 288`, `finality_depth = 1,080,000` (12 hours)
- `32 BPS`: `ghostdag_k = 362`, `finality_depth = 1,382,400` (12 hours)

`finality_depth()` is `BPS * FINALITY_DURATION` with `FINALITY_DURATION = 43_200` (`consensus/core/src/config/constants.rs`). Rates above 32 BPS (such as 100 BPS) are **projections**, not defined in `rusty-kaspa` `68cf8a5`. Any future BPS hard fork (for example, `10 -> 32 BPS`, or a projected higher rate) changes `ghostdag_k`, `finality_depth`, and the E-PMT epoch width $E = 100 \times \text{BPS}$.

The `ghostdag_k()` table covers 1 to 32 BPS, but `target_time_per_block()` in the same file panics unless BPS divides 1,000, so at `68cf8a5` a `Bps<BPS>` configuration builds only for 1, 2, 4, 5, 8, 10, 20 and 25 BPS. The 32 BPS figures in this note are arithmetic illustrations of the schedule, not a rate `rusty-kaspa` can be configured for at that commit.

## 2. Why Naive `epoch_id = blue_score / E` Breaks Across a BPS Hard Fork

Under Spec v2.4's fixed-rate rule, `epoch_id(B) = blue_score(B) / E` where $E = 100 \times \text{BPS}$ satisfies two invariants:
1. $E > k + 1$ so consecutive selected-chain blocks satisfy $\Delta e = \text{epoch\_id}(B) - \text{epoch\_id}(\text{parent}(B)) \in \{0, 1\}$ (rejecting $\Delta e \ge 2$).
2. $E \mid D_{\text{finality}}$ so the pruning/finality depth is an exact integer multiple of epochs (computed: 432 epochs = 12 hours).

If a hard fork switches `E` from $E_0 = 1{,}000$ (10 BPS) to $E_1 = 3{,}200$ (32 BPS) at some activation `blue_score` $B_{\text{hf}}$ while keeping the formula `blue_score / E`:
- **Epoch regression:** At $B_{\text{hf}} = 100{,}000{,}000$, `epoch_id` jumps *backwards* from `100,000` (`100_000_000 / 1_000`) to `31,250` (`100_000_000 / 3_200`) (computed), which the engine rejects with `EpochRegression` (`crates/kaspa-epmt/src/hybrid.rs`), and breaking every `epoch_id`-keyed anchor, undo journal entry, and verifier proof.
- **Epoch skip on rate decrease:** If a test network ever decreased $E$, `epoch_id` would jump forward by $\Delta e \gg 1$, which the engine rejects with `EpochJumpExceeded`.
- **Verifier ambiguity:** A stateless verifier receiving `(header_commitment, parent_blue_score, proof)` would not know which $E$ applied to `parent_blue_score` unless the schedule is deterministic from consensus parameters. (The blue score is the selected parent's: a block carries its parent's commitment, Spec Section 8.5.)

## 3. Piecewise Epoch Schedule (`EpochSchedule`)

Replace scalar `epoch_width` with a static, consensus-defined, strictly increasing list of segments:
```text
EpochSegment_j = {
    start_blue_score: u64,   // B_j (B_0 = 0)
    start_epoch_id:   u64,   // e_j (e_0 = 0), derived, never chosen
    epoch_width:      u64,   // E_j
}
```

The schedule is a consensus constant: it does not depend on any block of the chain, so every branch, every node and every stateless verifier computes the same `epoch_id` for the same blue score.

### Construction and validation

The segment triple carries no GHOSTDAG $k$ or finality depth, so the per-segment rules are checked when the schedule is built, from node-side parameters:
```text
SegmentParams_j = { start_blue_score: B_j, epoch_width: E_j, ghostdag_k: k_j, finality_depth: F_j }
```
- $k_j$ is the largest GHOSTDAG $k$ in force for any block whose blue score lies in segment $j$, and $F_j$ the finality depth the width must divide. When two finality depths apply inside one segment, the width must divide both; the constructor checks the one supplied.

`EpochSchedule::new(&[SegmentParams])` (node side) derives every $e_j$ and enforces, with a typed `ScheduleError` per rule:
1. $B_0 = 0$ (`FirstSegmentNotAtGenesis`).
2. $B_{j+1} > B_j$ (`NotIncreasing`).
3. $(B_{j+1} - B_j) \bmod E_j = 0$ (`Misaligned`).
4. $E_j > k_j + 1$ (`WidthNotAboveK`).
5. $F_j \ne 0$ and $E_j \mid F_j$ (`WidthNotDividingFinality`).
6. $E_{j+1} > k_j + 1$ (`NextWidthNotAboveK`).
7. $E_j > k_{j+1} + 1$ (`PrevWidthNotAboveK`): the same bound with the new $k$, for the lag window in which the old width is still in force while the larger $k$ already applies.

and derives the starting epoch index uniquely as:
```text
e_{j+1} = e_j + (B_{j+1} - B_j) / E_j
```

A light client does not know $k$, so `EpochSchedule::from_segments` (and `from_flat_triples`, the WASM wire form) checks structure only: $B_0 = e_0 = 0$, non-zero widths, rules 2 and 3, and that every supplied $e_j$ equals the derived value (`StartEpochMismatch`). Supplying $e_j$ is redundant by design; it is kept on the wire only so a verifier can reject a mistyped schedule.

### Epoch Lookup Function
For any block with `blue_score` $b$, let $j$ be the largest index with $B_j \le b$. Then:
```text
epoch_id(b) = e_j + (b - B_j) / E_j
```
For the single-segment schedule `[(0, 0, E)]`, `epoch_id(b) == b / E`, so single-segment chains match Spec v2.4 byte for byte. By construction $e_j \le B_j$, hence `epoch_id(b) <= b`: the lookup cannot overflow or divide by zero.

### Properties Preserved Across the Hard Fork
1. **Contiguous epochs, $\Delta e \in \{0, 1\}$:** Let $p < B_{j+1} \le b$ be a selected-chain parent and child with $b - p \le k + 1$, where $k$ is the $k$ in force at the crossing. Then $b - B_{j+1} < k + 1 < E_{j+1}$ gives `epoch_id(b) = e_{j+1}`, and $p > B_{j+1} - E_j$ (from $E_j > k + 1$) gives `epoch_id(p) = e_{j+1} - 1`. So the crossing block opens epoch $e_{j+1}$ with $\Delta e = 1$. Rules 4 and 6 give exactly this when the crossing happens under $k_j$; rule 7 gives it when the larger $k_{j+1}$ is already in force ($p > B_{j+1} - E_j$ from $E_j > k_{j+1} + 1$); section 4 covers the activation trigger.
2. **No pipeline stall or special-case flush (implemented and tested):** The block that crosses $B_{j+1}$ is a normal epoch-opening block $O_{e_{j+1}}$: `delta_prev` from epoch $e_{j+1} - 1$ (already folded asynchronously) swaps into `base_tree`, and `delta_curr` (the old-width epoch $e_{j+1} - 1$ blocks plus the opening block) promotes to `delta_prev` and folds in the background during epoch $e_{j+1}$.
3. **Stateless proof verification (implemented):** `verify_proof_with_schedule`, `verify_batch_proof_with_schedule`, `verify_delta_event_proof_with_schedule` and `verify_opening_bytes_with_schedule` replace `parent_blue_score / epoch_width` with `schedule.epoch_id(parent_blue_score)` (and the delta verifier maps the event block's blue score the same way, so a `DeltaPrev` block can sit in an epoch of a different width from the header). The scalar functions remain and behave as before.
4. **Undo journal continuity (tested):** Because `epoch_id` stays contiguous (`..., e_{j+1} - 1, e_{j+1}, e_{j+1} + 1, ...`) and the undo journal and engine checkpoints are keyed by `epoch_id` only (the rewind window is W = 8 epochs from the tip), `HybridPmt`'s inverse-op undo journal handles reorgs that cross the boundary without changes to its logic.

## 4. Activation Trigger: DAA Score vs Blue Score

In `rusty-kaspa` `68cf8a5`, fork activation is keyed by DAA score, not blue score: `ForkActivation::is_active(current_daa_score)` in `consensus/core/src/config/params.rs`, which `crescendo_activation` uses, and fork-dependent parameters are `ForkedParam<T>` values selected by `ForkedParam::get(daa_score)` in the same file.
- Because `blue_score` and `daa_score` do not advance 1:1 (red blocks do not increment `blue_score` while all blocks increment `daa_score`, and mergeset sizes vary), a `daa_score`-triggered BPS change will generally NOT fall on an exact `blue_score % E_old == 0` boundary.

### Option A (deferred epoch-boundary switch) does not fit a static schedule
Option A sets $B_{j+1} = \lceil b_{\text{first}(D_{\text{hf}})} / E_j \rceil \cdot E_j$, where $b_{\text{first}}$ is the blue score of the first selected-chain block with `daa_score >= D_hf`. That makes $B_{j+1}$ a function of the chain: competing branches can reach `D_hf` at different blue scores and so disagree on the schedule, and a stateless verifier cannot evaluate `epoch_id` without chain state. It contradicts the static consensus constant of section 3 and is not implemented. It is recorded here only so the trade-off is visible.

### Option B (pre-committed, aligned blue-score trigger) fits the type
Pre-commit an explicit `blue_score` trigger $B_{j+1} \equiv 0 \pmod{E_j}$ for the E-PMT width change, set as a consensus constant alongside the DAA-score BPS activation. This is what `EpochSchedule` implements. Two caveats, both computed from the section 1 figures:
1. **Divisibility across the fork.** With $E = 100 \times \text{BPS}$, the new width must also divide the finality depth still in force between $B_{j+1}$ and the DAA-score BPS activation. For `10 -> 20 BPS` it does ($432{,}000 \bmod 2{,}000 = 0$), for `10 -> 32 BPS` it does ($432{,}000 \bmod 3{,}200 = 0$), but for `10 -> 25 BPS`, a pair `rusty-kaspa` can configure, it does not: $432{,}000 \bmod 2{,}500 = 2{,}000$. The constructor rejects such a segment with `WidthNotDividingFinality`. The options are a width that divides both finality depths, an explicit decision that divisibility may lapse for the transition window (open question 2), or an intermediate segment.
2. **The lag case.** A pre-committed blue score cannot be guaranteed to precede the DAA activation: if the BPS increase activates first, blocks are produced under $k_{\text{new}}$ while the old width $E_j$ still applies, so segment $j$ must carry $k_j = k_{\text{new}}$ and rule 4 then requires $E_j > k_{\text{new}} + 1$. That holds for `10 -> 32 BPS` ($E_{10} = 1{,}000 > k_{32} + 1 = 363$) and `10 -> 25 BPS` ($1{,}000 > 289$), but not for `1 -> 10 BPS` ($E_1 = 100 < k_{10} + 1 = 125$), which the constructor rejects with `WidthNotAboveK`. In the lag window the new finality depth may also not be a multiple of the old width: for `10 -> 32 BPS`, $1{,}382{,}400 \bmod 1{,}000 = 400$.

## 5. Open Questions

1. **Trigger field:** Is a pre-committed `blue_score`-aligned E-PMT width transition (Option B) acceptable, and how far ahead of the DAA-score BPS activation should it be set so the lag case does not arise in practice?
2. **Pruning-point & finality-depth alignment across the fork:** During the 12-hour transition window after a BPS increase, `finality_depth` transitions from $43{,}200 \times \text{BPS}_{\text{old}}$ to $43{,}200 \times \text{BPS}_{\text{new}}$ blocks. How should pruning-point selection ensure the pruning point $P$ remains an E-PMT epoch-opening block $O_k$ (or is non-opening pruning-point sync with bounded intra-epoch delta replay preferred), and may $E \mid D_{\text{finality}}$ lapse inside that window (section 4, caveat 1)?
3. **Rates beyond 32 BPS:** `rusty-kaspa` `68cf8a5` defines GHOSTDAG $k$ only for `1..=32` BPS. Any rate above 32 BPS (e.g. 100 BPS or DAGKnight variable-rate consensus) needs consensus-defined bounds on maximum single-step `blue_score` jump $\Delta b_{\max}$ so the invariant $E > \Delta b_{\max}$ can be proven.
4. **Header activation path:** Should L1 activation replace `header.utxo_commitment` directly at a clean epoch boundary (requiring a simultaneous one-time cutover from MuHash3072), or run in dual/shadow mode first?

## 6. Reference Implementation

- Type and validation: `EpochSegment`, `SegmentParams`, `EpochSchedule` (`single`, `new`, `from_segments`, `from_flat_triples`, `epoch_id`, `epoch_width_at`, `segment_at`) and `ScheduleError` in `crates/kaspa-epmt-verify/src/lib.rs` (`no_std` + `alloc`), re-exported by `kaspa-epmt`; mirrored by `EpochSchedule`, `SegmentParams` and `ScheduleError` in `python/epmt.py`.
- Engines: `EpmtState::from_genesis_with_schedule`, `HybridEpmtEngine::from_genesis_with_schedule` and `HybridEpmtEngine::from_hybrid_with_schedule` take `&[SegmentParams]`, so an engine is never built from a structure-only schedule; the existing constructors build the single segment `[(0, 0, E)]` and behave as before.
- WASM: `verify_proof_sched_wasm`, `verify_batch_proof_sched_wasm`, `verify_delta_event_proof_sched_wasm` and `verify_opening_sched_wasm` take the schedule as a flat `[B_0, e_0, E_0, B_1, e_1, E_1, ...]` array of `u64`.
- Vectors: `python3 -I python/epmt.py --export-schedule-vectors <path>` writes `vectors/epmt_schedule_vectors.json`: $k = 2$, segments `(0, 0, 5)` and `(20, 4, 8)`, blue-score steps of 1 to 3 crossing from 19 to 21 (no block on the boundary), per-block commitments and openings, base and batch proofs on both sides of the boundary, and `DeltaPrev` proofs whose blocks lie in the width-5 epoch under a width-8 header, which the schedule verifier accepts and both scalar verifiers (widths 5 and 8) reject.
- Not covered: `snapshot_sync*` still take a scalar `epoch_width`; the trigger choice and the transition-window divisibility remain open (section 5).
