# Soliton

Hash-based coin-state proofs for post-quantum vaults on Kaspa. A vault, its watchtower or a counterparty can check from block headers that a coin is in the UTXO set, that it is not, or that it was spent or created in a named recent block, against one 32-byte root built only from BLAKE2b.

Soliton's commitment scheme is E-PMT, the epoch-pipelined Patricia-Merkle commitment. The specification, code, crates and test vectors keep that name (`kaspa-epmt`, `epmt.py`). E-PMT is a proposed commitment to Kaspa's live UTXO set, which can be computed beside MuHash3072, carried in a block's coinbase payload, or replace MuHash3072 in the 32-byte block header field `utxo_commitment`. It uses BLAKE2b only. The base set is a canonical crit-bit Patricia-Merkle tree, folded once per epoch. Each block's diff is hashed into 16-event Merkleized pages, which a per-epoch Merkle Mountain Range accumulates. A chain block carries the commitment to its selected parent's state, one block behind MuHash3072, because a block's own state commits to its own hash. A verifier that has only the carrying block's header tries at most two candidate parent blue scores (`carried_parent_blue_scores`). This repository holds the specification, the paper and the reference implementation (Spec v2.4 revision 3, implementation v0.9.9).

**Status.** E-PMT is a proposal: it has not been submitted to the Kaspa KIP repository or accepted by Kaspa's developers, and has no KIP number. Shadow mode, which needs no protocol change, is the only path that runs today: the sidecar and bridge have run against a Testnet-10 node, and the `kaspad` patch builds on `rusty-kaspa` `68cf8a5` and passes that tree's consensus unit tests and a smoke test of 1,100 simulated blocks with an epoch boundary and a reorganization. Enforcing the root in consensus would need a soft fork (the root carried in the coinbase payload) or a hard fork (the root in the header field); neither is defined, and three questions are open before either: fold time at mainnet scale, undo depth and activation. Delta-log memory is only partly mitigated. The soundness proofs have not been externally reviewed. The aarch64 NEON hashing is the crate's only `unsafe` code. See the paper's Deployment and Limitations sections and section 15 of the specification.

**Author and licence.** Written by KiiLabs. Copyright 2026 Stichting Kii Foundation, a non-profit. Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option, including the specification and the paper. The KiiLabs logo (`paper/kiilabs-logo.png`) is not covered by these licences.

## Contents

| Path | What it is |
|---|---|
| `spec/KIP-EPMT-v2.4.md` | Specification in KIP layout (no KIP number). `vectors/epmt_vectors.json` is bound to it by SHA-256 as Annex A. |
| `paper/epmt_paper.tex`, `paper/epmt_paper.pdf` | The paper: LaTeX source, and the PDF built from it with Tectonic (`tectonic paper/epmt_paper.tex`). |
| `docs/SPEC_DELTA_v2.3_v2.4.md` | What Spec v2.3 and v2.4 changed, and what they cost in hash compressions. |
| `docs/BPS_HARD_FORK_TRANSITION.md` | How epoch numbering survives a block-rate hard fork; the schedule type is implemented, the activation trigger is open. |
| `python/epmt.py` | Python reference implementation and self-tests; regenerates both vector files. |
| `crates/kaspa-epmt` | Rust engine: in-memory and RocksDB-backed hybrid engine, undo journal, snapshot sync. |
| `crates/kaspa-epmt-verify` | `no_std` proof verifier (also built for `wasm32`). |
| `crates/kaspa-epmt-wasm`, `wasm-test/`, `sdk/ts/` | WASM wrapper crate, Node.js and browser checks (the browser page can also verify a proof fetched from the sidecar), and a typed TypeScript/ESM light-client module. |
| `crates/kaspa-epmt-sidecar`, `python/kaspad_bridge.py`, `python/epmt_cli.py` | Sidecar that computes E-PMT alongside a node, and a bridge that feeds it accepted UTXO diffs from `kaspad` v2.0.1 (`--start-point live` on a running network). Ingest is off by default. |
| `crates/kaspa-epmt-conformance` | Checks the UTXO entry encoding against `rusty-kaspa` at commit `68cf8a5`. |
| `crates/kaspa-epmt-bench` | 1,000,000-coin benchmark; reports hash counts per change, store sizes and timings. |
| `integrations/rusty-kaspa-shadow/` | Shadow-mode hook crate and a patch for `rusty-kaspa`, which compute E-PMT inside the node without touching the header. |
| `fuzz/` | Seven `cargo-fuzz` targets over the decoders and verifiers. |
| `vectors/` | Cross-language test vectors: `epmt_vectors.json` and `epmt_lag_vectors.json` (Annex A; the second pairs each block with the commitment it carries) and `epmt_schedule_vectors.json` (a two-segment epoch schedule). |

## Proofs are inclusion-only

A `DeltaEventProof` proves only that a removal or addition happened in a given block inside `delta_curr` or `delta_prev`. It does not prove that an added coin is still unspent in later blocks. Membership and non-membership at a finalized snapshot are proved against `base_block(H)` with base proofs (`verify_proof`, `verify_batch_proof`).

## What is measured

Figures are labelled as measured (deterministic, from this repository's own runs), computed (arithmetic from the encoding) or not measured.

- **Measured, hash counts:** at 1,000,000 coins and 1,000 changes per block, the BLAKE2b compressions per change are 1.10 on the block-validation path, plus 1.70 (E = 250) or 0.79 to 0.81 (E = 1,000) in the background fold. Page store: 148.90 MiB over 65,536 pages.
- **Measured, proof sizes** (Python self-test): 1,197 B and 2,083 B delta-event proofs on a 10,000-mutation block; a 50-key batch proof 55.7% smaller than 50 single proofs on a 5,000-coin tree. The saving falls as the set grows.
- **Measured, adversarial checks:** 106,637 mutated proofs (55,217 proof mutants and 51,420 schedule mutants), none accepted. Seven fuzz targets: 30 minutes each on v0.9.9 (about 774 million inputs), with no crash.
- **Not measured:** absolute wall-clock latency, mainnet-scale state and mainnet UTXO churn. The paper's evaluation appendix gives timing comparisons as ratios between builds on one machine.

## Run the checks

```bash
./run_v099_gates.sh
```

The script runs six gates: the Python self-tests and vector reproduction, the `no_std` and WASM builds with the workspace tests, the `rusty-kaspa` conformance and shadow-hook tests, a 30 s run of each fuzz target, the 1,000,000-coin RocksDB bench, and the release build and tests; gate 1b checks the one-block lag, the light-client rule and that no epoch mutation cap remains. Gate 7 is optional: with `EPMT_LIVE_WRPC` set to a `kaspad` JSON-wRPC URL (and `EPMT_LIVE_PYTHON` to a Python that has `websockets`), it runs the bridge with `--start-point live` against that node for three minutes. In a git checkout the script refuses to run on uncommitted changes and records the commit it ran on. It needs Rust, Python 3, and optionally `wasm-pack`, Node.js, nightly Rust with `cargo-fuzz`, and the `wasm32-unknown-unknown` target. `./run_fuzz_long.sh` runs each fuzz target for 30 minutes.

## Limitations

- The undo journal keeps 8 epochs by default (`max_undo_epochs`), which covers reorgs of about 13 minutes at 10 BPS; a deeper reorg returns `UndoWindowUncovered`, and the node must rebuild or resync.
- The state after the block that opens an epoch waits for the background fold of the previous epoch; its commitment is carried by that block's selected children.
- There is no epoch mutation cap: any cap that can be reached halts the chain. An epoch's churn is bounded only by Kaspa's block limits, and a heavy epoch costs fold time, which is not measured at mainnet scale.
- Snapshot sync has been exercised only in-process against an honest simulated peer.
- The sidecar and bridge have run against Testnet-10 in short runs, the longest about 72 minutes, with roots that cover only coins created after the start.
- The coinbase soft-fork path is analysed only by reasoning from the code and in an idealised zero-delay model (paper, Deployment): a non-compliant block is still merged, so the rule holds only while the enforcing share, net of stalled hashrate, stays above one half, and delay, adversarial release timing and selfish mining are not analysed.
- `blake2b_simd` has SIMD backends only for x86 (SSE4.1, AVX2). On aarch64 CPUs with the SHA3 extension, Apple silicon included, the batched hashing paths use this crate's own NEON BLAKE2b, checked against the portable code by tests; setting `EPMT_PORTABLE_BLAKE2B` turns it off. On `wasm32` the hashing is portable code.
