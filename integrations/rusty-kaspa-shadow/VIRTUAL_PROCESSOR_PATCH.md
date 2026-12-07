# Applying the shadow-mode patch to `rusty-kaspa` (`68cf8a5`)

`epmt-shadow-68cf8a5.patch` adds an opt-in E-PMT shadow commitment to `kaspad`. With `--epmt-shadow`, the virtual processor feeds each newly selected chain block's UTXO diff to E-PMT in its own RocksDB store. Nothing changes `header.utxo_commitment` or any consensus result; MuHash3072 stays authoritative. Without the flag nothing runs.

## Apply

Clone this repository next to `rusty-kaspa`, into a folder named `kaspa-epmt`: the patch's path dependencies expect that name.

```bash
git clone https://github.com/KaspaKii/Soliton kaspa-epmt
git clone https://github.com/kaspanet/rusty-kaspa && cd rusty-kaspa
git checkout 68cf8a5
git apply ../kaspa-epmt/integrations/rusty-kaspa-shadow/epmt-shadow-68cf8a5.patch
cargo build -p kaspad
./target/debug/kaspad --help | grep epmt
```

Cargo updates `Cargo.lock` for the E-PMT crate versions on the first build.

## What the patch does

- `Cargo.toml`: adds `kaspa-epmt` and `kaspa-epmt-virtual-hook` as path dependencies, and a `[patch]` section so the hook's `kaspa-consensus-core` and `kaspa-hashes` resolve to this checkout (otherwise the types do not match).
- `consensus/core/src/config/mod.rs`, `kaspad/src/args.rs`: the `--epmt-shadow` flag (default off) and `--epmt-shadow-pin-depth` (`0` = auto by UTXO count via `recommended_pin_depth`, or `1` to `24`, default `0`). `args.rs` uses the clap builder, so these are builder arguments.
- `consensus/src/pipeline/virtual_processor/epmt_shadow.rs` (new) and `processor.rs`: after `resolve_virtual` commits a virtual state, the stored per-chain-block diffs are applied oldest first, with header blue scores (the virtual's blue score can repeat, which E-PMT rejects). On an intra-epoch reorg the shadow rolls back in O(1) via `HybridEpmtEngine::rewind_to_blue_score` with zero RocksDB I/O; on a cross-epoch reorg it rewinds to the fork epoch's opening checkpoint and replays forward.
- The shadow store sits at `<consensus instance dir>/epmt-shadow` (with disk-spilled delta logs under `<dir>/delta-spill` above 64 MiB), so a staging and an active consensus instance never share a store. On restart it attempts verified cold-reopen from the persisted 90-byte `shadow_anchor` (replaying only blocks between the saved anchor and the current sink), falling back to a streaming zero-`BTreeMap` rebuild via RocksDB SST bulk load if absent, torn (`IncompleteEpochCommit`), otherwise not reopenable (no or malformed anchor, pin depth mismatch), or unreachable. The anchor is written in the same atomic final write as each fold commit (background folds and rewinds included), so it always describes the committed base. A non-empty store that cannot be reopened is cleared before the rebuild, never built over; if a replay fails, the tracker is shut down (joining any background fold) before the store is cleared.
- Any E-PMT error is logged and turns the shadow off for the rest of the run; block processing carries on.

## Status

- **Built:** on a clean copy of `68cf8a51` (2026-12-07), `cargo build -p kaspad` (debug) succeeds with the patch, with no warning from the patched files, and `kaspad --help` lists both flags. The new `epmt_shadow.rs` passes `cargo fmt --check` under `rusty-kaspa`'s `.rustfmt.toml`.
- **Tested:** `cargo test -p kaspa-consensus --lib` passes (80 passed, 1 ignored, with the smoke test below). `epmt-shadow-smoke-test.rs`, appended to `consensus/src/pipeline/virtual_processor/tests.rs` for a local run, builds 1,100 blocks on mainnet parameters plus a side chain that overtakes the tip inside the current epoch: the shadow initialises, crosses an epoch boundary, rewinds, replays and stays enabled.

## Known issues

- `kaspad`'s panic hook (`core/src/panic.rs`) exits the process before unwinding, so a panic inside E-PMT stops the node. A panic in a background fold job is caught and returned as `FoldPanicked` in processes without such a hook, but not inside `kaspad`. Errors are contained; panics are not.
- A cross-epoch reorg deeper than the retained 8-epoch undo window (or before the start anchor) turns the shadow off; routine intra-epoch tip reorgs roll back in O(1) even during the first epoch.
- Cold initialisation (when no resumable anchor exists) streams `utxo_set` directly into `from_unsorted_iter` + SST bulk load (no global `Vec` or `BTreeMap` copy), though it still holds the virtual read lock while scanning. With `--epmt-shadow-pin-depth 0` it first counts the UTXO set in one extra pass under the same lock, to pick the pin depth. Not measured at mainnet size.
- The lockfile change moves `blake2b_simd` from 1.0.2 to 1.0.5 for the whole workspace, including `kaspa-hashes`, even with the flag off. Review before use.
- Both crates link RocksDB: `rusty-kaspa` uses `rocksdb` 0.24, so `kaspa-epmt` accepts 0.24 or 0.25.
