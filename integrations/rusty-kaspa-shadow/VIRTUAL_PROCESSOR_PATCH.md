# Applying the shadow-mode patch to `rusty-kaspa` (`68cf8a5`)

**Opt-in, off by default.** This revision of the patch matches the engine and hook crate held here (0.9.10) and was tested as described under Status. MuHash3072 stays authoritative, and the patch changes no consensus result. The sidecar plus the bridge over RPC needs no change to `kaspad` (see the top-level README).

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

The patch carries the `Cargo.lock` entries for the E-PMT crates at 0.9.10; with another checkout of this repository Cargo updates them on the first build.

## What the patch does

- `Cargo.toml`: adds `kaspa-epmt` and `kaspa-epmt-virtual-hook` as path dependencies, and a `[patch]` section so the hook's `kaspa-consensus-core` and `kaspa-hashes` resolve to this checkout (otherwise the types do not match).
- `consensus/core/src/config/mod.rs`, `kaspad/src/args.rs`: the `--epmt-shadow` flag (default off) and `--epmt-shadow-pin-depth` (`0` = auto by UTXO count via `recommended_pin_depth`, or `1` to `24`, default `0`). `args.rs` uses the clap builder, so these are builder arguments.
- `consensus/src/pipeline/virtual_processor/epmt_shadow.rs` (new) and `processor.rs`: after `resolve_virtual` commits a virtual state, the stored per-chain-block diffs are applied oldest first, with header blue scores (the virtual's blue score can repeat, which E-PMT rejects). Each applied block's commitment is logged at debug level (`epmt-shadow block <hash> bs <blue score> commit <commitment>`), and a metrics line at info level every 100 blocks.
- **Where the tracker starts.** The tracker never starts at the sink. Let `e` be the sink's epoch and `t = max(e - 3, 0)`; the opening block `O_t` of epoch `t` is the lowest selected-chain block with blue score in epoch `t`.
  - Fresh build: the sink's UTXO set is stepped back along the selected chain to the set after `O_t`, using the stored diffs of the chain blocks above it (`ShadowStepBack`); the tracker is built there by a streaming zero-`BTreeMap` build with RocksDB SST bulk load, and the chain blocks from `O_t` to the sink are replayed. Only right after a pruning-point sync, when `O_t` lies below the pruning point, does it build at the sink instead.
  - Restart: the store is reopened from its persisted `shadow_anchor`, a 123-byte v2 record (version byte, block hash, blue score, `base_id`, pin depth and a digest of the epoch parameters). The anchor names the block whose post-state the store's pages hold. With the two-epoch pipeline that is the committed base of the next epoch, not of the epoch that block opens, so a reopen does not resume at the anchor. It picks `t` as close to `e - 3` as the store's undo journal allows, finds `O_t` on the anchor's chain, checks that `O_t` is still on the sink's selected chain, rolls the pages back to `O_t` with the journal (rewriting the anchor in the same write) and replays the chain blocks from `O_t` to the sink.
  - Either way the commitments equal those of a node running since activation from the opening block of epoch `t + 1` on, which is at or below the sink. Commitments of blocks in epoch `t` itself, logged during the replay, are not (they use a different base).
  - A store that cannot be resumed is cleared and built afresh: a torn commit, a missing, malformed or earlier-format anchor (such as the 90-byte v0.9.9 record), other epoch parameters or pin depth, an anchor that is unknown, above the sink or more than 4 epochs below it, a journal that does not reach an epoch below the sink's, an `O_t` that a reorg while the node was down has taken off the selected chain, or a failed replay. A non-empty store is never built over; the tracker is shut down (joining any background fold) before the store is cleared.
- **Reorgs.** A reorg whose split lies in the current epoch rolls back in O(1) from in-memory checkpoints with zero RocksDB I/O. A deeper one rewinds the store to the opening checkpoint of the latest retained epoch at or below the split and replays forward. After a build or restart the tracker holds checkpoints at the opening blocks of epochs `t + 1` to `e`, so a reorg up to `E + 1` blue scores below the sink rewinds in place; from then on the window grows to the engine's 8 epochs. A reorg below what the tracker holds (`UndoWindowUncovered`) clears the store and rebuilds at the new sink, as above. Rebuilds are bounded by a back-off: at most 5 attempts, the first at once and each later one allowed 30 s, 60 s, 120 s and 240 s after the previous; the count resets once a rebuilt tracker has crossed an epoch boundary. When the attempts are spent the shadow turns off for the rest of the run.
- The shadow store sits at `<consensus instance dir>/epmt-shadow` (with disk-spilled delta logs under `<dir>/delta-spill` above 64 MiB), so a staging and an active consensus instance never share a store. The anchor is written in the same atomic final write as each fold commit (background folds included); a rewind writes one only if the rewound base matches its checkpoint.
- Any other E-PMT error (a failed background fold, a rewind that did not reproduce its checkpoint, a store error) is logged and turns the shadow off for the rest of the run; block processing carries on.

## Status

All runs on Apple M1 Max, on a clean copy of `68cf8a51`, 2026-12-07.

- **Built:** the patch applies with `git apply --check`; `cargo build --release -p kaspad` succeeds with no warning from the patched files, and `kaspad --help` lists both flags. `epmt_shadow.rs` passes `cargo fmt --check` under `rusty-kaspa`'s `.rustfmt.toml`.
- **Unit tests:** `cargo test -p kaspa-consensus --lib` passes (80 passed, 1 ignored, with the smoke test below).
- **Smoke test** (`epmt-shadow-smoke-test.rs`, appended to `consensus/src/pipeline/virtual_processor/tests.rs` for a local run; 1 BPS parameters, so `E = 100`). Three in-process nodes get the same blocks: one runs with the shadow from genesis; one is stopped at blue score 450 (mid-epoch) and reopened on its store; one runs without the shadow and is reopened with it, so it builds afresh. The test checks that both shadows are active and that their commitments equal the first node's after each block from the restart on: through a depth-3 reorg right after it, at the sink of a reorg whose split (blue score 150) lies below what the restarted trackers hold, which both answer with a rebuild, and for 120 blocks after it, across the next epoch boundary.
- **Simnet run** (measured: one single-parent chain of coinbase-only blocks under 10-BPS parameters, `E = 1000`; one run). A patched node followed the chain to blue score 9,200 and was restarted five times: clean stops at blue scores 1,500, 2,500 and 5,680, and `SIGKILL` while blocks were being submitted at 3,581 and 5,280. A second patched node, connected to it and never restarted, served as the reference. Right after the restart at 5,680 a side chain made a depth-2 reorg; the shadow rewound in place and stayed on. A side chain forked at blue score 1,500 then overtook the chain (a reorg of about 4,200 chain blocks); the restarted node rebuilt at the new sink rather than turning off, and followed the chain for another 3,400 blocks. Of the restarted node's logged commitments (replays included), 20,435 are of blocks above the epoch it last built or resumed at, and all equal the reference's for the same block. A third node, copied from the chain with its shadow store removed, built afresh at epoch 6 and matched the reference at all 2,202 of the blocks it logged above that epoch (every one the reference also saw).

## Known issues

- `kaspad`'s panic hook (`core/src/panic.rs`) exits the process before unwinding, so a panic inside E-PMT stops the node. A panic in a background fold job is caught and returned as `FoldPanicked` in processes without such a hook, but not inside `kaspad`. Errors are contained; panics are not.
- Building, resuming and rebuilding run on the virtual-processor thread. A build steps back and replays up to about four epochs of chain blocks (4,000 at 10 BPS) and scans the virtual UTXO set while holding the virtual read lock; with `--epmt-shadow-pin-depth 0` it first counts the set in one extra pass under the same lock, to pick the pin depth. The step-back holds one map entry per key the stepped-back blocks touch. Not measured at mainnet size.
- A rebuild after a deep reorg runs at whatever sink the virtual processor resolves next, which during a sync can be an intermediate sink; the tracker then follows the chain as usual.
- The lockfile change moves `blake2b_simd` from 1.0.2 to 1.0.5 for the whole workspace, including `kaspa-hashes`, even with the flag off. Review before use.
- A restart checks the store against its own anchor's `base_id` only; a store that is internally consistent but wrong is not detected until its commitments are compared with another node's.
- Both crates link RocksDB: `rusty-kaspa` uses `rocksdb` 0.24, so `kaspa-epmt` accepts 0.24 or 0.25.
