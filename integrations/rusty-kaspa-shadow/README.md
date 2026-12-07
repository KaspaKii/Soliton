# Shadow-mode integration with `rusty-kaspa`

Runs E-PMT inside `kaspad`'s virtual processor, behind an opt-in `--epmt-shadow` flag, without committing E-PMT into block headers (MuHash3072 stays authoritative). The aim is to measure E-PMT on real blocks: critical-path cost next to MuHash3072, RocksDB write volume and memory inside the node, reorg handling, and epoch mutation churn.

## Contents

- `kaspa-epmt-virtual-hook/`: the adapter crate. It maps `rusty-kaspa` UTXO entries to E-PMT keys and entries (destructuring `UtxoEntry` without a wildcard, so a new field fails the build), wraps `HybridEpmtEngine`, and provides `apply_virtual_diff`, `rewind_for_reorg` and `metrics()`.
- `epmt-shadow-68cf8a5.patch`: the patch for `rusty-kaspa` at commit `68cf8a5`. See `VIRTUAL_PROCESSOR_PATCH.md` for how to apply it, what it changes, its status and its known issues.
- `epmt-shadow-smoke-test.rs`: an in-process smoke test used to check the patch; not part of it.

## Check the hook crate

```bash
cd integrations/rusty-kaspa-shadow/kaspa-epmt-virtual-hook
RUSTFLAGS='-D warnings' cargo test
```

The test passes with the default RocksDB feature and with `--no-default-features`. The patch's smoke test (`epmt-shadow-smoke-test.rs`) opens, restarts and rebuilds a RocksDB-backed shadow inside `kaspa-consensus`. The sidecar and bridge, which need no patch, have run against a Testnet-10 node in short runs (see the paper's Evaluation section).
