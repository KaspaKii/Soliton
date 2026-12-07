# Changelog

## 0.9.9 (Spec v2.4 revision 3)

First public release.

- Rust engine (`kaspa-epmt`): the E-PMT state transition in memory and over RocksDB, with a background fold once per epoch, an undo journal of 8 epochs for reorganizations, chunked fold commits behind an in-progress marker, so a store torn by a crash is rejected on reopen, cold reopen checked against an expected `base_id`, delta logs that can spill to disk, top-down snapshot sync, and a four-message NEON BLAKE2b on aarch64 CPUs with the SHA3 extension.
- Proof verifier (`kaspa-epmt-verify`): `no_std`, also built for WASM, for base, batch and delta-event proofs and epoch openings, with the light-client rule of Spec Section 8.5 (`carried_parent_blue_scores`) and epoch schedules across block-rate hard forks.
- Python reference implementation (`python/epmt.py`) with self-tests, which generates the cross-language test vectors; `vectors/epmt_vectors.json` and `vectors/epmt_lag_vectors.json` are bound to the specification by SHA-256 as Annex A.
- Sidecar (`kaspa-epmt-sidecar`) that computes E-PMT beside a node and serves proofs, snapshots and Prometheus metrics, fed by a bridge from `kaspad` v2.0.1 (`python/kaspad_bridge.py`), with a command-line client (`python/epmt_cli.py`).
- Shadow-mode patch for `rusty-kaspa` at `68cf8a5` and its hook crate: behind `--epmt-shadow`, the virtual processor computes E-PMT beside MuHash3072 without changing the header.
- TypeScript/ESM light-client module (`sdk/ts/`) over the WASM verifier, and a browser page (`wasm-test/`) that checks the vectors and a proof fetched from the sidecar.
- Gates (`run_v099_gates.sh`): Python self-tests and vector reproduction, `no_std` and WASM builds, workspace tests, `rusty-kaspa` conformance, a short run of each fuzz target and the 1,000,000-coin benchmark; optional gate 7 runs the bridge against a node.
- Fuzzing: seven `cargo-fuzz` targets over the decoders and verifiers, 30 minutes each on this release, about 774 million inputs, no crash.
