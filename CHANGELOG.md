# Changelog

## Unreleased

Storage (no encoding, vector or hash change; the pin depth is local storage layout):

- `recommended_pin_depth(n)` is the smallest L in 16 to 24 with n <= 32 * 2^L, so pages hold 16 to 32 coins on average from about 1M to 537M coins. It replaces a table that stopped at L = 21 above 32M coins. 10M coins now get L = 19 (was 20). L = 24 is the largest depth the engine accepts; its in-RAM top levels take at most 2.25 GiB (computed), reached only above 2^29 coins.
- The bench defaults to the recommended depth (`--hybrid-pin-depth 0`; an explicit value still applies), and the shadow hook's in-memory and `open_or_init_rocksdb` builds use it instead of a fixed 16. The kaspad patch already passed the counted UTXO set and is unchanged.
- Each fold records its page reads, writes, deletions and undo bytes (`FoldIo`, `HybridPmt::last_fold_io`, `HybridEpmtEngine::fold_io`); the bench prints them on a `FOLD-IO` line.

## 0.9.10 (Spec v2.4 revision 4; encodings and all three vector files unchanged)

Fix release. Fixes first, then breaking changes.

Fixed (these affect v0.9.9; upgrade sidecars and shadow nodes):

- A shadow store reopened after a background fold could log wrong commitments, without an error, until the next epoch opening block. v0.9.10 resumes below the sink and replays, and rebuilds v0.9.9 stores.
- A reorganization of the block the shadow was built at turned the shadow off. The shadow is now built below the sink, so such a reorganization rewinds in place, and one deeper than the retained checkpoints triggers a rebuild.
- One snapshot records request could make the sidecar send the whole base set; responses are now capped.
- A crafted batch proof could make the verifier allocate tens of megabytes; it now uses O(|K| + 288) memory.
- Verifiers could return an entry that Spec Section 4.2 makes invalid; returned entries are now checked.
- A corrupted delta-log spill file was folded without detection; spill files now carry a checked trailer.

Breaking:

- Stores written by v0.9.9 do not reopen: the anchor is now a 123-byte v2 record that includes a digest of the epoch parameters, and an earlier or foreign store is cleared and rebuilt. A store written under other parameters is refused.
- Epoch schedules must satisfy `E_j > k_{j+1} + 1` as well as the earlier rules (`ScheduleError::PrevWidthNotAboveK`), in Rust and Python.
- Python `from_genesis` and `validate_epoch_width` require `epoch_width`, `ghostdag_k` and `finality_depth`.
- `verifyCarriedOpening` (SDK, WASM) requires `expectedBaseBlockHash`; SDK hex and outpoint parsing is strict (lowercase hex, even length, txid of 64 hex characters, index an integer in [0, 2^32 - 1]).
- `snapshot_sync` takes the expected base block hash as a required input; the bounded and hybrid variants accept it as an option, and Spec Section 9.6 requires callers to pass it.
- Sidecar ingest requires `parent_block_hash` after the first block (409 otherwise); v0.9.9 assumed the tip.
- The sidecar refuses a snapshot records response over 4,096 records or 1 MiB of entry bytes, unless it is a single record, with 413.

Engine, restart and reorganization:

- A reopened or freshly built shadow resumes three epochs below the sink: the store is rolled back with its undo journal and replayed forward. Commitments after a restart match a continuously running engine from the opening block of the epoch after the resume point on (clean stop, stop before commit, kill mid-commit, synchronous and background fold).
- The rewind window is W = 8 epochs from the tip, unaffected by earlier rewinds; the engine retains 2W + 1 epochs of checkpoints and undo records. A fresh build starts at the opening block of epoch e - 3, and a reorg deeper than the window triggers a rebuild with back-off (5 attempts, base 30 s, doubling).
- Delta-log spill files carry a 48-byte header per record and a 48-byte BLAKE2b trailer (magic `EPMTDSP1`), checked before every fold; altered or truncated files are refused, and old spill files are removed when the spill directory is attached.
- An invalid block diff fails as `InvalidBlockDiff` (block hash, blue score, reason); a failed fold is sticky; a rewind writes an anchor only if the rewound base matches its checkpoint.

- Shadow patch for `rusty-kaspa` at `68cf8a5`: the tracker builds or resumes three epochs below the sink and replays forward; a store that cannot be resumed is rebuilt; a reorganization deeper than the retained checkpoints triggers a rebuild with back-off instead of turning the shadow off. Its smoke test covers a restart mid-epoch, a late build and two reorganizations.

Verifier and core:

- Entry validity (Spec Section 4.2) is enforced when a block adds an entry, when a verifier returns an entry from a proof, and for snapshot-sync records, so a returned entry always decodes.
- An engine rejects a block whose page list exceeds `MAX_DIFF_PAGES` (262,144). The bound is not yet derived from consensus limits (open).
- The batch verifier uses O(|K| + 288) memory and constant stack (one index array partitioned in place, explicit parse stack).
- Python counts 170 bytes per expansion edge, as Rust and Spec Section 9.5.

Serving, sync and drivers:

- Sidecar: new flags `--max-concurrent-requests`, `--max-concurrent-work` and `--request-timeout-secs`; a 32 MiB verify-batch body limit; 413 for an oversized records response, 409 for an ingest whose parent is outside the coordinator window or missing, or that conflicts with a block already ingested, 503 under load or timeout; delta proofs use a per-window index kept across requests.
- Snapshot sync: servers refuse a records response over 4,096 records or 1 MiB unless it is a single record; clients rebuild the canonical tree from the records and reject unless it equals the opened base triple; the request budget is per peer.
- Bridge: stops on any missing or malformed RPC field, requires `selectedParentHash` and `blueScore`, and on a parent mismatch rolls back to the tracked parent or stops.

Hashing, safety and CI:

- `EPMT_PORTABLE_BLAKE2B` forces the portable path only for `1`, `true` or `yes` (any case); it is read once, at the first batched hash. Big-endian aarch64 takes the portable path.
- `kaspa-epmt` denies `unsafe` code except in the NEON module; every other crate forbids it.
- CI adds aarch64 jobs (`ubuntu-24.04-arm`, `macos-15`) on both hashing paths.
- Fuzzing: ten targets (adds snapshot sync with Byzantine peers, epoch schedule, carried opening), a `max_len` per target, `-malloc_limit_mb=32` and `-rss_limit_mb=1024`. The 774-million-input, 30-minute figure covers the seven v0.9.9 targets only.

Documentation:

- The shadow patch notes (`integrations/rusty-kaspa-shadow/VIRTUAL_PROCESSOR_PATCH.md`) describe where the tracker starts, how it resumes and rebuilds, and the smoke-test and simnet results.
- Spec revision 4: hybrid-root assumption, shadow `base_id`, sorting and netting rules, non-empty diffs, the E + K span, anchor metering, entry validity, `MAX_DIFF_PAGES`, snapshot-sync rules, and the schedule rule above.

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
