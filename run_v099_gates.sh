#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-GATE_OUTPUT_v0.9.9.md}"
TMPDIR_GATES="$(mktemp -d)"
LIVE_SIDECAR=""
LIVE_BRIDGE=""

cleanup() {
  if [ -n "$LIVE_BRIDGE" ]; then
    kill "$LIVE_BRIDGE" 2>/dev/null || true
  fi
  if [ -n "$LIVE_SIDECAR" ]; then
    kill "$LIVE_SIDECAR" 2>/dev/null || true
  fi
  rm -rf "$TMPDIR_GATES"
}
trap cleanup EXIT

VEC_CHECK="$TMPDIR_GATES/epmt_v24_check.json"
SCHED_CHECK="$TMPDIR_GATES/epmt_v24_schedule_check.json"
LAG_CHECK="$TMPDIR_GATES/epmt_v24_lag_check.json"
DB_S6="$TMPDIR_GATES/epmt_v099_s6"
DB_E250="$TMPDIR_GATES/epmt_v099_e250"
DB_E1000="$TMPDIR_GATES/epmt_v099_e1000"

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  DIRTY="$(git status --porcelain --untracked-files=all -- .)"
  if [ -n "$DIRTY" ] && [ "${EPMT_GATES_ALLOW_DIRTY:-0}" != "1" ]; then
    echo "refusing to run: uncommitted changes in this tree (EPMT_GATES_ALLOW_DIRTY=1 overrides):" >&2
    echo "$DIRTY" >&2
    exit 2
  fi
  TREE_STATE="commit $(git rev-parse HEAD)"
  [ -n "$DIRTY" ] && TREE_STATE="$TREE_STATE WITH UNCOMMITTED CHANGES"
else
  TREE_STATE="not a git checkout"
fi

check() {
  local marker="$1"
  shift
  if "$@"; then
    echo "$marker"
  else
    echo "FAILED: $marker"
    exit 1
  fi
}

{
  echo "# kaspa-epmt v0.9.9 (Spec v2.4): Verification Gate Output"
  echo ""
  echo "Generated on: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  echo "Host: $(uname -srm) | Rust: $(rustc --version) | Cargo: $(cargo --version)"
  echo "Tree: $TREE_STATE"
  echo ""

  echo "## Gate 1: Python Reference Self-Tests, Bridge Tests & Vector Reproducibility"
  echo '```text'
  echo "$ python3 -I python/epmt.py"
  python3 -I python/epmt.py
  echo "$ python3 -I python/epmt.py --export-vectors <tmp> && diff -u vectors/epmt_vectors.json <tmp>"
  python3 -I python/epmt.py --export-vectors "$VEC_CHECK"
  check "VECTORS IDENTICAL BYTE-FOR-BYTE" diff -u vectors/epmt_vectors.json "$VEC_CHECK"
  echo "$ python3 -I python/epmt.py --export-schedule-vectors <tmp> && diff -u vectors/epmt_schedule_vectors.json <tmp>"
  python3 -I python/epmt.py --export-schedule-vectors "$SCHED_CHECK"
  check "SCHEDULE VECTORS IDENTICAL BYTE-FOR-BYTE" diff -u vectors/epmt_schedule_vectors.json "$SCHED_CHECK"
  echo "$ python3 -I python/epmt.py --export-lag-vectors <tmp> && diff -u vectors/epmt_lag_vectors.json <tmp>"
  python3 -I python/epmt.py --export-lag-vectors "$LAG_CHECK"
  check "LAG VECTORS IDENTICAL BYTE-FOR-BYTE" diff -u vectors/epmt_lag_vectors.json "$LAG_CHECK"
  echo "$ shasum -a 256 vectors/epmt_vectors.json vectors/epmt_lag_vectors.json vectors/epmt_schedule_vectors.json"
  shasum -a 256 vectors/epmt_vectors.json vectors/epmt_lag_vectors.json vectors/epmt_schedule_vectors.json
  check "ANNEX A HASH MATCHES SPEC" grep -q "$(shasum -a 256 vectors/epmt_vectors.json | cut -d' ' -f1)" spec/KIP-EPMT-v2.4.md
  check "ANNEX A LAG VECTOR HASH MATCHES SPEC" grep -q "$(shasum -a 256 vectors/epmt_lag_vectors.json | cut -d' ' -f1)" spec/KIP-EPMT-v2.4.md
  check "SCHEDULE VECTOR HASH MATCHES SPEC" grep -q "$(shasum -a 256 vectors/epmt_schedule_vectors.json | cut -d' ' -f1)" spec/KIP-EPMT-v2.4.md
  echo "$ python3 -I python/kaspad_bridge.py --self-test"
  python3 -I python/kaspad_bridge.py --self-test
  echo "$ python3 -I python/epmt_cli.py --self-test"
  python3 -I python/epmt_cli.py --self-test
  echo '```'
  echo ""

  echo "## Gate 1b: One-Block Lag, No Mutation Cap, O(1) Light-Client Rule, Rollback & Crash-Safe Markers"
  echo '```text'
  if grep -n -E 'EpochMutationCapExceeded|max_epoch_mutations|MAX_EPOCH_MUTATIONS|mutation cap exceeded' \
      crates/kaspa-epmt/src/state.rs crates/kaspa-epmt/src/hybrid.rs crates/kaspa-epmt/src/error.rs \
      crates/kaspa-epmt/src/lib.rs python/epmt.py crates/kaspa-epmt-sidecar/src/main.rs; then
    echo "F2: an epoch mutation cap is still present"
    exit 1
  fi
  echo "F2: no epoch mutation cap rule in Rust or Python (0 matches)"
  echo "$ cargo test --release -p kaspa-epmt --test lag_and_cap -- --include-ignored --nocapture"
  cargo test --release -p kaspa-epmt --test lag_and_cap -- --include-ignored --nocapture
  echo "$ RUSTFLAGS='-D warnings' cargo test -p kaspa-epmt-verify --test vectors_verify -- lagged lag_vectors carried_parent light_client --nocapture"
  RUSTFLAGS='-D warnings' cargo test -p kaspa-epmt-verify --test vectors_verify -- lagged lag_vectors carried_parent light_client --nocapture
  echo "$ RUSTFLAGS='-D warnings' cargo test -p kaspa-epmt --test reorg -- hybrid_engine_o1_intra_epoch_rollback crash_safe_incomplete_commit top_arena_parallel_simd_l18 --nocapture"
  RUSTFLAGS='-D warnings' cargo test -p kaspa-epmt --test reorg -- hybrid_engine_o1_intra_epoch_rollback crash_safe_incomplete_commit top_arena_parallel_simd_l18 --nocapture
  echo '```'
  echo ""

  echo "## Gate 2: no_std / WASM Build + Node.js WASM & TypeScript SDK Execution + Workspace Tests"
  echo '```text'
  echo "$ RUSTFLAGS='-D warnings' cargo check -p kaspa-epmt-verify --no-default-features"
  RUSTFLAGS='-D warnings' cargo check -p kaspa-epmt-verify --no-default-features
  echo "$ RUSTFLAGS='-D warnings' cargo check -p kaspa-epmt-verify --no-default-features --features wasm"
  RUSTFLAGS='-D warnings' cargo check -p kaspa-epmt-verify --no-default-features --features wasm
  if rustup target list --installed 2>/dev/null | grep -q '^wasm32-unknown-unknown$'; then
    echo "$ RUSTFLAGS='-D warnings' cargo check -p kaspa-epmt-verify --target wasm32-unknown-unknown --no-default-features --features wasm"
    RUSTFLAGS='-D warnings' cargo check -p kaspa-epmt-verify --target wasm32-unknown-unknown --no-default-features --features wasm
  else
    echo "(skipping wasm32-unknown-unknown cross-check: target not installed; install with rustup target add wasm32-unknown-unknown)"
  fi
  if command -v wasm-pack >/dev/null 2>&1 && command -v node >/dev/null 2>&1; then
    echo "$ wasm-pack build crates/kaspa-epmt-wasm --target nodejs --out-dir ../../wasm-test/pkg-node"
    wasm-pack build crates/kaspa-epmt-wasm --target nodejs --out-dir ../../wasm-test/pkg-node
    echo "$ node wasm-test/verify_vectors_node.mjs"
    node wasm-test/verify_vectors_node.mjs
    echo "$ node sdk/ts/test_sdk_node.mjs"
    node sdk/ts/test_sdk_node.mjs
  else
    echo "(skipping real Node.js WASM & TS SDK execution: requires wasm-pack and node)"
  fi
  echo "$ RUSTFLAGS='-D warnings' cargo test --workspace -- --nocapture"
  RUSTFLAGS='-D warnings' cargo test --workspace -- --nocapture
  echo '```'
  echo ""

  echo "## Gate 3: Exhaustive rusty-kaspa UtxoEntry Conformance & Virtual-Processor Shadow Hook"
  echo '```text'
  echo "$ (cd crates/kaspa-epmt-conformance && RUSTFLAGS='-D warnings' cargo test)"
  (cd crates/kaspa-epmt-conformance && RUSTFLAGS='-D warnings' cargo test)
  echo "$ (cd integrations/rusty-kaspa-shadow/kaspa-epmt-virtual-hook && RUSTFLAGS='-D warnings' cargo test --no-default-features)"
  (cd integrations/rusty-kaspa-shadow/kaspa-epmt-virtual-hook && RUSTFLAGS='-D warnings' cargo test --no-default-features)
  echo '```'
  echo ""

  echo "## Gate 4: Seeded Fuzz Smoke Runs (30s per target; run ./run_fuzz_long.sh for 30-min runs)"
  echo '```text'
  if command -v cargo-fuzz >/dev/null 2>&1; then
    python3 -I python/seed_fuzz_corpus.py
    for tgt in decode_entry verify_proof verify_batch_proof verify_delta_proof hash_block_diff page_and_undo snapshot_messages; do
      echo "$ cargo +nightly fuzz run $tgt -- -max_total_time=30"
      (cd fuzz && cargo +nightly fuzz run "$tgt" -- -max_total_time=30)
    done
  else
    echo "cargo-fuzz not installed (install with: cargo install cargo-fuzz)"
    exit 1
  fi
  echo '```'
  echo ""

  echo "## Gate 5: 1M-Coin RocksDB Async Hybrid Benchmarks (E = 250 and E = 1,000)"
  echo '```text'
  echo "$ cargo run --release -p kaspa-epmt-bench --features rocksdb -- --coins 1000000 --blocks 500 --epoch-width 250 --muts 1000 --hybrid-pin-depth 16 --skip-per-block-pmt --rocksdb-path <tmp>/e250 --rocksdb-cache-mb 128"
  cargo run --release -p kaspa-epmt-bench --features rocksdb -- \
    --coins 1000000 --blocks 500 --epoch-width 250 --muts 1000 \
    --hybrid-pin-depth 16 --skip-per-block-pmt \
    --rocksdb-path "$DB_E250" --rocksdb-cache-mb 128
  du -sh "$DB_E250/epmt_subtrees"

  echo ""
  echo "$ cargo run --release -p kaspa-epmt-bench --features rocksdb -- --coins 1000000 --blocks 2000 --epoch-width 1000 --muts 1000 --hybrid-pin-depth 16 --skip-per-block-pmt --rocksdb-path <tmp>/e1000 --rocksdb-cache-mb 128"
  cargo run --release -p kaspa-epmt-bench --features rocksdb -- \
    --coins 1000000 --blocks 2000 --epoch-width 1000 --muts 1000 \
    --hybrid-pin-depth 16 --skip-per-block-pmt \
    --rocksdb-path "$DB_E1000" --rocksdb-cache-mb 128
  du -sh "$DB_E1000/epmt_subtrees"
  echo '```'
  echo ""

  echo "## Gate 6: Release Build, Workspace Tests & 3,000-Block 1M-Coin RocksDB Benchmark"
  echo '```text'
  echo "$ RUSTFLAGS='-D warnings' cargo build --release --workspace --all-targets"
  RUSTFLAGS='-D warnings' cargo build --release --workspace --all-targets
  echo "$ cargo test --release --workspace"
  cargo test --release --workspace
  echo "$ cargo test --release -p kaspa-epmt --test adversarial -- --nocapture"
  cargo test --release -p kaspa-epmt --test adversarial -- --nocapture
  echo "$ (cd crates/kaspa-epmt-conformance && cargo test --release)"
  (cd crates/kaspa-epmt-conformance && cargo test --release)
  echo "$ cargo run --release -p kaspa-epmt-bench --features rocksdb -- --coins 1000000 --blocks 3000 --epoch-width 1000 --muts 1000 --hybrid-pin-depth 16 --skip-per-block-pmt --rocksdb-path <tmp>/s6 --rocksdb-cache-mb 128"
  cargo run --release -p kaspa-epmt-bench --features rocksdb -- \
    --coins 1000000 --blocks 3000 --epoch-width 1000 --muts 1000 \
    --hybrid-pin-depth 16 --skip-per-block-pmt \
    --rocksdb-path "$DB_S6" --rocksdb-cache-mb 128
  echo '```'
  echo ""

  echo "## Gate 7: Optional Live Bridge Check Against a kaspad Node"
  echo '```text'
  if [ -n "${EPMT_LIVE_WRPC:-}" ]; then
    LIVE_NET="${EPMT_LIVE_NETWORK:-testnet}"
    LIVE_PORT="${EPMT_LIVE_PORT:-18319}"
    LIVE_SECS="${EPMT_LIVE_SECONDS:-180}"
    LIVE_PY="${EPMT_LIVE_PYTHON:-python3}"
    echo "$ target/release/kaspa-epmt-sidecar --network $LIVE_NET --simulate=false --enable-ingest --listen 127.0.0.1:$LIVE_PORT"
    target/release/kaspa-epmt-sidecar --network "$LIVE_NET" --simulate=false --enable-ingest \
      --listen "127.0.0.1:$LIVE_PORT" > "$TMPDIR_GATES/live_sidecar.log" 2>&1 &
    LIVE_SIDECAR=$!
    sleep 3
    echo "$ python -I -u python/kaspad_bridge.py --network $LIVE_NET --kaspad-wrpc <node> --sidecar-url http://127.0.0.1:$LIVE_PORT --start-point live   (for $LIVE_SECS s)"
    "$LIVE_PY" -I -u python/kaspad_bridge.py --network "$LIVE_NET" --kaspad-wrpc "$EPMT_LIVE_WRPC" \
      --sidecar-url "http://127.0.0.1:$LIVE_PORT" --start-point live > "$TMPDIR_GATES/live_bridge.log" 2>&1 &
    LIVE_BRIDGE=$!
    sleep "$LIVE_SECS"
    LIVE_ALIVE=0
    kill -0 "$LIVE_BRIDGE" 2>/dev/null && LIVE_ALIVE=1
    LIVE_STATUS="$(curl -s "http://127.0.0.1:$LIVE_PORT/v1/status" || true)"
    kill "$LIVE_BRIDGE" "$LIVE_SIDECAR" 2>/dev/null || true
    wait "$LIVE_BRIDGE" "$LIVE_SIDECAR" 2>/dev/null || true
    LIVE_BRIDGE=""
    LIVE_SIDECAR=""
    grep -v -E '^(block=|reorg:)' "$TMPDIR_GATES/live_bridge.log" | head -20 || true
    echo "chain blocks posted: $(grep -c '^block=' "$TMPDIR_GATES/live_bridge.log" || true) | reorg events: $(grep -c '^reorg:' "$TMPDIR_GATES/live_bridge.log" || true)"
    LIVE_SUMMARY="$(printf '%s' "$LIVE_STATUS" | python3 -I -c 'import json, sys
try:
    d = json.load(sys.stdin)
    print("sidecar v%s: blocks_processed=%s epoch_id=%s" % (d["version"], d["blocks_processed"], d["epoch_id"]))
except Exception:
    print("sidecar status unavailable")')"
    echo "$LIVE_SUMMARY"
    if [ "$LIVE_ALIVE" -ne 1 ] || ! printf '%s' "$LIVE_SUMMARY" | grep -q 'blocks_processed=[1-9]'; then
      echo "FAILED: LIVE BRIDGE CHECK (bridge stopped early or posted no block)"
      exit 1
    fi
    echo "LIVE BRIDGE CHECK PASSED"
  else
    echo "(skipped: set EPMT_LIVE_WRPC to a kaspad JSON-wRPC URL, and EPMT_LIVE_PYTHON to a Python that has websockets, to run the bridge with --start-point live against that node for EPMT_LIVE_SECONDS, default 180, on a sidecar at 127.0.0.1:EPMT_LIVE_PORT, default 18319)"
  fi
  echo '```'
} 2>&1 | tee "$OUT"
