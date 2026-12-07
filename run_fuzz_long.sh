#!/usr/bin/env bash
set -euo pipefail

# Long fuzz runner: 30 minutes (1800s) per target across all 7 targets (3.5h total).
# Override duration for shorter checks: ./run_fuzz_long.sh 300
FUZZ_SECONDS="${1:-1800}"
OUT="${2:-FUZZ_LONG_v0.9.9.md}"
TARGETS=(
  decode_entry
  verify_proof
  verify_batch_proof
  verify_delta_proof
  hash_block_diff
  page_and_undo
  snapshot_messages
)

if ! command -v cargo-fuzz >/dev/null 2>&1; then
  echo "Error: cargo-fuzz not installed (install with: cargo install cargo-fuzz)" >&2
  exit 1
fi

python3 -I python/seed_fuzz_corpus.py

{
  echo "# kaspa-epmt v0.9.9 (Spec v2.4): Long Fuzz Report"
  echo ""
  echo "- Started: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  echo "- Duration per target: ${FUZZ_SECONDS}s (7 targets)"
  echo "- Host: $(uname -srm) | Rust nightly: $(rustc +nightly --version)"
  echo ""

  for tgt in "${TARGETS[@]}"; do
    echo "## Target: \`$tgt\` (${FUZZ_SECONDS}s)"
    echo '```text'
    echo "$ (cd fuzz && cargo +nightly fuzz run $tgt -- -max_total_time=${FUZZ_SECONDS} -print_final_stats=1)"
    (cd fuzz && cargo +nightly fuzz run "$tgt" -- -max_total_time="${FUZZ_SECONDS}" -print_final_stats=1)
    echo '```'
    echo ""
  done

  echo "Completed: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
} 2>&1 | tee "$OUT"
