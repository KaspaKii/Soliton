# Fuzz targets and their -max_len, sourced by run_fuzz_long.sh and run_v099_gates.sh.
# Each limit is above the largest input the target's resource cases need, so libFuzzer's default
# (4,096 bytes, or the largest seed) does not hide them.
FUZZ_TARGETS=(
  decode_entry
  verify_proof
  verify_batch_proof
  verify_delta_proof
  hash_block_diff
  page_and_undo
  snapshot_messages
  snapshot_sync
  epoch_schedule
  carried_opening
)

fuzz_max_len() {
  case "$1" in
    decode_entry) echo 8192 ;;          # entries with long scripts
    verify_proof) echo 32768 ;;         # 288 path steps plus header fields
    verify_batch_proof) echo 131072 ;;  # 255 input keys plus deep, many-key proofs
    verify_delta_proof) echo 32768 ;;   # page of up to 1,426 bytes plus MMR and diff siblings
    hash_block_diff) echo 65536 ;;      # 16 additions with long entries
    page_and_undo) echo 65536 ;;        # full pages and undo records
    snapshot_messages) echo 1048576 ;;  # up to 4,096 expansion edges of 170 bytes
    snapshot_sync) echo 4096 ;;         # generator parameters plus peer edits
    epoch_schedule) echo 1024 ;;        # up to 8 segments plus probes
    carried_opening) echo 1024 ;;       # schedule, opening fields and one edit
    *) echo "unknown fuzz target: $1" >&2; return 1 ;;
  esac
}

# Memory limits for libFuzzer, so an allocation blow-up is reported as a finding instead of passing
# (libFuzzer's own default is 2,048 MB for both, which hides anything below that).
#
# -malloc_limit_mb=32 caps one allocation. Inputs are at most 1 MiB, so an honest decode or
# verification never needs a single block near that size; a length field turned into a capacity
# does.
#
# -rss_limit_mb=1024 caps the process. Measured by reading libFuzzer's "rss:" lines over 40 s runs
# of the seeded corpus on Apple M1 Max: 442 to 723 MB per target (sanitizer and coverage overhead
# plus corpus growth; it rose with run time, 205 to 510 MB for decode_entry between 20 s and 40 s).
# 1,024 MB is about 1.4 times the highest of those. It catches a blow-up of a few hundred MB, the
# size a length field turned into an allocation gives. It does NOT catch a 55 MB peak such as the
# batch verifier's old subset copies: that sits inside the honest spread of the baseline, so that
# class is held by the unit tests (the key cap and the partition test), not by the fuzz limit.
FUZZ_MALLOC_LIMIT_MB=32
FUZZ_RSS_LIMIT_MB=1024

# All per-target libFuzzer flags: input length and the memory limits.
fuzz_run_flags() {
  echo "-max_len=$(fuzz_max_len "$1") -malloc_limit_mb=${FUZZ_MALLOC_LIMIT_MB} -rss_limit_mb=${FUZZ_RSS_LIMIT_MB}"
}
