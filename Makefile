SHELL := /usr/bin/env bash
.PHONY: help test gates wasm bench-1m bench-10m bench-10m-l20 fuzz-long sidecar clean

help:
	@echo "kaspa-epmt v0.9.10 developer targets:"
	@echo "  make test          Run Python self-tests, vectors, bridge, no_std check, and Rust workspace tests"
	@echo "  make wasm          Build kaspa-epmt-wasm for Node.js and run WASM + TypeScript SDK tests"
	@echo "  make gates         Run the full verification suite (./run_v099_gates.sh)"
	@echo "  make bench-1m      1M-coin RocksDB async hybrid benchmark (E=1000, L=16)"
	@echo "  make bench-10m     10M-coin RocksDB async hybrid benchmark (E=1000, auto L=20 via --hybrid-pin-depth 0)"
	@echo "  make fuzz-long     Run 30 minutes of fuzzing per target, with per-target -max_len (./run_fuzz_long.sh)"
	@echo "  make sidecar       Start kaspa-epmt-sidecar in local simulation mode on 127.0.0.1:18310"

test:
	python3 -I python/epmt.py
	python3 -I python/kaspad_bridge.py --self-test
	python3 -I python/epmt_cli.py --self-test
	RUSTFLAGS='-D warnings' cargo check -p kaspa-epmt-verify --no-default-features
	RUSTFLAGS='-D warnings' cargo test --workspace

wasm:
	wasm-pack build crates/kaspa-epmt-wasm --target nodejs --out-dir ../../wasm-test/pkg-node
	node wasm-test/verify_vectors_node.mjs
	node sdk/ts/test_sdk_node.mjs

gates:
	./run_v099_gates.sh

bench-1m:
	cargo run --release -p kaspa-epmt-bench --features rocksdb -- \
	  --coins 1000000 --blocks 2000 --epoch-width 1000 --muts 1000 \
	  --hybrid-pin-depth 16 --skip-per-block-pmt \
	  --rocksdb-path /tmp/epmt_v099_1m --rocksdb-cache-mb 128

bench-10m:
	cargo run --release -p kaspa-epmt-bench --features rocksdb -- \
	  --coins 10000000 --blocks 2000 --epoch-width 1000 --muts 1000 \
	  --hybrid-pin-depth 0 --hybrid-only --no-meter \
	  --rocksdb-path /tmp/epmt_v099_10m --rocksdb-cache-mb 256

fuzz-long:
	./run_fuzz_long.sh

sidecar:
	cargo run --release -p kaspa-epmt-sidecar -- --listen 127.0.0.1:18310 --epoch-width 50 --ghostdag-k 4 --sim-coins 5000
