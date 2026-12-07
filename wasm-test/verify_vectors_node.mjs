#!/usr/bin/env node
/**
 * Checks the test vectors against the WASM build of `kaspa-epmt-verify` (Spec v2.4) under Node.js.
 *
 * Build & run:
 *   wasm-pack build crates/kaspa-epmt-wasm --target nodejs --out-dir ../../wasm-test/pkg-node
 *   node wasm-test/verify_vectors_node.mjs
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

const pkgPath = path.join(__dirname, "pkg-node", "kaspa_epmt_wasm.js");
if (!fs.existsSync(pkgPath)) {
  console.error(
    `Missing WASM Node bundle at ${pkgPath}.\n` +
      `Build it first with:\n` +
      `  wasm-pack build crates/kaspa-epmt-wasm --target nodejs --out-dir ../../wasm-test/pkg-node`
  );
  process.exit(1);
}

const wasm = require(pkgPath);
const vecsPath = path.join(__dirname, "..", "vectors", "epmt_vectors.json");
const v = JSON.parse(fs.readFileSync(vecsPath, "utf8"));
assert.equal(v.spec_version, "2.4");

const hexToBytes = (hex) => Uint8Array.from(Buffer.from(hex, "hex"));
const concatBytes = (arrays) => {
  const total = arrays.reduce((acc, a) => acc + a.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.length;
  }
  return out;
};

const ew = BigInt(v.epoch_width);
const hdr = hexToBytes(v.proof_header_commitment);
const hdrBs = BigInt(v.proof_header_blue_score);
const ehdr = hexToBytes(v.empty_commitment);

// 1. Verify all 13 epoch openings via verify_opening_wasm
for (const blk of v.blocks) {
  const op = JSON.parse(
    wasm.verify_opening_wasm(
      hexToBytes(blk.expected_epoch_opening),
      hexToBytes(blk.expected_utxo_commitment),
      BigInt(blk.blue_score),
      ew,
      hexToBytes(blk.expected_base_block_hash)
    )
  );
  assert.equal(op.valid, true);
  assert.equal(op.base_root, blk.expected_base_root);
  assert.equal(op.base_count, blk.expected_base_count);
  assert.equal(op.base_bytes, blk.expected_base_bytes);
  assert.equal(op.base_block_hash, blk.expected_base_block_hash);
  assert.equal(op.base_blue_score, blk.expected_base_blue_score);
}

// 1b. The expected base block is required and must match (Spec Section 9.6 step 1).
{
  const blk = v.blocks[v.blocks.length - 1];
  const args = [hexToBytes(blk.expected_epoch_opening), hexToBytes(blk.expected_utxo_commitment), BigInt(blk.blue_score)];
  const wrong = hexToBytes(blk.expected_base_block_hash);
  wrong[0] ^= 1;
  assert.throws(() => wasm.verify_opening_wasm(...args, ew, wrong), /base_block_hash mismatch/);
  assert.throws(() => wasm.verify_opening_wasm(...args, ew, new Uint8Array(31)), /expected_base_block_hash must be 32 bytes/);
  assert.throws(() => wasm.verify_opening_wasm(...args, ew));
  assert.throws(() => wasm.verify_opening_sched_wasm(...args, BigUint64Array.from([0n, 0n, ew]), wrong), /base_block_hash mismatch/);
}

// 2. Verify all 5 single-key base proofs via verify_proof_wasm
const baseCases = [
  ["member_inline_88B", hdr, hdrBs, v.member_inline_key, v.member_inline_proof, true, v.member_inline_entry, v.proof_base_block_hash, v.proof_base_blue_score],
  ["member_hashed_89B", hdr, hdrBs, v.member_hashed_key, v.member_hashed_proof, true, v.member_hashed_entry, v.proof_base_block_hash, v.proof_base_blue_score],
  ["absent_inline_88B", hdr, hdrBs, v.absent_inline_key, v.absent_inline_proof, false, null, v.proof_base_block_hash, v.proof_base_blue_score],
  ["absent_hashed_89B", hdr, hdrBs, v.absent_hashed_key, v.absent_hashed_proof, false, null, v.proof_base_block_hash, v.proof_base_blue_score],
  ["empty", ehdr, 0n, v.absent_inline_key, v.empty_proof, false, null, v.empty_block_hash, 0],
];

for (const [name, h, bs, kHex, pHex, isMem, entryHex, baseBh, baseBs] of baseCases) {
  const res = JSON.parse(wasm.verify_proof_wasm(h, bs, ew, hexToBytes(kHex), hexToBytes(pHex)));
  assert.equal(res.valid, true, name);
  assert.equal(res.is_member, isMem, name);
  assert.equal(res.entry_hex, entryHex, name);
  assert.equal(res.base_block_hash, baseBh, name);
  assert.equal(res.base_blue_score, baseBs, name);

  const bad = hexToBytes(pHex);
  bad[bad.length - 1] ^= 0x01;
  assert.throws(() => wasm.verify_proof_wasm(h, bs, ew, hexToBytes(kHex), bad), `${name} bit-flip must reject`);
}

// 3. Verify both deduplicated multi-key batch proofs via verify_batch_proof_wasm
const batchKeysConcat = concatBytes(v.batch_keys.map(hexToBytes));
const batchRes = JSON.parse(
  wasm.verify_batch_proof_wasm(hdr, hdrBs, ew, batchKeysConcat, hexToBytes(v.batch_proof))
);
assert.equal(batchRes.valid, true);
assert.equal(batchRes.base_block_hash, v.proof_base_block_hash);
assert.equal(batchRes.base_blue_score, v.proof_base_blue_score);
assert.deepEqual(batchRes.entries_hex, v.batch_expected_entries);

const badBatch = hexToBytes(v.batch_proof);
badBatch[150] ^= 0x80;
assert.throws(
  () => wasm.verify_batch_proof_wasm(hdr, hdrBs, ew, batchKeysConcat, badBatch),
  "batch proof tamper must reject"
);

const emptyBatchKeys = concatBytes([hexToBytes(v.absent_inline_key), hexToBytes(v.absent_hashed_key)]);
const emptyBatchRes = JSON.parse(
  wasm.verify_batch_proof_wasm(ehdr, 0n, ew, emptyBatchKeys, hexToBytes(v.empty_batch_proof))
);
assert.equal(emptyBatchRes.valid, true);
assert.deepEqual(emptyBatchRes.entries_hex, [null, null]);

// 4. Verify all 4 Merkleized sub-epoch MMR DeltaEventProofs via verify_delta_event_proof_wasm
const deltaCases = [
  ["delta_curr_rem", v.delta_curr_rem_key, v.delta_curr_rem_proof, "delta_curr", "removal", v.delta_curr_rem_block_hash, v.delta_curr_rem_blue_score, null],
  ["delta_curr_add", v.delta_curr_add_key, v.delta_curr_add_proof, "delta_curr", "addition", v.delta_curr_add_block_hash, v.delta_curr_add_blue_score, v.delta_curr_add_entry],
  ["delta_prev_rem", v.delta_prev_rem_key, v.delta_prev_rem_proof, "delta_prev", "removal", v.delta_prev_rem_block_hash, v.delta_prev_rem_blue_score, null],
  ["delta_prev_add", v.delta_prev_add_key, v.delta_prev_add_proof, "delta_prev", "addition", v.delta_prev_add_block_hash, v.delta_prev_add_blue_score, v.delta_prev_add_entry],
];

for (const [name, kHex, pHex, slot, kind, bh, bbs, entryHex] of deltaCases) {
  const res = JSON.parse(
    wasm.verify_delta_event_proof_wasm(hdr, hdrBs, ew, hexToBytes(kHex), hexToBytes(pHex))
  );
  assert.equal(res.valid, true, name);
  assert.equal(res.epoch_slot, slot, name);
  assert.equal(res.event_kind, kind, name);
  assert.equal(res.block_hash, bh, name);
  assert.equal(res.block_blue_score, bbs, name);
  assert.equal(res.entry_hex, entryHex, name);

  const bad = hexToBytes(pHex);
  bad[bad.length - 1] ^= 0x01;
  assert.throws(
    () => wasm.verify_delta_event_proof_wasm(hdr, hdrBs, ew, hexToBytes(kHex), bad),
    `${name} bit-flip must reject`
  );
  assert.throws(
    () => wasm.verify_delta_event_proof_wasm(hdr, hdrBs + ew, ew, hexToBytes(kHex), hexToBytes(pHex)),
    `${name} cross-epoch replay must reject`
  );
}

// 5. Two-segment epoch schedule vectors via the *_sched_wasm exports (flat [B_j, e_j, E_j] triples)
const sv = JSON.parse(
  fs.readFileSync(path.join(__dirname, "..", "vectors", "epmt_schedule_vectors.json"), "utf8")
);
assert.equal(sv.spec_version, "2.4");
const sched = BigUint64Array.from(sv.schedule.flat().map(BigInt));
assert.throws(() => wasm.verify_opening_sched_wasm(new Uint8Array(196), new Uint8Array(32), 0n, sched.subarray(0, 4), new Uint8Array(32)), "malformed schedule must reject");

for (const blk of sv.blocks) {
  const op = JSON.parse(
    wasm.verify_opening_sched_wasm(
      hexToBytes(blk.expected_epoch_opening),
      hexToBytes(blk.expected_utxo_commitment),
      BigInt(blk.blue_score),
      sched,
      hexToBytes(blk.expected_base_block_hash)
    )
  );
  assert.equal(op.base_root, blk.expected_base_root);
  assert.equal(op.base_blue_score, blk.expected_base_blue_score);
}

const scalarAccepts = (fn) =>
  sv.scalar_widths_checked.filter((w) => {
    try {
      fn(BigInt(w));
      return true;
    } catch {
      return false;
    }
  });

let schedProofs = 0;
for (const h of sv.headers) {
  const shdr = hexToBytes(h.header_commitment);
  const sbs = BigInt(h.header_blue_score);
  for (const bp of h.base_proofs) {
    const k = hexToBytes(bp.key);
    const p = hexToBytes(bp.proof);
    const res = JSON.parse(wasm.verify_proof_sched_wasm(shdr, sbs, sched, k, p));
    assert.equal(res.entry_hex, bp.expected_entry);
    assert.equal(res.base_blue_score, h.base_blue_score);
    assert.deepEqual(scalarAccepts((w) => wasm.verify_proof_wasm(shdr, sbs, w, k, p)), bp.scalar_widths_accepting);
    schedProofs += 1;
  }
  const keys = concatBytes(h.batch_keys.map(hexToBytes));
  const bp = hexToBytes(h.batch_proof);
  const bres = JSON.parse(wasm.verify_batch_proof_sched_wasm(shdr, sbs, sched, keys, bp));
  assert.deepEqual(bres.entries_hex, h.batch_expected_entries);
  assert.deepEqual(
    scalarAccepts((w) => wasm.verify_batch_proof_wasm(shdr, sbs, w, keys, bp)),
    h.batch_scalar_widths_accepting
  );
  schedProofs += 1;
  for (const dp of h.delta_proofs) {
    const k = hexToBytes(dp.key);
    const p = hexToBytes(dp.proof);
    const res = JSON.parse(wasm.verify_delta_event_proof_sched_wasm(shdr, sbs, sched, k, p));
    assert.equal(res.epoch_slot, dp.slot, dp.label);
    assert.equal(res.event_kind, dp.kind, dp.label);
    assert.equal(res.block_blue_score, dp.block_blue_score, dp.label);
    assert.equal(res.entry_hex, dp.entry, dp.label);
    assert.deepEqual(
      scalarAccepts((w) => wasm.verify_delta_event_proof_wasm(shdr, sbs, w, k, p)),
      dp.scalar_widths_accepting,
      dp.label
    );
    schedProofs += 1;
  }
}

// Light-client rule (Spec Section 8.5): from the carrying block's blue score alone, the
// candidates match the lag vectors and exactly one verifies each carried opening.
const lv = JSON.parse(
  fs.readFileSync(path.join(__dirname, "..", "vectors", "epmt_lag_vectors.json"), "utf8")
);
const lk = BigInt(lv.ghostdag_k);
const lew = BigInt(lv.epoch_width);
for (const c of lv.carriers) {
  const cands = Array.from(wasm.carried_parent_blue_scores_wasm(BigInt(c.carrier_blue_score), lk, lew));
  assert.deepEqual(cands, c.candidate_parent_blue_scores.map(BigInt), `carrier ${c.carrier_blue_score}`);
  const ok = cands.filter((pbs) => {
    try {
      // The opening's own base block (bytes 60..92) stands in for the pruning point here.
      const op = hexToBytes(c.carried_epoch_opening);
      wasm.verify_opening_wasm(op, hexToBytes(c.carried_utxo_commitment), pbs, lew, op.slice(60, 92));
      return true;
    } catch {
      return false;
    }
  });
  assert.equal(ok.length, 1, `carrier ${c.carrier_blue_score}`);
  assert.equal(ok[0] / lew, BigInt(c.parent_epoch_id));
}
const lsched = BigUint64Array.from([0n, 0n, 5n, 10n, 2n, 8n]);
assert.deepEqual(Array.from(wasm.carried_parent_blue_scores_sched_wasm(11n, 3n, lsched)), [10n, 9n]);
assert.throws(() => wasm.carried_parent_blue_scores_wasm(12n, 10n, 5n), "three epochs must reject");
// Strictly O(1) check with large K and E (no linear scan)
assert.deepEqual(Array.from(wasm.carried_parent_blue_scores_wasm(2000000001n, 500000000n, 1000000000n)), [2000000000n, 1999999999n]);

console.log(
  `WASM Node.js verification PASSED: ${v.blocks.length} openings + 5 base proofs + ` +
    `2 batch proofs + 4 Merkleized MMR delta proofs + tamper/replay rejections OK | ` +
    `schedule: ${sv.blocks.length} openings + ${schedProofs} proofs, scalar-width outcomes OK | ` +
    `light client: ${lv.carriers.length} carried openings, one candidate each`
);
