#!/usr/bin/env node
/**
 * Node.js test for the `sdk/ts/` high-level SDK over `wasm-test/pkg-node`.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import {
  bytesToHex,
  carriedParentCandidates,
  hexToBytes,
  makeOutpointKey,
  verifyCarriedBatchProof,
  verifyCarriedDeltaEventProof,
  verifyCarriedOpening,
  verifyCarriedProof,
} from "./index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const pkgPath = path.join(__dirname, "..", "..", "wasm-test", "pkg-node", "kaspa_epmt_wasm.js");
const wasm = require(pkgPath);

const v = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "..", "vectors", "epmt_vectors.json"), "utf8"));
const lv = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "..", "vectors", "epmt_lag_vectors.json"), "utf8"));

// 1. Outpoint key helper parity
const keyCheck = makeOutpointKey("aa".repeat(32), 0);
assert.equal(bytesToHex(keyCheck), v.member_inline_key);

// 2. All 13 carried openings via verifyCarriedOpening (automatic 1-or-2 candidate resolution)
for (const c of lv.carriers) {
  const op = verifyCarriedOpening(wasm, {
    opening: c.carried_epoch_opening,
    headerCommitment: c.carried_utxo_commitment,
    carrierBlueScore: c.carrier_blue_score,
    ghostdagK: lv.ghostdag_k,
    epochConfig: lv.epoch_width,
    // The opening's own base block (bytes 60..92) stands in for the caller's pruning point.
    expectedBaseBlockHash: c.carried_epoch_opening.slice(120, 184),
  });
  assert.equal(op.valid, true);
  assert.equal(op.matchedParentBlueScore / BigInt(lv.epoch_width), BigInt(c.parent_epoch_id));
}

// 2b. The expected base block is required and must match.
{
  const c = lv.carriers[0];
  const base = {
    opening: c.carried_epoch_opening,
    headerCommitment: c.carried_utxo_commitment,
    carrierBlueScore: c.carrier_blue_score,
    ghostdagK: lv.ghostdag_k,
    epochConfig: lv.epoch_width,
  };
  assert.throws(() => verifyCarriedOpening(wasm, base), /expectedBaseBlockHash is required/);
  assert.throws(() => verifyCarriedOpening(wasm, { ...base, expectedBaseBlockHash: "ee".repeat(32) }));
  assert.throws(() => verifyCarriedOpening(wasm, { ...base, expectedBaseBlockHash: "ee".repeat(31) }), /32 bytes/);
}

// 2c. Strict hex and outpoint parsing.
for (const bad of ["zz", "1z", "-1", "AB", "abc", " ab", 12, null]) {
  assert.throws(() => hexToBytes(bad), `hexToBytes(${JSON.stringify(bad)}) accepted`);
}
assert.deepEqual(Array.from(hexToBytes("0x0aff")), [10, 255]);
const tx = "aa".repeat(32);
for (const badTx of ["zz".repeat(32), "aa".repeat(31), "aa".repeat(33), "AA".repeat(32), "aa".repeat(31) + "a"]) {
  assert.throws(() => makeOutpointKey(badTx, 0), `txid ${badTx} accepted`);
}
for (const badIdx of [2 ** 32 + 5, 2 ** 32, -1, 1.5, "5", NaN, -1n, 2n ** 32n, undefined]) {
  assert.throws(() => makeOutpointKey(tx, badIdx), `index ${String(badIdx)} accepted`);
}
assert.equal(makeOutpointKey(tx, 0).length, 36);
assert.deepEqual(Array.from(makeOutpointKey(tx, 2 ** 32 - 1).slice(32)), [255, 255, 255, 255]);
assert.deepEqual(makeOutpointKey(tx, 7n), makeOutpointKey(tx, 7));

// 3. Single-key, batch, and delta proofs verified automatically at a boundary-straddling child (bs=21)
const pRes = verifyCarriedProof(wasm, {
  headerCommitment: v.proof_header_commitment,
  carrierBlueScore: 21,
  ghostdagK: lv.ghostdag_k,
  epochConfig: v.epoch_width,
  key: v.member_inline_key,
  proof: v.member_inline_proof,
});
assert.equal(pRes.isMember, true);
assert.equal(pRes.entryHex, v.member_inline_entry);
assert.equal(pRes.matchedParentBlueScore, 19n);

const bRes = verifyCarriedBatchProof(wasm, {
  headerCommitment: v.proof_header_commitment,
  carrierBlueScore: 21,
  ghostdagK: lv.ghostdag_k,
  epochConfig: v.epoch_width,
  keys: v.batch_keys,
  proof: v.batch_proof,
});
assert.deepEqual(bRes.entriesHex, v.batch_expected_entries);

const dRes = verifyCarriedDeltaEventProof(wasm, {
  headerCommitment: v.proof_header_commitment,
  carrierBlueScore: 21,
  ghostdagK: lv.ghostdag_k,
  epochConfig: v.epoch_width,
  key: v.delta_curr_add_key,
  proof: v.delta_curr_add_proof,
});
assert.equal(dRes.epochSlot, "delta_curr");
assert.equal(dRes.eventKind, "addition");
assert.equal(dRes.entryHex, v.delta_curr_add_entry);

// 4. O(1) large-K candidate check
assert.deepEqual(
  carriedParentCandidates(wasm, 2_000_000_001n, 500_000_000n, 1_000_000_000n),
  [2_000_000_000n, 1_999_999_999n],
);

console.log(
  `TypeScript/ESM SDK Node.js tests PASSED: ${lv.carriers.length} carried openings + ` +
    `base/batch/delta carried proofs + O(1) large-K check OK`,
);
