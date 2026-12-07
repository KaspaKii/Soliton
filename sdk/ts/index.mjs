/**
 * sdk/ts: ESM module, with TypeScript types, over `kaspa-epmt-wasm` (Spec v2.4).
 *
 * Applies the light-client rule of Spec Section 8.5 (`carried_parent_blue_scores`): it tries the
 * one or two candidate blue scores of the selected parent against a carrying block's header and
 * returns typed results with camelCase fields.
 */

/**
 * Decodes lowercase hex (an optional `0x` prefix is allowed). Throws on anything else: a
 * non-string, an odd length, or any character outside `[0-9a-f]`.
 */
export function hexToBytes(hex) {
  if (typeof hex !== "string") {
    throw new TypeError(`hex must be a string, got ${typeof hex}`);
  }
  const clean = hex.startsWith("0x") ? hex.slice(2) : hex;
  if (clean.length % 2 !== 0) {
    throw new Error(`Invalid hex string length: ${clean.length}`);
  }
  if (!/^[0-9a-f]*$/.test(clean)) {
    throw new Error("Invalid hex string: only the characters 0-9 and a-f are allowed");
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export function bytesToHex(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i++) {
    s += bytes[i].toString(16).padStart(2, "0");
  }
  return s;
}

function toBytes(input) {
  if (typeof input === "string") return hexToBytes(input);
  if (input instanceof Uint8Array) return input;
  throw new TypeError("expected a hex string or a Uint8Array");
}

function concatBytes(parts) {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

/**
 * Builds a 36-byte canonical E-PMT outpoint key: `txid[32] || u32be(index)`. `txidHex` must be
 * exactly 64 lowercase hex characters and `index` an integer (number or bigint) in
 * [0, 2^32 - 1]; anything else throws.
 */
export function makeOutpointKey(txidHex, index) {
  if (typeof txidHex !== "string" || !/^[0-9a-f]{64}$/.test(txidHex)) {
    throw new Error("txid must be exactly 64 lowercase hex characters");
  }
  const idx = typeof index === "bigint" ? index : Number.isInteger(index) ? BigInt(index) : null;
  if (idx === null || idx < 0n || idx > 0xffffffffn) {
    throw new RangeError(`index must be an integer in [0, 2^32 - 1], got ${String(index)}`);
  }
  const key = new Uint8Array(36);
  key.set(hexToBytes(txidHex), 0);
  new DataView(key.buffer).setUint32(32, Number(idx), false);
  return key;
}

/** Encodes a list of `{ startBlueScore, startEpochId, epochWidth }` segments for WASM. */
export function encodeScheduleFlat(segments) {
  const flat = new BigUint64Array(segments.length * 3);
  for (let i = 0; i < segments.length; i++) {
    flat[i * 3] = BigInt(segments[i].startBlueScore);
    flat[i * 3 + 1] = BigInt(segments[i].startEpochId);
    flat[i * 3 + 2] = BigInt(segments[i].epochWidth);
  }
  return flat;
}

function normalizeEpochConfig(epochConfig) {
  if (epochConfig instanceof BigUint64Array) {
    return { isSchedule: true, value: epochConfig };
  }
  if (Array.isArray(epochConfig)) {
    return { isSchedule: true, value: encodeScheduleFlat(epochConfig) };
  }
  return { isSchedule: false, value: BigInt(epochConfig) };
}

/** Returns the 1 or 2 candidate selected-parent blue scores for a carrying block header. */
export function carriedParentCandidates(wasm, carrierBlueScore, ghostdagK, epochConfig) {
  const bs = BigInt(carrierBlueScore);
  const k = BigInt(ghostdagK);
  const cfg = normalizeEpochConfig(epochConfig);
  const raw = cfg.isSchedule
    ? wasm.carried_parent_blue_scores_sched_wasm(bs, k, cfg.value)
    : wasm.carried_parent_blue_scores_wasm(bs, k, cfg.value);
  return Array.from(raw, (v) => BigInt(v));
}

function tryCandidates(candidates, verifyFn) {
  let lastErr = null;
  for (const parentBs of candidates) {
    try {
      return { parsed: JSON.parse(verifyFn(parentBs)), matchedParentBlueScore: parentBs };
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr ?? "verification failed"));
}

/**
 * Verifies a carried snapshot opening (Spec Section 9.6 step 1). `expectedBaseBlockHash` is the
 * base block being synced to (the pruning point); the opening must name it, so it is required.
 */
export function verifyCarriedOpening(
  wasm,
  { opening, headerCommitment, carrierBlueScore, ghostdagK, epochConfig, expectedBaseBlockHash },
) {
  if (expectedBaseBlockHash === undefined || expectedBaseBlockHash === null) {
    throw new Error("expectedBaseBlockHash is required (Spec Section 9.6 step 1)");
  }
  const op = toBytes(opening);
  const hdr = toBytes(headerCommitment);
  const expected = toBytes(expectedBaseBlockHash);
  if (expected.length !== 32) {
    throw new Error(`expectedBaseBlockHash must be 32 bytes, got ${expected.length}`);
  }
  const cfg = normalizeEpochConfig(epochConfig);
  const cands = carriedParentCandidates(wasm, carrierBlueScore, ghostdagK, epochConfig);
  const { parsed, matchedParentBlueScore } = tryCandidates(cands, (pbs) =>
    cfg.isSchedule
      ? wasm.verify_opening_sched_wasm(op, hdr, pbs, cfg.value, expected)
      : wasm.verify_opening_wasm(op, hdr, pbs, cfg.value, expected),
  );
  return {
    valid: true,
    baseRoot: parsed.base_root,
    baseCount: parsed.base_count,
    baseBytes: parsed.base_bytes,
    baseBlockHash: parsed.base_block_hash,
    baseBlueScore: parsed.base_blue_score,
    matchedParentBlueScore,
  };
}

export function verifyCarriedProof(
  wasm,
  { headerCommitment, carrierBlueScore, ghostdagK, epochConfig, key, proof },
) {
  const hdr = toBytes(headerCommitment);
  const k = toBytes(key);
  const p = toBytes(proof);
  const cfg = normalizeEpochConfig(epochConfig);
  const cands = carriedParentCandidates(wasm, carrierBlueScore, ghostdagK, epochConfig);
  const { parsed, matchedParentBlueScore } = tryCandidates(cands, (pbs) =>
    cfg.isSchedule
      ? wasm.verify_proof_sched_wasm(hdr, pbs, cfg.value, k, p)
      : wasm.verify_proof_wasm(hdr, pbs, cfg.value, k, p),
  );
  return {
    valid: true,
    isMember: parsed.is_member,
    entryHex: parsed.entry_hex,
    baseBlockHash: parsed.base_block_hash,
    baseBlueScore: parsed.base_blue_score,
    matchedParentBlueScore,
  };
}

export function verifyCarriedBatchProof(
  wasm,
  { headerCommitment, carrierBlueScore, ghostdagK, epochConfig, keys, proof },
) {
  const hdr = toBytes(headerCommitment);
  const keysConcat = concatBytes(keys.map(toBytes));
  const p = toBytes(proof);
  const cfg = normalizeEpochConfig(epochConfig);
  const cands = carriedParentCandidates(wasm, carrierBlueScore, ghostdagK, epochConfig);
  const { parsed, matchedParentBlueScore } = tryCandidates(cands, (pbs) =>
    cfg.isSchedule
      ? wasm.verify_batch_proof_sched_wasm(hdr, pbs, cfg.value, keysConcat, p)
      : wasm.verify_batch_proof_wasm(hdr, pbs, cfg.value, keysConcat, p),
  );
  return {
    valid: true,
    entriesHex: parsed.entries_hex,
    baseBlockHash: parsed.base_block_hash,
    baseBlueScore: parsed.base_blue_score,
    matchedParentBlueScore,
  };
}

export function verifyCarriedDeltaEventProof(
  wasm,
  { headerCommitment, carrierBlueScore, ghostdagK, epochConfig, key, proof },
) {
  const hdr = toBytes(headerCommitment);
  const k = toBytes(key);
  const p = toBytes(proof);
  const cfg = normalizeEpochConfig(epochConfig);
  const cands = carriedParentCandidates(wasm, carrierBlueScore, ghostdagK, epochConfig);
  const { parsed, matchedParentBlueScore } = tryCandidates(cands, (pbs) =>
    cfg.isSchedule
      ? wasm.verify_delta_event_proof_sched_wasm(hdr, pbs, cfg.value, k, p)
      : wasm.verify_delta_event_proof_wasm(hdr, pbs, cfg.value, k, p),
  );
  return {
    valid: true,
    epochSlot: parsed.epoch_slot,
    eventKind: parsed.event_kind,
    blockHash: parsed.block_hash,
    blockBlueScore: parsed.block_blue_score,
    entryHex: parsed.entry_hex,
    matchedParentBlueScore,
  };
}
