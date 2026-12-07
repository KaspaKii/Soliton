/**
 * sdk/ts: ESM module, with TypeScript types, over `kaspa-epmt-wasm` (Spec v2.4).
 *
 * Applies the light-client rule of Spec Section 8.5 (`carried_parent_blue_scores`): it tries the
 * one or two candidate blue scores of the selected parent against a carrying block's header and
 * returns typed results with camelCase fields.
 */

export function hexToBytes(hex) {
  const clean = hex.startsWith("0x") ? hex.slice(2) : hex;
  if (clean.length % 2 !== 0) {
    throw new Error(`Invalid hex string length: ${clean.length}`);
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
  return typeof input === "string" ? hexToBytes(input) : input;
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

/** Builds a 36-byte canonical E-PMT outpoint key: `txid[32] || u32be(index)`. */
export function makeOutpointKey(txidHex, index) {
  const txid = hexToBytes(txidHex);
  if (txid.length !== 32) {
    throw new Error(`txid must be 32 bytes, got ${txid.length}`);
  }
  const key = new Uint8Array(36);
  key.set(txid, 0);
  new DataView(key.buffer).setUint32(32, index >>> 0, false);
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

export function verifyCarriedOpening(
  wasm,
  { opening, headerCommitment, carrierBlueScore, ghostdagK, epochConfig },
) {
  const op = toBytes(opening);
  const hdr = toBytes(headerCommitment);
  const cfg = normalizeEpochConfig(epochConfig);
  const cands = carriedParentCandidates(wasm, carrierBlueScore, ghostdagK, epochConfig);
  const { parsed, matchedParentBlueScore } = tryCandidates(cands, (pbs) =>
    cfg.isSchedule
      ? wasm.verify_opening_sched_wasm(op, hdr, pbs, cfg.value)
      : wasm.verify_opening_wasm(op, hdr, pbs, cfg.value),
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
