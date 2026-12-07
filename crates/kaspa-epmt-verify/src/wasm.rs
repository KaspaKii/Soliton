//! Zero-serde WASM bindings (`--features wasm`) for browser and light-wallet clients.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use wasm_bindgen::prelude::*;

use crate::{
    carried_parent_blue_scores, carried_parent_blue_scores_with_schedule, verify_batch_proof,
    verify_batch_proof_with_schedule, verify_delta_event_proof,
    verify_delta_event_proof_with_schedule, verify_opening_bytes,
    verify_opening_bytes_with_schedule, verify_proof, verify_proof_with_schedule, DeltaEpochSlot,
    DeltaEventOutcome, EpochSchedule, Key, ProofOutcome, VerifiedBatchProof, VerifiedDeltaEvent,
    VerifiedOpening, VerifiedProof,
};

fn to_hex(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(LUT[(b >> 4) as usize] as char);
        s.push(LUT[(b & 0x0f) as usize] as char);
    }
    s
}

fn parse_h32(slice: &[u8], name: &str) -> Result<[u8; 32], JsValue> {
    if slice.len() != 32 {
        return Err(JsValue::from_str(&format!("{name} must be 32 bytes")));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(slice);
    Ok(out)
}

fn parse_key(slice: &[u8]) -> Result<Key, JsValue> {
    if slice.len() != 36 {
        return Err(JsValue::from_str("key must be 36 bytes"));
    }
    let mut out = [0u8; 36];
    out.copy_from_slice(slice);
    Ok(out)
}

fn parse_keys(keys_concat_36b: &[u8]) -> Result<Vec<Key>, JsValue> {
    if keys_concat_36b.is_empty() || keys_concat_36b.len() % 36 != 0 {
        return Err(JsValue::from_str("keys_concat_36b must be a non-empty multiple of 36 bytes"));
    }
    let mut keys = Vec::with_capacity(keys_concat_36b.len() / 36);
    for ch in keys_concat_36b.chunks_exact(36) {
        keys.push(parse_key(ch)?);
    }
    Ok(keys)
}

/// Parses a flat `[B_0, e_0, E_0, B_1, e_1, E_1, ...]` schedule (structure checks only).
fn parse_schedule(schedule_flat: &[u64]) -> Result<EpochSchedule, JsValue> {
    EpochSchedule::from_flat_triples(schedule_flat)
        .map_err(|e| JsValue::from_str(&format!("invalid epoch schedule: {e}")))
}

fn proof_json(v: VerifiedProof) -> String {
    let (is_member, entry_json) = match v.outcome {
        ProofOutcome::Member(e) => (true, format!("\"{}\"", to_hex(&e))),
        ProofOutcome::Absent => (false, "null".to_string()),
    };
    format!(
        "{{\"valid\":true,\"is_member\":{is_member},\"base_block_hash\":\"{}\",\"base_blue_score\":{},\"entry_hex\":{entry_json}}}",
        to_hex(&v.base_block_hash),
        v.base_blue_score
    )
}

fn batch_json(v: VerifiedBatchProof) -> String {
    let mut entries = String::from("[");
    for (i, o) in v.outcomes.iter().enumerate() {
        if i > 0 {
            entries.push(',');
        }
        match o {
            ProofOutcome::Member(e) => {
                entries.push('"');
                entries.push_str(&to_hex(e));
                entries.push('"');
            }
            ProofOutcome::Absent => entries.push_str("null"),
        }
    }
    entries.push(']');
    format!(
        "{{\"valid\":true,\"base_block_hash\":\"{}\",\"base_blue_score\":{},\"entries_hex\":{entries}}}",
        to_hex(&v.base_block_hash),
        v.base_blue_score
    )
}

fn delta_json(v: VerifiedDeltaEvent) -> String {
    let slot = match v.epoch_slot {
        DeltaEpochSlot::DeltaCurr => "delta_curr",
        DeltaEpochSlot::DeltaPrev => "delta_prev",
    };
    let (kind, entry_json) = match v.outcome {
        DeltaEventOutcome::Removed => ("removal", "null".to_string()),
        DeltaEventOutcome::Added(e) => ("addition", format!("\"{}\"", to_hex(&e))),
    };
    format!(
        "{{\"valid\":true,\"epoch_slot\":\"{slot}\",\"event_kind\":\"{kind}\",\"block_hash\":\"{}\",\"block_blue_score\":{},\"entry_hex\":{entry_json}}}",
        to_hex(&v.block_hash),
        v.block_blue_score
    )
}

fn opening_json(v: VerifiedOpening) -> String {
    format!(
        "{{\"valid\":true,\"base_root\":\"{}\",\"base_count\":{},\"base_bytes\":{},\"base_block_hash\":\"{}\",\"base_blue_score\":{}}}",
        to_hex(&v.base_root),
        v.base_count,
        v.base_bytes,
        to_hex(&v.base_block_hash),
        v.base_blue_score
    )
}

/// Verifies a Spec v2.4 single-key base proof and returns JSON metadata.
#[wasm_bindgen]
pub fn verify_proof_wasm(
    header_commitment: &[u8],
    parent_blue_score: u64,
    epoch_width: u64,
    key: &[u8],
    proof: &[u8],
) -> Result<String, JsValue> {
    let hdr = parse_h32(header_commitment, "header_commitment")?;
    let k = parse_key(key)?;
    let v = verify_proof(&hdr, parent_blue_score, epoch_width, &k, proof)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(proof_json(v))
}

/// As `verify_proof_wasm`, with the epoch schedule as flat `[B_j, e_j, E_j]` triples.
#[wasm_bindgen]
pub fn verify_proof_sched_wasm(
    header_commitment: &[u8],
    parent_blue_score: u64,
    schedule_flat: &[u64],
    key: &[u8],
    proof: &[u8],
) -> Result<String, JsValue> {
    let hdr = parse_h32(header_commitment, "header_commitment")?;
    let k = parse_key(key)?;
    let schedule = parse_schedule(schedule_flat)?;
    let v = verify_proof_with_schedule(&hdr, parent_blue_score, &schedule, &k, proof)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(proof_json(v))
}

/// Verifies a Spec v2.4 deduplicated batch base proof for concatenated 36-byte sorted keys.
#[wasm_bindgen]
pub fn verify_batch_proof_wasm(
    header_commitment: &[u8],
    parent_blue_score: u64,
    epoch_width: u64,
    keys_concat_36b: &[u8],
    proof: &[u8],
) -> Result<String, JsValue> {
    let hdr = parse_h32(header_commitment, "header_commitment")?;
    let keys = parse_keys(keys_concat_36b)?;
    let v = verify_batch_proof(&hdr, parent_blue_score, epoch_width, &keys, proof)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(batch_json(v))
}

/// As `verify_batch_proof_wasm`, with the epoch schedule as flat `[B_j, e_j, E_j]` triples.
#[wasm_bindgen]
pub fn verify_batch_proof_sched_wasm(
    header_commitment: &[u8],
    parent_blue_score: u64,
    schedule_flat: &[u64],
    keys_concat_36b: &[u8],
    proof: &[u8],
) -> Result<String, JsValue> {
    let hdr = parse_h32(header_commitment, "header_commitment")?;
    let keys = parse_keys(keys_concat_36b)?;
    let schedule = parse_schedule(schedule_flat)?;
    let v = verify_batch_proof_with_schedule(&hdr, parent_blue_score, &schedule, &keys, proof)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(batch_json(v))
}

/// Verifies a Spec v2.4 sub-epoch Merkleized MMR `DeltaEventProof` and returns JSON metadata.
#[wasm_bindgen]
pub fn verify_delta_event_proof_wasm(
    header_commitment: &[u8],
    parent_blue_score: u64,
    epoch_width: u64,
    key: &[u8],
    proof: &[u8],
) -> Result<String, JsValue> {
    let hdr = parse_h32(header_commitment, "header_commitment")?;
    let k = parse_key(key)?;
    let v = verify_delta_event_proof(&hdr, parent_blue_score, epoch_width, &k, proof)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(delta_json(v))
}

/// As `verify_delta_event_proof_wasm`, with the epoch schedule as flat `[B_j, e_j, E_j]` triples.
#[wasm_bindgen]
pub fn verify_delta_event_proof_sched_wasm(
    header_commitment: &[u8],
    parent_blue_score: u64,
    schedule_flat: &[u64],
    key: &[u8],
    proof: &[u8],
) -> Result<String, JsValue> {
    let hdr = parse_h32(header_commitment, "header_commitment")?;
    let k = parse_key(key)?;
    let schedule = parse_schedule(schedule_flat)?;
    let v = verify_delta_event_proof_with_schedule(&hdr, parent_blue_score, &schedule, &k, proof)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(delta_json(v))
}

/// Verifies a raw 196-byte snapshot opening message against a confirmed header commitment.
/// `expected_base_block_hash` (32 bytes) is the base block the caller syncs to, the pruning point
/// in Spec Section 9.6 step 1, which says the opening MUST name it; so it is required.
#[wasm_bindgen]
pub fn verify_opening_wasm(
    opening_196b: &[u8],
    header_commitment: &[u8],
    parent_blue_score: u64,
    epoch_width: u64,
    expected_base_block_hash: &[u8],
) -> Result<String, JsValue> {
    let hdr = parse_h32(header_commitment, "header_commitment")?;
    let expected = parse_h32(expected_base_block_hash, "expected_base_block_hash")?;
    let v = verify_opening_bytes(
        opening_196b,
        &hdr,
        parent_blue_score,
        epoch_width,
        Some(&expected),
    )
    .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(opening_json(v))
}

/// As `verify_opening_wasm`, with the epoch schedule as flat `[B_j, e_j, E_j]` triples.
#[wasm_bindgen]
pub fn verify_opening_sched_wasm(
    opening_196b: &[u8],
    header_commitment: &[u8],
    parent_blue_score: u64,
    schedule_flat: &[u64],
    expected_base_block_hash: &[u8],
) -> Result<String, JsValue> {
    let hdr = parse_h32(header_commitment, "header_commitment")?;
    let schedule = parse_schedule(schedule_flat)?;
    let expected = parse_h32(expected_base_block_hash, "expected_base_block_hash")?;
    let v = verify_opening_bytes_with_schedule(
        opening_196b,
        &hdr,
        parent_blue_score,
        &schedule,
        Some(&expected),
    )
    .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(opening_json(v))
}

/// Light-client rule (Spec Section 8.5): the one or two values to try as `parent_blue_score`
/// when only the carrying block's blue score is known, latest first. At most one verifies.
#[wasm_bindgen]
pub fn carried_parent_blue_scores_wasm(
    carrier_blue_score: u64,
    ghostdag_k: u64,
    epoch_width: u64,
) -> Result<Vec<u64>, JsValue> {
    let (latest, earlier) = carried_parent_blue_scores(carrier_blue_score, ghostdag_k, epoch_width)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(earlier.map_or_else(|| alloc::vec![latest], |e| alloc::vec![latest, e]))
}

/// As `carried_parent_blue_scores_wasm`, with the epoch schedule as flat `[B_j, e_j, E_j]` triples.
#[wasm_bindgen]
pub fn carried_parent_blue_scores_sched_wasm(
    carrier_blue_score: u64,
    ghostdag_k: u64,
    schedule_flat: &[u64],
) -> Result<Vec<u64>, JsValue> {
    let schedule = parse_schedule(schedule_flat)?;
    let (latest, earlier) =
        carried_parent_blue_scores_with_schedule(carrier_blue_score, ghostdag_k, &schedule)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(earlier.map_or_else(|| alloc::vec![latest], |e| alloc::vec![latest, e]))
}
