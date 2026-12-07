use std::collections::BTreeMap;
use std::sync::Arc;

use kaspa_epmt_verify::validate_batch_keys;

use crate::error::{EpmtError, Result};
use crate::hash::{h48, Hash32, Hash48, Phase, TAG_DPAGE, TAG_REC};
use crate::mmr::{build_diff_merkle_proof, build_mmr_inclusion_proof, hash_mmr_leaf};
use crate::state::{collect_delta_chunks, encode_add_page, encode_rem_page, EpmtState};
use crate::tree::TreeNode;
use crate::{get_bit, pack_u48, EpochSchedule, Key, INLINE_LEAF_MAX_LEN, PAGE_SIZE};

pub use kaspa_epmt_verify::{
    DeltaEpochSlot, DeltaEventKind, DeltaEventOutcome, ProofOutcome, VerifiedBatchProof,
    VerifiedDeltaEvent, VerifiedProof, MAX_BATCH_KEYS, MAX_DIFF_PAGES,
};

pub fn generate_proof(
    state: &EpmtState,
    key: &Key,
    base_utxos: &BTreeMap<Key, Vec<u8>>,
) -> Result<Vec<u8>> {
    let (_, total_count, total_bytes) = state.base_triple();
    let mut out = Vec::with_capacity(288 + 24 * 62);
    out.extend_from_slice(&pack_u48(total_count)?);
    out.extend_from_slice(&pack_u48(total_bytes)?);
    out.extend_from_slice(&state.base_block_hash);
    out.extend_from_slice(&state.base_blue_score.to_le_bytes());
    out.extend_from_slice(&state.delta_prev_tail);
    out.extend_from_slice(&state.delta_curr_tail);

    let Some(root) = state.base_tree.as_ref() else {
        out.push(0x00);
        out.extend_from_slice(&0u16.to_le_bytes());
        return Ok(out);
    };

    let mut steps: Vec<(u16, Arc<TreeNode>)> = Vec::with_capacity(32);
    let mut cur = Arc::clone(root);
    loop {
        match cur.as_ref() {
            TreeNode::Internal(inner) => {
                if get_bit(key, inner.d) == 0 {
                    steps.push((inner.d, Arc::clone(&inner.right)));
                    cur = Arc::clone(&inner.left);
                } else {
                    steps.push((inner.d, Arc::clone(&inner.left)));
                    cur = Arc::clone(&inner.right);
                }
            }
            TreeNode::Leaf(leaf) => {
                if &leaf.key == key {
                    let entry = base_utxos
                        .get(key)
                        .ok_or(EpmtError::InvalidProof("missing entry in base_utxos map"))?;
                    let elen = u32::try_from(entry.len())
                        .map_err(|_| EpmtError::EntryTooLarge(entry.len()))?;
                    out.push(0x01);
                    out.extend_from_slice(&elen.to_le_bytes());
                    out.extend_from_slice(entry);
                } else {
                    let entry_p = base_utxos
                        .get(&leaf.key)
                        .ok_or(EpmtError::InvalidProof("missing neighbor entry in base_utxos map"))?;
                    let elen = u32::try_from(entry_p.len())
                        .map_err(|_| EpmtError::EntryTooLarge(entry_p.len()))?;
                    out.push(0x02);
                    out.extend_from_slice(&leaf.key);
                    out.extend_from_slice(&elen.to_le_bytes());
                    if entry_p.len() <= INLINE_LEAF_MAX_LEN {
                        out.extend_from_slice(entry_p);
                    } else {
                        let v_p = h48(TAG_REC, entry_p, None, Phase::Unmetered);
                        out.extend_from_slice(&v_p);
                    }
                }
                break;
            }
        }
    }

    steps.reverse();
    out.extend_from_slice(&(steps.len() as u16).to_le_bytes());
    for (d, sib) in steps {
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&pack_u48(sib.count())?);
        out.extend_from_slice(&pack_u48(sib.nbytes())?);
        out.extend_from_slice(&sib.hash());
    }
    Ok(out)
}

/// Strictly verifies a Spec v2.4 base-snapshot proof by delegating to `kaspa-epmt-verify`.
pub fn verify_proof(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    key: &Key,
    proof: &[u8],
) -> Result<VerifiedProof> {
    kaspa_epmt_verify::verify_proof(header_commitment, parent_blue_score, epoch_width, key, proof)
        .map_err(Into::into)
}

/// As [`verify_proof`], mapping `parent_blue_score` to its epoch through a consensus schedule.
pub fn verify_proof_with_schedule(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    schedule: &EpochSchedule,
    key: &Key,
    proof: &[u8],
) -> Result<VerifiedProof> {
    kaspa_epmt_verify::verify_proof_with_schedule(
        header_commitment,
        parent_blue_score,
        schedule,
        key,
        proof,
    )
    .map_err(Into::into)
}

/// Generates a compact O(log m + log E) sub-epoch `DeltaEventProof` proving that `key` was spent
/// (`Removal`) or created (`Addition`) in a specific block inside `DeltaCurr` or `DeltaPrev`.
///
/// Inclusion-only semantics: a delta event proof shows only that a removal or addition occurred
/// in that block. It does NOT show that an added coin is still unspent in later blocks; current
/// membership or non-membership at a finalized snapshot is authenticated at `base_block(H)`.
pub fn generate_delta_event_proof(
    state: &EpmtState,
    epoch_slot: DeltaEpochSlot,
    key: &Key,
    event_kind: DeltaEventKind,
    entry_lookup: Option<&BTreeMap<Key, Vec<u8>>>,
) -> Result<Vec<u8>> {
    let tail_log = match epoch_slot {
        DeltaEpochSlot::DeltaCurr => state.delta_curr_log.as_ref(),
        DeltaEpochSlot::DeltaPrev => state.delta_prev_log.as_ref(),
    };
    let chunks = collect_delta_chunks(tail_log);
    if chunks.is_empty() {
        return Err(EpmtError::InvalidProof("selected delta epoch is empty"));
    }

    let mut found: Option<(usize, usize)> = None;
    for (i, ch) in chunks.iter().enumerate().rev() {
        let pos = match event_kind {
            DeltaEventKind::Removal => ch.removals.iter().position(|k| k == key),
            DeltaEventKind::Addition => ch.hashed_adds.iter().position(|a| &a.key == key),
        };
        if let Some(j) = pos {
            found = Some((i, j));
            break;
        }
    }
    let (target_idx, target_pos) =
        found.ok_or(EpmtError::InvalidProof("event not found in selected delta epoch"))?;

    let leaf_hashes: Vec<Hash48> = chunks
        .iter()
        .enumerate()
        .map(|(i, ch)| {
            hash_mmr_leaf(
                i as u64,
                &ch.block_hash,
                ch.blue_score,
                &ch.diff_root,
                None,
                Phase::Unmetered,
            )
        })
        .collect();
    let (siblings, other_peaks) = build_mmr_inclusion_proof(&leaf_hashes, target_idx as u64)?;

    let ch = chunks[target_idx];
    let n_rems = ch.removals.len();
    let n_adds = ch.hashed_adds.len();

    let rem_page_blobs: Vec<Vec<u8>> = ch
        .removals
        .chunks(PAGE_SIZE)
        .map(encode_rem_page)
        .collect();
    let add_page_blobs: Vec<Vec<u8>> = ch
        .hashed_adds
        .chunks(PAGE_SIZE)
        .map(encode_add_page)
        .collect();

    let mut all_page_hashes: Vec<Hash48> =
        Vec::with_capacity(rem_page_blobs.len() + add_page_blobs.len());
    for b in &rem_page_blobs {
        all_page_hashes.push(h48(TAG_DPAGE, b, None, Phase::Unmetered));
    }
    for b in &add_page_blobs {
        all_page_hashes.push(h48(TAG_DPAGE, b, None, Phase::Unmetered));
    }

    let page_index = target_pos / PAGE_SIZE;
    let event_in_page = (target_pos % PAGE_SIZE) as u8;
    let (opened_page, opened_global_slot) = match event_kind {
        DeltaEventKind::Removal => (&rem_page_blobs[page_index], page_index),
        DeltaEventKind::Addition => (&add_page_blobs[page_index], rem_page_blobs.len() + page_index),
    };

    let diff_siblings = build_diff_merkle_proof(&all_page_hashes, opened_global_slot)?;

    let mut out = Vec::with_capacity(512 + opened_page.len() + diff_siblings.len() * 48);
    out.push(epoch_slot as u8);
    match epoch_slot {
        DeltaEpochSlot::DeltaCurr => {
            out.extend_from_slice(&state.epoch_anchor);
        }
        DeltaEpochSlot::DeltaPrev => {
            out.extend_from_slice(&state.base_block_hash);
            out.extend_from_slice(&state.base_blue_score.to_le_bytes());
            out.extend_from_slice(&state.base_id);
            out.extend_from_slice(&state.delta_curr_tail);
        }
    }

    out.extend_from_slice(&(chunks.len() as u64).to_le_bytes());
    out.extend_from_slice(&(target_idx as u64).to_le_bytes());
    out.extend_from_slice(&ch.block_hash);
    out.extend_from_slice(&ch.blue_score.to_le_bytes());
    for s in &siblings {
        out.extend_from_slice(s);
    }
    for p in &other_peaks {
        out.extend_from_slice(p);
    }

    out.push(event_kind as u8);
    out.extend_from_slice(&(n_rems as u32).to_le_bytes());
    out.extend_from_slice(&(n_adds as u32).to_le_bytes());
    out.extend_from_slice(&(page_index as u32).to_le_bytes());
    out.push(event_in_page);
    out.extend_from_slice(&(opened_page.len() as u32).to_le_bytes());
    out.extend_from_slice(opened_page);
    for ds in &diff_siblings {
        out.extend_from_slice(ds);
    }

    if event_kind == DeltaEventKind::Addition {
        let entry = entry_lookup
            .and_then(|m| m.get(key))
            .ok_or(EpmtError::InvalidProof("missing raw entry for Addition delta proof"))?;
        out.extend_from_slice(entry);
    }

    Ok(out)
}

/// Strictly verifies a Spec v2.4 sub-epoch `DeltaEventProof` by delegating to `kaspa-epmt-verify`.
///
/// Inclusion-only semantics: verifying an `Addition` event proves that the outpoint was created
/// in `block_hash`, not that it remained unspent in subsequent blocks.
pub fn verify_delta_event_proof(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    key: &Key,
    proof: &[u8],
) -> Result<VerifiedDeltaEvent> {
    kaspa_epmt_verify::verify_delta_event_proof(
        header_commitment,
        parent_blue_score,
        epoch_width,
        key,
        proof,
    )
    .map_err(Into::into)
}

/// As [`verify_delta_event_proof`], mapping header and block blue scores through a schedule.
pub fn verify_delta_event_proof_with_schedule(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    schedule: &EpochSchedule,
    key: &Key,
    proof: &[u8],
) -> Result<VerifiedDeltaEvent> {
    kaspa_epmt_verify::verify_delta_event_proof_with_schedule(
        header_commitment,
        parent_blue_score,
        schedule,
        key,
        proof,
    )
    .map_err(Into::into)
}

/// Generates a Spec v2.4 deduplicated multi-key base-snapshot proof for strictly sorted unique `keys`.
pub fn generate_batch_proof(
    state: &EpmtState,
    keys: &[Key],
    base_utxos: &BTreeMap<Key, Vec<u8>>,
) -> Result<Vec<u8>> {
    validate_batch_keys(keys)?;

    let (_, total_count, total_bytes) = state.base_triple();
    let mut out = Vec::with_capacity(256 + keys.len() * 512);
    out.extend_from_slice(&pack_u48(total_count)?);
    out.extend_from_slice(&pack_u48(total_bytes)?);
    out.extend_from_slice(&state.base_block_hash);
    out.extend_from_slice(&state.base_blue_score.to_le_bytes());
    out.extend_from_slice(&state.delta_prev_tail);
    out.extend_from_slice(&state.delta_curr_tail);

    let Some(root) = state.base_tree.as_ref() else {
        out.push(0x00);
        return Ok(out);
    };

    out.push(0x01);

    fn emit_stub(node: &TreeNode, out: &mut Vec<u8>) -> Result<()> {
        out.push(0x03);
        out.extend_from_slice(&pack_u48(node.count())?);
        out.extend_from_slice(&pack_u48(node.nbytes())?);
        out.extend_from_slice(&node.hash());
        Ok(())
    }

    fn emit(
        node: &TreeNode,
        subset: &[Key],
        base_utxos: &BTreeMap<Key, Vec<u8>>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        match node {
            TreeNode::Leaf(leaf) => {
                if let Some(match_idx) = subset.iter().position(|k| k == &leaf.key) {
                    let entry = base_utxos
                        .get(&leaf.key)
                        .ok_or(EpmtError::InvalidProof("missing entry in base_utxos map"))?;
                    let elen = u32::try_from(entry.len())
                        .map_err(|_| EpmtError::EntryTooLarge(entry.len()))?;
                    out.push(0x01);
                    out.extend_from_slice(&(match_idx as u32).to_le_bytes());
                    out.extend_from_slice(&elen.to_le_bytes());
                    out.extend_from_slice(entry);
                } else {
                    let entry_p = base_utxos
                        .get(&leaf.key)
                        .ok_or(EpmtError::InvalidProof("missing neighbor entry in base_utxos map"))?;
                    let elen = u32::try_from(entry_p.len())
                        .map_err(|_| EpmtError::EntryTooLarge(entry_p.len()))?;
                    out.push(0x02);
                    out.extend_from_slice(&leaf.key);
                    out.extend_from_slice(&elen.to_le_bytes());
                    if entry_p.len() <= INLINE_LEAF_MAX_LEN {
                        out.extend_from_slice(entry_p);
                    } else {
                        let v_p = h48(TAG_REC, entry_p, None, Phase::Unmetered);
                        out.extend_from_slice(&v_p);
                    }
                }
                Ok(())
            }
            TreeNode::Internal(inner) => {
                let mut left_sub: Vec<Key> = Vec::new();
                let mut right_sub: Vec<Key> = Vec::new();
                for &k in subset {
                    if get_bit(&k, inner.d) == 0 {
                        left_sub.push(k);
                    } else {
                        right_sub.push(k);
                    }
                }
                out.push(0x00);
                out.extend_from_slice(&inner.d.to_le_bytes());
                if left_sub.is_empty() {
                    emit_stub(&inner.left, out)?;
                } else {
                    emit(&inner.left, &left_sub, base_utxos, out)?;
                }
                if right_sub.is_empty() {
                    emit_stub(&inner.right, out)?;
                } else {
                    emit(&inner.right, &right_sub, base_utxos, out)?;
                }
                Ok(())
            }
        }
    }

    emit(root, keys, base_utxos, &mut out)?;
    Ok(out)
}

/// Strictly verifies a Spec v2.4 deduplicated batch base proof by delegating to `kaspa-epmt-verify`.
pub fn verify_batch_proof(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    keys: &[Key],
    proof: &[u8],
) -> Result<VerifiedBatchProof> {
    kaspa_epmt_verify::verify_batch_proof(
        header_commitment,
        parent_blue_score,
        epoch_width,
        keys,
        proof,
    )
    .map_err(Into::into)
}

/// As [`verify_batch_proof`], mapping `parent_blue_score` to its epoch through a schedule.
pub fn verify_batch_proof_with_schedule(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    schedule: &EpochSchedule,
    keys: &[Key],
    proof: &[u8],
) -> Result<VerifiedBatchProof> {
    kaspa_epmt_verify::verify_batch_proof_with_schedule(
        header_commitment,
        parent_blue_score,
        schedule,
        keys,
        proof,
    )
    .map_err(Into::into)
}
