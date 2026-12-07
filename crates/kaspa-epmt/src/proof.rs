use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use kaspa_epmt_verify::validate_batch_keys;

use crate::error::{EpmtError, Result};
use crate::hash::{h48, Hash32, Hash48, Phase, TAG_DPAGE, TAG_REC};
use crate::mmr::{build_diff_merkle_proof, hash_mmr_leaf, hash_mmr_node, mmr_peak_location};
use crate::state::{encode_add_page, encode_rem_page, DeltaChunk, EpmtState};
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
    let mut index = DeltaWindowIndex::new();
    index.sync(slot_tail(state, epoch_slot));
    index.generate_proof(state, epoch_slot, key, event_kind, entry_lookup)
}

fn slot_tail(state: &EpmtState, epoch_slot: DeltaEpochSlot) -> Option<&Arc<DeltaChunk>> {
    match epoch_slot {
        DeltaEpochSlot::DeltaCurr => state.delta_curr_log.as_ref(),
        DeltaEpochSlot::DeltaPrev => state.delta_prev_log.as_ref(),
    }
}

/// Lookup structure over one delta window (the chain of per-block diffs behind a delta log tail)
/// that serves sub-epoch delta proofs without rescanning or re-hashing the window.
///
/// It keeps the MMR leaf hashes and every complete interior node (so the peaks and the siblings of
/// any leaf are read, not recomputed) and a map from each removed or added key to its latest block
/// and position. [`DeltaWindowIndex::sync`] moves it to a new tail: a tail that extends the
/// current one costs only the new blocks, anything else (a reorg or a new epoch) rebuilds.
/// Proofs are byte-identical to [`generate_delta_event_proof`] on the same state.
///
/// Memory is about 100 bytes per distinct key in the window plus two 48-byte hashes per block.
#[derive(Default)]
pub struct DeltaWindowIndex {
    tail: Option<Arc<DeltaChunk>>,
    chunks: Vec<Arc<DeltaChunk>>,
    /// `levels[h][i]` is the MMR node of height `h` over leaves `i * 2^h ..`; only complete nodes.
    levels: Vec<Vec<Hash48>>,
    removals: HashMap<Key, (u32, u32)>,
    additions: HashMap<Key, (u32, u32)>,
    hashes: u64,
}

impl DeltaWindowIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Blocks indexed.
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// True when the index is at exactly this tail.
    pub fn is_at(&self, tail: Option<&Arc<DeltaChunk>>) -> bool {
        match (&self.tail, tail) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// BLAKE2b calls made so far to build and rebuild the index (a cost counter for tests).
    pub fn hash_count(&self) -> u64 {
        self.hashes
    }

    /// The MMR peaks, tallest first, as the epoch MMR holds them.
    pub fn peaks(&self) -> Vec<Hash48> {
        let n = self.chunks.len() as u64;
        let mut out = Vec::with_capacity(n.count_ones() as usize);
        let mut offset = 0usize;
        for h in (0..64u32).rev() {
            if (n >> h) & 1 == 1 {
                out.push(self.levels[h as usize][offset >> h]);
                offset += 1usize << h;
            }
        }
        out
    }

    /// Moves the index to `tail`, appending only blocks past the current tail when it is an
    /// ancestor of `tail`, and rebuilding from scratch otherwise.
    pub fn sync(&mut self, tail: Option<&Arc<DeltaChunk>>) {
        if self.is_at(tail) {
            return;
        }
        let mut fresh: Vec<Arc<DeltaChunk>> = Vec::new();
        let mut cur = tail.cloned();
        let mut found = self.tail.is_none();
        while let Some(c) = cur {
            if matches!(&self.tail, Some(t) if Arc::ptr_eq(t, &c)) {
                found = true;
                break;
            }
            cur = c.parent.clone();
            fresh.push(c);
        }
        if !found {
            *self = Self {
                hashes: self.hashes,
                ..Self::default()
            };
        }
        for c in fresh.into_iter().rev() {
            self.push(c);
        }
        self.tail = tail.cloned();
    }

    fn push(&mut self, chunk: Arc<DeltaChunk>) {
        let idx = self.chunks.len();
        let leaf = hash_mmr_leaf(
            idx as u64,
            &chunk.block_hash,
            chunk.blue_score,
            &chunk.diff_root,
            None,
            Phase::Unmetered,
        );
        self.hashes += 1;
        if self.levels.is_empty() {
            self.levels.push(Vec::new());
        }
        self.levels[0].push(leaf);
        let mut h = 1usize;
        while self.levels[h - 1].len() % 2 == 0 {
            let below = &self.levels[h - 1];
            let n = below.len();
            let node = hash_mmr_node(h as u8, &below[n - 2], &below[n - 1], None, Phase::Unmetered);
            self.hashes += 1;
            if self.levels.len() == h {
                self.levels.push(Vec::new());
            }
            self.levels[h].push(node);
            h += 1;
        }
        // Later blocks overwrite earlier ones; within a block the first position wins.
        for (j, k) in chunk.removals.iter().enumerate().rev() {
            self.removals.insert(*k, (idx as u32, j as u32));
        }
        for (j, a) in chunk.hashed_adds.iter().enumerate().rev() {
            self.additions.insert(a.key, (idx as u32, j as u32));
        }
        self.chunks.push(chunk);
    }

    /// `(siblings_bottom_up, other_peaks_tallest_first)` for `leaf_index`.
    fn inclusion_proof(&self, leaf_index: u64) -> Result<(Vec<Hash48>, Vec<Hash48>)> {
        let n = self.chunks.len() as u64;
        let loc = mmr_peak_location(n, leaf_index)?;
        let mut siblings = Vec::with_capacity(loc.peak_height);
        let mut others = Vec::with_capacity(loc.total_peaks.saturating_sub(1));
        let mut offset = 0usize;
        let mut slot = 0usize;
        for h in (0..64u32).rev() {
            if (n >> h) & 1 == 0 {
                continue;
            }
            if slot == loc.peak_slot {
                for lvl in 0..h as usize {
                    let at = (offset >> lvl) + (loc.local_index as usize >> lvl);
                    siblings.push(self.levels[lvl][at ^ 1]);
                }
            } else {
                others.push(self.levels[h as usize][offset >> h]);
            }
            offset += 1usize << h;
            slot += 1;
        }
        Ok((siblings, others))
    }

    /// As [`generate_delta_event_proof`], for an index already synced to the slot's tail in `state`.
    pub fn generate_proof(
        &self,
        state: &EpmtState,
        epoch_slot: DeltaEpochSlot,
        key: &Key,
        event_kind: DeltaEventKind,
        entry_lookup: Option<&BTreeMap<Key, Vec<u8>>>,
    ) -> Result<Vec<u8>> {
        if !self.is_at(slot_tail(state, epoch_slot)) {
            return Err(EpmtError::InvalidProof("delta index is not at the state's tail"));
        }
        if self.chunks.is_empty() {
            return Err(EpmtError::InvalidProof("selected delta epoch is empty"));
        }
        let found = match event_kind {
            DeltaEventKind::Removal => self.removals.get(key),
            DeltaEventKind::Addition => self.additions.get(key),
        };
        let &(target_idx, target_pos) =
            found.ok_or(EpmtError::InvalidProof("event not found in selected delta epoch"))?;
        let (target_idx, target_pos) = (target_idx as usize, target_pos as usize);
        let (siblings, other_peaks) = self.inclusion_proof(target_idx as u64)?;
        let chunks = &self.chunks;

        let ch = &chunks[target_idx];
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
