pub use kaspa_epmt_verify::MmrPeakLoc;

use crate::error::{EpmtError, Result};
use crate::hash::{
    d_empty, h48, h48_4way, Hash32, Hash48, Meter, Phase, TAG_DNODE, TAG_MMR_L, TAG_MMR_N,
    TAG_MMR_R,
};

#[inline]
pub fn hash_mmr_leaf(
    leaf_index: u64,
    block_hash: &Hash32,
    blue_score: u64,
    diff_root: &Hash48,
    meter: Option<&Meter>,
    phase: Phase,
) -> Hash48 {
    let mut pre = [0u8; 96];
    pre[0..8].copy_from_slice(&leaf_index.to_le_bytes());
    pre[8..40].copy_from_slice(block_hash);
    pre[40..48].copy_from_slice(&blue_score.to_le_bytes());
    pre[48..96].copy_from_slice(diff_root);
    h48(TAG_MMR_L, &pre, meter, phase)
}

#[inline]
pub fn hash_mmr_node(
    height: u8,
    left: &Hash48,
    right: &Hash48,
    meter: Option<&Meter>,
    phase: Phase,
) -> Hash48 {
    let mut pre = [0u8; 97];
    pre[0] = height;
    pre[1..49].copy_from_slice(left);
    pre[49..97].copy_from_slice(right);
    h48(TAG_MMR_N, &pre, meter, phase)
}

pub fn hash_mmr_root(
    leaf_count: u64,
    peaks: &[Hash48],
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Hash48> {
    if leaf_count == 0 {
        return Ok(d_empty());
    }
    if peaks.len() != leaf_count.count_ones() as usize {
        return Err(EpmtError::InvalidProof("MMR peak count mismatch"));
    }
    let mut pre = Vec::with_capacity(8 + peaks.len() * 48);
    pre.extend_from_slice(&leaf_count.to_le_bytes());
    for p in peaks {
        pre.extend_from_slice(p);
    }
    Ok(h48(TAG_MMR_R, &pre, meter, phase))
}


/// Deterministically locates `leaf_index` inside an MMR of `leaf_count` leaves.
/// Peaks are ordered from highest height (MSB set bit) to lowest (LSB set bit).
pub fn mmr_peak_location(leaf_count: u64, leaf_index: u64) -> Result<MmrPeakLoc> {
    if leaf_count == 0 || leaf_index >= leaf_count {
        return Err(EpmtError::InvalidProof("MMR leaf_index out of range"));
    }
    let total_peaks = leaf_count.count_ones() as usize;
    let mut offset = 0u64;
    let mut slot = 0usize;
    let max_bit = 63 - leaf_count.leading_zeros();
    for h in (0..=max_bit).rev() {
        if ((leaf_count >> h) & 1) == 1 {
            let span = 1u64 << h;
            if leaf_index < offset + span {
                return Ok(MmrPeakLoc {
                    peak_slot: slot,
                    total_peaks,
                    peak_height: h as usize,
                    local_index: leaf_index - offset,
                });
            }
            offset += span;
            slot += 1;
        }
    }
    Err(EpmtError::InvalidProof("MMR peak location failed"))
}

/// Persistent CoW per-epoch MMR accumulator.
/// Holds at most `<= 16` live peaks (< 1 KB) for O(1) branch cloning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmrState {
    pub leaf_count: u64,
    pub peaks: Box<[(u8, Hash48)]>,
    pub root: Hash48,
}

impl Default for MmrState {
    fn default() -> Self {
        Self::empty()
    }
}

impl MmrState {
    pub fn empty() -> Self {
        Self {
            leaf_count: 0,
            peaks: Vec::new().into_boxed_slice(),
            root: d_empty(),
        }
    }

    pub fn append(
        &self,
        block_hash: &Hash32,
        blue_score: u64,
        diff_root: &Hash48,
        meter: Option<&Meter>,
        phase: Phase,
    ) -> Self {
        let idx = self.leaf_count;
        let mut cur = hash_mmr_leaf(idx, block_hash, blue_score, diff_root, meter, phase);
        let mut h = 0u8;
        let mut next_peaks: Vec<(u8, Hash48)> = Vec::with_capacity(self.peaks.len() + 1);
        next_peaks.extend_from_slice(&self.peaks);
        while let Some(&(top_h, top_hash)) = next_peaks.last() {
            if top_h != h {
                break;
            }
            next_peaks.pop();
            h += 1;
            cur = hash_mmr_node(h, &top_hash, &cur, meter, phase);
        }
        next_peaks.push((h, cur));
        let new_count = idx + 1;
        let peak_hashes: Vec<Hash48> = next_peaks.iter().map(|(_, ph)| *ph).collect();
        let new_root = hash_mmr_root(new_count, &peak_hashes, meter, phase)
            .expect("peak count matches popcount");
        Self {
            leaf_count: new_count,
            peaks: next_peaks.into_boxed_slice(),
            root: new_root,
        }
    }
}

/// Builds `(siblings_bottom_up, other_peaks_msb_to_lsb)` for `leaf_index` given all epoch MMR leaves.
pub fn build_mmr_inclusion_proof(
    leaves: &[Hash48],
    leaf_index: u64,
) -> Result<(Vec<Hash48>, Vec<Hash48>)> {
    let leaf_count = leaves.len() as u64;
    let loc = mmr_peak_location(leaf_count, leaf_index)?;
    let max_bit = 63 - leaf_count.leading_zeros();

    let mut offset = 0usize;
    let mut slot = 0usize;
    let mut all_peaks: Vec<Hash48> = Vec::with_capacity(loc.total_peaks);
    let mut siblings: Vec<Hash48> = Vec::with_capacity(loc.peak_height);

    for h in (0..=max_bit).rev() {
        if ((leaf_count >> h) & 1) == 1 {
            let span = 1usize << h;
            let mut level: Vec<Hash48> = leaves[offset..offset + span].to_vec();
            offset += span;
            let mut idx_cur = loc.local_index as usize;
            for lvl in 0..(h as usize) {
                if slot == loc.peak_slot {
                    siblings.push(level[idx_cur ^ 1]);
                    idx_cur >>= 1;
                }
                let mut nxt = Vec::with_capacity(level.len() / 2);
                for pair in level.chunks_exact(2) {
                    nxt.push(hash_mmr_node(
                        (lvl + 1) as u8,
                        &pair[0],
                        &pair[1],
                        None,
                        Phase::Unmetered,
                    ));
                }
                level = nxt;
            }
            all_peaks.push(level[0]);
            slot += 1;
        }
    }

    let other_peaks: Vec<Hash48> = all_peaks
        .into_iter()
        .enumerate()
        .filter_map(|(i, p)| if i != loc.peak_slot { Some(p) } else { None })
        .collect();
    Ok((siblings, other_peaks))
}


// ---------------------------------------------------------------------------
// Balanced Binary Merkle Tree over Per-Block Diff Pages (Spec v2.4)
// ---------------------------------------------------------------------------

#[inline]
pub fn hash_diff_node(
    level: u8,
    left: &Hash48,
    right: &Hash48,
    meter: Option<&Meter>,
    phase: Phase,
) -> Hash48 {
    let mut pre = [0u8; 97];
    pre[0] = level;
    pre[1..49].copy_from_slice(left);
    pre[49..97].copy_from_slice(right);
    h48(TAG_DNODE, &pre, meter, phase)
}

/// Computes the canonical balanced binary Merkle root over non-empty diff page hashes,
/// promoting an unpaired odd node unchanged at each level (non-malleable because `n_rems`
/// and `n_adds` are explicitly committed in `TAG_DROOT`). Uses 4-way SIMD per layer.
pub fn diff_merkle_root(
    page_hashes: &[Hash48],
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Hash48> {
    if page_hashes.is_empty() {
        return Err(EpmtError::InvalidProof(
            "cannot compute diff merkle root of empty page list",
        ));
    }
    let mut level_nodes: Vec<Hash48> = page_hashes.to_vec();
    let mut lvl = 1u8;
    while level_nodes.len() > 1 {
        let pairs = level_nodes.len() / 2;
        let has_odd = (level_nodes.len() & 1) == 1;
        let mut nxt: Vec<Hash48> = Vec::with_capacity(pairs + usize::from(has_odd));
        let mut p = 0usize;
        while p + 4 <= pairs {
            let mut pre = [[0u8; 97]; 4];
            for k in 0..4 {
                let idx = 2 * (p + k);
                pre[k][0] = lvl;
                pre[k][1..49].copy_from_slice(&level_nodes[idx]);
                pre[k][49..97].copy_from_slice(&level_nodes[idx + 1]);
            }
            let digests = h48_4way(
                TAG_DNODE,
                [&pre[0], &pre[1], &pre[2], &pre[3]],
                meter,
                phase,
            );
            nxt.extend_from_slice(&digests);
            p += 4;
        }
        while p < pairs {
            nxt.push(hash_diff_node(
                lvl,
                &level_nodes[2 * p],
                &level_nodes[2 * p + 1],
                meter,
                phase,
            ));
            p += 1;
        }
        if has_odd {
            nxt.push(*level_nodes.last().unwrap());
        }
        level_nodes = nxt;
        lvl = lvl
            .checked_add(1)
            .ok_or(EpmtError::InvalidProof("diff merkle height overflow"))?;
    }
    Ok(level_nodes[0])
}

/// Exact deterministic sibling count for `leaf_index` in a `total_pages`-leaf diff Merkle tree.
pub fn diff_merkle_sibling_count(total_pages: usize, leaf_index: usize) -> Result<usize> {
    if total_pages == 0 || leaf_index >= total_pages {
        return Err(EpmtError::InvalidProof("diff page index out of bounds"));
    }
    let mut cnt = 0usize;
    let mut idx = leaf_index;
    let mut n = total_pages;
    while n > 1 {
        if !((idx & 1) == 0 && idx + 1 == n) {
            cnt += 1;
        }
        idx >>= 1;
        n = n.div_ceil(2);
    }
    Ok(cnt)
}

/// Builds the bottom-up Merkle inclusion siblings for `leaf_index` in `page_hashes`.
pub fn build_diff_merkle_proof(page_hashes: &[Hash48], leaf_index: usize) -> Result<Vec<Hash48>> {
    let n_total = page_hashes.len();
    let expected_sibs = diff_merkle_sibling_count(n_total, leaf_index)?;
    let mut level_nodes: Vec<Hash48> = page_hashes.to_vec();
    let mut idx = leaf_index;
    let mut lvl = 1u8;
    let mut siblings = Vec::with_capacity(expected_sibs);

    while level_nodes.len() > 1 {
        let m = level_nodes.len();
        if !((idx & 1) == 0 && idx + 1 == m) {
            siblings.push(level_nodes[idx ^ 1]);
        }
        let mut nxt = Vec::with_capacity(m.div_ceil(2));
        let mut i = 0usize;
        while i < m {
            if i + 1 < m {
                nxt.push(hash_diff_node(
                    lvl,
                    &level_nodes[i],
                    &level_nodes[i + 1],
                    None,
                    Phase::Unmetered,
                ));
            } else {
                nxt.push(level_nodes[i]);
            }
            i += 2;
        }
        level_nodes = nxt;
        idx >>= 1;
        lvl += 1;
    }
    Ok(siblings)
}
