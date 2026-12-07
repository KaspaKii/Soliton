use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

use crate::error::{EpmtError, Result};
use crate::hash::{compute_leaf_hash, h48, Hash32, Hash48, Phase, TAG_NODE};
use crate::hybrid::{top_bits, HybridPmt, PageWrite, SubtreeStore, SubtreeTriple};
use crate::state::EpmtState;
use crate::tree::{build_from_sorted_leaves, make_leaf_from_hash, TreeNode};
use crate::{first_diff_bit, pack_u48, EpochSchedule, Key, KEY_LEN, MAX_U48};

pub use kaspa_epmt_verify::{ExpansionEdge, VerifiedOpening, MAX_WIRE_EXPANSION_EDGES};

pub const DEFAULT_MAX_FRONTIER_ENTRIES: usize = 65_536;
/// Most records one records response may carry. [`HonestSnapshotPeer::get_records`] refuses a
/// larger subtree, and the sync driver never asks for one (its count cap is clamped to this).
pub const MAX_RECORDS_PER_RESPONSE: u64 = 4_096;
/// Largest entry byte total of a records response with more than one record. A single record is
/// always served: it cannot be split further.
pub const MAX_RECORD_BYTES_PER_RESPONSE: u64 = 1 << 20;
/// Most levels [`HonestSnapshotPeer::expand`] walks for one request, matching the driver's
/// per-request edge limit of `2^12 - 1`.
pub const MAX_EXPAND_LEVELS: usize = 12;
const STREAM_WRITE_BATCH_PAGES: usize = 256;

/// Decodes a length-prefixed wire list of `ExpansionEdge`s safely (delegates to `kaspa-epmt-verify`).
pub fn decode_expansion_batch(data: &[u8]) -> Result<Vec<ExpansionEdge>> {
    kaspa_epmt_verify::decode_expansion_batch(data).map_err(Into::into)
}

/// Verifies a raw 196-byte snapshot opening message (delegates to `kaspa-epmt-verify`).
pub fn verify_opening_bytes(
    raw: &[u8],
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    expected_base_block_hash: Option<&Hash32>,
) -> Result<VerifiedOpening> {
    kaspa_epmt_verify::verify_opening_bytes(
        raw,
        header_commitment,
        parent_blue_score,
        epoch_width,
        expected_base_block_hash,
    )
    .map_err(Into::into)
}

/// As [`verify_opening_bytes`], mapping `parent_blue_score` to its epoch through a schedule.
pub fn verify_opening_bytes_with_schedule(
    raw: &[u8],
    header_commitment: &Hash32,
    parent_blue_score: u64,
    schedule: &EpochSchedule,
    expected_base_block_hash: Option<&Hash32>,
) -> Result<VerifiedOpening> {
    kaspa_epmt_verify::verify_opening_bytes_with_schedule(
        raw,
        header_commitment,
        parent_blue_score,
        schedule,
        expected_base_block_hash,
    )
    .map_err(Into::into)
}

pub trait SnapshotPeer: Send + Sync {
    fn get_opening(&self) -> Result<[u8; 196]>;
    fn expand(
        &self,
        node_hash: &Hash48,
        max_levels: usize,
        count_cap: u64,
        byte_cap: u64,
    ) -> Result<Vec<ExpansionEdge>>;
    fn get_records(&self, node_hash: &Hash48) -> Result<Vec<(Key, Vec<u8>)>>;
}

pub struct HonestSnapshotPeer {
    opening: [u8; 196],
    utxos: BTreeMap<Key, Vec<u8>>,
    by_hash: HashMap<Hash48, Arc<TreeNode>>,
}

/// Whether a subtree of `count` records and `nbytes` entry bytes fits one records response
/// ([`MAX_RECORDS_PER_RESPONSE`], [`MAX_RECORD_BYTES_PER_RESPONSE`]).
pub fn records_response_allowed(count: u64, nbytes: u64) -> bool {
    count <= MAX_RECORDS_PER_RESPONSE && (count <= 1 || nbytes <= MAX_RECORD_BYTES_PER_RESPONSE)
}

impl HonestSnapshotPeer {
    /// `(count, nbytes)` of the subtree rooted at `node_hash`, if this peer serves it.
    pub fn subtree_size(&self, node_hash: &Hash48) -> Option<(u64, u64)> {
        self.by_hash.get(node_hash).map(|n| (n.count(), n.nbytes()))
    }

    pub fn new(state: &EpmtState, base_utxos: BTreeMap<Key, Vec<u8>>) -> Result<Self> {
        let opening = state.epoch_opening()?;
        let mut by_hash = HashMap::new();
        if let Some(ref root) = state.base_tree {
            Self::index(root, &mut by_hash);
        }
        Ok(Self {
            opening,
            utxos: base_utxos,
            by_hash,
        })
    }

    fn index(node: &Arc<TreeNode>, map: &mut HashMap<Hash48, Arc<TreeNode>>) {
        map.insert(node.hash(), Arc::clone(node));
        if let TreeNode::Internal(inner) = node.as_ref() {
            Self::index(&inner.left, map);
            Self::index(&inner.right, map);
        }
    }
}

impl SnapshotPeer for HonestSnapshotPeer {
    fn get_opening(&self) -> Result<[u8; 196]> {
        Ok(self.opening)
    }

    fn expand(
        &self,
        node_hash: &Hash48,
        max_levels: usize,
        count_cap: u64,
        byte_cap: u64,
    ) -> Result<Vec<ExpansionEdge>> {
        let node = self
            .by_hash
            .get(node_hash)
            .ok_or(EpmtError::Snapshot("missing node"))?;
        if !matches!(node.as_ref(), TreeNode::Internal(_)) {
            return Err(EpmtError::Snapshot("cannot expand leaf"));
        }
        let max_levels = max_levels.min(MAX_EXPAND_LEVELS);
        let mut edges = Vec::new();
        let mut queue: VecDeque<(Arc<TreeNode>, usize)> = VecDeque::new();
        queue.push_back((Arc::clone(node), 0));
        while let Some((cur, lvl)) = queue.pop_front() {
            if let TreeNode::Internal(inner) = cur.as_ref() {
                edges.push(ExpansionEdge {
                    parent_hash: inner.hash,
                    d: inner.d,
                    c_left: inner.left.count(),
                    b_left: inner.left.nbytes(),
                    h_left: inner.left.hash(),
                    c_right: inner.right.count(),
                    b_right: inner.right.nbytes(),
                    h_right: inner.right.hash(),
                });
                if lvl + 1 < max_levels {
                    for child in [&inner.left, &inner.right] {
                        if matches!(child.as_ref(), TreeNode::Internal(_))
                            && (child.count() > count_cap || child.nbytes() > byte_cap)
                        {
                            queue.push_back((Arc::clone(child), lvl + 1));
                        }
                    }
                }
            }
        }
        Ok(edges)
    }

    fn get_records(&self, node_hash: &Hash48) -> Result<Vec<(Key, Vec<u8>)>> {
        let node = self
            .by_hash
            .get(node_hash)
            .ok_or(EpmtError::Snapshot("missing subtree"))?;
        if !records_response_allowed(node.count(), node.nbytes()) {
            return Err(EpmtError::Snapshot(
                "subtree exceeds the records response cap",
            ));
        }
        let mut out = Vec::with_capacity(node.count() as usize);
        fn collect(
            cur: &TreeNode,
            utxos: &BTreeMap<Key, Vec<u8>>,
            out: &mut Vec<(Key, Vec<u8>)>,
        ) -> Result<()> {
            match cur {
                TreeNode::Leaf(l) => {
                    let e = utxos
                        .get(&l.key)
                        .ok_or(EpmtError::Snapshot("missing leaf record"))?;
                    out.push((l.key, e.clone()));
                }
                TreeNode::Internal(i) => {
                    collect(&i.left, utxos, out)?;
                    collect(&i.right, utxos, out)?;
                }
            }
            Ok(())
        }
        collect(node, &self.utxos, &mut out)?;
        Ok(out)
    }
}

#[derive(Debug)]
pub struct SnapshotStats {
    pub recovered: BTreeMap<Key, Vec<u8>>,
    pub base_block_hash: Hash32,
    pub base_blue_score: u64,
    pub expansion_rpcs: usize,
    pub record_rpcs: usize,
    pub peak_frontier_entries: usize,
    pub peak_ram_bytes_est: usize,
    pub payload_bytes: usize,
    pub faulted_peers: usize,
}

pub struct StreamingSnapshotStats<S: SubtreeStore> {
    pub hybrid: HybridPmt<S>,
    pub recovered_coins: u64,
    pub recovered_bytes: u64,
    pub base_block_hash: Hash32,
    pub base_blue_score: u64,
    pub expansion_rpcs: usize,
    pub record_rpcs: usize,
    pub peak_frontier_entries: usize,
    pub peak_ram_bytes_est: usize,
    pub payload_bytes: usize,
    pub faulted_peers: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct SnapshotBudget {
    pub max_frontier_entries: usize,
    pub max_total_coins: u64,
    /// Expansion and records requests allowed to each peer. A peer that reaches it is dropped
    /// and the next peer is tried; sync fails only when no peer remains.
    pub max_rpcs: usize,
}

impl Default for SnapshotBudget {
    fn default() -> Self {
        Self {
            max_frontier_entries: DEFAULT_MAX_FRONTIER_ENTRIES,
            max_total_coins: MAX_U48,
            max_rpcs: usize::MAX,
        }
    }
}

/// Joins the verified records subtrees, in key order, into the canonical crit-bit root.
///
/// Each subtree was rebuilt canonically from its own records. It is a subtree of the canonical
/// trie over all records only if its internal split depth is deeper than the split depth to
/// each neighbouring subtree; the joins between neighbours then follow from those boundary
/// depths alone. Memory is O(288) entries.
struct CanonicalJoin {
    /// Right spine: `(left subtree triple, split depth joining it to what follows)`, with split
    /// depths strictly increasing towards the top.
    spine: Vec<((Hash48, u64, u64), u16)>,
    /// Rightmost subtree, its last key and its internal split depth (`None` for one record).
    right: Option<((Hash48, u64, u64), Key, Option<u16>)>,
}

impl CanonicalJoin {
    fn new() -> Self {
        Self {
            spine: Vec::new(),
            right: None,
        }
    }

    fn join(
        left: (Hash48, u64, u64),
        right: (Hash48, u64, u64),
        d: u16,
    ) -> Result<(Hash48, u64, u64)> {
        let c = left
            .1
            .checked_add(right.1)
            .ok_or(EpmtError::Snapshot("joined count overflow"))?;
        let b = left
            .2
            .checked_add(right.2)
            .ok_or(EpmtError::Snapshot("joined bytes overflow"))?;
        let mut pre = [0u8; 122];
        pre[0..2].copy_from_slice(&d.to_le_bytes());
        pre[2..8].copy_from_slice(&pack_u48(left.1)?);
        pre[8..14].copy_from_slice(&pack_u48(left.2)?);
        pre[14..20].copy_from_slice(&pack_u48(right.1)?);
        pre[20..26].copy_from_slice(&pack_u48(right.2)?);
        pre[26..74].copy_from_slice(&left.0);
        pre[74..122].copy_from_slice(&right.0);
        Ok((h48(TAG_NODE, &pre, None, Phase::Unmetered), c, b))
    }

    /// Adds the next subtree (records strictly above every earlier one).
    fn push(&mut self, triple: (Hash48, u64, u64), first: &Key, last: &Key) -> Result<()> {
        let internal = if first == last {
            None
        } else {
            Some(first_diff_bit(first, last).ok_or(EpmtError::DuplicateKey)?)
        };
        let Some((mut node, prev_last, prev_internal)) = self.right.take() else {
            self.right = Some((triple, *last, internal));
            return Ok(());
        };
        let d = first_diff_bit(&prev_last, first).ok_or(EpmtError::DuplicateKey)?;
        if prev_internal.is_some_and(|x| x <= d) || internal.is_some_and(|x| x <= d) {
            return Err(EpmtError::Snapshot("records subtree is not canonical"));
        }
        while let Some(&(left, ld)) = self.spine.last() {
            if ld < d {
                break;
            }
            if ld == d {
                return Err(EpmtError::Snapshot("records subtree is not canonical"));
            }
            self.spine.pop();
            node = Self::join(left, node, ld)?;
        }
        self.spine.push((node, d));
        self.right = Some((triple, *last, internal));
        Ok(())
    }

    fn finish(mut self) -> Result<Option<(Hash48, u64, u64)>> {
        let Some((mut node, _, _)) = self.right.take() else {
            return Ok(None);
        };
        while let Some((left, ld)) = self.spine.pop() {
            node = Self::join(left, node, ld)?;
        }
        Ok(Some(node))
    }
}

/// Validates an expansion batch rooted at `(root_h, root_c, root_b, parent_d)` and returns its
/// unexpanded frontier leaves in **canonical left-to-right key order**.
fn verify_expansion_ordered(
    root_h: Hash48,
    root_c: u64,
    root_b: u64,
    parent_d: i32,
    edges: &[ExpansionEdge],
    max_edges_per_rpc: usize,
) -> Result<Vec<(Hash48, u64, u64, i32)>> {
    if edges.is_empty() || edges.len() > max_edges_per_rpc {
        return Err(EpmtError::Snapshot("invalid expansion edge count"));
    }
    let mut local: HashMap<Hash48, (u64, u64, i32)> = HashMap::with_capacity(edges.len() + 2);
    let mut children: HashMap<Hash48, (Hash48, Hash48)> = HashMap::with_capacity(edges.len());
    local.insert(root_h, (root_c, root_b, parent_d));

    for e in edges {
        let (exp_c, exp_b, pd) = local
            .remove(&e.parent_hash)
            .ok_or(EpmtError::Snapshot("unlinked expansion edge"))?;
        if e.d >= 288 || (e.d as i32) <= pd {
            return Err(EpmtError::Snapshot("invalid split depth in expansion"));
        }
        if e.c_left < 1
            || e.c_right < 1
            || e.c_left.checked_add(e.c_right) != Some(exp_c)
            || e.b_left.checked_add(e.b_right) != Some(exp_b)
        {
            return Err(EpmtError::Snapshot("expansion count/bytes mismatch"));
        }
        if e.h_left == e.h_right
            || local.contains_key(&e.h_left)
            || local.contains_key(&e.h_right)
            || children.contains_key(&e.h_left)
            || children.contains_key(&e.h_right)
        {
            return Err(EpmtError::Snapshot("duplicate hash in expansion"));
        }
        let mut pre = [0u8; 122];
        pre[0..2].copy_from_slice(&e.d.to_le_bytes());
        pre[2..8].copy_from_slice(&pack_u48(e.c_left)?);
        pre[8..14].copy_from_slice(&pack_u48(e.b_left)?);
        pre[14..20].copy_from_slice(&pack_u48(e.c_right)?);
        pre[20..26].copy_from_slice(&pack_u48(e.b_right)?);
        pre[26..74].copy_from_slice(&e.h_left);
        pre[74..122].copy_from_slice(&e.h_right);
        let calc = h48(TAG_NODE, &pre, None, Phase::Unmetered);
        if calc != e.parent_hash {
            return Err(EpmtError::Snapshot("expansion hash mismatch"));
        }
        children.insert(e.parent_hash, (e.h_left, e.h_right));
        local.insert(e.h_left, (e.c_left, e.b_left, e.d as i32));
        local.insert(e.h_right, (e.c_right, e.b_right, e.d as i32));
    }

    // Traverse the verified local tree in canonical left-to-right DFS order.
    let mut ordered = Vec::with_capacity(local.len());
    let mut stack = vec![root_h];
    while let Some(cur) = stack.pop() {
        if let Some(&(hl, hr)) = children.get(&cur) {
            stack.push(hr);
            stack.push(hl);
        } else if let Some(&(lc, lb, ld)) = local.get(&cur) {
            ordered.push((cur, lc, lb, ld));
        } else {
            return Err(EpmtError::Snapshot("broken expansion DAG"));
        }
    }
    if ordered.len() != local.len() {
        return Err(EpmtError::Snapshot("unreachable leaves in expansion"));
    }
    Ok(ordered)
}

/// Checks one records response for the frontier entry `(h, c, b)` (Spec Section 9.6 step 4):
/// exactly `c` records, keys strictly ascending and above `prev_key`, entry lengths that fit
/// `u32`, pass the Section 4.2 entry check and sum to `b`, all before any hashing; then the rebuilt subtree root must equal `h`.
fn verify_records_chunk(
    recs: Vec<(Key, Vec<u8>)>,
    h: Hash48,
    c: u64,
    b: u64,
    prev_key: Option<Key>,
) -> Result<Vec<(Key, Vec<u8>, Hash48)>> {
    if recs.len() as u64 != c {
        return Err(EpmtError::Snapshot("record count mismatch"));
    }
    let mut total_b = 0u64;
    let mut prev_k = prev_key;
    for (k, e) in &recs {
        if prev_k.is_some_and(|pk| *k <= pk) {
            return Err(EpmtError::Snapshot(
                "records not strictly ascending across chunks",
            ));
        }
        prev_k = Some(*k);
        u32::try_from(e.len()).map_err(|_| EpmtError::EntryTooLarge(e.len()))?;
        // Spec Section 4.2: a committed entry is always valid, so a record that is not is refused
        // here, before it can be hashed or handed to the caller.
        kaspa_epmt_verify::validate_entry(e)?;
        total_b = total_b
            .checked_add(e.len() as u64)
            .ok_or(EpmtError::Snapshot("record bytes overflow"))?;
    }
    if total_b != b {
        return Err(EpmtError::Snapshot("record byte total mismatch"));
    }
    let mut leaves = Vec::with_capacity(recs.len());
    let mut verified = Vec::with_capacity(recs.len());
    for (k, e) in recs {
        #[cfg(test)]
        tests::LEAF_HASHES.with(|n| n.set(n.get() + 1));
        let lh = compute_leaf_hash(&k, &e, None, Phase::Unmetered)?;
        leaves.push(make_leaf_from_hash(k, e.len() as u32, lh));
        verified.push((k, e, lh));
    }
    let rebuilt = build_from_sorted_leaves(&leaves, None, Phase::Unmetered)?
        .ok_or(EpmtError::Snapshot("empty rebuilt subtree"))?;
    if rebuilt.hash() != h {
        return Err(EpmtError::Snapshot("rebuilt subtree hash mismatch"));
    }
    Ok(verified)
}

/// Core deterministic left-to-right DFS snapshot driver.
/// Invokes `on_verified_chunk` with strictly ascending `(Key, Vec<u8>, Hash48)` chunks whose
/// subtree hashes have already been cryptographically verified against the confirmed header.
#[allow(clippy::too_many_arguments)]
fn run_verified_snapshot_stream<F>(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    peers: &[&dyn SnapshotPeer],
    count_cap: u64,
    byte_cap: u64,
    expand_levels: usize,
    expected_base_block_hash: Option<&Hash32>,
    budget: SnapshotBudget,
    mut on_verified_chunk: F,
) -> Result<(VerifiedOpening, usize, usize, usize, usize, usize, usize)>
where
    F: FnMut(Vec<(Key, Vec<u8>, Hash48)>) -> Result<()>,
{
    if epoch_width == 0 {
        return Err(EpmtError::Snapshot("epoch_width must be > 0"));
    }
    // A server refuses records requests above these caps, so never ask for more.
    let count_cap = count_cap.min(MAX_RECORDS_PER_RESPONSE);
    let byte_cap = byte_cap.min(MAX_RECORD_BYTES_PER_RESPONSE);
    // Each active peer with the number of expansion and records requests it has served.
    let mut active: Vec<(&dyn SnapshotPeer, usize)> = peers.iter().map(|p| (*p, 0)).collect();
    let mut faulted = 0usize;
    let mut opening: Option<VerifiedOpening> = None;

    while !active.is_empty() && opening.is_none() {
        let peer = active[0].0;
        let res = (|| -> Result<VerifiedOpening> {
            let raw = peer.get_opening()?;
            verify_opening_bytes(
                &raw,
                header_commitment,
                parent_blue_score,
                epoch_width,
                expected_base_block_hash,
            )
        })();

        match res {
            Ok(v) => opening = Some(v),
            Err(_) => {
                active.remove(0);
                faulted += 1;
            }
        }
    }

    let op = opening.ok_or(EpmtError::AllPeersFailed)?;
    if op.base_count > budget.max_total_coins {
        return Err(EpmtError::Snapshot("snapshot coin count exceeds budget"));
    }
    if op.base_count == 0 {
        return Ok((op, 0, 0, 0, 196, 196, faulted));
    }

    let max_edges_per_rpc = (1usize << expand_levels.min(12)) - 1;
    let mut frontier: Vec<(Hash48, u64, u64, i32)> =
        vec![(op.base_root, op.base_count, op.base_bytes, -1)];
    let mut last_seen_key: Option<Key> = None;
    let mut exp_rpcs = 0usize;
    let mut rec_rpcs = 0usize;
    let mut peak_frontier = 1usize;
    let mut peak_ram = 60usize;
    let mut payload_bytes = 196usize;
    let mut rr = 0usize;
    let mut joined = CanonicalJoin::new();

    while let Some((h, c, b, parent_d)) = frontier.pop() {
        peak_frontier = peak_frontier.max(frontier.len() + 1);
        let need_expand = c > 1 && (c > count_cap || b > byte_cap);
        let mut done = false;

        while !active.is_empty() && !done {
            let idx = rr % active.len();
            if active[idx].1 >= budget.max_rpcs {
                // This peer has used its request budget: drop it and try the next one.
                active.remove(idx);
                faulted += 1;
                continue;
            }
            active[idx].1 += 1;
            let peer = active[idx].0;

            if need_expand {
                exp_rpcs += 1;
                let step_res: Result<()> = (|| {
                    let edges = peer.expand(&h, expand_levels, count_cap, byte_cap)?;
                    let ordered = verify_expansion_ordered(
                        h,
                        c,
                        b,
                        parent_d,
                        &edges,
                        max_edges_per_rpc,
                    )?;
                    let edge_bytes = edges
                        .len()
                        .checked_mul(ExpansionEdge::WIRE_LEN)
                        .ok_or(EpmtError::Snapshot("payload overflow"))?;
                    payload_bytes = payload_bytes
                        .checked_add(edge_bytes)
                        .ok_or(EpmtError::Snapshot("payload overflow"))?;
                    if frontier.len().saturating_add(ordered.len()) > budget.max_frontier_entries {
                        return Err(EpmtError::Snapshot("frontier exceeded DoS cap"));
                    }
                    // Push right-to-left so frontier.pop() always visits keys left-to-right!
                    for item in ordered.into_iter().rev() {
                        frontier.push(item);
                    }
                    peak_ram = peak_ram.max(frontier.len() * 60 + edge_bytes);
                    Ok(())
                })();
                match step_res {
                    Ok(()) => {
                        done = true;
                        rr += 1;
                    }
                    Err(_) => {
                        active.remove(idx);
                        faulted += 1;
                    }
                }
            } else {
                rec_rpcs += 1;
                let step_res: Result<Vec<(Key, Vec<u8>, Hash48)>> = (|| {
                    let recs = peer.get_records(&h)?;
                    let verified = verify_records_chunk(recs, h, c, b, last_seen_key)?;
                    let chunk_bytes = (c as usize)
                        .checked_mul(KEY_LEN)
                        .and_then(|v| v.checked_add(b as usize))
                        .ok_or(EpmtError::Snapshot("chunk bytes overflow"))?;
                    payload_bytes = payload_bytes
                        .checked_add(chunk_bytes)
                        .ok_or(EpmtError::Snapshot("payload overflow"))?;
                    peak_ram = peak_ram.max(frontier.len() * 60 + chunk_bytes);
                    Ok(verified)
                })();
                match step_res {
                    Ok(verified) => {
                        if let (Some((first_k, _, _)), Some((last_k, _, _))) =
                            (verified.first(), verified.last())
                        {
                            // A failure here means the committed tree itself is not canonical
                            // (no peer can change a verified subtree), so the sync stops.
                            joined.push((h, c, b), first_k, last_k)?;
                            last_seen_key = Some(*last_k);
                        }
                        on_verified_chunk(verified)?;
                        done = true;
                        rr += 1;
                    }
                    Err(_) => {
                        active.remove(idx);
                        faulted += 1;
                    }
                }
            }
        }

        if !done {
            return Err(EpmtError::AllPeersFailed);
        }
    }

    // Defence in depth beyond the per-subtree rebuild: the records, joined canonically, must
    // reproduce the opened base root (rejects a non-canonical tree under a forged commitment).
    if joined.finish()? != Some((op.base_root, op.base_count, op.base_bytes)) {
        return Err(EpmtError::Snapshot(
            "recovered records do not rebuild the opened base root",
        ));
    }

    Ok((
        op,
        exp_rpcs,
        rec_rpcs,
        peak_frontier,
        peak_ram,
        payload_bytes,
        faulted,
    ))
}

/// Spec Section 9.6 snapshot sync with default local limits. `expected_base_block_hash` is the
/// pruning point `P` the opening must name (step 1 says MUST, so it is not optional here).
#[allow(clippy::too_many_arguments)]
pub fn snapshot_sync(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    peers: &[&dyn SnapshotPeer],
    count_cap: u64,
    byte_cap: u64,
    expand_levels: usize,
    expected_base_block_hash: &Hash32,
) -> Result<SnapshotStats> {
    snapshot_sync_bounded(
        header_commitment,
        parent_blue_score,
        epoch_width,
        peers,
        count_cap,
        byte_cap,
        expand_levels,
        Some(expected_base_block_hash),
        SnapshotBudget::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn snapshot_sync_bounded(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    peers: &[&dyn SnapshotPeer],
    count_cap: u64,
    byte_cap: u64,
    expand_levels: usize,
    expected_base_block_hash: Option<&Hash32>,
    budget: SnapshotBudget,
) -> Result<SnapshotStats> {
    let mut recovered: BTreeMap<Key, Vec<u8>> = BTreeMap::new();
    let (op, exp_rpcs, rec_rpcs, peak_frontier, peak_ram, payload_bytes, faulted) =
        run_verified_snapshot_stream(
            header_commitment,
            parent_blue_score,
            epoch_width,
            peers,
            count_cap,
            byte_cap,
            expand_levels,
            expected_base_block_hash,
            budget,
            |chunk| {
                for (k, e, _) in chunk {
                    if recovered.insert(k, e).is_some() {
                        return Err(EpmtError::Snapshot("duplicate key across chunks"));
                    }
                }
                Ok(())
            },
        )?;

    Ok(SnapshotStats {
        recovered,
        base_block_hash: op.base_block_hash,
        base_blue_score: op.base_blue_score,
        expansion_rpcs: exp_rpcs,
        record_rpcs: rec_rpcs,
        peak_frontier_entries: peak_frontier,
        peak_ram_bytes_est: peak_ram,
        payload_bytes,
        faulted_peers: faulted,
    })
}

/// Zero-`BTreeMap` streaming IBD into `HybridPmt<S>`:
///
/// Exploits deterministic left-to-right DFS arrival to assemble one `pin_depth` bucket at a time,
/// flushing verified v3 pages straight into `SubtreeStore` in bounded WriteBatches while streaming
/// raw `(Key, Vec<u8>)` records to `on_utxo` (e.g. a node's UTXO DB).
///
/// Contract:
/// - `store` must be empty on entry (returns `Err` if `store.page_count() != 0`).
/// - Records are handed to `on_utxo` and page batches are written to `store` incrementally before
///   the final root-triple check against the confirmed opening. If this function returns `Err`,
///   the caller must discard both `store` and any records previously delivered to `on_utxo`.
#[allow(clippy::too_many_arguments)]
pub fn snapshot_sync_to_hybrid<S, F>(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    peers: &[&dyn SnapshotPeer],
    count_cap: u64,
    byte_cap: u64,
    expand_levels: usize,
    expected_base_block_hash: Option<&Hash32>,
    budget: SnapshotBudget,
    pin_depth: u16,
    store: S,
    mut on_utxo: F,
) -> Result<StreamingSnapshotStats<S>>
where
    S: SubtreeStore,
    F: FnMut(Key, Vec<u8>) -> Result<()>,
{
    if store.page_count() != 0 {
        return Err(EpmtError::Snapshot(
            "snapshot_sync_to_hybrid requires an empty SubtreeStore",
        ));
    }
    let mut hyb = HybridPmt::new(pin_depth, store)?;
    let mut current_bucket: Option<u32> = None;
    let mut bucket_leaves: Vec<(Key, u32, Hash48)> = Vec::new();
    let mut pending_writes: Vec<PageWrite> = Vec::with_capacity(STREAM_WRITE_BATCH_PAGES);
    let mut pending_top: Vec<(u32, Option<SubtreeTriple>)> =
        Vec::with_capacity(STREAM_WRITE_BATCH_PAGES);
    let mut recovered_coins = 0u64;
    let mut recovered_bytes = 0u64;

    let flush_batch = |hyb: &mut HybridPmt<S>,
                       writes: &mut Vec<PageWrite>,
                       top_updates: &mut Vec<(u32, Option<SubtreeTriple>)>|
     -> Result<()> {
        if writes.is_empty() {
            return Ok(());
        }
        hyb.store.commit_epoch_batch(writes, None, None)?;
        hyb.top
            .apply_bucket_updates(top_updates, None, Phase::Unmetered)?;
        writes.clear();
        top_updates.clear();
        Ok(())
    };

    let finish_bucket = |hyb: &mut HybridPmt<S>,
                         bid: u32,
                         leaves: &mut Vec<(Key, u32, Hash48)>,
                         writes: &mut Vec<PageWrite>,
                         top_updates: &mut Vec<(u32, Option<SubtreeTriple>)>|
     -> Result<()> {
        if leaves.is_empty() {
            return Ok(());
        }
        let (blob, triple) = HybridPmt::<S>::build_single_bucket_page(leaves, pin_depth, bid)?;
        leaves.clear();
        writes.push(PageWrite {
            bucket_id: bid,
            new_blob: Some(blob),
            old_len: None,
        });
        top_updates.push((bid, Some(triple)));
        if writes.len() >= STREAM_WRITE_BATCH_PAGES {
            flush_batch(hyb, writes, top_updates)?;
        }
        Ok(())
    };

    let (op, exp_rpcs, rec_rpcs, peak_frontier, peak_ram, payload_bytes, faulted) =
        run_verified_snapshot_stream(
            header_commitment,
            parent_blue_score,
            epoch_width,
            peers,
            count_cap,
            byte_cap,
            expand_levels,
            expected_base_block_hash,
            budget,
            |chunk| {
                for (k, e, lh) in chunk {
                    let bid = top_bits(&k, pin_depth);
                    if let Some(cur_bid) = current_bucket {
                        if bid != cur_bid {
                            finish_bucket(
                                &mut hyb,
                                cur_bid,
                                &mut bucket_leaves,
                                &mut pending_writes,
                                &mut pending_top,
                            )?;
                            current_bucket = Some(bid);
                        }
                    } else {
                        current_bucket = Some(bid);
                    }
                    let elen = u32::try_from(e.len())
                        .map_err(|_| EpmtError::EntryTooLarge(e.len()))?;
                    recovered_coins += 1;
                    recovered_bytes += elen as u64;
                    bucket_leaves.push((k, elen, lh));
                    on_utxo(k, e)?;
                }
                Ok(())
            },
        )?;

    if let Some(cur_bid) = current_bucket {
        finish_bucket(
            &mut hyb,
            cur_bid,
            &mut bucket_leaves,
            &mut pending_writes,
            &mut pending_top,
        )?;
    }
    flush_batch(&mut hyb, &mut pending_writes, &mut pending_top)?;

    let (got_h, got_c, got_b) = hyb.root_triple();
    if got_h != op.base_root || got_c != op.base_count || got_b != op.base_bytes {
        return Err(EpmtError::Snapshot(
            "streamed HybridPmt root triple mismatch against opening",
        ));
    }

    Ok(StreamingSnapshotStats {
        hybrid: hyb,
        recovered_coins,
        recovered_bytes,
        base_block_hash: op.base_block_hash,
        base_blue_score: op.base_blue_score,
        expansion_rpcs: exp_rpcs,
        record_rpcs: rec_rpcs,
        peak_frontier_entries: peak_frontier,
        peak_ram_bytes_est: peak_ram,
        payload_bytes,
        faulted_peers: faulted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        /// Leaf hashes computed by `verify_records_chunk` on this thread.
        pub(super) static LEAF_HASHES: Cell<usize> = const { Cell::new(0) };
    }

    fn records(n: u8) -> Vec<(Key, Vec<u8>)> {
        (0..n)
            .map(|i| {
                let e = kaspa_epmt_verify::encode_entry(i as u64 + 1, 1, false, 0, None, &[0x51; 34]);
                ([i; KEY_LEN], e)
            })
            .collect()
    }

    /// The root a chunk of `recs` rebuilds to, so a test can offer a chunk whose hash is right.
    fn chunk_root(recs: &[(Key, Vec<u8>)]) -> Hash48 {
        let leaves: Vec<_> = recs
            .iter()
            .map(|(k, e)| {
                let lh = compute_leaf_hash(k, e, None, Phase::Unmetered).unwrap();
                make_leaf_from_hash(*k, e.len() as u32, lh)
            })
            .collect();
        build_from_sorted_leaves(&leaves, None, Phase::Unmetered).unwrap().unwrap().hash()
    }

    #[test]
    fn records_chunk_refuses_an_entry_that_is_not_valid_before_any_hashing() {
        let ok = records(6);
        let b = |r: &[(Key, Vec<u8>)]| r.iter().map(|(_, e)| e.len() as u64).sum::<u64>();
        // Honest chunk is accepted.
        assert!(verify_records_chunk(ok.clone(), chunk_root(&ok), 6, b(&ok), None).is_ok());
        let mut bad_version = ok[2].1.clone();
        bad_version[0] = 0x02;
        let mut reserved = ok[2].1.clone();
        reserved[1] |= 0x80;
        let mut short_cov = ok[2].1[..30].to_vec();
        short_cov[1] |= 0x02;
        for bad in [bad_version, reserved, short_cov, vec![0x01; 5], vec![]] {
            let mut recs = ok.clone();
            recs[2].1 = bad;
            // The chunk's hash is right for these records, so only the entry check can refuse it.
            let root = chunk_root(&recs);
            LEAF_HASHES.with(|n| n.set(0));
            let err = verify_records_chunk(recs.clone(), root, 6, b(&recs), None).err();
            assert!(matches!(err, Some(EpmtError::InvalidEntry(_))), "{err:?}");
            assert_eq!(LEAF_HASHES.with(|n| n.get()), 0);
        }
    }

    #[test]
    fn records_chunk_sizes_are_checked_before_any_hashing() {
        let recs = records(8);
        let b: u64 = recs.iter().map(|(_, e)| e.len() as u64).sum();
        let h = [0u8; 48];
        for (c, b, prev) in [(8, b + 1, None), (7, b, None), (8, b, Some([5u8; KEY_LEN]))] {
            LEAF_HASHES.with(|n| n.set(0));
            assert!(verify_records_chunk(recs.clone(), h, c, b, prev).is_err());
            assert_eq!(LEAF_HASHES.with(|n| n.get()), 0);
        }
        // Sizes match: the records are hashed, and the wrong root is then caught.
        LEAF_HASHES.with(|n| n.set(0));
        assert!(verify_records_chunk(recs, h, 8, b, None).is_err());
        assert_eq!(LEAF_HASHES.with(|n| n.get()), 8);
    }
}
