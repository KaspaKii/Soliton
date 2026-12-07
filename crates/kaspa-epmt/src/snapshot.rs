use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

use crate::error::{EpmtError, Result};
use crate::hash::{compute_leaf_hash, h48, Hash32, Hash48, Phase, TAG_NODE};
use crate::hybrid::{top_bits, HybridPmt, PageWrite, SubtreeStore, SubtreeTriple};
use crate::state::EpmtState;
use crate::tree::{build_from_sorted_leaves, make_leaf_from_hash, TreeNode};
use crate::{pack_u48, EpochSchedule, Key, KEY_LEN, MAX_U48};

pub use kaspa_epmt_verify::{ExpansionEdge, VerifiedOpening, MAX_WIRE_EXPANSION_EDGES};

pub const DEFAULT_MAX_FRONTIER_ENTRIES: usize = 65_536;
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

impl HonestSnapshotPeer {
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
    let mut active: Vec<&dyn SnapshotPeer> = peers.to_vec();
    let mut faulted = 0usize;
    let mut opening: Option<VerifiedOpening> = None;

    while !active.is_empty() && opening.is_none() {
        let peer = active[0];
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

    while let Some((h, c, b, parent_d)) = frontier.pop() {
        peak_frontier = peak_frontier.max(frontier.len() + 1);
        let need_expand = c > 1 && (c > count_cap || b > byte_cap);
        let mut done = false;

        while !active.is_empty() && !done {
            if exp_rpcs.saturating_add(rec_rpcs) >= budget.max_rpcs {
                return Err(EpmtError::Snapshot("snapshot RPC budget exceeded"));
            }
            let idx = rr % active.len();
            let peer = active[idx];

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
                    if recs.len() as u64 != c {
                        return Err(EpmtError::Snapshot("record count mismatch"));
                    }
                    let mut total_b = 0u64;
                    let mut prev_k = last_seen_key;
                    let mut leaves = Vec::with_capacity(recs.len());
                    let mut verified = Vec::with_capacity(recs.len());
                    for (k, e) in recs {
                        if let Some(pk) = prev_k {
                            if k <= pk {
                                return Err(EpmtError::Snapshot(
                                    "records not strictly ascending across chunks",
                                ));
                            }
                        }
                        prev_k = Some(k);
                        let elen = u32::try_from(e.len())
                            .map_err(|_| EpmtError::EntryTooLarge(e.len()))?;
                        total_b = total_b
                            .checked_add(e.len() as u64)
                            .ok_or(EpmtError::Snapshot("record bytes overflow"))?;
                        let lh = compute_leaf_hash(&k, &e, None, Phase::Unmetered)?;
                        leaves.push(make_leaf_from_hash(k, elen, lh));
                        verified.push((k, e, lh));
                    }
                    if total_b != b {
                        return Err(EpmtError::Snapshot("record byte total mismatch"));
                    }
                    let rebuilt = build_from_sorted_leaves(&leaves, None, Phase::Unmetered)?
                        .ok_or(EpmtError::Snapshot("empty rebuilt subtree"))?;
                    if rebuilt.hash() != h {
                        return Err(EpmtError::Snapshot("rebuilt subtree hash mismatch"));
                    }
                    let chunk_bytes = (c as usize)
                        .checked_mul(KEY_LEN)
                        .and_then(|v| v.checked_add(total_b as usize))
                        .ok_or(EpmtError::Snapshot("chunk bytes overflow"))?;
                    payload_bytes = payload_bytes
                        .checked_add(chunk_bytes)
                        .ok_or(EpmtError::Snapshot("payload overflow"))?;
                    peak_ram = peak_ram.max(frontier.len() * 60 + chunk_bytes);
                    Ok(verified)
                })();
                match step_res {
                    Ok(verified) => {
                        if let Some((last_k, _, _)) = verified.last() {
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

pub fn snapshot_sync(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    peers: &[&dyn SnapshotPeer],
    count_cap: u64,
    byte_cap: u64,
    expand_levels: usize,
) -> Result<SnapshotStats> {
    snapshot_sync_bounded(
        header_commitment,
        parent_blue_score,
        epoch_width,
        peers,
        count_cap,
        byte_cap,
        expand_levels,
        None,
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
