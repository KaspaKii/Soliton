use std::collections::BTreeMap;
use std::sync::Arc;

use rayon::prelude::*;

use crate::error::{EpmtError, Result};
use crate::hash::{
    compute_leaf_hash, compute_leaf_hashes_batch, h48, t_empty, Hash48, Meter, Phase, TAG_BASE,
    TAG_NODE,
};
use crate::{first_diff_bit, get_bit, pack_u48, unpack_u48, Key, KEY_LEN, MAX_U48};

const PARALLEL_THRESHOLD: usize = 256;
pub const PAGE_MAGIC: u16 = 0x4550; // "EP"
pub const PAGE_VERSION: u16 = 3; // v2.2: 89-byte leaves (no redundant rec_hash)
pub const MAX_PAGE_NODES: usize = 1_048_576;
pub const MIN_PAGE_NODE_BYTES: usize = 71; // internal node is 71 B, leaf is 89 B

#[derive(Debug, Clone)]
pub struct LeafNode {
    pub key: Key,
    pub nbytes: u64,
    pub hash: Hash48,
}

#[derive(Debug, Clone)]
pub struct InternalNode {
    pub d: u16,
    pub left: Arc<TreeNode>,
    pub right: Arc<TreeNode>,
    pub count: u64,
    pub nbytes: u64,
    pub hash: Hash48,
    pub sample_key: Key,
}

#[derive(Debug, Clone)]
pub enum TreeNode {
    Leaf(LeafNode),
    Internal(InternalNode),
}

impl TreeNode {
    #[inline]
    pub fn hash(&self) -> Hash48 {
        match self {
            TreeNode::Leaf(l) => l.hash,
            TreeNode::Internal(n) => n.hash,
        }
    }

    #[inline]
    pub fn count(&self) -> u64 {
        match self {
            TreeNode::Leaf(_) => 1,
            TreeNode::Internal(n) => n.count,
        }
    }

    #[inline]
    pub fn nbytes(&self) -> u64 {
        match self {
            TreeNode::Leaf(l) => l.nbytes,
            TreeNode::Internal(n) => n.nbytes,
        }
    }

    #[inline]
    pub fn sample_key(&self) -> &Key {
        match self {
            TreeNode::Leaf(l) => &l.key,
            TreeNode::Internal(n) => &n.sample_key,
        }
    }
}

/// Fixed 72-byte RAM-pinned top-tree node layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TopNode {
    pub hash: Hash48,
    pub left: u32,
    pub right: u32,
    pub count: [u8; 6],
    pub bytes: [u8; 6],
    pub split_d: u16,
    pub flags: u16,
}

const _: () = assert!(std::mem::size_of::<TopNode>() == 72);

#[derive(Debug, Clone)]
pub struct FoldOp {
    pub key: Key,
    pub is_add: bool,
    pub entry_len: u32,
    pub leaf_hash: Hash48,
}

impl FoldOp {
    pub fn remove(key: Key) -> Self {
        Self {
            key,
            is_add: false,
            entry_len: 0,
            leaf_hash: [0u8; 48],
        }
    }

    pub fn add(key: Key, entry_len: u32, leaf_hash: Hash48) -> Self {
        Self {
            key,
            is_add: true,
            entry_len,
            leaf_hash,
        }
    }
}

#[inline]
pub fn make_leaf_from_hash(key: Key, entry_len: u32, leaf_hash: Hash48) -> Arc<TreeNode> {
    Arc::new(TreeNode::Leaf(LeafNode {
        key,
        nbytes: entry_len as u64,
        hash: leaf_hash,
    }))
}

pub fn make_leaf(
    key: Key,
    entry: &[u8],
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Arc<TreeNode>> {
    let elen = u32::try_from(entry.len()).map_err(|_| EpmtError::EntryTooLarge(entry.len()))?;
    let hash = compute_leaf_hash(&key, entry, meter, phase)?;
    Ok(make_leaf_from_hash(key, elen, hash))
}

pub fn make_node(
    d: u16,
    left: Arc<TreeNode>,
    right: Arc<TreeNode>,
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Arc<TreeNode>> {
    if d >= 288 {
        return Err(EpmtError::InvalidSplitDepth(d));
    }
    let count = left
        .count()
        .checked_add(right.count())
        .ok_or(EpmtError::U48Overflow(u64::MAX))?;
    let nbytes = left
        .nbytes()
        .checked_add(right.nbytes())
        .ok_or(EpmtError::U48Overflow(u64::MAX))?;
    if count > MAX_U48 {
        return Err(EpmtError::U48Overflow(count));
    }
    if nbytes > MAX_U48 {
        return Err(EpmtError::U48Overflow(nbytes));
    }
    let mut pre = [0u8; 122];
    pre[0..2].copy_from_slice(&d.to_le_bytes());
    pre[2..8].copy_from_slice(&pack_u48(left.count())?);
    pre[8..14].copy_from_slice(&pack_u48(left.nbytes())?);
    pre[14..20].copy_from_slice(&pack_u48(right.count())?);
    pre[20..26].copy_from_slice(&pack_u48(right.nbytes())?);
    pre[26..74].copy_from_slice(&left.hash());
    pre[74..122].copy_from_slice(&right.hash());
    let hash = h48(TAG_NODE, &pre, meter, phase);
    let sample_key = *left.sample_key();
    Ok(Arc::new(TreeNode::Internal(InternalNode {
        d,
        left,
        right,
        count,
        nbytes,
        hash,
        sample_key,
    })))
}

pub fn root_triple(tree: Option<&Arc<TreeNode>>) -> (Hash48, u64, u64) {
    match tree {
        None => (t_empty(), 0, 0),
        Some(node) => (node.hash(), node.count(), node.nbytes()),
    }
}

pub fn compute_base_id_from_triple(
    h: &Hash48,
    count: u64,
    nbytes: u64,
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Hash48> {
    let mut pre = [0u8; 60];
    pre[0..48].copy_from_slice(h);
    pre[48..54].copy_from_slice(&pack_u48(count)?);
    pre[54..60].copy_from_slice(&pack_u48(nbytes)?);
    Ok(h48(TAG_BASE, &pre, meter, phase))
}

pub fn compute_base_id(
    tree: Option<&Arc<TreeNode>>,
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Hash48> {
    let (h, count, nbytes) = root_triple(tree);
    compute_base_id_from_triple(&h, count, nbytes, meter, phase)
}

#[inline]
fn split_leaves_at_bit(leaves: &[Arc<TreeNode>], d: u16) -> usize {
    leaves.partition_point(|l| get_bit(l.sample_key(), d) == 0)
}

#[inline]
fn split_ops_at_bit(ops: &[FoldOp], d: u16) -> usize {
    ops.partition_point(|op| get_bit(&op.key, d) == 0)
}

pub fn build_from_sorted_leaves(
    leaves: &[Arc<TreeNode>],
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Option<Arc<TreeNode>>> {
    match leaves.len() {
        0 => Ok(None),
        1 => Ok(Some(Arc::clone(&leaves[0]))),
        n => {
            let d = first_diff_bit(leaves[0].sample_key(), leaves[n - 1].sample_key())
                .ok_or(EpmtError::DuplicateKey)?;
            let mid = split_leaves_at_bit(leaves, d);
            let (left, right) = if n >= PARALLEL_THRESHOLD {
                let (l, r) = rayon::join(
                    || build_from_sorted_leaves(&leaves[..mid], meter, phase),
                    || build_from_sorted_leaves(&leaves[mid..], meter, phase),
                );
                (l?, r?)
            } else {
                (
                    build_from_sorted_leaves(&leaves[..mid], meter, phase)?,
                    build_from_sorted_leaves(&leaves[mid..], meter, phase)?,
                )
            };
            let l = left.ok_or(EpmtError::DuplicateKey)?;
            let r = right.ok_or(EpmtError::DuplicateKey)?;
            Ok(Some(make_node(d, l, r, meter, phase)?))
        }
    }
}

pub fn build_pmt_from_map(
    utxos: &BTreeMap<Key, Vec<u8>>,
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Option<Arc<TreeNode>>> {
    for e in utxos.values() {
        kaspa_epmt_verify::validate_entry(e)?;
    }
    let entries: Vec<(Key, &[u8])> = utxos.iter().map(|(k, e)| (*k, e.as_slice())).collect();
    let leaves: Result<Vec<Arc<TreeNode>>> = if entries.len() >= PARALLEL_THRESHOLD {
        entries
            .par_chunks(64)
            .map(|chunk| {
                let hashes = compute_leaf_hashes_batch(chunk, meter, phase)?;
                Ok(chunk
                    .iter()
                    .zip(hashes)
                    .map(|((k, e), lh)| make_leaf_from_hash(*k, e.len() as u32, lh))
                    .collect::<Vec<_>>())
            })
            .collect::<Result<Vec<_>>>()
            .map(|vecs| vecs.into_iter().flatten().collect())
    } else {
        entries
            .iter()
            .map(|(k, e)| make_leaf(*k, e, meter, phase))
            .collect()
    };
    build_from_sorted_leaves(&leaves?, meter, phase)
}

/// Zero-leaf-hash canonical fold: uses precomputed `op.leaf_hash` from critical path directly.
pub fn batch_fold(
    tree: Option<&Arc<TreeNode>>,
    ops: &[FoldOp],
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Option<Arc<TreeNode>>> {
    if ops.is_empty() {
        return Ok(tree.cloned());
    }

    let Some(node) = tree else {
        let mut leaves = Vec::with_capacity(ops.len());
        for op in ops {
            if !op.is_add {
                return Err(EpmtError::KeyAbsent);
            }
            leaves.push(make_leaf_from_hash(op.key, op.entry_len, op.leaf_hash));
        }
        return build_from_sorted_leaves(&leaves, meter, phase);
    };

    match node.as_ref() {
        TreeNode::Leaf(existing) => {
            let mut leaves: Vec<Arc<TreeNode>> = Vec::with_capacity(ops.len() + 1);
            let mut inserted_existing = false;
            let mut deleted_existing = false;
            for op in ops {
                if op.key == existing.key {
                    if op.is_add {
                        return Err(EpmtError::KeyAlreadyLive);
                    }
                    deleted_existing = true;
                    continue;
                }
                if !op.is_add {
                    return Err(EpmtError::KeyAbsent);
                }
                if !inserted_existing && !deleted_existing && existing.key < op.key {
                    leaves.push(Arc::clone(node));
                    inserted_existing = true;
                }
                leaves.push(make_leaf_from_hash(op.key, op.entry_len, op.leaf_hash));
            }
            if !inserted_existing && !deleted_existing {
                leaves.push(Arc::clone(node));
            }
            build_from_sorted_leaves(&leaves, meter, phase)
        }
        TreeNode::Internal(inner) => {
            let c1 = first_diff_bit(&ops[0].key, &inner.sample_key);
            let c2 = first_diff_bit(&ops[ops.len() - 1].key, &inner.sample_key);
            let c3 = if ops.len() > 1 {
                first_diff_bit(&ops[0].key, &ops[ops.len() - 1].key)
            } else {
                None
            };
            let d_top = [c1, c2, c3].into_iter().flatten().min().unwrap_or(288);

            if d_top < inner.d {
                let mid = split_ops_at_bit(ops, d_top);
                let (ops0, ops1) = ops.split_at(mid);
                let (new_l, new_r) = if get_bit(&inner.sample_key, d_top) == 0 {
                    (
                        batch_fold(Some(node), ops0, meter, phase)?,
                        batch_fold(None, ops1, meter, phase)?,
                    )
                } else {
                    (
                        batch_fold(None, ops0, meter, phase)?,
                        batch_fold(Some(node), ops1, meter, phase)?,
                    )
                };
                return match (new_l, new_r) {
                    (None, r) => Ok(r),
                    (l, None) => Ok(l),
                    (Some(l), Some(r)) => Ok(Some(make_node(d_top, l, r, meter, phase)?)),
                };
            }

            let mid = split_ops_at_bit(ops, inner.d);
            let (ops0, ops1) = ops.split_at(mid);
            let (new_l, new_r) =
                if ops.len() >= PARALLEL_THRESHOLD && !ops0.is_empty() && !ops1.is_empty() {
                    let (l, r) = rayon::join(
                        || batch_fold(Some(&inner.left), ops0, meter, phase),
                        || batch_fold(Some(&inner.right), ops1, meter, phase),
                    );
                    (l?, r?)
                } else {
                    (
                        batch_fold(Some(&inner.left), ops0, meter, phase)?,
                        batch_fold(Some(&inner.right), ops1, meter, phase)?,
                    )
                };

            match (new_l, new_r) {
                (None, r) => Ok(r),
                (l, None) => Ok(l),
                (Some(l), Some(r)) => {
                    if Arc::ptr_eq(&l, &inner.left) && Arc::ptr_eq(&r, &inner.right) {
                        Ok(Some(Arc::clone(node)))
                    } else {
                        Ok(Some(make_node(inner.d, l, r, meter, phase)?))
                    }
                }
            }
        }
    }
}

/// Post-order incremental subtree page serialization v3:
///   - Leaf:     `0x01 || key[36] || u32le(len) || leaf_hash[48]` (89 B, down from 137 B)
///   - Internal: `0x00 || u16le(d) || u32le(l) || u32le(r) || u48(c) || u48(b) || hash[48]` (71 B)
pub fn serialize_incremental_page(tree: &TreeNode) -> Result<Vec<u8>> {
    let leaves_est = tree.count() as usize;
    let mut body = Vec::with_capacity(leaves_est * 160);
    let mut count = 0u32;

    fn emit(n: &TreeNode, body: &mut Vec<u8>, count: &mut u32) -> Result<u32> {
        match n {
            TreeNode::Leaf(l) => {
                let idx = *count;
                *count += 1;
                body.push(0x01);
                body.extend_from_slice(&l.key);
                body.extend_from_slice(&(l.nbytes as u32).to_le_bytes());
                body.extend_from_slice(&l.hash);
                Ok(idx)
            }
            TreeNode::Internal(i) => {
                let l_idx = emit(&i.left, body, count)?;
                let r_idx = emit(&i.right, body, count)?;
                let idx = *count;
                *count += 1;
                body.push(0x00);
                body.extend_from_slice(&i.d.to_le_bytes());
                body.extend_from_slice(&l_idx.to_le_bytes());
                body.extend_from_slice(&r_idx.to_le_bytes());
                body.extend_from_slice(&pack_u48(i.count)?);
                body.extend_from_slice(&pack_u48(i.nbytes)?);
                body.extend_from_slice(&i.hash);
                Ok(idx)
            }
        }
    }

    let root_idx = emit(tree, &mut body, &mut count)?;
    let mut out = Vec::with_capacity(12 + body.len());
    out.extend_from_slice(&PAGE_MAGIC.to_le_bytes());
    out.extend_from_slice(&PAGE_VERSION.to_le_bytes());
    out.extend_from_slice(&root_idx.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Zero-hash bounded deserialization of a post-order v3 incremental page blob.
pub fn deserialize_incremental_page(blob: &[u8]) -> Result<Arc<TreeNode>> {
    if blob.len() < 12 {
        return Err(EpmtError::InvalidPage("truncated header"));
    }
    let magic = u16::from_le_bytes([blob[0], blob[1]]);
    let ver = u16::from_le_bytes([blob[2], blob[3]]);
    if magic != PAGE_MAGIC || ver != PAGE_VERSION {
        return Err(EpmtError::InvalidPage("invalid magic or version"));
    }
    let root_idx = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
    let node_count = u32::from_le_bytes(blob[8..12].try_into().unwrap()) as usize;
    let remaining = blob.len() - 12;
    if node_count == 0
        || node_count > MAX_PAGE_NODES
        || node_count > remaining / MIN_PAGE_NODE_BYTES
    {
        return Err(EpmtError::InvalidPage("node_count exceeds blob capacity"));
    }

    let mut nodes: Vec<Arc<TreeNode>> = Vec::with_capacity(node_count);
    let mut pos = 12usize;
    for _ in 0..node_count {
        if pos >= blob.len() {
            return Err(EpmtError::InvalidPage("unexpected EOF"));
        }
        let tag = blob[pos];
        pos += 1;
        match tag {
            0x01 => {
                if pos + KEY_LEN + 4 + 48 > blob.len() {
                    return Err(EpmtError::InvalidPage("truncated leaf"));
                }
                let mut key = [0u8; KEY_LEN];
                key.copy_from_slice(&blob[pos..pos + KEY_LEN]);
                pos += KEY_LEN;
                let elen = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap());
                pos += 4;
                let mut leaf_hash = [0u8; 48];
                leaf_hash.copy_from_slice(&blob[pos..pos + 48]);
                pos += 48;
                nodes.push(Arc::new(TreeNode::Leaf(LeafNode {
                    key,
                    nbytes: elen as u64,
                    hash: leaf_hash,
                })));
            }
            0x00 => {
                if pos + 2 + 4 + 4 + 6 + 6 + 48 > blob.len() {
                    return Err(EpmtError::InvalidPage("truncated internal node"));
                }
                let d = u16::from_le_bytes([blob[pos], blob[pos + 1]]);
                pos += 2;
                let l_idx = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let r_idx = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let count = unpack_u48(&blob[pos..pos + 6]);
                pos += 6;
                let nbytes = unpack_u48(&blob[pos..pos + 6]);
                pos += 6;
                let mut hash = [0u8; 48];
                hash.copy_from_slice(&blob[pos..pos + 48]);
                pos += 48;
                if d >= 288 || l_idx >= nodes.len() || r_idx >= nodes.len() || l_idx == r_idx {
                    return Err(EpmtError::InvalidPage("invalid internal node references"));
                }
                let left = Arc::clone(&nodes[l_idx]);
                let right = Arc::clone(&nodes[r_idx]);
                let sample_key = *left.sample_key();
                nodes.push(Arc::new(TreeNode::Internal(InternalNode {
                    d,
                    left,
                    right,
                    count,
                    nbytes,
                    hash,
                    sample_key,
                })));
            }
            _ => return Err(EpmtError::InvalidPage("unknown node tag")),
        }
    }
    if pos != blob.len() || root_idx >= nodes.len() {
        return Err(EpmtError::InvalidPage("trailing bytes or invalid root index"));
    }
    Ok(Arc::clone(&nodes[root_idx]))
}

/// Offline / startup cryptographic scrubber: validates structural tree integrity (rejecting
/// unreachable dead nodes or shared DAG references), every internal node hash, split-depth
/// ordering, count, and byte total inside a serialized v3 page blob.
pub fn verify_page_integrity(blob: &[u8]) -> Result<(Hash48, u64, u64)> {
    verify_page_integrity_impl(blob, None)
}

/// Bucket-aware cryptographic scrubber: validates everything in `verify_page_integrity` PLUS
/// `bucket_id < (1 << pin_depth)`, every internal node `d >= pin_depth`, and every leaf
/// `top_bits(leaf.key, pin_depth) == bucket_id`.
pub fn verify_page_integrity_in_bucket(
    blob: &[u8],
    pin_depth: u16,
    bucket_id: u32,
) -> Result<(Hash48, u64, u64)> {
    if !(1..=24).contains(&pin_depth) {
        return Err(EpmtError::InvalidPinDepth(pin_depth));
    }
    if bucket_id >= (1u32 << pin_depth) {
        return Err(EpmtError::InvalidPage("bucket_id out of range for pin_depth"));
    }
    verify_page_integrity_impl(blob, Some((pin_depth, bucket_id)))
}

fn verify_page_integrity_impl(
    blob: &[u8],
    bucket_ctx: Option<(u16, u32)>,
) -> Result<(Hash48, u64, u64)> {
    if blob.len() < 12 {
        return Err(EpmtError::InvalidPage("truncated header"));
    }
    let magic = u16::from_le_bytes([blob[0], blob[1]]);
    let ver = u16::from_le_bytes([blob[2], blob[3]]);
    if magic != PAGE_MAGIC || ver != PAGE_VERSION {
        return Err(EpmtError::InvalidPage("invalid magic or version"));
    }
    let root_idx = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
    let node_count = u32::from_le_bytes(blob[8..12].try_into().unwrap()) as usize;
    let remaining = blob.len() - 12;
    if node_count == 0
        || node_count > MAX_PAGE_NODES
        || node_count > remaining / MIN_PAGE_NODE_BYTES
    {
        return Err(EpmtError::InvalidPage("node_count exceeds blob capacity"));
    }

    enum RawNode {
        Leaf {
            key: Key,
            nbytes: u64,
            hash: Hash48,
        },
        Internal {
            d: u16,
            left: usize,
            right: usize,
            count: u64,
            nbytes: u64,
            hash: Hash48,
        },
    }

    let mut raw_nodes: Vec<RawNode> = Vec::with_capacity(node_count);
    let mut pos = 12usize;
    for _ in 0..node_count {
        if pos >= blob.len() {
            return Err(EpmtError::InvalidPage("unexpected EOF"));
        }
        let tag = blob[pos];
        pos += 1;
        match tag {
            0x01 => {
                if pos + KEY_LEN + 4 + 48 > blob.len() {
                    return Err(EpmtError::InvalidPage("truncated leaf"));
                }
                let mut key = [0u8; KEY_LEN];
                key.copy_from_slice(&blob[pos..pos + KEY_LEN]);
                pos += KEY_LEN;
                let elen = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap());
                pos += 4;
                let mut hash = [0u8; 48];
                hash.copy_from_slice(&blob[pos..pos + 48]);
                pos += 48;
                raw_nodes.push(RawNode::Leaf {
                    key,
                    nbytes: elen as u64,
                    hash,
                });
            }
            0x00 => {
                if pos + 2 + 4 + 4 + 6 + 6 + 48 > blob.len() {
                    return Err(EpmtError::InvalidPage("truncated internal node"));
                }
                let d = u16::from_le_bytes([blob[pos], blob[pos + 1]]);
                pos += 2;
                let left = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let right = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let count = unpack_u48(&blob[pos..pos + 6]);
                pos += 6;
                let nbytes = unpack_u48(&blob[pos..pos + 6]);
                pos += 6;
                let mut hash = [0u8; 48];
                hash.copy_from_slice(&blob[pos..pos + 48]);
                pos += 48;
                if d >= 288 || left >= raw_nodes.len() || right >= raw_nodes.len() || left == right {
                    return Err(EpmtError::InvalidPage("invalid internal node references"));
                }
                raw_nodes.push(RawNode::Internal {
                    d,
                    left,
                    right,
                    count,
                    nbytes,
                    hash,
                });
            }
            _ => return Err(EpmtError::InvalidPage("unknown node tag")),
        }
    }
    if pos != blob.len() || root_idx >= raw_nodes.len() {
        return Err(EpmtError::InvalidPage("trailing bytes or invalid root index"));
    }

    let mut visited = vec![false; raw_nodes.len()];
    let mut visited_count = 0usize;

    #[allow(clippy::type_complexity)]
    fn check(
        nodes: &[RawNode],
        idx: usize,
        parent_d: Option<u16>,
        bucket_ctx: Option<(u16, u32)>,
        visited: &mut [bool],
        visited_count: &mut usize,
    ) -> Result<(Key, Key, Hash48, u64, u64)> {
        if visited[idx] {
            return Err(EpmtError::InvalidPage("shared DAG node reference inside page"));
        }
        visited[idx] = true;
        *visited_count += 1;

        match &nodes[idx] {
            RawNode::Leaf { key, nbytes, hash } => {
                if let Some((pin_depth, expected_bid)) = bucket_ctx {
                    let prefix = u32::from_be_bytes([key[0], key[1], key[2], key[3]]);
                    let actual_bid = prefix >> (32 - pin_depth as u32);
                    if actual_bid != expected_bid {
                        return Err(EpmtError::InvalidPage(
                            "leaf key prefix disagrees with bucket_id",
                        ));
                    }
                }
                Ok((*key, *key, *hash, 1, *nbytes))
            }
            RawNode::Internal {
                d,
                left,
                right,
                count,
                nbytes,
                hash,
            } => {
                if let Some((pin_depth, _)) = bucket_ctx {
                    if *d < pin_depth {
                        return Err(EpmtError::InvalidPage(
                            "internal split depth below pin_depth",
                        ));
                    }
                }
                if let Some(pd) = parent_d {
                    if *d <= pd {
                        return Err(EpmtError::InvalidPage("non-increasing split depth"));
                    }
                }
                let (l_min, l_max, l_h, l_c, l_b) =
                    check(nodes, *left, Some(*d), bucket_ctx, visited, visited_count)?;
                let (r_min, r_max, r_h, r_c, r_b) =
                    check(nodes, *right, Some(*d), bucket_ctx, visited, visited_count)?;
                if l_max >= r_min {
                    return Err(EpmtError::InvalidPage("unsorted child key ranges"));
                }
                if get_bit(&l_min, *d) != 0
                    || get_bit(&l_max, *d) != 0
                    || get_bit(&r_min, *d) != 1
                    || get_bit(&r_max, *d) != 1
                {
                    return Err(EpmtError::InvalidPage("child key disagrees with split bit"));
                }
                let calc_c = l_c
                    .checked_add(r_c)
                    .ok_or(EpmtError::InvalidPage("count overflow"))?;
                let calc_b = l_b
                    .checked_add(r_b)
                    .ok_or(EpmtError::InvalidPage("bytes overflow"))?;
                if calc_c != *count || calc_b != *nbytes || calc_c > MAX_U48 || calc_b > MAX_U48 {
                    return Err(EpmtError::InvalidPage("corrupt internal count or bytes"));
                }
                let mut pre = [0u8; 122];
                pre[0..2].copy_from_slice(&d.to_le_bytes());
                pre[2..8].copy_from_slice(&pack_u48(l_c)?);
                pre[8..14].copy_from_slice(&pack_u48(l_b)?);
                pre[14..20].copy_from_slice(&pack_u48(r_c)?);
                pre[20..26].copy_from_slice(&pack_u48(r_b)?);
                pre[26..74].copy_from_slice(&l_h);
                pre[74..122].copy_from_slice(&r_h);
                if h48(TAG_NODE, &pre, None, Phase::Unmetered) != *hash {
                    return Err(EpmtError::InvalidPage("internal node hash mismatch"));
                }
                Ok((l_min, r_max, *hash, calc_c, calc_b))
            }
        }
    }

    let (_, _, root_h, root_c, root_b) = check(
        &raw_nodes,
        root_idx,
        None,
        bucket_ctx,
        &mut visited,
        &mut visited_count,
    )?;
    if visited_count != raw_nodes.len() {
        return Err(EpmtError::InvalidPage("unreachable dead nodes inside page"));
    }
    Ok((root_h, root_c, root_b))
}
