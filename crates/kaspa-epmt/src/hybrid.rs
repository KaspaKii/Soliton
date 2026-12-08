use std::collections::{BTreeMap, HashMap};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use rayon::prelude::*;

use crate::error::{EpmtError, Result};
use crate::hash::{
    compute_leaf_hashes_batch, h48, h48_4way, h48_many_into, t_empty, Hash32, Hash48, Meter,
    Phase, TAG_NODE,
};
use crate::mmr::MmrState;
use crate::state::{
    catch_fold_panic, collect_delta_chunks, compute_epoch_anchor, compute_header_commitment,
    decode_spill_record, encode_delta_spill_record, fold_pool, for_each_spill_record,
    hash_block_diff_slices, net_delta_log, DeltaChunk, SpillDigest, SpillPartition,
};
use crate::tree::{
    compute_base_id_from_triple, verify_page_integrity_in_bucket, FoldOp, TopNode,
    MAX_PAGE_NODES, MIN_PAGE_NODE_BYTES, PAGE_MAGIC, PAGE_VERSION,
};
use crate::{
    first_diff_bit, get_bit, pack_u48, schedule_from_params, unpack_u48, validate_epoch_width,
    EpochSchedule, Key, SegmentParams, KEY_LEN, MAX_U48,
};

const NONE_IDX: u32 = u32::MAX;
const FLAG_BUCKET_LEAF: u16 = 1;
pub const MAX_UNDO_OPS: usize = 4_000_000;
const MIN_UNDO_OP_BYTES: usize = 37; // 0x00 || key[36]

/// Default undo journal depth: 8 epochs (covers reorgs up to `8 * E` blue blocks).
pub const DEFAULT_MAX_UNDO_EPOCHS: u64 = 8;

/// Metadata key persisted inside `SubtreeStore` during chunked RocksDB epoch commits:
///   - `[0x01, u64le(epoch_id)]`: multi-chunk commit in progress (crash-torn if seen on reopen)
///   - `[0x00, u64le(epoch_id)]`: commit finalized cleanly
const META_FOLD_STATE_KEY: &[u8] = b"fold_state";

/// Records committed in the same atomic final write as an epoch commit's undo record and `Clean`
/// fold-state marker, after every page chunk, so a crash can never separate them from the pages.
#[derive(Debug, Default, Clone)]
pub struct CommitExtras {
    /// Metadata records to put (`Some`) or delete (`None`).
    pub meta: Vec<(Vec<u8>, Option<Vec<u8>>)>,
    /// Undo record to delete (a rewind step drops the record it has just applied).
    pub delete_undo: Option<u64>,
}

/// Version byte that starts every cold-reopen anchor record this crate writes.
const ANCHOR_VERSION: u8 = 2;

/// Cold-reopen anchor record, written in the same atomic final write as the epoch commit that
/// leaves its state in the store (see `HybridEpmtEngine::with_persisted_anchor_meta`):
/// `version[1] = 2 || block_hash[32] || blue_score[8] || base_id[48] || pin_depth[2] ||
/// params_digest[32]` (123 bytes).
///
/// The store's pages hold the post-state of `block_hash`, which is an epoch opening block (or the
/// block an engine was built at). With the two-epoch pipeline that state is the committed base
/// of the next epoch, not of the epoch that block opens, so a reopen does not resume at this
/// block directly: [`HybridEpmtEngine::resume`] steps the pages back to an earlier opening block
/// with the undo journal and the caller replays from there. `params_digest`
/// ([`engine_params_digest`]) binds the epoch schedule, GHOSTDAG k and finality depth the store
/// was written under, so a store is never reopened under other parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PersistedAnchor {
    pub block_hash: Hash32,
    pub blue_score: u64,
    pub base_id: Hash48,
    pub pin_depth: u16,
    pub params_digest: Hash32,
}

impl PersistedAnchor {
    pub const LEN: usize = 123;

    pub fn encode(&self) -> [u8; Self::LEN] {
        let mut buf = [0u8; Self::LEN];
        buf[0] = ANCHOR_VERSION;
        buf[1..33].copy_from_slice(&self.block_hash);
        buf[33..41].copy_from_slice(&self.blue_score.to_le_bytes());
        buf[41..89].copy_from_slice(&self.base_id);
        buf[89..91].copy_from_slice(&self.pin_depth.to_le_bytes());
        buf[91..123].copy_from_slice(&self.params_digest);
        buf
    }

    /// Decodes a record written by [`PersistedAnchor::encode`]. Returns `None` for any other
    /// length or version, including the 90-byte records of earlier releases, which carry no
    /// parameters and are therefore never reopened.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() != Self::LEN || raw[0] != ANCHOR_VERSION {
            return None;
        }
        Some(Self {
            block_hash: raw[1..33].try_into().ok()?,
            blue_score: u64::from_le_bytes(raw[33..41].try_into().ok()?),
            base_id: raw[41..89].try_into().ok()?,
            pin_depth: u16::from_le_bytes([raw[89], raw[90]]),
            params_digest: raw[91..123].try_into().ok()?,
        })
    }
}

/// Digest of the engine parameters a store is written under: every schedule segment's start
/// blue score, epoch width, GHOSTDAG k and finality depth. A single-segment engine
/// (`HybridEpmtEngine::from_hybrid`) has the one segment `(0, E, k, finality_depth)`.
pub fn engine_params_digest(segments: &[SegmentParams]) -> Hash32 {
    let mut buf = Vec::with_capacity(segments.len() * 32);
    for s in segments {
        for v in [
            s.start_blue_score,
            s.epoch_width,
            s.ghostdag_k,
            s.finality_depth,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    kaspa_epmt_verify::h32(b"EPMT-engine-par", &buf)
}

/// Epochs below the sink's epoch at which a node builds or resumes its engine. Built at the
/// opening block of epoch `e - 3` and replayed to a sink in epoch `e`, an engine holds exact
/// checkpoints at the opening blocks of epochs `e - 2 ..= e`, so a reorg whose split lies up to
/// `E + 1` blue scores below the sink rewinds without a rebuild.
pub const RESUME_EPOCHS_BELOW_SINK: u64 = 3;

/// Picks the epoch `t` whose opening block a reopened store resumes at, for a sink in epoch
/// `sink_epoch` and a store anchored in epoch `anchor_epoch` whose journal reaches down to
/// `floor` ([`HybridPmt::resume_floor`]): as close to `sink_epoch - RESUME_EPOCHS_BELOW_SINK`
/// as the journal allows, never above the anchor. Returns `None` when no such epoch lies below
/// the sink's epoch (the engine would not be exact at the sink; rebuild instead), except at epoch
/// 0, whose opening block is the chain's first block.
pub fn resume_epoch(sink_epoch: u64, anchor_epoch: u64, floor: u64) -> Option<u64> {
    let t = sink_epoch
        .saturating_sub(RESUME_EPOCHS_BELOW_SINK)
        .max(floor)
        .min(anchor_epoch);
    (t < sink_epoch || t == 0).then_some(t)
}

/// Steps a UTXO set back along the selected chain: feed it the diffs of the chain blocks above
/// the target block, newest first (`undo_block`), then `apply` it to the sink's set to get the
/// set after the target block. This is how a node builds its engine at an opening block below
/// its sink (see [`HybridEpmtEngine::as_resume_point`]). Memory follows the number of distinct
/// keys the stepped-back blocks touch.
#[derive(Debug, Default, Clone)]
pub struct UtxoStepBack {
    /// Key -> entry after the target block (`None`: absent), for every key a stepped-back block
    /// touched. The oldest block fed in decides, so later calls overwrite earlier ones.
    changes: HashMap<Key, Option<Vec<u8>>>,
}

impl UtxoStepBack {
    pub fn new() -> Self {
        Self::default()
    }

    /// Undoes one chain block whose diff added `added` and removed `removed` (with the entries
    /// it removed). Call for each block from the sink down to, but not including, the target.
    pub fn undo_block<A, R, E>(&mut self, added: A, removed: R)
    where
        A: IntoIterator<Item = Key>,
        R: IntoIterator<Item = (Key, E)>,
        E: AsRef<[u8]>,
    {
        for k in added {
            self.changes.insert(k, None);
        }
        for (k, e) in removed {
            self.changes.insert(k, Some(e.as_ref().to_vec()));
        }
    }

    /// The set after the target block, from the sink's set.
    pub fn apply<I, E>(self, sink_set: I) -> impl Iterator<Item = (Key, Vec<u8>)>
    where
        I: IntoIterator<Item = (Key, E)>,
        E: AsRef<[u8]>,
    {
        let changes = self.changes;
        let restored: Vec<(Key, Vec<u8>)> = changes
            .iter()
            .filter_map(|(k, v)| v.as_ref().map(|e| (*k, e.clone())))
            .collect();
        sink_set
            .into_iter()
            .filter(move |(k, _)| !changes.contains_key(k))
            .map(|(k, e)| (k, e.as_ref().to_vec()))
            .chain(restored)
    }
}

/// The block whose post-state a commit leaves in the store, for the anchor record under `key`.
#[derive(Debug, Clone)]
struct AnchorSpec {
    key: Vec<u8>,
    base_block_hash: Hash32,
    base_blue_score: u64,
    params_digest: Hash32,
}

/// What an epoch commit does with the cold-reopen anchor record.
#[derive(Clone, Copy)]
enum AnchorWrite<'a> {
    /// Leave the record as it is.
    Keep,
    /// Write the anchor of the state this commit produces.
    Put(&'a AnchorSpec),
    /// Delete the record: the commit produces an intermediate state no anchor describes.
    Delete(&'a [u8]),
}

impl<'a> AnchorWrite<'a> {
    fn put_or_keep(spec: Option<&'a AnchorSpec>) -> Self {
        spec.map_or(AnchorWrite::Keep, AnchorWrite::Put)
    }
}

/// Smallest pin depth `recommended_pin_depth` returns: 65,536 pages.
pub const MIN_RECOMMENDED_PIN_DEPTH: u16 = 16;
/// Largest pin depth the engine accepts (`TopArena::new`, `HybridPmt::new`): 16,777,216 pages.
/// The in-RAM top levels hold at most `2 * 2^L - 1` nodes of 72 bytes, 2.25 GiB at `L = 24`
/// (computed); `recommended_pin_depth` reaches it only above 2^29 coins.
pub const MAX_PIN_DEPTH: u16 = 24;
/// Most leaves a page holds on average under `recommended_pin_depth`.
pub const MAX_LEAVES_PER_PAGE: u64 = 32;

/// Recommends a local storage `pin_depth` (`L`) for a live UTXO count `n`: the smallest `L` in
/// `MIN_RECOMMENDED_PIN_DEPTH..=MAX_PIN_DEPTH` with `n <= MAX_LEAVES_PER_PAGE * 2^L`. Above
/// `2^16 * 16` coins and up to `2^24 * 32`, pages then hold 16 to 32 leaves on average
/// (`16 < n / 2^L <= 32`), so the page count grows with `n` and a fold that changes `m` coins
/// rewrites about `2^L * (1 - e^(-m / 2^L))` pages of bounded size, close to `m` pages once
/// `2^L` is well above `m`. The in-RAM top levels take at most `144 * 2^L` bytes, at most
/// about 9 bytes per coin on that range (computed). Below the range `L` stays at 16; above it
/// `L` stays at 24 and pages grow with `n`.
/// `pin_depth` is purely local storage layout and has zero effect on any consensus hash.
#[inline]
pub fn recommended_pin_depth(estimated_coins: u64) -> u16 {
    let pages = estimated_coins.div_ceil(MAX_LEAVES_PER_PAGE).max(1);
    // ceil(log2(pages)): 0 for one page.
    let l = (u64::BITS - (pages - 1).leading_zeros()) as u16;
    l.clamp(MIN_RECOMMENDED_PIN_DEPTH, MAX_PIN_DEPTH)
}

#[inline]
pub fn top_bits(key: &Key, pin_depth: u16) -> u32 {
    let prefix = u32::from_be_bytes([key[0], key[1], key[2], key[3]]);
    prefix >> (32 - pin_depth as u32)
}

#[inline]
fn bucket_bit(bid: u32, d: u16, pin_depth: u16) -> u8 {
    ((bid >> (pin_depth - 1 - d)) & 1) as u8
}

#[inline]
fn diff_bucket(b1: u32, b2: u32, pin_depth: u16) -> Option<u16> {
    let x = b1 ^ b2;
    if x == 0 {
        None
    } else {
        Some((x.leading_zeros() - (32 - pin_depth as u32)) as u16)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubtreeTriple {
    pub hash: Hash48,
    pub count: u64,
    pub nbytes: u64,
}

/// Page store I/O of one epoch fold, counted at the page writer. Local storage accounting only.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FoldIo {
    /// Existing pages the fold read (one per page it changed).
    pub pages_read: u64,
    /// Serialized bytes of those pages.
    pub bytes_read: u64,
    /// Pages written with a new blob.
    pub pages_written: u64,
    /// Serialized bytes of those blobs.
    pub bytes_written: u64,
    /// Pages the fold emptied and deleted.
    pub pages_deleted: u64,
    /// Encoded bytes of the undo record committed with the fold (0 when none).
    pub undo_bytes: u64,
    /// Live pages in the store after the fold.
    pub pages_after: u64,
}

impl FoldIo {
    fn from_writes(writes: &[PageWrite], undo: Option<&EpochUndoEntry>) -> Self {
        let mut io = FoldIo {
            undo_bytes: undo.map_or(0, |u| u.encoded_len() as u64),
            ..FoldIo::default()
        };
        for w in writes {
            if let Some(len) = w.old_len {
                io.pages_read += 1;
                io.bytes_read += len as u64;
            }
            match &w.new_blob {
                Some(b) => {
                    io.pages_written += 1;
                    io.bytes_written += b.len() as u64;
                }
                None => io.pages_deleted += u64::from(w.old_len.is_some()),
            }
        }
        io
    }
}

#[derive(Debug, Clone)]
pub struct PageWrite {
    pub bucket_id: u32,
    pub new_blob: Option<Vec<u8>>,
    pub old_len: Option<usize>,
}

/// Compact O(net changes) inverse-operation undo journal entry:
///   - Coin added in epoch `e` -> `0x00 || key[36]` (37 B)
///   - Coin removed in epoch `e` -> `0x01 || key[36] || u32le(entry_len) || leaf_hash[48]` (89 B)
#[derive(Debug, Clone)]
pub struct EpochUndoEntry {
    pub epoch_id: u64,
    pub inverse_ops: Vec<FoldOp>,
}

impl EpochUndoEntry {
    pub fn encoded_len(&self) -> usize {
        let ops_bytes: usize = self
            .inverse_ops
            .iter()
            .map(|op| if op.is_add { 89 } else { 37 })
            .sum();
        12 + ops_bytes
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        out.extend_from_slice(&self.epoch_id.to_le_bytes());
        out.extend_from_slice(&(self.inverse_ops.len() as u32).to_le_bytes());
        for op in &self.inverse_ops {
            if op.is_add {
                out.push(0x01);
                out.extend_from_slice(&op.key);
                out.extend_from_slice(&op.entry_len.to_le_bytes());
                out.extend_from_slice(&op.leaf_hash);
            } else {
                out.push(0x00);
                out.extend_from_slice(&op.key);
            }
        }
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self> {
        if data.len() < 12 {
            return Err(EpmtError::InvalidUndo("truncated undo header"));
        }
        let epoch_id = u64::from_le_bytes(data[0..8].try_into().unwrap());
        let n_ops = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let remaining = data.len() - 12;
        if n_ops > MAX_UNDO_OPS || n_ops > remaining / MIN_UNDO_OP_BYTES {
            return Err(EpmtError::InvalidUndo("n_ops exceeds undo blob capacity"));
        }

        let mut pos = 12usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
            let end = pos
                .checked_add(n)
                .ok_or(EpmtError::InvalidUndo("length overflow"))?;
            if end > data.len() {
                return Err(EpmtError::InvalidUndo("truncated inverse undo record"));
            }
            let s = &data[*pos..end];
            *pos = end;
            Ok(s)
        };

        let mut inverse_ops = Vec::with_capacity(n_ops);
        for _ in 0..n_ops {
            let tag = take(&mut pos, 1)?[0];
            let mut key = [0u8; KEY_LEN];
            key.copy_from_slice(take(&mut pos, KEY_LEN)?);
            match tag {
                0x00 => inverse_ops.push(FoldOp::remove(key)),
                0x01 => {
                    let entry_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
                    let mut leaf_hash = [0u8; 48];
                    leaf_hash.copy_from_slice(take(&mut pos, 48)?);
                    inverse_ops.push(FoldOp::add(key, entry_len, leaf_hash));
                }
                _ => return Err(EpmtError::InvalidUndo("unknown inverse op tag")),
            }
        }
        if pos != data.len() {
            return Err(EpmtError::InvalidUndo("trailing bytes in inverse undo record"));
        }
        Ok(Self {
            epoch_id,
            inverse_ops,
        })
    }
}

pub trait SubtreeStore: Send + Sync {
    /// A page returned by `multi_get_pages`: borrowed or pinned where the backend allows it, so
    /// the epoch fold's batched read does not copy every page.
    type Page<'a>: AsRef<[u8]> + Send + Sync
    where
        Self: 'a;
    fn get_page(&self, bucket_id: u32) -> Result<Option<Vec<u8>>>;
    /// Single-page pinned read used by parallel Rayon fold workers so each worker loads, folds,
    /// and drops its pinned slice independently without pinning the entire page store at once.
    fn get_page_pinned<'a>(&'a self, bucket_id: u32) -> Result<Option<Self::Page<'a>>> {
        Ok(self.multi_get_pages(&[bucket_id])?.into_iter().next().flatten())
    }
    fn multi_get_pages<'a>(&'a self, bucket_ids: &[u32]) -> Result<Vec<Option<Self::Page<'a>>>>;
    fn commit_epoch_batch(
        &mut self,
        writes: &[PageWrite],
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
    ) -> Result<()>;
    /// Owning commit path: allows storage backends (notably RocksDB) to consume `writes` and
    /// flush in bounded WriteBatch chunks while freeing page blobs progressively to curb peak RSS.
    fn commit_epoch_batch_owned(
        &mut self,
        writes: Vec<PageWrite>,
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
    ) -> Result<()> {
        self.commit_epoch_batch(&writes, undo, prune_undo_before)
    }
    /// Bulk-loads strictly sorted initial pages into an empty store (used by `from_unsorted_iter`
    /// and `snapshot_sync_to_hybrid`). Backends like RocksDB can ingest an SST file directly to
    /// bypass WAL/memtable overhead; defaults to `commit_epoch_batch_owned`.
    fn bulk_load_pages(&mut self, writes: Vec<PageWrite>) -> Result<()> {
        self.commit_epoch_batch_owned(writes, None, None)
    }
    fn get_undo(&self, epoch_id: u64) -> Result<Option<EpochUndoEntry>>;
    fn delete_undo(&mut self, epoch_id: u64) -> Result<()>;
    fn undo_epoch_ids(&self) -> Result<Vec<u64>>;
    fn for_each_page_chunk(
        &self,
        chunk_size: usize,
        f: &mut dyn FnMut(&[(u32, Vec<u8>)]) -> Result<()>,
    ) -> Result<()>;
    fn scan_pages(&self) -> Result<Vec<(u32, Vec<u8>)>> {
        let mut out = Vec::with_capacity(self.page_count());
        self.for_each_page_chunk(1024, &mut |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(out)
    }
    fn page_count(&self) -> usize;
    fn stored_bytes(&self) -> usize;
    fn undo_bytes(&self) -> usize;
    /// Reads an arbitrary small metadata blob (e.g. shadow anchor or fold state marker).
    fn get_meta(&self, _key: &[u8]) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
    /// Persists an arbitrary small metadata blob.
    fn put_meta(&mut self, _key: &[u8], _val: &[u8]) -> Result<()> {
        Ok(())
    }
    /// Deletes a metadata blob.
    fn delete_meta(&mut self, _key: &[u8]) -> Result<()> {
        Ok(())
    }
    /// As `commit_epoch_batch_owned`, also committing `extras` in the same final write as the undo
    /// record and the `Clean` marker. The default applies `extras` after the commit, which is
    /// enough for in-memory stores; a persistent store whose metadata or undo deletes can fail
    /// after the pages are written should override it so the whole commit is atomic.
    fn commit_epoch_batch_with_extras(
        &mut self,
        writes: Vec<PageWrite>,
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
        extras: &CommitExtras,
    ) -> Result<()> {
        if !writes.is_empty() || undo.is_some() || prune_undo_before.is_some() {
            self.commit_epoch_batch_owned(writes, undo, prune_undo_before)?;
        }
        if let Some(ep) = extras.delete_undo {
            self.delete_undo(ep)?;
        }
        for (key, val) in &extras.meta {
            match val {
                Some(v) => self.put_meta(key, v)?,
                None => self.delete_meta(key)?,
            }
        }
        Ok(())
    }
    /// Returns `Some(epoch_id)` if the store contains a crash-torn chunked commit marker.
    fn fold_commit_in_progress(&self) -> Result<Option<u64>> {
        match self.get_meta(META_FOLD_STATE_KEY)? {
            Some(bytes) if bytes.len() == 9 && bytes[0] == 0x01 => {
                Ok(Some(u64::from_le_bytes(bytes[1..9].try_into().unwrap())))
            }
            _ => Ok(None),
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct MemSubtreeStore {
    pages: HashMap<u32, Vec<u8>>,
    undos: BTreeMap<u64, Vec<u8>>,
    meta: HashMap<Vec<u8>, Vec<u8>>,
    total_bytes: usize,
    total_undo_bytes: usize,
}

impl MemSubtreeStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Test helper: directly overwrite a raw page blob to simulate storage corruption.
    pub fn insert_raw_page_for_test(&mut self, bucket_id: u32, blob: Vec<u8>) {
        let new_len = blob.len();
        if let Some(old) = self.pages.insert(bucket_id, blob) {
            self.total_bytes = self.total_bytes.saturating_sub(old.len());
        }
        self.total_bytes += new_len;
    }

    /// Test helper: mark an incomplete chunked epoch commit to simulate a mid-commit crash.
    pub fn set_fold_in_progress_for_test(&mut self, epoch_id: u64) {
        let mut val = [0u8; 9];
        val[0] = 0x01;
        val[1..9].copy_from_slice(&epoch_id.to_le_bytes());
        self.meta
            .insert(META_FOLD_STATE_KEY.to_vec(), val.to_vec());
    }
}

impl SubtreeStore for MemSubtreeStore {
    type Page<'a> = &'a [u8];

    fn get_page(&self, bucket_id: u32) -> Result<Option<Vec<u8>>> {
        Ok(self.pages.get(&bucket_id).cloned())
    }

    fn get_page_pinned<'a>(&'a self, bucket_id: u32) -> Result<Option<&'a [u8]>> {
        Ok(self.pages.get(&bucket_id).map(Vec::as_slice))
    }

    fn multi_get_pages<'a>(&'a self, bucket_ids: &[u32]) -> Result<Vec<Option<&'a [u8]>>> {
        Ok(bucket_ids
            .iter()
            .map(|id| self.pages.get(id).map(Vec::as_slice))
            .collect())
    }

    fn commit_epoch_batch(
        &mut self,
        writes: &[PageWrite],
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
    ) -> Result<()> {
        for w in writes {
            match &w.new_blob {
                Some(blob) => {
                    let new_len = blob.len();
                    if let Some(old) = self.pages.insert(w.bucket_id, blob.clone()) {
                        self.total_bytes = self.total_bytes.saturating_sub(old.len());
                    }
                    self.total_bytes += new_len;
                }
                None => {
                    if let Some(old) = self.pages.remove(&w.bucket_id) {
                        self.total_bytes = self.total_bytes.saturating_sub(old.len());
                    }
                }
            }
        }
        if let Some(u) = undo {
            let enc = u.encode();
            let enc_len = enc.len();
            if let Some(old) = self.undos.insert(u.epoch_id, enc) {
                self.total_undo_bytes = self.total_undo_bytes.saturating_sub(old.len());
            }
            self.total_undo_bytes += enc_len;
        }
        if let Some(cutoff) = prune_undo_before {
            self.undos.retain(|&ep, v| {
                if ep < cutoff {
                    self.total_undo_bytes = self.total_undo_bytes.saturating_sub(v.len());
                    false
                } else {
                    true
                }
            });
        }
        Ok(())
    }

    fn commit_epoch_batch_owned(
        &mut self,
        writes: Vec<PageWrite>,
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
    ) -> Result<()> {
        for w in writes {
            match w.new_blob {
                Some(blob) => {
                    let new_len = blob.len();
                    if let Some(old) = self.pages.insert(w.bucket_id, blob) {
                        self.total_bytes = self.total_bytes.saturating_sub(old.len());
                    }
                    self.total_bytes += new_len;
                }
                None => {
                    if let Some(old) = self.pages.remove(&w.bucket_id) {
                        self.total_bytes = self.total_bytes.saturating_sub(old.len());
                    }
                }
            }
        }
        if let Some(u) = undo {
            let enc = u.encode();
            let enc_len = enc.len();
            if let Some(old) = self.undos.insert(u.epoch_id, enc) {
                self.total_undo_bytes = self.total_undo_bytes.saturating_sub(old.len());
            }
            self.total_undo_bytes += enc_len;
        }
        if let Some(cutoff) = prune_undo_before {
            self.undos.retain(|&ep, v| {
                if ep < cutoff {
                    self.total_undo_bytes = self.total_undo_bytes.saturating_sub(v.len());
                    false
                } else {
                    true
                }
            });
        }
        Ok(())
    }

    fn get_undo(&self, epoch_id: u64) -> Result<Option<EpochUndoEntry>> {
        match self.undos.get(&epoch_id) {
            None => Ok(None),
            Some(bytes) => Ok(Some(EpochUndoEntry::decode(bytes)?)),
        }
    }

    fn delete_undo(&mut self, epoch_id: u64) -> Result<()> {
        if let Some(old) = self.undos.remove(&epoch_id) {
            self.total_undo_bytes = self.total_undo_bytes.saturating_sub(old.len());
        }
        Ok(())
    }

    fn undo_epoch_ids(&self) -> Result<Vec<u64>> {
        Ok(self.undos.keys().copied().collect())
    }

    fn for_each_page_chunk(
        &self,
        chunk_size: usize,
        f: &mut dyn FnMut(&[(u32, Vec<u8>)]) -> Result<()>,
    ) -> Result<()> {
        let cap = chunk_size.max(1);
        let mut bids: Vec<u32> = self.pages.keys().copied().collect();
        bids.sort_unstable();
        let mut buf: Vec<(u32, Vec<u8>)> = Vec::with_capacity(cap.min(bids.len()));
        for bid in bids {
            if let Some(blob) = self.pages.get(&bid) {
                buf.push((bid, blob.clone()));
                if buf.len() >= cap {
                    f(&buf)?;
                    buf.clear();
                }
            }
        }
        if !buf.is_empty() {
            f(&buf)?;
        }
        Ok(())
    }

    fn page_count(&self) -> usize {
        self.pages.len()
    }

    fn stored_bytes(&self) -> usize {
        self.total_bytes
    }

    fn undo_bytes(&self) -> usize {
        self.total_undo_bytes
    }

    fn get_meta(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        Ok(self.meta.get(key).cloned())
    }

    fn put_meta(&mut self, key: &[u8], val: &[u8]) -> Result<()> {
        self.meta.insert(key.to_vec(), val.to_vec());
        Ok(())
    }

    fn delete_meta(&mut self, key: &[u8]) -> Result<()> {
        self.meta.remove(key);
        Ok(())
    }
}

#[cfg(feature = "rocksdb")]
pub struct RocksSubtreeStore {
    db: rocksdb::DB,
    db_path: PathBuf,
    live_pages: usize,
    live_bytes: usize,
    undo_sizes: BTreeMap<u64, usize>,
    total_undo_bytes: usize,
    chunk_target_bytes: usize,
    crash_after_chunks: Option<usize>,
}

#[cfg(feature = "rocksdb")]
impl RocksSubtreeStore {
    /// Page bytes per `WriteBatch` chunk in `commit_epoch_batch_owned`.
    const CHUNK_TARGET_BYTES: usize = 16 * 1024 * 1024;

    /// Prefix and suffix of the temporary SST file written by `bulk_load_pages`.
    const BULK_SST_PREFIX: &'static str = "bulk_load_";
    const BULK_SST_SUFFIX: &'static str = ".sst";

    #[inline]
    fn page_key(bid: u32) -> [u8; 5] {
        let b = bid.to_be_bytes();
        [b'p', b[0], b[1], b[2], b[3]]
    }

    #[inline]
    fn undo_key(epoch_id: u64) -> [u8; 9] {
        let b = epoch_id.to_be_bytes();
        [b'u', b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]
    }

    #[inline]
    fn meta_key(key: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + key.len());
        out.push(b'm');
        out.extend_from_slice(key);
        out
    }

    #[inline]
    fn encode_fold_state(in_progress: bool, epoch_id: u64) -> [u8; 9] {
        let mut out = [0u8; 9];
        out[0] = u8::from(in_progress);
        out[1..9].copy_from_slice(&epoch_id.to_le_bytes());
        out
    }

    pub fn open(path: &std::path::Path, block_cache_mb: usize) -> Result<Self> {
        let mut opts = rocksdb::Options::default();
        opts.create_if_missing(true);
        opts.set_compression_type(rocksdb::DBCompressionType::None);
        opts.set_write_buffer_size(64 * 1024 * 1024);
        opts.set_max_write_buffer_number(4);
        opts.set_target_file_size_base(64 * 1024 * 1024);
        opts.set_bytes_per_sync(8 * 1024 * 1024);
        let cores = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(2);
        opts.increase_parallelism(cores.max(2));

        let mut bb = rocksdb::BlockBasedOptions::default();
        if block_cache_mb > 0 {
            let cache = rocksdb::Cache::new_lru_cache(block_cache_mb * 1024 * 1024);
            bb.set_block_cache(&cache);
        }
        bb.set_bloom_filter(10.0, false);
        opts.set_block_based_table_factory(&bb);

        let db = rocksdb::DB::open(&opts, path).map_err(|e| EpmtError::Storage(e.to_string()))?;

        let mut live_pages = 0usize;
        let mut live_bytes = 0usize;
        let mut undo_sizes = BTreeMap::new();
        let mut total_undo_bytes = 0usize;
        for item in db.iterator(rocksdb::IteratorMode::Start) {
            let (k, v) = item.map_err(|e| EpmtError::Storage(e.to_string()))?;
            if k.len() == 5 && k[0] == b'p' {
                live_pages += 1;
                live_bytes += v.len();
            } else if k.len() == 9 && k[0] == b'u' {
                let ep = u64::from_be_bytes(k[1..9].try_into().unwrap());
                undo_sizes.insert(ep, v.len());
                total_undo_bytes += v.len();
            }
        }
        // A bulk-load SST left by a process that stopped mid-load is never ingested. The store's
        // lock is held from here on, so no other process can be writing one.
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with(Self::BULK_SST_PREFIX) && name.ends_with(Self::BULK_SST_SUFFIX) {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        Ok(Self {
            db,
            db_path: path.to_path_buf(),
            live_pages,
            live_bytes,
            undo_sizes,
            total_undo_bytes,
            chunk_target_bytes: Self::CHUNK_TARGET_BYTES,
            crash_after_chunks: None,
        })
    }

    /// `true` when the store holds no record at all (no page, undo record or metadata).
    pub fn is_empty(&self) -> Result<bool> {
        match self.db.iterator(rocksdb::IteratorMode::Start).next() {
            None => Ok(true),
            Some(Ok(_)) => Ok(false),
            Some(Err(e)) => Err(EpmtError::Storage(e.to_string())),
        }
    }

    /// Test hook: commit pages in chunks of `chunk_bytes`, and make the next chunked commit stop
    /// with an error right after its `crash_after_chunks`-th chunk write, leaving the store as a
    /// crash between chunks would.
    #[doc(hidden)]
    pub fn simulate_crash_after_chunks_for_test(&mut self, chunk_bytes: usize, crash_after_chunks: usize) {
        self.chunk_target_bytes = chunk_bytes.max(1);
        self.crash_after_chunks = Some(crash_after_chunks);
    }

    /// Chunked owning commit shared by `commit_epoch_batch_owned` and
    /// `commit_epoch_batch_with_extras`: `extras` go into the final batch with the undo record
    /// and the `Clean` marker.
    fn commit_owned_chunked(
        &mut self,
        writes: Vec<PageWrite>,
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
        extras: &CommitExtras,
    ) -> Result<()> {
        let chunk_target_bytes = self.chunk_target_bytes;
        let marker_epoch = undo.map(|u| u.epoch_id).unwrap_or(0);
        let fold_state_key = Self::meta_key(META_FOLD_STATE_KEY);
        let mut marked_in_progress = false;
        let mut chunks_written = 0usize;

        let mut wb = rocksdb::WriteBatch::default();
        let mut batch_bytes = 0usize;
        let mut pending_live_pages = self.live_pages;
        let mut pending_live_bytes = self.live_bytes;

        for w in writes {
            match (w.new_blob, w.old_len) {
                (Some(blob), Some(old_len)) => {
                    let blen = blob.len();
                    wb.put(Self::page_key(w.bucket_id), &blob);
                    drop(blob);
                    pending_live_bytes = pending_live_bytes.saturating_sub(old_len) + blen;
                    batch_bytes += blen + 16;
                }
                (Some(blob), None) => {
                    let blen = blob.len();
                    wb.put(Self::page_key(w.bucket_id), &blob);
                    drop(blob);
                    pending_live_pages += 1;
                    pending_live_bytes += blen;
                    batch_bytes += blen + 16;
                }
                (None, Some(old_len)) => {
                    wb.delete(Self::page_key(w.bucket_id));
                    pending_live_pages = pending_live_pages.saturating_sub(1);
                    pending_live_bytes = pending_live_bytes.saturating_sub(old_len);
                    batch_bytes += 16;
                }
                (None, None) => {}
            }
            if batch_bytes >= chunk_target_bytes {
                if !marked_in_progress {
                    wb.put(&fold_state_key, Self::encode_fold_state(true, marker_epoch));
                    marked_in_progress = true;
                }
                self.db
                    .write(wb)
                    .map_err(|e| EpmtError::Storage(e.to_string()))?;
                self.live_pages = pending_live_pages;
                self.live_bytes = pending_live_bytes;
                wb = rocksdb::WriteBatch::default();
                batch_bytes = 0;
                chunks_written += 1;
                if self.crash_after_chunks == Some(chunks_written) {
                    self.crash_after_chunks = None;
                    return Err(EpmtError::Storage("simulated crash between commit chunks".into()));
                }
            }
        }

        let staged_undo = undo.map(|u| {
            let enc = u.encode();
            wb.put(Self::undo_key(u.epoch_id), &enc);
            (u.epoch_id, enc.len())
        });

        let mut pruned_epochs: Vec<(u64, usize)> = Vec::new();
        if let Some(cutoff) = prune_undo_before {
            for (&ep, &sz) in &self.undo_sizes {
                if ep < cutoff {
                    wb.delete(Self::undo_key(ep));
                    pruned_epochs.push((ep, sz));
                }
            }
        }
        if let Some(ep) = extras.delete_undo {
            wb.delete(Self::undo_key(ep));
        }
        for (key, val) in &extras.meta {
            match val {
                Some(v) => wb.put(Self::meta_key(key), v),
                None => wb.delete(Self::meta_key(key)),
            }
        }

        if marked_in_progress {
            wb.put(&fold_state_key, Self::encode_fold_state(false, marker_epoch));
        }

        if !wb.is_empty() {
            self.db
                .write(wb)
                .map_err(|e| EpmtError::Storage(e.to_string()))?;
        }
        self.live_pages = pending_live_pages;
        self.live_bytes = pending_live_bytes;
        if let Some((ep, enc_len)) = staged_undo {
            if let Some(old_len) = self.undo_sizes.insert(ep, enc_len) {
                self.total_undo_bytes = self.total_undo_bytes.saturating_sub(old_len);
            }
            self.total_undo_bytes += enc_len;
        }
        for (ep, sz) in pruned_epochs {
            self.undo_sizes.remove(&ep);
            self.total_undo_bytes = self.total_undo_bytes.saturating_sub(sz);
        }
        if let Some(ep) = extras.delete_undo {
            if let Some(old_len) = self.undo_sizes.remove(&ep) {
                self.total_undo_bytes = self.total_undo_bytes.saturating_sub(old_len);
            }
        }
        Ok(())
    }
}

#[cfg(feature = "rocksdb")]
impl SubtreeStore for RocksSubtreeStore {
    type Page<'a> = rocksdb::DBPinnableSlice<'a>;

    fn get_page(&self, bucket_id: u32) -> Result<Option<Vec<u8>>> {
        self.db
            .get(Self::page_key(bucket_id))
            .map_err(|e| EpmtError::Storage(e.to_string()))
    }

    fn get_page_pinned<'a>(
        &'a self,
        bucket_id: u32,
    ) -> Result<Option<rocksdb::DBPinnableSlice<'a>>> {
        self.db
            .get_pinned(Self::page_key(bucket_id))
            .map_err(|e| EpmtError::Storage(e.to_string()))
    }

    /// Pinned reads: each page stays where RocksDB holds it (block cache or memtable) instead
    /// of being copied twice, into a C buffer and then into a `Vec`, as `DB::multi_get` does.
    fn multi_get_pages<'a>(
        &'a self,
        bucket_ids: &[u32],
    ) -> Result<Vec<Option<rocksdb::DBPinnableSlice<'a>>>> {
        bucket_ids
            .iter()
            .map(|id| {
                self.db
                    .get_pinned(Self::page_key(*id))
                    .map_err(|e| EpmtError::Storage(e.to_string()))
            })
            .collect()
    }

    /// Stages accounting updates and publishes them ONLY AFTER `db.write(wb)` succeeds.
    fn commit_epoch_batch(
        &mut self,
        writes: &[PageWrite],
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
    ) -> Result<()> {
        let mut wb = rocksdb::WriteBatch::default();
        let mut next_live_pages = self.live_pages;
        let mut next_live_bytes = self.live_bytes;

        for w in writes {
            match (&w.new_blob, w.old_len) {
                (Some(blob), Some(old_len)) => {
                    wb.put(Self::page_key(w.bucket_id), blob);
                    next_live_bytes = next_live_bytes.saturating_sub(old_len) + blob.len();
                }
                (Some(blob), None) => {
                    wb.put(Self::page_key(w.bucket_id), blob);
                    next_live_pages += 1;
                    next_live_bytes += blob.len();
                }
                (None, Some(old_len)) => {
                    wb.delete(Self::page_key(w.bucket_id));
                    next_live_pages = next_live_pages.saturating_sub(1);
                    next_live_bytes = next_live_bytes.saturating_sub(old_len);
                }
                (None, None) => {}
            }
        }

        let staged_undo = undo.map(|u| {
            let enc = u.encode();
            wb.put(Self::undo_key(u.epoch_id), &enc);
            (u.epoch_id, enc.len())
        });

        let mut pruned_epochs: Vec<(u64, usize)> = Vec::new();
        if let Some(cutoff) = prune_undo_before {
            for (&ep, &sz) in &self.undo_sizes {
                if ep < cutoff {
                    wb.delete(Self::undo_key(ep));
                    pruned_epochs.push((ep, sz));
                }
            }
        }

        // Persist atomically FIRST; if I/O fails, in-memory accounting stays untouched.
        self.db
            .write(wb)
            .map_err(|e| EpmtError::Storage(e.to_string()))?;

        // Publish staged accounting after commit succeeds.
        self.live_pages = next_live_pages;
        self.live_bytes = next_live_bytes;
        if let Some((ep, enc_len)) = staged_undo {
            if let Some(old_len) = self.undo_sizes.insert(ep, enc_len) {
                self.total_undo_bytes = self.total_undo_bytes.saturating_sub(old_len);
            }
            self.total_undo_bytes += enc_len;
        }
        for (ep, sz) in pruned_epochs {
            self.undo_sizes.remove(&ep);
            self.total_undo_bytes = self.total_undo_bytes.saturating_sub(sz);
        }
        Ok(())
    }

    /// Chunked owning commit (16 MiB `WriteBatch` chunks): consumes `writes` so each serialized
    /// page blob is freed immediately after being staged, preventing 2x-3x peak RSS spikes at
    /// 10M+ coins where an epoch touches ~1.5+ GiB of pages. The undo entry and pruning run in
    /// the final batch.
    fn commit_epoch_batch_owned(
        &mut self,
        writes: Vec<PageWrite>,
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
    ) -> Result<()> {
        self.commit_owned_chunked(writes, undo, prune_undo_before, &CommitExtras::default())
    }

    /// Atomic: `extras` are written in the final batch with the undo record and `Clean` marker.
    fn commit_epoch_batch_with_extras(
        &mut self,
        writes: Vec<PageWrite>,
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
        extras: &CommitExtras,
    ) -> Result<()> {
        self.commit_owned_chunked(writes, undo, prune_undo_before, extras)
    }

    fn get_undo(&self, epoch_id: u64) -> Result<Option<EpochUndoEntry>> {
        match self
            .db
            .get(Self::undo_key(epoch_id))
            .map_err(|e| EpmtError::Storage(e.to_string()))?
        {
            None => Ok(None),
            Some(bytes) => Ok(Some(EpochUndoEntry::decode(&bytes)?)),
        }
    }

    fn delete_undo(&mut self, epoch_id: u64) -> Result<()> {
        self.db
            .delete(Self::undo_key(epoch_id))
            .map_err(|e| EpmtError::Storage(e.to_string()))?;
        if let Some(old_len) = self.undo_sizes.remove(&epoch_id) {
            self.total_undo_bytes = self.total_undo_bytes.saturating_sub(old_len);
        }
        Ok(())
    }

    fn undo_epoch_ids(&self) -> Result<Vec<u64>> {
        Ok(self.undo_sizes.keys().copied().collect())
    }

    fn for_each_page_chunk(
        &self,
        chunk_size: usize,
        f: &mut dyn FnMut(&[(u32, Vec<u8>)]) -> Result<()>,
    ) -> Result<()> {
        let cap = chunk_size.max(1);
        let mut buf: Vec<(u32, Vec<u8>)> = Vec::with_capacity(cap);
        for item in self
            .db
            .iterator(rocksdb::IteratorMode::From(b"p", rocksdb::Direction::Forward))
        {
            let (k, v) = item.map_err(|e| EpmtError::Storage(e.to_string()))?;
            if k.first() != Some(&b'p') {
                break;
            }
            if k.len() == 5 {
                let bid = u32::from_be_bytes([k[1], k[2], k[3], k[4]]);
                buf.push((bid, v.to_vec()));
                if buf.len() >= cap {
                    f(&buf)?;
                    buf.clear();
                }
            }
        }
        if !buf.is_empty() {
            f(&buf)?;
        }
        Ok(())
    }

    fn page_count(&self) -> usize {
        self.live_pages
    }

    fn stored_bytes(&self) -> usize {
        self.live_bytes
    }

    fn undo_bytes(&self) -> usize {
        self.total_undo_bytes
    }

    fn get_meta(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.db
            .get(Self::meta_key(key))
            .map_err(|e| EpmtError::Storage(e.to_string()))
    }

    fn put_meta(&mut self, key: &[u8], val: &[u8]) -> Result<()> {
        self.db
            .put(Self::meta_key(key), val)
            .map_err(|e| EpmtError::Storage(e.to_string()))
    }

    fn delete_meta(&mut self, key: &[u8]) -> Result<()> {
        self.db
            .delete(Self::meta_key(key))
            .map_err(|e| EpmtError::Storage(e.to_string()))
    }

    /// Zero-WAL / zero-memtable SST bulk ingestion for empty stores when loading >= 1,024 strictly
    /// sorted pages (initial shadow-mode trie build or streaming pruning-point IBD).
    fn bulk_load_pages(&mut self, writes: Vec<PageWrite>) -> Result<()> {
        let can_sst = self.live_pages == 0
            && writes.len() >= 1024
            && writes.iter().all(|w| w.new_blob.is_some())
            && writes.windows(2).all(|w| w[0].bucket_id < w[1].bucket_id);
        if !can_sst {
            return self.commit_epoch_batch_owned(writes, None, None);
        }

        let sst_path = self.db_path.join(format!(
            "{}{}{}",
            Self::BULK_SST_PREFIX,
            std::process::id(),
            Self::BULK_SST_SUFFIX
        ));
        let loaded = (|| -> Result<(usize, usize)> {
            let mut sst_opts = rocksdb::Options::default();
            sst_opts.set_compression_type(rocksdb::DBCompressionType::None);
            let mut writer = rocksdb::SstFileWriter::create(&sst_opts);
            writer
                .open(&sst_path)
                .map_err(|e| EpmtError::Storage(format!("open sst {}: {e}", sst_path.display())))?;

            let mut loaded_pages = 0usize;
            let mut loaded_bytes = 0usize;
            for w in writes {
                if let Some(blob) = w.new_blob {
                    let key = Self::page_key(w.bucket_id);
                    writer
                        .put(key, &blob)
                        .map_err(|e| EpmtError::Storage(format!("write sst: {e}")))?;
                    loaded_pages += 1;
                    loaded_bytes += blob.len();
                }
            }
            writer
                .finish()
                .map_err(|e| EpmtError::Storage(format!("finish sst: {e}")))?;
            // Move semantics: RocksDB links the file into the store instead of copying it.
            let mut ingest_opts = rocksdb::IngestExternalFileOptions::default();
            ingest_opts.set_move_files(true);
            self.db
                .ingest_external_file_opts(&ingest_opts, vec![&sst_path])
                .map_err(|e| EpmtError::Storage(format!("ingest sst: {e}")))?;
            Ok((loaded_pages, loaded_bytes))
        })();
        // Nothing of the temporary SST may outlive this call: after a moved ingest only the
        // store's own link remains, and on any error the partial file goes.
        let _ = std::fs::remove_file(&sst_path);
        let (loaded_pages, loaded_bytes) = loaded?;
        self.live_pages = loaded_pages;
        self.live_bytes = loaded_bytes;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Zero-Arc Flat PageArena (Reused Per Rayon Worker, Zero Background Leaf Hashing)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum PageNode {
    Leaf {
        key: Key,
        entry_len: u32,
        hash: Hash48,
    },
    Internal {
        d: u16,
        left: u32,
        right: u32,
        count: u64,
        nbytes: u64,
        hash: Hash48,
        sample_key: Key,
    },
}

impl PageNode {
    #[inline]
    fn hash(&self) -> Hash48 {
        match self {
            PageNode::Leaf { hash, .. } => *hash,
            PageNode::Internal { hash, .. } => *hash,
        }
    }

    #[inline]
    fn count(&self) -> u64 {
        match self {
            PageNode::Leaf { .. } => 1,
            PageNode::Internal { count, .. } => *count,
        }
    }

    #[inline]
    fn nbytes(&self) -> u64 {
        match self {
            PageNode::Leaf { entry_len, .. } => *entry_len as u64,
            PageNode::Internal { nbytes, .. } => *nbytes,
        }
    }

    #[inline]
    fn sample_key(&self) -> &Key {
        match self {
            PageNode::Leaf { key, .. } => key,
            PageNode::Internal { sample_key, .. } => sample_key,
        }
    }
}

struct PageWorkerScratch {
    nodes: Vec<PageNode>,
}

impl PageWorkerScratch {
    fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(128),
        }
    }
}

fn deserialize_into_arena(blob: &[u8], nodes: &mut Vec<PageNode>) -> Result<u32> {
    nodes.clear();
    if blob.len() < 12 {
        return Err(EpmtError::InvalidPage("truncated header"));
    }
    let magic = u16::from_le_bytes([blob[0], blob[1]]);
    let ver = u16::from_le_bytes([blob[2], blob[3]]);
    if magic != PAGE_MAGIC || ver != PAGE_VERSION {
        return Err(EpmtError::InvalidPage("invalid magic or version"));
    }
    let root_idx = u32::from_le_bytes(blob[4..8].try_into().unwrap());
    let node_count = u32::from_le_bytes(blob[8..12].try_into().unwrap()) as usize;
    let remaining = blob.len() - 12;
    if node_count == 0
        || node_count > MAX_PAGE_NODES
        || node_count > remaining / MIN_PAGE_NODE_BYTES
    {
        return Err(EpmtError::InvalidPage("node_count exceeds blob capacity"));
    }
    nodes.reserve(node_count);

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
                let entry_len = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap());
                pos += 4;
                let mut hash = [0u8; 48];
                hash.copy_from_slice(&blob[pos..pos + 48]);
                pos += 48;
                nodes.push(PageNode::Leaf {
                    key,
                    entry_len,
                    hash,
                });
            }
            0x00 => {
                if pos + 2 + 4 + 4 + 6 + 6 + 48 > blob.len() {
                    return Err(EpmtError::InvalidPage("truncated internal node"));
                }
                let d = u16::from_le_bytes([blob[pos], blob[pos + 1]]);
                pos += 2;
                let left = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap());
                pos += 4;
                let right = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap());
                pos += 4;
                let count = unpack_u48(&blob[pos..pos + 6]);
                pos += 6;
                let nbytes = unpack_u48(&blob[pos..pos + 6]);
                pos += 6;
                let mut hash = [0u8; 48];
                hash.copy_from_slice(&blob[pos..pos + 48]);
                pos += 48;
                if d >= 288
                    || (left as usize) >= nodes.len()
                    || (right as usize) >= nodes.len()
                    || left == right
                {
                    return Err(EpmtError::InvalidPage("invalid internal node references"));
                }
                let sample_key = *nodes[left as usize].sample_key();
                nodes.push(PageNode::Internal {
                    d,
                    left,
                    right,
                    count,
                    nbytes,
                    hash,
                    sample_key,
                });
            }
            _ => return Err(EpmtError::InvalidPage("unknown node tag")),
        }
    }
    if pos != blob.len() || (root_idx as usize) >= nodes.len() {
        return Err(EpmtError::InvalidPage("trailing bytes or invalid root index"));
    }
    Ok(root_idx)
}

/// Single-pass exact-sized v3 page serializer.
/// Every full binary crit-bit trie with `L >= 1` leaves has exactly `L` 89-byte leaves and
/// `L - 1` 71-byte internal nodes (`12 + 89*L + 71*(L - 1) = 160*L - 59` bytes), so we allocate
/// once and patch the 12-byte header in place with zero intermediate buffer copy.
fn serialize_from_arena(nodes: &[PageNode], root_idx: u32) -> Result<Vec<u8>> {
    let leaves = nodes[root_idx as usize].count() as usize;
    let exact_len = leaves
        .checked_mul(160)
        .and_then(|v| v.checked_sub(59))
        .unwrap_or(12);
    let mut out = Vec::with_capacity(exact_len);
    out.extend_from_slice(&[0u8; 12]);
    let mut count = 0u32;

    fn emit(nodes: &[PageNode], idx: u32, out: &mut Vec<u8>, count: &mut u32) -> Result<u32> {
        match &nodes[idx as usize] {
            PageNode::Leaf {
                key,
                entry_len,
                hash,
            } => {
                let out_idx = *count;
                *count += 1;
                out.push(0x01);
                out.extend_from_slice(key);
                out.extend_from_slice(&entry_len.to_le_bytes());
                out.extend_from_slice(hash);
                Ok(out_idx)
            }
            PageNode::Internal {
                d,
                left,
                right,
                count: c,
                nbytes,
                hash,
                ..
            } => {
                let l_idx = emit(nodes, *left, out, count)?;
                let r_idx = emit(nodes, *right, out, count)?;
                let out_idx = *count;
                *count += 1;
                out.push(0x00);
                out.extend_from_slice(&d.to_le_bytes());
                out.extend_from_slice(&l_idx.to_le_bytes());
                out.extend_from_slice(&r_idx.to_le_bytes());
                out.extend_from_slice(&pack_u48(*c)?);
                out.extend_from_slice(&pack_u48(*nbytes)?);
                out.extend_from_slice(hash);
                Ok(out_idx)
            }
        }
    }

    let new_root = emit(nodes, root_idx, &mut out, &mut count)?;
    out[0..2].copy_from_slice(&PAGE_MAGIC.to_le_bytes());
    out[2..4].copy_from_slice(&PAGE_VERSION.to_le_bytes());
    out[4..8].copy_from_slice(&new_root.to_le_bytes());
    out[8..12].copy_from_slice(&count.to_le_bytes());
    Ok(out)
}

#[inline]
fn arena_make_node(
    nodes: &mut Vec<PageNode>,
    d: u16,
    left: u32,
    right: u32,
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<u32> {
    if d >= 288 {
        return Err(EpmtError::InvalidSplitDepth(d));
    }
    let lc = nodes[left as usize].count();
    let lb = nodes[left as usize].nbytes();
    let lh = nodes[left as usize].hash();
    let sample_key = *nodes[left as usize].sample_key();

    let rc = nodes[right as usize].count();
    let rb = nodes[right as usize].nbytes();
    let rh = nodes[right as usize].hash();

    let count = lc.checked_add(rc).ok_or(EpmtError::U48Overflow(u64::MAX))?;
    let nbytes = lb.checked_add(rb).ok_or(EpmtError::U48Overflow(u64::MAX))?;
    if count > MAX_U48 {
        return Err(EpmtError::U48Overflow(count));
    }
    if nbytes > MAX_U48 {
        return Err(EpmtError::U48Overflow(nbytes));
    }

    let mut pre = [0u8; 122];
    pre[0..2].copy_from_slice(&d.to_le_bytes());
    pre[2..8].copy_from_slice(&pack_u48(lc)?);
    pre[8..14].copy_from_slice(&pack_u48(lb)?);
    pre[14..20].copy_from_slice(&pack_u48(rc)?);
    pre[20..26].copy_from_slice(&pack_u48(rb)?);
    pre[26..74].copy_from_slice(&lh);
    pre[74..122].copy_from_slice(&rh);
    let hash = h48(TAG_NODE, &pre, meter, phase);

    let idx = nodes.len() as u32;
    nodes.push(PageNode::Internal {
        d,
        left,
        right,
        count,
        nbytes,
        hash,
        sample_key,
    });
    Ok(idx)
}

fn arena_build_sorted_leaves(
    nodes: &mut Vec<PageNode>,
    leaf_indices: &[u32],
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<u32> {
    match leaf_indices.len() {
        0 => Ok(NONE_IDX),
        1 => Ok(leaf_indices[0]),
        n => {
            let k0 = *nodes[leaf_indices[0] as usize].sample_key();
            let kn = *nodes[leaf_indices[n - 1] as usize].sample_key();
            let d = first_diff_bit(&k0, &kn).ok_or(EpmtError::DuplicateKey)?;
            let mid =
                leaf_indices.partition_point(|&li| get_bit(nodes[li as usize].sample_key(), d) == 0);
            let l = arena_build_sorted_leaves(nodes, &leaf_indices[..mid], meter, phase)?;
            let r = arena_build_sorted_leaves(nodes, &leaf_indices[mid..], meter, phase)?;
            arena_make_node(nodes, d, l, r, meter, phase)
        }
    }
}

fn arena_batch_fold(
    nodes: &mut Vec<PageNode>,
    idx: u32,
    ops: &[FoldOp],
    meter: Option<&Meter>,
    phase: Phase,
    record_undo: bool,
    inverse_out: &mut Vec<FoldOp>,
) -> Result<u32> {
    if ops.is_empty() {
        return Ok(idx);
    }

    if idx == NONE_IDX {
        let mut leaf_indices = Vec::with_capacity(ops.len());
        for op in ops {
            if !op.is_add {
                return Err(EpmtError::KeyAbsent);
            }
            if record_undo {
                inverse_out.push(FoldOp::remove(op.key));
            }
            let li = nodes.len() as u32;
            nodes.push(PageNode::Leaf {
                key: op.key,
                entry_len: op.entry_len,
                hash: op.leaf_hash,
            });
            leaf_indices.push(li);
        }
        return arena_build_sorted_leaves(nodes, &leaf_indices, meter, phase);
    }

    match nodes[idx as usize] {
        PageNode::Leaf {
            key: existing_key,
            entry_len: existing_len,
            hash: existing_hash,
        } => {
            let mut leaf_indices = Vec::with_capacity(ops.len() + 1);
            let mut inserted_existing = false;
            let mut deleted_existing = false;

            for op in ops {
                if op.key == existing_key {
                    if op.is_add {
                        return Err(EpmtError::KeyAlreadyLive);
                    }
                    deleted_existing = true;
                    if record_undo {
                        inverse_out.push(FoldOp::add(existing_key, existing_len, existing_hash));
                    }
                    continue;
                }
                if !op.is_add {
                    return Err(EpmtError::KeyAbsent);
                }
                if !inserted_existing && !deleted_existing && existing_key < op.key {
                    leaf_indices.push(idx);
                    inserted_existing = true;
                }
                if record_undo {
                    inverse_out.push(FoldOp::remove(op.key));
                }
                let li = nodes.len() as u32;
                nodes.push(PageNode::Leaf {
                    key: op.key,
                    entry_len: op.entry_len,
                    hash: op.leaf_hash,
                });
                leaf_indices.push(li);
            }
            if !inserted_existing && !deleted_existing {
                leaf_indices.push(idx);
            }
            arena_build_sorted_leaves(nodes, &leaf_indices, meter, phase)
        }
        PageNode::Internal {
            d,
            left,
            right,
            sample_key,
            ..
        } => {
            let c1 = first_diff_bit(&ops[0].key, &sample_key);
            let c2 = first_diff_bit(&ops[ops.len() - 1].key, &sample_key);
            let c3 = if ops.len() > 1 {
                first_diff_bit(&ops[0].key, &ops[ops.len() - 1].key)
            } else {
                None
            };
            let d_top = [c1, c2, c3].into_iter().flatten().min().unwrap_or(288);

            if d_top < d {
                let mid = ops.partition_point(|o| get_bit(&o.key, d_top) == 0);
                let (ops0, ops1) = ops.split_at(mid);
                let (new_l, new_r) = if get_bit(&sample_key, d_top) == 0 {
                    let l = arena_batch_fold(nodes, idx, ops0, meter, phase, record_undo, inverse_out)?;
                    let r = arena_batch_fold(nodes, NONE_IDX, ops1, meter, phase, record_undo, inverse_out)?;
                    (l, r)
                } else {
                    let l = arena_batch_fold(nodes, NONE_IDX, ops0, meter, phase, record_undo, inverse_out)?;
                    let r = arena_batch_fold(nodes, idx, ops1, meter, phase, record_undo, inverse_out)?;
                    (l, r)
                };
                if new_l == NONE_IDX {
                    return Ok(new_r);
                }
                if new_r == NONE_IDX {
                    return Ok(new_l);
                }
                return arena_make_node(nodes, d_top, new_l, new_r, meter, phase);
            }

            let mid = ops.partition_point(|o| get_bit(&o.key, d) == 0);
            let (ops0, ops1) = ops.split_at(mid);
            let new_l = arena_batch_fold(nodes, left, ops0, meter, phase, record_undo, inverse_out)?;
            let new_r = arena_batch_fold(nodes, right, ops1, meter, phase, record_undo, inverse_out)?;
            if new_l == NONE_IDX {
                return Ok(new_r);
            }
            if new_r == NONE_IDX {
                return Ok(new_l);
            }
            if new_l == left && new_r == right {
                return Ok(idx);
            }
            arena_make_node(nodes, d, new_l, new_r, meter, phase)
        }
    }
}

// ---------------------------------------------------------------------------
// TopArena (72-byte RAM-pinned nodes for top L levels)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TopArena {
    pub pin_depth: u16,
    nodes: Vec<TopNode>,
    free_list: Vec<u32>,
    root: u32,
}

impl TopArena {
    pub fn new(pin_depth: u16) -> Result<Self> {
        if !(1..=24).contains(&pin_depth) {
            return Err(EpmtError::InvalidPinDepth(pin_depth));
        }
        Ok(Self {
            pin_depth,
            nodes: Vec::new(),
            free_list: Vec::new(),
            root: NONE_IDX,
        })
    }

    pub fn live_nodes(&self) -> usize {
        self.nodes.len() - self.free_list.len()
    }

    pub fn ram_bytes(&self) -> usize {
        self.nodes.len() * std::mem::size_of::<TopNode>()
    }

    pub fn root_triple(&self) -> (Hash48, u64, u64) {
        if self.root == NONE_IDX {
            (t_empty(), 0, 0)
        } else {
            let n = &self.nodes[self.root as usize];
            (n.hash, unpack_u48(&n.count), unpack_u48(&n.bytes))
        }
    }

    pub fn get_bucket_triple(&self, bid: u32) -> Option<SubtreeTriple> {
        let mut idx = self.root;
        while idx != NONE_IDX {
            let n = self.nodes[idx as usize];
            if (n.flags & FLAG_BUCKET_LEAF) != 0 {
                if n.left == bid {
                    return Some(SubtreeTriple {
                        hash: n.hash,
                        count: unpack_u48(&n.count),
                        nbytes: unpack_u48(&n.bytes),
                    });
                }
                return None;
            }
            if bucket_bit(bid, n.split_d, self.pin_depth) == 0 {
                idx = n.left;
            } else {
                idx = n.right;
            }
        }
        None
    }

    #[inline]
    fn alloc(&mut self, node: TopNode) -> u32 {
        if let Some(idx) = self.free_list.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        }
    }

    #[inline]
    fn free(&mut self, idx: u32) {
        self.free_list.push(idx);
    }

    #[inline]
    fn sample_bucket(&self, mut idx: u32) -> u32 {
        loop {
            let n = &self.nodes[idx as usize];
            if (n.flags & FLAG_BUCKET_LEAF) != 0 {
                return n.left;
            }
            idx = n.left;
        }
    }

    fn make_bucket_leaf(&mut self, bid: u32, t: SubtreeTriple) -> Result<u32> {
        Ok(self.alloc(TopNode {
            hash: t.hash,
            left: bid,
            right: 0,
            count: pack_u48(t.count)?,
            bytes: pack_u48(t.nbytes)?,
            split_d: self.pin_depth,
            flags: FLAG_BUCKET_LEAF,
        }))
    }

    #[inline]
    fn alloc_dirty_internal(
        &mut self,
        d: u16,
        left_idx: u32,
        right_idx: u32,
        dirty_by_depth: &mut [Vec<u32>],
    ) -> u32 {
        let idx = self.alloc(TopNode {
            hash: [0u8; 48],
            left: left_idx,
            right: right_idx,
            count: [0u8; 6],
            bytes: [0u8; 6],
            split_d: d,
            flags: 0,
        });
        dirty_by_depth[d as usize].push(idx);
        idx
    }

    fn build_from_sorted_buckets(
        &mut self,
        items: &[(u32, SubtreeTriple)],
        dirty_by_depth: &mut [Vec<u32>],
    ) -> Result<u32> {
        match items.len() {
            0 => Ok(NONE_IDX),
            1 => self.make_bucket_leaf(items[0].0, items[0].1),
            n => {
                let d = diff_bucket(items[0].0, items[n - 1].0, self.pin_depth)
                    .ok_or(EpmtError::DuplicateKey)?;
                let mid = items.partition_point(|(bid, _)| bucket_bit(*bid, d, self.pin_depth) == 0);
                let l = self.build_from_sorted_buckets(&items[..mid], dirty_by_depth)?;
                let r = self.build_from_sorted_buckets(&items[mid..], dirty_by_depth)?;
                Ok(self.alloc_dirty_internal(d, l, r, dirty_by_depth))
            }
        }
    }

    /// Applies sorted bucket updates and hashes every dirty `TopArena` internal node bottom-up
    /// (`d = pin_depth - 1` down to `0`) in parallel 4-way SIMD batches (`h48_4way`).
    /// Scales `L = 18 / 20 / 21` across all CPU cores with exact hash and meter parity.
    pub fn apply_bucket_updates(
        &mut self,
        updates: &[(u32, Option<SubtreeTriple>)],
        meter: Option<&Meter>,
        phase: Phase,
    ) -> Result<(Hash48, u64, u64)> {
        if updates.is_empty() {
            return Ok(self.root_triple());
        }
        let mut dirty_by_depth: Vec<Vec<u32>> = vec![Vec::new(); self.pin_depth as usize];
        self.root = self.fold_node(self.root, updates, &mut dirty_by_depth)?;
        self.rehash_dirty_layers(&dirty_by_depth, meter, phase)?;
        Ok(self.root_triple())
    }

    fn rehash_dirty_layers(
        &mut self,
        dirty_by_depth: &[Vec<u32>],
        meter: Option<&Meter>,
        phase: Phase,
    ) -> Result<()> {
        for layer in dirty_by_depth.iter().rev() {
            if layer.is_empty() {
                continue;
            }
            let nodes_ref: &[TopNode] = &self.nodes;
            let eval_chunk = |chunk: &[u32]| -> Result<Vec<(u32, Hash48, [u8; 6], [u8; 6])>> {
                let len = chunk.len();
                let mut pre = [[0u8; 122]; 4];
                let mut counts = [[0u8; 6]; 4];
                let mut bytes = [[0u8; 6]; 4];
                for (k, &idx) in chunk.iter().enumerate() {
                    let node = nodes_ref[idx as usize];
                    let ln = nodes_ref[node.left as usize];
                    let rn = nodes_ref[node.right as usize];
                    let c_l = unpack_u48(&ln.count);
                    let b_l = unpack_u48(&ln.bytes);
                    let c_r = unpack_u48(&rn.count);
                    let b_r = unpack_u48(&rn.bytes);
                    let count = c_l.checked_add(c_r).ok_or(EpmtError::U48Overflow(u64::MAX))?;
                    let nbytes = b_l.checked_add(b_r).ok_or(EpmtError::U48Overflow(u64::MAX))?;
                    counts[k] = pack_u48(count)?;
                    bytes[k] = pack_u48(nbytes)?;
                    pre[k][0..2].copy_from_slice(&node.split_d.to_le_bytes());
                    pre[k][2..8].copy_from_slice(&ln.count);
                    pre[k][8..14].copy_from_slice(&ln.bytes);
                    pre[k][14..20].copy_from_slice(&rn.count);
                    pre[k][20..26].copy_from_slice(&rn.bytes);
                    pre[k][26..74].copy_from_slice(&ln.hash);
                    pre[k][74..122].copy_from_slice(&rn.hash);
                }
                let hashes = if len == 4 {
                    h48_4way(
                        TAG_NODE,
                        [&pre[0], &pre[1], &pre[2], &pre[3]],
                        meter,
                        phase,
                    )
                } else {
                    let mut slices = [b"" as &[u8]; 4];
                    let mut out_h = [[0u8; 48]; 4];
                    for k in 0..len {
                        slices[k] = &pre[k];
                    }
                    h48_many_into(TAG_NODE, &slices[..len], &mut out_h[..len], meter, phase);
                    out_h
                };
                let mut out = Vec::with_capacity(len);
                for k in 0..len {
                    out.push((chunk[k], hashes[k], counts[k], bytes[k]));
                }
                Ok(out)
            };

            let computed: Vec<(u32, Hash48, [u8; 6], [u8; 6])> = if layer.len() >= 128 {
                layer
                    .par_chunks(4)
                    .map(eval_chunk)
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .collect()
            } else {
                let mut out = Vec::with_capacity(layer.len());
                for chunk in layer.chunks(4) {
                    out.extend(eval_chunk(chunk)?);
                }
                out
            };

            for (idx, hash, count, bytes) in computed {
                let slot = &mut self.nodes[idx as usize];
                slot.hash = hash;
                slot.count = count;
                slot.bytes = bytes;
            }
        }
        Ok(())
    }

    fn fold_node(
        &mut self,
        idx: u32,
        updates: &[(u32, Option<SubtreeTriple>)],
        dirty_by_depth: &mut [Vec<u32>],
    ) -> Result<u32> {
        if updates.is_empty() {
            return Ok(idx);
        }

        if idx == NONE_IDX {
            let live: Vec<(u32, SubtreeTriple)> = updates
                .iter()
                .filter_map(|(bid, opt)| opt.map(|t| (*bid, t)))
                .collect();
            return self.build_from_sorted_buckets(&live, dirty_by_depth);
        }

        let cur = self.nodes[idx as usize];
        if (cur.flags & FLAG_BUCKET_LEAF) != 0 {
            let existing_bid = cur.left;
            let existing_triple = SubtreeTriple {
                hash: cur.hash,
                count: unpack_u48(&cur.count),
                nbytes: unpack_u48(&cur.bytes),
            };
            let mut merged: Vec<(u32, SubtreeTriple)> = Vec::with_capacity(updates.len() + 1);
            let mut handled_existing = false;
            for &(bid, opt) in updates {
                if !handled_existing && existing_bid < bid {
                    merged.push((existing_bid, existing_triple));
                    handled_existing = true;
                }
                if bid == existing_bid {
                    handled_existing = true;
                    if let Some(t) = opt {
                        merged.push((bid, t));
                    }
                } else if let Some(t) = opt {
                    merged.push((bid, t));
                }
            }
            if !handled_existing {
                merged.push((existing_bid, existing_triple));
            }

            if merged.is_empty() {
                self.free(idx);
                return Ok(NONE_IDX);
            }
            if merged.len() == 1 {
                let (bid, t) = merged[0];
                self.nodes[idx as usize] = TopNode {
                    hash: t.hash,
                    left: bid,
                    right: 0,
                    count: pack_u48(t.count)?,
                    bytes: pack_u48(t.nbytes)?,
                    split_d: self.pin_depth,
                    flags: FLAG_BUCKET_LEAF,
                };
                return Ok(idx);
            }
            self.free(idx);
            return self.build_from_sorted_buckets(&merged, dirty_by_depth);
        }

        let sample = self.sample_bucket(idx);
        let c1 = diff_bucket(updates[0].0, sample, self.pin_depth);
        let c2 = diff_bucket(updates[updates.len() - 1].0, sample, self.pin_depth);
        let c3 = if updates.len() > 1 {
            diff_bucket(updates[0].0, updates[updates.len() - 1].0, self.pin_depth)
        } else {
            None
        };
        let d_top = [c1, c2, c3]
            .into_iter()
            .flatten()
            .min()
            .unwrap_or(self.pin_depth);

        if d_top < cur.split_d {
            let mid = updates.partition_point(|(bid, _)| bucket_bit(*bid, d_top, self.pin_depth) == 0);
            let (u0, u1) = updates.split_at(mid);
            let (new_l, new_r) = if bucket_bit(sample, d_top, self.pin_depth) == 0 {
                (
                    self.fold_node(idx, u0, dirty_by_depth)?,
                    self.fold_node(NONE_IDX, u1, dirty_by_depth)?,
                )
            } else {
                (
                    self.fold_node(NONE_IDX, u0, dirty_by_depth)?,
                    self.fold_node(idx, u1, dirty_by_depth)?,
                )
            };
            if new_l == NONE_IDX {
                return Ok(new_r);
            }
            if new_r == NONE_IDX {
                return Ok(new_l);
            }
            return Ok(self.alloc_dirty_internal(d_top, new_l, new_r, dirty_by_depth));
        }

        let d = cur.split_d;
        let mid = updates.partition_point(|(bid, _)| bucket_bit(*bid, d, self.pin_depth) == 0);
        let (u0, u1) = updates.split_at(mid);
        let new_l = self.fold_node(cur.left, u0, dirty_by_depth)?;
        let new_r = self.fold_node(cur.right, u1, dirty_by_depth)?;
        if new_l == NONE_IDX {
            self.free(idx);
            return Ok(new_r);
        }
        if new_r == NONE_IDX {
            self.free(idx);
            return Ok(new_l);
        }
        let slot = &mut self.nodes[idx as usize];
        slot.left = new_l;
        slot.right = new_r;
        slot.split_d = d;
        slot.flags = 0;
        dirty_by_depth[d as usize].push(idx);
        Ok(idx)
    }
}

/// Incremental Hybrid PMT v0.6 (Spec v2.2):
///   - Top-pinned 72-byte `TopArena` (d < pin_depth)
///   - Zero-`Arc`, zero-leaf-hash flat `PageArena` folding with 89 B v3 page leaves
///   - Zero-hash TopArena root-triple check on every loaded page
///   - Pre-commit aggregate U48 validation before RocksDB WriteBatch commit
///   - O(changes) inverse-operation undo journal (8 epochs by default)
pub struct HybridPmt<S: SubtreeStore> {
    pub top: TopArena,
    pub store: S,
    pub max_undo_epochs: u64,
    last_folded_epoch: Option<u64>,
    /// Undo records kept behind the newest fold, when an engine needs more than
    /// `max_undo_epochs` (see `HybridEpmtEngine`); `None` keeps `max_undo_epochs`.
    undo_retention_epochs: Option<u64>,
    /// Page I/O of the latest committed epoch fold (`batch_fold_epoch` or an engine's fold).
    pub last_fold_io: FoldIo,
}

impl<S: SubtreeStore> HybridPmt<S> {
    pub fn new(pin_depth: u16, store: S) -> Result<Self> {
        Ok(Self {
            top: TopArena::new(pin_depth)?,
            store,
            max_undo_epochs: DEFAULT_MAX_UNDO_EPOCHS,
            last_folded_epoch: None,
            undo_retention_epochs: None,
            last_fold_io: FoldIo::default(),
        })
    }

    pub fn from_map(
        utxos: &BTreeMap<Key, Vec<u8>>,
        pin_depth: u16,
        store: S,
        meter: Option<&Meter>,
        phase: Phase,
    ) -> Result<Self> {
        let mut hyb = Self::new(pin_depth, store)?;
        for e in utxos.values() {
            kaspa_epmt_verify::validate_entry(e)?;
        }
        if utxos.is_empty() {
            hyb.last_folded_epoch = Some(0);
            return Ok(hyb);
        }
        let entries: Vec<(Key, &[u8])> = utxos.iter().map(|(k, e)| (*k, e.as_slice())).collect();
        let ops: Result<Vec<FoldOp>> = entries
            .par_chunks(64)
            .map(|chunk| {
                let hashes = compute_leaf_hashes_batch(chunk, meter, phase)?;
                Ok(chunk
                    .iter()
                    .zip(hashes)
                    .map(|((k, e), lh)| FoldOp::add(*k, e.len() as u32, lh))
                    .collect::<Vec<_>>())
            })
            .collect::<Result<Vec<_>>>()
            .map(|vecs| vecs.into_iter().flatten().collect());
        hyb.batch_fold_epoch(0, &ops?, meter, phase, false)?;
        hyb.last_folded_epoch = Some(0);
        Ok(hyb)
    }

    /// Cold-restart recovery: streams persisted v3 pages in 1,024-page chunks and rebuilds
    /// `TopArena` in parallel without leaf re-hashing. Always validates `bucket_id < (1 << pin_depth)`.
    /// When `scrub_integrity` is `true`, also cryptographically scrubs every internal hash,
    /// split depth >= `pin_depth`, leaf prefix == `bucket_id`, and rejects dead/DAG-shared page nodes.
    /// When `expected_base_id` is `Some`, verifies the rebuilt root triple's `base_id` against it
    /// so stale but internally valid pages are rejected.
    /// Builds a `HybridPmt<S>` directly from an arbitrary unsorted iterator of `(Key, E)` without
    /// materializing a global `BTreeMap<Key, Vec<u8>>`.
    ///
    /// Hashes incoming entries in parallel 4-way SIMD chunks, buckets them by `top_bits(key, pin_depth)`,
    /// builds v3 pages in parallel, and commits them via `commit_epoch_batch_owned`. Eliminates the
    /// double-memory spike during `kaspad --epmt-shadow` initialization on large UTXO sets.
    pub fn from_unsorted_iter<E, I>(
        items: I,
        pin_depth: u16,
        store: S,
        meter: Option<&Meter>,
        phase: Phase,
    ) -> Result<Self>
    where
        E: AsRef<[u8]> + Sync,
        I: IntoIterator<Item = (Key, E)>,
    {
        let mut hyb = Self::new(pin_depth, store)?;
        const HASH_BATCH: usize = 4096;

        let mut buckets: HashMap<u32, Vec<(Key, u32, Hash48)>> = HashMap::new();
        let mut batch: Vec<(Key, E)> = Vec::with_capacity(HASH_BATCH);

        let flush_hash_batch = |batch: &mut Vec<(Key, E)>,
                                buckets: &mut HashMap<u32, Vec<(Key, u32, Hash48)>>|
         -> Result<()> {
            if batch.is_empty() {
                return Ok(());
            }
            let hashed: Result<Vec<(Key, u32, Hash48)>> = batch
                .par_chunks(64)
                .map(|chunk| {
                    let mut pairs = [([0u8; 36], b"" as &[u8]); 64];
                    let mut hashes = [[0u8; 48]; 64];
                    let len = chunk.len();
                    for (slot, (k, e)) in pairs[..len].iter_mut().zip(chunk.iter()) {
                        kaspa_epmt_verify::validate_entry(e.as_ref())?;
                        *slot = (*k, e.as_ref());
                    }
                    crate::hash::compute_leaf_hashes_into(
                        &pairs[..len],
                        &mut hashes[..len],
                        meter,
                        phase,
                    )?;
                    let mut out = Vec::with_capacity(len);
                    for ((k, e), lh) in chunk.iter().zip(hashes[..len].iter()) {
                        let elen = u32::try_from(e.as_ref().len())
                            .map_err(|_| EpmtError::EntryTooLarge(e.as_ref().len()))?;
                        out.push((*k, elen, *lh));
                    }
                    Ok(out)
                })
                .collect::<Result<Vec<_>>>()
                .map(|vecs| vecs.into_iter().flatten().collect());
            for (k, elen, lh) in hashed? {
                let bid = top_bits(&k, pin_depth);
                buckets.entry(bid).or_default().push((k, elen, lh));
            }
            batch.clear();
            Ok(())
        };

        for item in items {
            batch.push(item);
            if batch.len() >= HASH_BATCH {
                flush_hash_batch(&mut batch, &mut buckets)?;
            }
        }
        flush_hash_batch(&mut batch, &mut buckets)?;

        if buckets.is_empty() {
            hyb.last_folded_epoch = Some(0);
            return Ok(hyb);
        }

        let mut bucket_vec: Vec<(u32, Vec<(Key, u32, Hash48)>)> = buckets.into_iter().collect();
        bucket_vec.sort_unstable_by_key(|(bid, _)| *bid);

        let built: Result<Vec<(PageWrite, (u32, Option<SubtreeTriple>))>> = bucket_vec
            .into_par_iter()
            .map(|(bid, mut leaves)| {
                leaves.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                let mut scratch = PageWorkerScratch::new();
                scratch.nodes.reserve(leaves.len() * 2);
                let mut leaf_indices = Vec::with_capacity(leaves.len());
                let mut prev_k: Option<Key> = None;
                for &(key, entry_len, hash) in &leaves {
                    if let Some(pk) = prev_k {
                        if key == pk {
                            return Err(EpmtError::DuplicateKey);
                        }
                    }
                    prev_k = Some(key);
                    let idx = scratch.nodes.len() as u32;
                    scratch.nodes.push(PageNode::Leaf {
                        key,
                        entry_len,
                        hash,
                    });
                    leaf_indices.push(idx);
                }
                let root_idx =
                    arena_build_sorted_leaves(&mut scratch.nodes, &leaf_indices, meter, phase)?;
                let rn = &scratch.nodes[root_idx as usize];
                let triple = SubtreeTriple {
                    hash: rn.hash(),
                    count: rn.count(),
                    nbytes: rn.nbytes(),
                };
                let blob = serialize_from_arena(&scratch.nodes, root_idx)?;
                Ok((
                    PageWrite {
                        bucket_id: bid,
                        new_blob: Some(blob),
                        old_len: None,
                    },
                    (bid, Some(triple)),
                ))
            })
            .collect();
        let built = built?;

        let mut writes = Vec::with_capacity(built.len());
        let mut top_updates = Vec::with_capacity(built.len());
        let mut total_count = 0u64;
        let mut total_bytes = 0u64;
        for (pw, (bid, opt_t)) in built {
            if let Some(t) = opt_t {
                total_count = total_count
                    .checked_add(t.count)
                    .ok_or(EpmtError::U48Overflow(u64::MAX))?;
                total_bytes = total_bytes
                    .checked_add(t.nbytes)
                    .ok_or(EpmtError::U48Overflow(u64::MAX))?;
            }
            writes.push(pw);
            top_updates.push((bid, opt_t));
        }
        if total_count > MAX_U48 {
            return Err(EpmtError::U48Overflow(total_count));
        }
        if total_bytes > MAX_U48 {
            return Err(EpmtError::U48Overflow(total_bytes));
        }

        hyb.store.bulk_load_pages(writes)?;
        hyb.top.apply_bucket_updates(&top_updates, meter, phase)?;
        hyb.last_folded_epoch = Some(0);
        Ok(hyb)
    }

    /// Cold-restart recovery: rejects stores with an incomplete chunked-commit marker
    /// (`EpmtError::IncompleteEpochCommit`), streams persisted v3 pages in 1,024-page chunks,
    /// and rebuilds `TopArena` in parallel without leaf re-hashing.
    pub fn reopen_from_store(
        pin_depth: u16,
        store: S,
        scrub_integrity: bool,
        expected_base_id: Option<&Hash48>,
    ) -> Result<Self> {
        if let Some(epoch_id) = store.fold_commit_in_progress()? {
            return Err(EpmtError::IncompleteEpochCommit { epoch_id });
        }
        let mut hyb = Self::new(pin_depth, store)?;
        let max_bucket = 1u32 << pin_depth;
        let mut updates: Vec<(u32, Option<SubtreeTriple>)> =
            Vec::with_capacity(hyb.store.page_count());

        hyb.store.for_each_page_chunk(1024, &mut |chunk| {
            let chunk_updates: Result<Vec<(u32, Option<SubtreeTriple>)>> = chunk
                .par_iter()
                .map_init(PageWorkerScratch::new, |scratch, (bid, blob)| {
                    if *bid >= max_bucket {
                        return Err(EpmtError::InvalidPage("bucket_id out of range for pin_depth"));
                    }
                    let triple = if scrub_integrity {
                        let (hash, count, nbytes) =
                            verify_page_integrity_in_bucket(blob, pin_depth, *bid)?;
                        SubtreeTriple {
                            hash,
                            count,
                            nbytes,
                        }
                    } else {
                        let r = deserialize_into_arena(blob, &mut scratch.nodes)?;
                        let rn = &scratch.nodes[r as usize];
                        if top_bits(rn.sample_key(), pin_depth) != *bid {
                            return Err(EpmtError::InvalidPage(
                                "page root sample_key disagrees with bucket_id",
                            ));
                        }
                        SubtreeTriple {
                            hash: rn.hash(),
                            count: rn.count(),
                            nbytes: rn.nbytes(),
                        }
                    };
                    Ok((*bid, Some(triple)))
                })
                .collect();
            updates.extend(chunk_updates?);
            Ok(())
        })?;

        if !updates.is_empty() {
            updates.sort_unstable_by_key(|(bid, _)| *bid);
            hyb.top.apply_bucket_updates(&updates, None, Phase::Unmetered)?;
        }

        if let Some(expected) = expected_base_id {
            let (h, c, b) = hyb.root_triple();
            let actual = compute_base_id_from_triple(&h, c, b, None, Phase::Unmetered)?;
            if &actual != expected {
                return Err(EpmtError::BaseIdMismatch {
                    expected: *expected,
                    actual,
                });
            }
        }

        hyb.last_folded_epoch = hyb.store.undo_epoch_ids()?.into_iter().max();
        Ok(hyb)
    }

    /// Builds a single bucket's serialized v3 page blob + `SubtreeTriple` from strictly sorted
    /// `(key, entry_len, leaf_hash)` items all belonging to `bucket_id` (used by streaming IBD).
    pub fn build_single_bucket_page(
        leaves: &[(Key, u32, Hash48)],
        pin_depth: u16,
        bucket_id: u32,
    ) -> Result<(Vec<u8>, SubtreeTriple)> {
        if !(1..=24).contains(&pin_depth) {
            return Err(EpmtError::InvalidPinDepth(pin_depth));
        }
        if leaves.is_empty() {
            return Err(EpmtError::InvalidPage("cannot build empty bucket page"));
        }
        let mut scratch = PageWorkerScratch::new();
        scratch.nodes.reserve(leaves.len() * 2);
        let mut leaf_indices = Vec::with_capacity(leaves.len());
        let mut prev_k: Option<Key> = None;
        for &(key, entry_len, hash) in leaves {
            if top_bits(&key, pin_depth) != bucket_id {
                return Err(EpmtError::InvalidPage(
                    "leaf key does not belong to target bucket",
                ));
            }
            if let Some(pk) = prev_k {
                if key <= pk {
                    return Err(EpmtError::DuplicateKey);
                }
            }
            prev_k = Some(key);
            let idx = scratch.nodes.len() as u32;
            scratch.nodes.push(PageNode::Leaf {
                key,
                entry_len,
                hash,
            });
            leaf_indices.push(idx);
        }
        let root_idx =
            arena_build_sorted_leaves(&mut scratch.nodes, &leaf_indices, None, Phase::Unmetered)?;
        let rn = &scratch.nodes[root_idx as usize];
        let triple = SubtreeTriple {
            hash: rn.hash(),
            count: rn.count(),
            nbytes: rn.nbytes(),
        };
        let blob = serialize_from_arena(&scratch.nodes, root_idx)?;
        Ok((blob, triple))
    }

    pub fn root_triple(&self) -> (Hash48, u64, u64) {
        self.top.root_triple()
    }

    fn undo_retention(&self) -> u64 {
        self.undo_retention_epochs.unwrap_or(self.max_undo_epochs)
    }

    /// `true` when `key` is a leaf of the committed tree (one page read).
    pub fn contains_key(&self, key: &Key) -> Result<bool> {
        let Some(page) = self
            .store
            .get_page_pinned(top_bits(key, self.top.pin_depth))?
        else {
            return Ok(false);
        };
        let mut nodes = Vec::new();
        let mut idx = deserialize_into_arena(page.as_ref(), &mut nodes)?;
        loop {
            match nodes[idx as usize] {
                PageNode::Leaf { key: k, .. } => return Ok(&k == key),
                PageNode::Internal { d, left, right, .. } => {
                    idx = if get_bit(key, d) == 0 { left } else { right };
                }
            }
        }
    }

    /// The lowest epoch `t` whose opening block's post-state the pages can be stepped back to,
    /// for a store whose anchor block lies in epoch `anchor_epoch`. The pages hold the result of
    /// fold `anchor_epoch + 1`, and fold `m` produces the post-state of the opening block of
    /// epoch `m - 1`, so reaching epoch `t` needs undo records `t + 2 ..= anchor_epoch + 1`.
    /// Errors if the journal holds a record above `anchor_epoch + 1`, which no anchor written
    /// with its commit can leave.
    pub fn resume_floor(&self, anchor_epoch: u64) -> Result<u64> {
        let ids: std::collections::BTreeSet<u64> =
            self.store.undo_epoch_ids()?.into_iter().collect();
        if ids
            .last()
            .is_some_and(|&m| m > anchor_epoch.saturating_add(1))
        {
            return Err(EpmtError::InvalidUndo(
                "undo record above the anchor's epoch",
            ));
        }
        let mut t = anchor_epoch;
        while t > 0 && ids.contains(&(t + 1)) {
            t -= 1;
        }
        Ok(t)
    }

    pub fn batch_fold_epoch(
        &mut self,
        epoch_id: u64,
        ops: &[FoldOp],
        meter: Option<&Meter>,
        phase: Phase,
        record_undo: bool,
    ) -> Result<(Hash48, u64, u64)> {
        self.fold_epoch_with(epoch_id, ops, meter, phase, record_undo, AnchorWrite::Keep, None)
    }

    /// `batch_fold_epoch` that also commits the anchor change `anchor` and the deletion of undo
    /// record `delete_undo` in the same atomic final write as the epoch's pages.
    #[allow(clippy::too_many_arguments)]
    fn fold_epoch_with(
        &mut self,
        epoch_id: u64,
        ops: &[FoldOp],
        meter: Option<&Meter>,
        phase: Phase,
        record_undo: bool,
        anchor: AnchorWrite<'_>,
        delete_undo: Option<u64>,
    ) -> Result<(Hash48, u64, u64)> {
        if ops.is_empty() {
            return self.commit_empty_fold(epoch_id, record_undo, anchor, delete_undo);
        }
        let mut acc = FoldAccum::default();
        if record_undo {
            acc.inverse_ops.reserve(ops.len());
        }
        self.fold_pages_into(ops, meter, phase, record_undo, &mut acc)?;
        self.finish_fold(epoch_id, acc, meter, phase, record_undo, anchor, delete_undo)
    }

    /// A fold with no net change: commits only the (empty) undo record and the extras.
    fn commit_empty_fold(
        &mut self,
        epoch_id: u64,
        record_undo: bool,
        anchor: AnchorWrite<'_>,
        delete_undo: Option<u64>,
    ) -> Result<(Hash48, u64, u64)> {
        let triple = self.top.root_triple();
        if record_undo || delete_undo.is_some() || !matches!(anchor, AnchorWrite::Keep) {
            let undo = record_undo.then(|| EpochUndoEntry {
                epoch_id,
                inverse_ops: Vec::new(),
            });
            let prune_before = if record_undo {
                epoch_id.checked_sub(self.undo_retention())
            } else {
                None
            };
            let extras = self.commit_extras(&triple, anchor, delete_undo)?;
            self.store
                .commit_epoch_batch_with_extras(Vec::new(), undo.as_ref(), prune_before, &extras)?;
        }
        self.last_fold_io = FoldIo {
            pages_after: self.store.page_count() as u64,
            ..FoldIo::default()
        };
        if record_undo || self.last_folded_epoch.map_or(true, |cur| epoch_id > cur) {
            self.last_folded_epoch = Some(epoch_id);
        }
        Ok(triple)
    }

    /// The extra records of a commit that leaves root `triple` in the store.
    fn commit_extras(
        &self,
        triple: &(Hash48, u64, u64),
        anchor: AnchorWrite<'_>,
        delete_undo: Option<u64>,
    ) -> Result<CommitExtras> {
        let mut extras = CommitExtras {
            meta: Vec::new(),
            delete_undo,
        };
        match anchor {
            AnchorWrite::Keep => {}
            AnchorWrite::Put(a) => {
                let base_id = compute_base_id_from_triple(
                    &triple.0,
                    triple.1,
                    triple.2,
                    None,
                    Phase::Unmetered,
                )?;
                let rec = PersistedAnchor {
                    block_hash: a.base_block_hash,
                    blue_score: a.base_blue_score,
                    base_id,
                    pin_depth: self.top.pin_depth,
                    params_digest: a.params_digest,
                }
                .encode();
                extras.meta.push((a.key.clone(), Some(rec.to_vec())));
            }
            AnchorWrite::Delete(key) => extras.meta.push((key.to_vec(), None)),
        }
        Ok(extras)
    }

    /// Folds `ops` (sorted by key) into their pages without writing anything: the new page blobs,
    /// TopArena updates and inverse ops are appended to `acc` for `finish_fold`. Successive calls
    /// must cover disjoint, ascending sets of pages.
    fn fold_pages_into(
        &self,
        ops: &[FoldOp],
        meter: Option<&Meter>,
        phase: Phase,
        record_undo: bool,
        acc: &mut FoldAccum,
    ) -> Result<()> {
        let pin_depth = self.top.pin_depth;
        let mut groups: Vec<(u32, &[FoldOp])> = Vec::new();
        let mut i = 0;
        while i < ops.len() {
            let bid = top_bits(&ops[i].key, pin_depth);
            let mut j = i + 1;
            while j < ops.len() && top_bits(&ops[j].key, pin_depth) == bid {
                j += 1;
            }
            groups.push((bid, &ops[i..j]));
            i = j;
        }

        // Step 1: Collect expected TopArena triples (zero-hash integrity check)
        let expected_triples: Vec<Option<SubtreeTriple>> = groups
            .iter()
            .map(|&(bid, _)| self.top.get_bucket_triple(bid))
            .collect();
        let store_ref = &self.store;

        // Step 2: Parallel pinned page read + zero-Arc flat PageArena fold + root-triple check.
        // Each worker pins, deserializes, and immediately drops its page slice, parallelizing
        // RocksDB reads across cores and eliminating the ~1.5 GiB all-pages-pinned RSS spike.
        let folded: Result<Vec<(PageWrite, Option<SubtreeTriple>, Vec<FoldOp>)>> = groups
            .par_iter()
            .zip(expected_triples.par_iter())
            .map_init(PageWorkerScratch::new, |scratch, ((bid, b_ops), exp_triple)| {
                let opt_blob = store_ref.get_page_pinned(*bid)?;
                let old_len = opt_blob.as_ref().map(|b| b.as_ref().len());
                let root_idx = match (opt_blob, exp_triple) {
                    (Some(blob), Some(exp)) => {
                        let r = deserialize_into_arena(blob.as_ref(), &mut scratch.nodes)?;
                        drop(blob); // release RocksDB block-cache pin immediately
                        let rn = &scratch.nodes[r as usize];
                        if rn.hash() != exp.hash
                            || rn.count() != exp.count
                            || rn.nbytes() != exp.nbytes
                        {
                            return Err(EpmtError::PageIntegrityMismatch { bucket_id: *bid });
                        }
                        r
                    }
                    (None, None) => {
                        scratch.nodes.clear();
                        NONE_IDX
                    }
                    _ => return Err(EpmtError::PageIntegrityMismatch { bucket_id: *bid }),
                };

                let mut local_inv = if record_undo {
                    Vec::with_capacity(b_ops.len())
                } else {
                    Vec::new()
                };
                let next_root = arena_batch_fold(
                    &mut scratch.nodes,
                    root_idx,
                    b_ops,
                    meter,
                    phase,
                    record_undo,
                    &mut local_inv,
                )?;

                if next_root == NONE_IDX {
                    Ok((
                        PageWrite {
                            bucket_id: *bid,
                            new_blob: None,
                            old_len,
                        },
                        None,
                        local_inv,
                    ))
                } else {
                    let n = &scratch.nodes[next_root as usize];
                    let triple = SubtreeTriple {
                        hash: n.hash(),
                        count: n.count(),
                        nbytes: n.nbytes(),
                    };
                    let blob = serialize_from_arena(&scratch.nodes, next_root)?;
                    Ok((
                        PageWrite {
                            bucket_id: *bid,
                            new_blob: Some(blob),
                            old_len,
                        },
                        Some(triple),
                        local_inv,
                    ))
                }
            })
            .collect();
        let folded = folded?;

        acc.writes.reserve(folded.len());
        acc.top_updates.reserve(folded.len());
        acc.old_triples.reserve(folded.len());
        for ((pw, triple_opt, mut local_inv), exp_old) in
            folded.into_iter().zip(expected_triples.into_iter())
        {
            acc.old_triples.push((pw.bucket_id, exp_old));
            acc.top_updates.push((pw.bucket_id, triple_opt));
            acc.writes.push(pw);
            if record_undo {
                acc.inverse_ops.append(&mut local_inv);
            }
        }
        Ok(())
    }

    /// Validates, applies and commits the pages gathered in `acc` as epoch `epoch_id`.
    #[allow(clippy::too_many_arguments)]
    fn finish_fold(
        &mut self,
        epoch_id: u64,
        acc: FoldAccum,
        meter: Option<&Meter>,
        phase: Phase,
        record_undo: bool,
        anchor: AnchorWrite<'_>,
        delete_undo: Option<u64>,
    ) -> Result<(Hash48, u64, u64)> {
        let FoldAccum {
            writes,
            top_updates,
            old_triples,
            inverse_ops,
        } = acc;

        // Step 3: Pre-validate global u48 aggregate bounds BEFORE writing RocksDB so
        // TopArena::apply_bucket_updates cannot fail.
        let (_, cur_total_count, cur_total_bytes) = self.top.root_triple();
        let mut next_total_count = cur_total_count;
        let mut next_total_bytes = cur_total_bytes;
        for ((_, exp_old), (_, triple_opt)) in old_triples.iter().zip(top_updates.iter()) {
            if let Some(old) = exp_old {
                next_total_count = next_total_count.saturating_sub(old.count);
                next_total_bytes = next_total_bytes.saturating_sub(old.nbytes);
            }
            if let Some(new_t) = triple_opt {
                next_total_count = next_total_count
                    .checked_add(new_t.count)
                    .ok_or(EpmtError::U48Overflow(u64::MAX))?;
                next_total_bytes = next_total_bytes
                    .checked_add(new_t.nbytes)
                    .ok_or(EpmtError::U48Overflow(u64::MAX))?;
            }
        }
        if next_total_count > MAX_U48 {
            return Err(EpmtError::U48Overflow(next_total_count));
        }
        if next_total_bytes > MAX_U48 {
            return Err(EpmtError::U48Overflow(next_total_bytes));
        }

        let undo_entry = if record_undo {
            Some(EpochUndoEntry {
                epoch_id,
                inverse_ops,
            })
        } else {
            None
        };
        let prune_before = if record_undo {
            epoch_id.checked_sub(self.undo_retention())
        } else {
            None
        };

        // Step 4: Incremental update of RAM-pinned 72-byte TopArena, before the commit so the
        // anchor written with the pages carries the base_id they produce.
        let triple = self.top.apply_bucket_updates(&top_updates, meter, phase)?;

        let mut io = FoldIo::from_writes(&writes, undo_entry.as_ref());

        // Step 5: Owning commit (chunked 16 MiB WriteBatches on RocksDB + inverse-op undo record
        // + extras in the final batch). On failure the TopArena goes back to the committed base.
        let committed = match self.commit_extras(&triple, anchor, delete_undo) {
            Ok(extras) => self.store.commit_epoch_batch_with_extras(
                writes,
                undo_entry.as_ref(),
                prune_before,
                &extras,
            ),
            Err(e) => Err(e),
        };
        if let Err(e) = committed {
            let _ = self
                .top
                .apply_bucket_updates(&old_triples, None, Phase::Unmetered);
            return Err(e);
        }
        io.pages_after = self.store.page_count() as u64;
        self.last_fold_io = io;
        if record_undo || self.last_folded_epoch.map_or(true, |cur| epoch_id > cur) {
            self.last_folded_epoch = Some(epoch_id);
        }
        Ok(triple)
    }

    /// Folds a disk-spilled epoch delta log without loading it whole: the file is streamed into
    /// `key[0]` bucket files, then each page-aligned group of buckets is netted and its pages
    /// folded in turn, and everything commits once. Fold-time memory follows the largest group
    /// instead of the whole log. Pages, TopArena, undo record and hash counts equal
    /// `batch_fold_epoch` over `net_delta_log` of the same events. Returns the new root triple
    /// and the number of cancelled add-then-remove pairs.
    fn fold_epoch_from_spill(
        &mut self,
        epoch_id: u64,
        spill_path: &Path,
        meter: Option<&Meter>,
        phase: Phase,
        anchor: AnchorWrite<'_>,
    ) -> Result<((Hash48, u64, u64), u64)> {
        let part = SpillPartition::build(spill_path)?;
        // A page is the top `pin_depth` key bits, so every page lies inside one group.
        let pin_depth = self.top.pin_depth;
        let span = if pin_depth >= 8 { 1usize } else { 1usize << (8 - pin_depth) };
        let mut acc = FoldAccum::default();
        let mut cancelled = 0u64;
        for lo in (0..256usize).step_by(span) {
            let (ops, c) = part.net_range(lo as u8, (lo + span - 1) as u8)?;
            cancelled += c;
            if !ops.is_empty() {
                self.fold_pages_into(&ops, meter, phase, true, &mut acc)?;
            }
        }
        drop(part);
        let triple = if acc.writes.is_empty() {
            self.commit_empty_fold(epoch_id, true, anchor, None)?
        } else {
            self.finish_fold(epoch_id, acc, meter, phase, true, anchor, None)?
        };
        Ok((triple, cancelled))
    }

    /// Rewinds the hybrid tree and persisted pages to immediately before `target_epoch_id`.
    ///
    /// Pre-validates that the undo journal contiguously covers every folded epoch from
    /// `target_epoch_id` through the current folded tip before mutating any page or undo record.
    /// Returns `Err(EpmtError::UndoWindowUncovered { .. })` when the journal does not cover
    /// `target_epoch_id`.
    ///
    /// Undo records are applied and deleted one epoch at a time, newest first, and
    /// `last_folded_epoch` is moved back after each applied undo. If a later epoch's fold or
    /// store call fails, a retry therefore resumes from the last fully rewound epoch.
    pub fn rewind_to_before(&mut self, target_epoch_id: u64) -> Result<(Hash48, u64, u64)> {
        self.rewind_to_before_with(target_epoch_id, None, true)
    }

    /// `rewind_to_before` that keeps the anchor record under `anchor.key` true to the store: each
    /// step drops its undo record in the same write as its pages, a step that leaves an
    /// intermediate state deletes the anchor, and the last step writes `anchor` when
    /// `put_final` is set (otherwise it deletes it too, for a caller that checks the result
    /// before writing the anchor itself).
    fn rewind_to_before_with(
        &mut self,
        target_epoch_id: u64,
        anchor: Option<&AnchorSpec>,
        put_final: bool,
    ) -> Result<(Hash48, u64, u64)> {
        let mut epochs = self.store.undo_epoch_ids()?;
        epochs.sort_unstable();
        let earliest = epochs.first().copied();
        let max_undo = epochs.last().copied();
        let tip = match (self.last_folded_epoch, max_undo) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let Some(tip_epoch) = tip else {
            if self.top.live_nodes() == 0 {
                return Ok(self.top.root_triple());
            }
            return Err(EpmtError::UndoWindowUncovered {
                target_epoch_id,
                earliest_available: None,
            });
        };

        if target_epoch_id > tip_epoch {
            return Ok(self.top.root_triple());
        }

        let Some(min_ep) = earliest else {
            return Err(EpmtError::UndoWindowUncovered {
                target_epoch_id,
                earliest_available: None,
            });
        };
        if target_epoch_id < min_ep {
            return Err(EpmtError::UndoWindowUncovered {
                target_epoch_id,
                earliest_available: Some(min_ep),
            });
        }

        let mut to_apply: Vec<EpochUndoEntry> =
            Vec::with_capacity((tip_epoch - target_epoch_id + 1) as usize);
        for ep in (target_epoch_id..=tip_epoch).rev() {
            match self.store.get_undo(ep)? {
                Some(undo) if undo.epoch_id == ep => to_apply.push(undo),
                Some(_) => return Err(EpmtError::InvalidUndo("undo epoch_id mismatch")),
                None => {
                    return Err(EpmtError::UndoWindowUncovered {
                        target_epoch_id,
                        earliest_available: Some(min_ep),
                    });
                }
            }
        }

        let steps = to_apply.len();
        for (i, undo) in to_apply.into_iter().enumerate() {
            let anchor_write = match anchor {
                None => AnchorWrite::Keep,
                Some(a) if i + 1 == steps && put_final => AnchorWrite::Put(a),
                Some(a) => AnchorWrite::Delete(&a.key),
            };
            self.fold_epoch_with(
                undo.epoch_id,
                &undo.inverse_ops,
                None,
                Phase::Unmetered,
                false,
                anchor_write,
                Some(undo.epoch_id),
            )?;
            self.last_folded_epoch = undo.epoch_id.checked_sub(1);
        }
        self.last_folded_epoch = target_epoch_id.checked_sub(1);
        Ok(self.top.root_triple())
    }
}

/// Page writes and TopArena changes of one fold, gathered over one or more key ranges before the
/// single commit.
#[derive(Default)]
struct FoldAccum {
    writes: Vec<PageWrite>,
    top_updates: Vec<(u32, Option<SubtreeTriple>)>,
    old_triples: Vec<(u32, Option<SubtreeTriple>)>,
    inverse_ops: Vec<FoldOp>,
}


// ---------------------------------------------------------------------------
// Async Pipelined HybridEpmtEngine<S> (v0.9: HybridPmt behind Background PendingFold)
// ---------------------------------------------------------------------------

struct HybridFoldOutcome<S: SubtreeStore> {
    hyb: HybridPmt<S>,
    result: Result<((Hash48, u64, u64), Hash48, u64, f64)>,
}

/// Source of a closed epoch's delta log for background folding: either an in-RAM `Arc<DeltaChunk>`
/// chain or a disk-spilled sequential record file (`delta_ep_<epoch>.bin`).
#[derive(Clone)]
enum DeltaFoldInput {
    InMemory(Option<Arc<DeltaChunk>>),
    SpillFile(PathBuf),
}

impl DeltaFoldInput {
    fn is_empty(&self) -> bool {
        matches!(self, DeltaFoldInput::InMemory(None))
    }

    /// Nets this delta log and folds it into `hyb` as epoch `epoch_id` (recording undo), writing
    /// `anchor` atomically with the commit. Returns the new root triple and the cancel count.
    fn fold_into<S: SubtreeStore>(
        &self,
        hyb: &mut HybridPmt<S>,
        epoch_id: u64,
        meter: Option<&Meter>,
        phase: Phase,
        anchor: AnchorWrite<'_>,
    ) -> Result<((Hash48, u64, u64), u64)> {
        match self {
            DeltaFoldInput::InMemory(tail) => {
                let folded = net_delta_log(tail.as_ref()).and_then(|(ops, cancelled)| {
                    let triple =
                        hyb.fold_epoch_with(epoch_id, &ops, meter, phase, true, anchor, None)?;
                    Ok((triple, cancelled))
                });
                folded.map_err(|e| self.name_invalid_block(hyb, e))
            }
            DeltaFoldInput::SpillFile(path) => hyb
                .fold_epoch_from_spill(epoch_id, path, meter, phase, anchor)
                .map_err(|e| self.name_invalid_block(hyb, e)),
        }
    }

    /// Turns a fold error caused by a block diff that does not apply (`KeyAbsent`,
    /// `KeyAlreadyLive`, `RecreatedSpentKey`) into `InvalidBlockDiff` naming the first such block
    /// of this window, found by replaying the window's diffs in order against `hyb`, which a
    /// failed fold leaves at its pre-fold state. Runs only on that error path. Any other error,
    /// or a window in which no block can be named, is returned unchanged.
    fn name_invalid_block<S: SubtreeStore>(&self, hyb: &HybridPmt<S>, err: EpmtError) -> EpmtError {
        if !matches!(
            err,
            EpmtError::KeyAbsent | EpmtError::KeyAlreadyLive | EpmtError::RecreatedSpentKey
        ) {
            return err;
        }
        let mut live: HashMap<Key, bool> = HashMap::new();
        let mut spent: std::collections::HashSet<Key> = std::collections::HashSet::new();
        // Netting runs before the fold (Section 8.3), so a re-creation of a key removed earlier in
        // the window (`RecreatedSpentKey`) is reported in preference to a fold failure
        // (`KeyAbsent`, `KeyAlreadyLive`), whichever block holds the fold failure.
        let mut found: Option<(Hash32, u64, EpmtError)> = None;
        let mut recreated: Option<(Hash32, u64)> = None;
        let mut check =
            |block_hash: &Hash32, blue_score: u64, rems: &[Key], adds: &[Key]| -> Result<()> {
                if recreated.is_some() {
                    return Ok(());
                }
                let is_live = |k: &Key, live: &HashMap<Key, bool>| match live.get(k) {
                    Some(&v) => Ok(v),
                    None => hyb.contains_key(k),
                };
                for k in rems {
                    if found.is_none() && !is_live(k, &live)? {
                        found = Some((*block_hash, blue_score, EpmtError::KeyAbsent));
                    }
                    live.insert(*k, false);
                    spent.insert(*k);
                }
                for k in adds {
                    if spent.contains(k) {
                        recreated = Some((*block_hash, blue_score));
                        return Ok(());
                    }
                    if found.is_none() && is_live(k, &live)? {
                        found = Some((*block_hash, blue_score, EpmtError::KeyAlreadyLive));
                    }
                    live.insert(*k, true);
                }
                Ok(())
            };
        let scanned = match self {
            DeltaFoldInput::InMemory(tail) => collect_delta_chunks(tail.as_ref())
                .into_iter()
                .try_for_each(|c| {
                    let adds: Vec<Key> = c.hashed_adds.iter().map(|a| a.key).collect();
                    check(&c.block_hash, c.blue_score, &c.removals, &adds)
                }),
            DeltaFoldInput::SpillFile(path) => for_each_spill_record(path, &mut |h, bs, rec| {
                let (rems, adds) = decode_spill_record(rec);
                let adds: Vec<Key> = adds.iter().map(|a| a.key).collect();
                check(h, bs, &rems, &adds)
            }),
        };
        if let Some((block_hash, blue_score)) = recreated {
            found = Some((block_hash, blue_score, EpmtError::RecreatedSpentKey));
        }
        match (scanned, found) {
            (Ok(()), Some((block_hash, blue_score, reason))) => EpmtError::InvalidBlockDiff {
                block_hash,
                blue_score,
                reason: Box::new(reason),
            },
            _ => err,
        }
    }
}

/// Writes spill record `rec` at byte `at` of `path` followed by `trailer`, and trims the file to
/// end right after them, so the file always ends at the engine's recorded length plus a trailer
/// that covers exactly its records. On failure the file is cut back to `at` and `old_trailer` is
/// put back (best effort) and the caller keeps its old length; a later write at the same offset
/// overwrites any torn bytes.
fn write_spill_record_at(
    path: &Path,
    at: u64,
    rec: &[u8],
    trailer: &[u8],
    old_trailer: &[u8],
) -> Result<()> {
    let io_err = |e: std::io::Error| {
        EpmtError::Storage(format!("append delta spill {}: {e}", path.display()))
    };
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(io_err)?;
    let written = f
        .seek(SeekFrom::Start(at))
        .and_then(|_| f.write_all(rec))
        .and_then(|_| f.write_all(trailer))
        .and_then(|_| f.set_len(at + (rec.len() + trailer.len()) as u64));
    if let Err(e) = written {
        let _ = restore_spill_end(&mut f, at, old_trailer);
        return Err(io_err(e));
    }
    Ok(())
}

/// Cuts an open spill file back to `len` record bytes followed by `trailer`.
fn restore_spill_end(f: &mut std::fs::File, len: u64, trailer: &[u8]) -> std::io::Result<()> {
    f.set_len(len)?;
    f.seek(SeekFrom::Start(len))?;
    f.write_all(trailer)
}

/// Cuts spill file `path` back to `len` record bytes followed by the trailer of `digest`.
fn truncate_spill_file(path: &Path, len: u64, digest: &SpillDigest) -> Result<()> {
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .and_then(|mut f| restore_spill_end(&mut f, len, &digest.trailer()))
        .map_err(|e| EpmtError::Storage(format!("truncate delta spill {}: {e}", path.display())))
}

/// Creates spill file `path` holding `chunks` then `rec`, and returns its record length and
/// digest (the file ends with the digest's trailer). On failure the partial file is removed.
fn create_spill_file(
    path: &Path,
    chunks: &[&Arc<DeltaChunk>],
    rec: &[u8],
) -> Result<(u64, SpillDigest)> {
    let mut digest = SpillDigest::new();
    let written = (|| -> std::io::Result<u64> {
        let mut f = std::fs::File::create(path)?;
        let mut len = 0u64;
        for c in chunks {
            let r =
                encode_delta_spill_record(&c.block_hash, c.blue_score, &c.removals, &c.hashed_adds);
            f.write_all(&r)?;
            digest.push(&r);
            len += r.len() as u64;
        }
        f.write_all(rec)?;
        digest.push(rec);
        f.write_all(&digest.trailer())?;
        Ok(len + rec.len() as u64)
    })();
    match written {
        Ok(len) => Ok((len, digest)),
        Err(e) => {
            let _ = std::fs::remove_file(path);
            Err(EpmtError::Storage(format!(
                "write delta spill {}: {e}",
                path.display()
            )))
        }
    }
}

/// Spill-file change made while staging an epoch boundary, undone if the boundary fold fails.
enum StagedSpill {
    None,
    /// The opening block's record was appended to the current spill file.
    Appended(PathBuf),
    /// A new spill file was created from the in-RAM log.
    Created(PathBuf),
}

struct HybridPendingFold<S: SubtreeStore + 'static> {
    target_epoch_id: u64,
    state: Mutex<Option<HybridFoldOutcome<S>>>,
    cv: Condvar,
}

impl<S: SubtreeStore + 'static> HybridPendingFold<S> {
    fn spawn(
        mut hyb: HybridPmt<S>,
        target_epoch_id: u64,
        delta_prev: DeltaFoldInput,
        meter: Option<Arc<Meter>>,
        anchor: Option<AnchorSpec>,
    ) -> Arc<Self> {
        let handle = Arc::new(Self {
            target_epoch_id,
            state: Mutex::new(None),
            cv: Condvar::new(),
        });
        let worker_handle = Arc::clone(&handle);
        fold_pool().spawn(move || {
            let t0 = Instant::now();
            let m_ref = meter.as_deref();
            let result = catch_fold_panic(|| {
                let (triple, cancelled) = delta_prev.fold_into(
                    &mut hyb,
                    target_epoch_id,
                    m_ref,
                    Phase::Background,
                    AnchorWrite::put_or_keep(anchor.as_ref()),
                )?;
                let base_id = compute_base_id_from_triple(
                    &triple.0,
                    triple.1,
                    triple.2,
                    m_ref,
                    Phase::Background,
                )?;
                Ok((triple, base_id, cancelled, t0.elapsed().as_secs_f64() * 1e3))
            });
            let mut guard = worker_handle.state.lock().unwrap();
            *guard = Some(HybridFoldOutcome { hyb, result });
            worker_handle.cv.notify_all();
        });
        handle
    }

    fn wait(&self) -> HybridFoldOutcome<S> {
        let mut guard = self.state.lock().unwrap();
        while guard.is_none() {
            guard = self.cv.wait(guard).unwrap();
        }
        guard.take().expect("HybridPendingFold awaited once")
    }

    fn is_ready(&self) -> bool {
        self.state.lock().unwrap().is_some()
    }
}

#[derive(Clone)]
struct EngineEpochCheckpoint {
    epoch_id: u64,
    last_blue_score: u64,
    base_triple_cache: (Hash48, u64, u64),
    base_block_hash: Hash32,
    base_blue_score: u64,
    base_id: Hash48,
    opening_block_hash: Hash32,
    opening_blue_score: u64,
    delta_prev_mmr: MmrState,
    delta_prev_tail: Hash48,
    delta_prev_log: Option<Arc<DeltaChunk>>,
    delta_prev_spill_path: Option<PathBuf>,
    epoch_anchor: Hash48,
    utxo_commitment: Hash32,
    cancelled_total: u64,
}

/// Lightweight per-block checkpoint inside the current epoch (`< 1 KB`/block because `DeltaChunk`
/// is `Arc`-linked). Enables O(1) intra-epoch reorg rollback with zero RocksDB I/O and without
/// cancelling or blocking on an in-flight background fold.
#[derive(Clone)]
struct IntraEpochCheckpoint {
    last_blue_score: u64,
    delta_curr_mmr: MmrState,
    delta_curr_tail: Hash48,
    delta_curr_log: Option<Arc<DeltaChunk>>,
    delta_curr_gross_mutations: u64,
    delta_curr_in_ram_bytes: usize,
    delta_curr_spill_len: u64,
    delta_curr_spill_digest: SpillDigest,
    utxo_commitment: Hash32,
}

/// Spec v2.4 epoch-pipelined engine backed by `HybridPmt<S>` (e.g. RocksDB)
/// executing background epoch folds asynchronously on `epmt-fold-*` without blocking block
/// validation on disk I/O.
pub struct HybridEpmtEngine<S: SubtreeStore + 'static> {
    /// `epoch_width`, `ghostdag_k` and `finality_depth` are the parameters of the schedule segment
    /// in force at genesis (the `from_genesis` arguments). `schedule` maps blue scores to epochs.
    pub epoch_width: u64,
    pub ghostdag_k: u64,
    pub finality_depth: u64,
    pub schedule: Arc<EpochSchedule>,
    pub epoch_id: u64,
    pub last_blue_score: u64,
    hyb: Option<HybridPmt<S>>,
    pending: Option<Arc<HybridPendingFold<S>>>,
    max_undo_epochs: u64,
    epoch_checkpoints: BTreeMap<u64, EngineEpochCheckpoint>,
    intra_epoch_checkpoints: Vec<IntraEpochCheckpoint>,
    delta_spill_dir: Option<PathBuf>,
    delta_spill_threshold_bytes: usize,
    delta_curr_in_ram_bytes: usize,
    delta_curr_spill_path: Option<PathBuf>,
    delta_curr_spill_len: u64,
    delta_prev_spill_path: Option<PathBuf>,
    delta_curr_spill_digest: SpillDigest,
    anchor_meta_key: Option<Vec<u8>>,
    /// [`engine_params_digest`] of the parameters this engine runs under, written into anchors.
    params_digest: Hash32,
    /// Construction epoch of an engine built as a resume point (see `as_resume_point`).
    resume_epoch: Option<u64>,
    /// Error of a failed background fold; every later call returns it.
    fold_failure: Option<EpmtError>,
    base_triple_cache: (Hash48, u64, u64),
    pub base_block_hash: Hash32,
    pub base_blue_score: u64,
    pub base_id: Hash48,
    pub opening_block_hash: Hash32,
    pub opening_blue_score: u64,
    pub delta_prev_mmr: MmrState,
    pub delta_curr_mmr: MmrState,
    pub delta_prev_tail: Hash48,
    pub delta_curr_tail: Hash48,
    pub epoch_anchor: Hash48,
    pub utxo_commitment: Hash32,
    pub delta_prev_log: Option<Arc<DeltaChunk>>,
    pub delta_curr_log: Option<Arc<DeltaChunk>>,
    pub delta_curr_gross_mutations: u64,
    pub cancelled_total: u64,
    pub async_pipeline: bool,
    pub fold_ms: Vec<f64>,
    /// Page I/O of each timed fold, in the order of `fold_ms`.
    pub fold_io: Vec<FoldIo>,
}

impl<S: SubtreeStore + 'static> HybridEpmtEngine<S> {
    fn current_checkpoint(&self) -> EngineEpochCheckpoint {
        EngineEpochCheckpoint {
            epoch_id: self.epoch_id,
            last_blue_score: self.last_blue_score,
            base_triple_cache: self.base_triple_cache,
            base_block_hash: self.base_block_hash,
            base_blue_score: self.base_blue_score,
            base_id: self.base_id,
            opening_block_hash: self.opening_block_hash,
            opening_blue_score: self.opening_blue_score,
            delta_prev_mmr: self.delta_prev_mmr.clone(),
            delta_prev_tail: self.delta_prev_tail,
            delta_prev_log: self.delta_prev_log.clone(),
            delta_prev_spill_path: self.delta_prev_spill_path.clone(),
            epoch_anchor: self.epoch_anchor,
            utxo_commitment: self.utxo_commitment,
            cancelled_total: self.cancelled_total,
        }
    }

    fn current_intra_checkpoint(&self) -> IntraEpochCheckpoint {
        IntraEpochCheckpoint {
            last_blue_score: self.last_blue_score,
            delta_curr_mmr: self.delta_curr_mmr.clone(),
            delta_curr_tail: self.delta_curr_tail,
            delta_curr_log: self.delta_curr_log.clone(),
            delta_curr_gross_mutations: self.delta_curr_gross_mutations,
            delta_curr_in_ram_bytes: self.delta_curr_in_ram_bytes,
            delta_curr_spill_len: self.delta_curr_spill_len,
            delta_curr_spill_digest: self.delta_curr_spill_digest.clone(),
            utxo_commitment: self.utxo_commitment,
        }
    }

    fn delta_prev_fold_input(&self) -> DeltaFoldInput {
        if let Some(ref p) = self.delta_prev_spill_path {
            DeltaFoldInput::SpillFile(p.clone())
        } else {
            DeltaFoldInput::InMemory(self.delta_prev_log.clone())
        }
    }

    /// Single-segment engine over an existing `HybridPmt<S>`: `epoch_id(b) = b / epoch_width`.
    pub fn from_hybrid(
        hyb: HybridPmt<S>,
        genesis_block_hash: Hash32,
        blue_score: u64,
        epoch_width: u64,
        ghostdag_k: u64,
        finality_depth: u64,
        meter: Option<&Meter>,
    ) -> Result<Self> {
        validate_epoch_width(epoch_width, ghostdag_k, finality_depth)?;
        let schedule = EpochSchedule::single(epoch_width)?;
        let segment = SegmentParams {
            start_blue_score: 0,
            epoch_width,
            ghostdag_k,
            finality_depth,
        };
        Self::from_hybrid_inner(
            hyb,
            genesis_block_hash,
            blue_score,
            schedule,
            segment,
            meter,
            engine_params_digest(&[segment]),
        )
    }

    /// Engine over an existing `HybridPmt<S>` under a consensus epoch schedule, validated with
    /// [`EpochSchedule::new`] (GHOSTDAG k and finality-depth rules per segment).
    pub fn from_hybrid_with_schedule(
        hyb: HybridPmt<S>,
        genesis_block_hash: Hash32,
        blue_score: u64,
        segments: &[SegmentParams],
        meter: Option<&Meter>,
    ) -> Result<Self> {
        let (schedule, at) = schedule_from_params(segments, blue_score)?;
        let digest = engine_params_digest(segments);
        Self::from_hybrid_inner(
            hyb,
            genesis_block_hash,
            blue_score,
            schedule,
            at,
            meter,
            digest,
        )
    }

    /// Resumes an engine from a store reopened at its persisted anchor
    /// (`HybridPmt::reopen_from_store` with `Some(&anchor.base_id)`).
    ///
    /// `(opening_hash, opening_blue_score)` is the opening block `O_t` of an epoch `t` at or below
    /// the anchor's epoch `a`, on the anchor block's selected chain (the anchor block itself when
    /// `t == a`). The pages are stepped back to the post-state of `O_t` with undo records
    /// `t + 2 ..= a + 1` (see [`HybridPmt::resume_floor`]), the anchor is rewritten for `O_t` in
    /// the same write, and the engine starts at `O_t` as a resume point (`as_resume_point`). The
    /// caller then replays every selected-chain block after `O_t`; commitments equal those of a
    /// node running since activation from the opening block of epoch `t + 1` on, so a caller
    /// serving commitments at a sink in epoch `e` picks `t < e`.
    ///
    /// Refuses a store written under other parameters (`segments` digest), another pin depth, or
    /// whose journal does not reach epoch `t`.
    pub fn resume(
        mut hyb: HybridPmt<S>,
        anchor: &PersistedAnchor,
        opening_hash: Hash32,
        opening_blue_score: u64,
        segments: &[SegmentParams],
        meta_key: impl Into<Vec<u8>>,
    ) -> Result<Self> {
        let digest = engine_params_digest(segments);
        if anchor.params_digest != digest {
            return Err(EpmtError::Storage(
                "store was written under other epoch parameters; rebuild it".into(),
            ));
        }
        if anchor.pin_depth != hyb.top.pin_depth {
            return Err(EpmtError::Storage(format!(
                "store anchor pin depth {} does not match its pages ({})",
                anchor.pin_depth, hyb.top.pin_depth
            )));
        }
        let (schedule, at) = schedule_from_params(segments, opening_blue_score)?;
        let a = schedule.epoch_id(anchor.blue_score);
        let t = schedule.epoch_id(opening_blue_score);
        if t > a
            || (t == a
                && (opening_hash, opening_blue_score) != (anchor.block_hash, anchor.blue_score))
        {
            return Err(EpmtError::Storage(
                "resume block is not an opening block at or below the store anchor".into(),
            ));
        }
        let floor = hyb.resume_floor(a)?;
        if t < floor {
            return Err(EpmtError::UndoWindowUncovered {
                target_epoch_id: t + 1,
                earliest_available: Some(floor + 1),
            });
        }
        let key = meta_key.into();
        if t < a {
            let spec = AnchorSpec {
                key: key.clone(),
                base_block_hash: opening_hash,
                base_blue_score: opening_blue_score,
                params_digest: digest,
            };
            hyb.rewind_to_before_with(t + 2, Some(&spec), true)?;
        }
        Self::from_hybrid_inner(
            hyb,
            opening_hash,
            opening_blue_score,
            schedule,
            at,
            None,
            digest,
        )?
        .as_resume_point()
        .with_persisted_anchor_meta(key)
    }

    /// Declares the construction state a resume point instead of the activation state: the
    /// engine was built at an opening block `O_t` from that block's UTXO set, and the caller
    /// replays the chain after it. Its commitments in epoch `t` are not those of a node running
    /// since activation (that node's base is the previous opening block's state), so epoch `t`
    /// is no rewind target, and its first boundary writes no undo record (a reopened store keeps
    /// the record that produced `O_t`'s state; a fresh one has none). From the opening block of
    /// epoch `t + 1` on, the engine equals one running since activation. Call it right after
    /// construction.
    pub fn as_resume_point(mut self) -> Self {
        self.resume_epoch = Some(self.epoch_id);
        self.epoch_checkpoints.remove(&self.epoch_id);
        self
    }

    /// Epochs of engine checkpoints and undo records kept behind the tip: twice the rewind window
    /// plus one, so a rewind of up to `max_undo_epochs` epochs is always possible from a tip
    /// that is itself at most `max_undo_epochs` epochs below the highest epoch reached.
    fn retained_epochs(&self) -> u64 {
        self.max_undo_epochs.saturating_mul(2).saturating_add(1)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_hybrid_inner(
        mut hyb: HybridPmt<S>,
        genesis_block_hash: Hash32,
        blue_score: u64,
        schedule: EpochSchedule,
        at: SegmentParams,
        meter: Option<&Meter>,
        params_digest: Hash32,
    ) -> Result<Self> {
        let epoch_id = schedule.epoch_id(blue_score);
        let max_undo_epochs = hyb.max_undo_epochs;
        hyb.undo_retention_epochs = Some(max_undo_epochs.saturating_mul(2).saturating_add(1));
        let base_triple_cache = hyb.root_triple();
        let base_id = compute_base_id_from_triple(
            &base_triple_cache.0,
            base_triple_cache.1,
            base_triple_cache.2,
            meter,
            Phase::Background,
        )?;
        let empty_mmr = MmrState::empty();
        let epoch_anchor = compute_epoch_anchor(
            epoch_id,
            &genesis_block_hash,
            blue_score,
            &base_id,
            &empty_mmr.root,
            meter,
            Phase::Background,
        );
        let utxo_commitment =
            compute_header_commitment(&epoch_anchor, &empty_mmr.root, meter, Phase::Background);
        let mut engine = Self {
            epoch_width: at.epoch_width,
            ghostdag_k: at.ghostdag_k,
            finality_depth: at.finality_depth,
            schedule: Arc::new(schedule),
            epoch_id,
            last_blue_score: blue_score,
            hyb: Some(hyb),
            pending: None,
            max_undo_epochs,
            epoch_checkpoints: BTreeMap::new(),
            intra_epoch_checkpoints: Vec::new(),
            delta_spill_dir: None,
            delta_spill_threshold_bytes: usize::MAX,
            delta_curr_in_ram_bytes: 0,
            delta_curr_spill_path: None,
            delta_curr_spill_len: 0,
            delta_prev_spill_path: None,
            delta_curr_spill_digest: SpillDigest::new(),
            anchor_meta_key: None,
            params_digest,
            resume_epoch: None,
            fold_failure: None,
            base_triple_cache,
            base_block_hash: genesis_block_hash,
            base_blue_score: blue_score,
            base_id,
            opening_block_hash: genesis_block_hash,
            opening_blue_score: blue_score,
            delta_prev_tail: empty_mmr.root,
            delta_curr_tail: empty_mmr.root,
            delta_prev_mmr: empty_mmr.clone(),
            delta_curr_mmr: empty_mmr,
            epoch_anchor,
            utxo_commitment,
            delta_prev_log: None,
            delta_curr_log: None,
            delta_curr_gross_mutations: 0,
            cancelled_total: 0,
            async_pipeline: true,
            fold_ms: Vec::new(),
            fold_io: Vec::new(),
        };
        let cp = engine.current_checkpoint();
        engine.epoch_checkpoints.insert(epoch_id, cp);
        let icp = engine.current_intra_checkpoint();
        engine.intra_epoch_checkpoints.push(icp);
        Ok(engine)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_genesis(
        initial_utxos: &BTreeMap<Key, Vec<u8>>,
        pin_depth: u16,
        store: S,
        genesis_block_hash: Hash32,
        blue_score: u64,
        epoch_width: u64,
        ghostdag_k: u64,
        finality_depth: u64,
        meter: Option<&Meter>,
    ) -> Result<Self> {
        let hyb = HybridPmt::from_map(initial_utxos, pin_depth, store, meter, Phase::Background)?;
        Self::from_hybrid(
            hyb,
            genesis_block_hash,
            blue_score,
            epoch_width,
            ghostdag_k,
            finality_depth,
            meter,
        )
    }

    /// As [`HybridEpmtEngine::from_genesis`], under a consensus epoch schedule.
    #[allow(clippy::too_many_arguments)]
    pub fn from_genesis_with_schedule(
        initial_utxos: &BTreeMap<Key, Vec<u8>>,
        pin_depth: u16,
        store: S,
        genesis_block_hash: Hash32,
        blue_score: u64,
        segments: &[SegmentParams],
        meter: Option<&Meter>,
    ) -> Result<Self> {
        let hyb = HybridPmt::from_map(initial_utxos, pin_depth, store, meter, Phase::Background)?;
        Self::from_hybrid_with_schedule(hyb, genesis_block_hash, blue_score, segments, meter)
    }

    pub fn with_async_pipeline(mut self, enabled: bool) -> Self {
        self.async_pipeline = enabled;
        self
    }

    /// Enables optional disk spilling of the epoch delta logs into `dir` once `delta_curr`
    /// exceeds `threshold_bytes` (pass `0` to spill every non-empty block immediately).
    /// Bounds delta-log RAM under adversarial churn when no epoch mutation cap is enforced.
    /// Spill files (`delta_ep_*`) in `dir` that this engine does not reference are left over from
    /// an earlier run (a cold reopen starts with empty delta logs) and are removed, so `dir` must
    /// not be shared with another engine.
    pub fn with_delta_spill_dir(
        mut self,
        dir: impl Into<PathBuf>,
        threshold_bytes: usize,
    ) -> Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|e| EpmtError::Storage(format!("create delta spill dir {}: {e}", dir.display())))?;
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| EpmtError::Storage(format!("read delta spill dir {}: {e}", dir.display())))?;
        for entry in entries.flatten() {
            let path = entry.path();
            let referenced = self.delta_curr_spill_path.as_ref() == Some(&path)
                || self.delta_prev_spill_path.as_ref() == Some(&path)
                || self
                    .epoch_checkpoints
                    .values()
                    .any(|cp| cp.delta_prev_spill_path.as_ref() == Some(&path));
            if !referenced && entry.file_name().to_string_lossy().starts_with("delta_ep_") {
                let _ = if path.is_dir() {
                    std::fs::remove_dir_all(&path)
                } else {
                    std::fs::remove_file(&path)
                };
            }
        }
        self.delta_spill_dir = Some(dir);
        self.delta_spill_threshold_bytes = threshold_bytes;
        Ok(self)
    }

    /// Configures automatic persistence of a [`PersistedAnchor`] under `meta_key`, naming the
    /// opening block whose post-state the store holds. Every fold commit, background folds
    /// included, writes the anchor of the state it produces in the same atomic final write as its
    /// pages, undo record and `Clean` marker. Rewinds delete it while they run and write it once
    /// the rewound state is checked, so a store never holds an anchor that disagrees with it
    /// after a crash. A background fold's state is the next epoch's base, so a reopen resumes
    /// with [`HybridEpmtEngine::resume`], never directly at the anchor block.
    pub fn with_persisted_anchor_meta(mut self, meta_key: impl Into<Vec<u8>>) -> Result<Self> {
        let key = meta_key.into();
        self.anchor_meta_key = Some(key);
        self.persist_current_anchor_if_configured()?;
        Ok(self)
    }

    fn persist_current_anchor_if_configured(&mut self) -> Result<()> {
        let Some(ref key) = self.anchor_meta_key else {
            return Ok(());
        };
        let Some(hyb) = self.hyb.as_mut() else {
            return Ok(());
        };
        let buf = PersistedAnchor {
            block_hash: self.base_block_hash,
            blue_score: self.base_blue_score,
            base_id: self.base_id,
            pin_depth: hyb.top.pin_depth,
            params_digest: self.params_digest,
        }
        .encode();
        hyb.store.put_meta(key, &buf)
    }

    /// The anchor a commit producing the post-state of block `(block_hash, blue_score)` writes,
    /// if anchor persistence is configured.
    fn anchor_spec(&self, block_hash: Hash32, blue_score: u64) -> Option<AnchorSpec> {
        self.anchor_meta_key.as_ref().map(|key| AnchorSpec {
            key: key.clone(),
            base_block_hash: block_hash,
            base_blue_score: blue_score,
            params_digest: self.params_digest,
        })
    }

    /// Joins any in-flight background fold and releases the store (and with it any RocksDB
    /// lock), returning the fold's error if it failed. Dropping the engine also joins the fold;
    /// this form reports the error.
    pub fn shutdown(mut self) -> Result<()> {
        match self.pending.take() {
            Some(pending) => pending.wait().result.map(|_| ()),
            None => Ok(()),
        }
    }

    pub fn base_triple(&self) -> (Hash48, u64, u64) {
        self.base_triple_cache
    }

    pub fn is_fold_ready(&self) -> bool {
        self.pending.as_ref().map_or(true, |p| p.is_ready())
    }

    /// Returns a reference to the underlying `HybridPmt<S>` when idle (no background fold running).
    pub fn hybrid_if_idle(&self) -> Option<&HybridPmt<S>> {
        self.hyb.as_ref()
    }

    /// Returns a mutable reference to the underlying `HybridPmt<S>` when idle.
    pub fn hybrid_mut_if_idle(&mut self) -> Option<&mut HybridPmt<S>> {
        self.hyb.as_mut()
    }

    /// Joins any in-flight speculative fold (propagating any error from it), rewinds it if it was
    /// targeting an unopened future epoch, and returns the underlying `HybridPmt<S>` aligned to
    /// `self.base_triple()`.
    pub fn into_hybrid_at_base(mut self) -> Result<HybridPmt<S>> {
        if let Some(e) = &self.fold_failure {
            return Err(e.clone());
        }
        if let Some(pending) = self.pending.take() {
            let target_ep = pending.target_epoch_id;
            let outcome = pending.wait();
            let mut hyb = outcome.hyb;
            let _ = outcome.result?;
            let anchor = self.anchor_spec(self.base_block_hash, self.base_blue_score);
            hyb.rewind_to_before_with(target_ep, anchor.as_ref(), true)?;
            return Ok(hyb);
        }
        Ok(self.hyb.take().expect("HybridEpmtEngine owns HybridPmt"))
    }

    /// Joins any in-flight speculative fold (propagating any error from it), validates undo and
    /// checkpoint coverage, and rewinds both `HybridPmt<S>` and the engine's epoch metadata
    /// (`epoch_id`, `base_id`, `epoch_anchor`, `utxo_commitment`, and delta logs) to the opening
    /// state of `target_epoch_id - 1` (immediately before `target_epoch_id`).
    ///
    /// The window is `max_undo_epochs` epochs from the tip: a target below
    /// `epoch_id - max_undo_epochs` returns `UndoWindowUncovered` and changes nothing, whatever
    /// the journal still holds, so whether a reorg rewinds depends only on the tip and the target.
    /// The rewound tree is checked against the checkpoint before the anchor is written; on a
    /// mismatch the store is left without an anchor and the engine returns the error from then
    /// on. A failed background fold's error is likewise returned by every later call.
    pub fn rewind_hybrid_to_before(&mut self, target_epoch_id: u64) -> Result<(Hash48, u64, u64)> {
        if let Some(e) = &self.fold_failure {
            return Err(e.clone());
        }
        let window_floor = self.epoch_id.saturating_sub(self.max_undo_epochs);
        if target_epoch_id < window_floor {
            return Err(EpmtError::UndoWindowUncovered {
                target_epoch_id,
                earliest_available: Some(window_floor),
            });
        }
        if let Some(pending) = self.pending.take() {
            let target_ep = pending.target_epoch_id;
            let outcome = pending.wait();
            let mut hyb = outcome.hyb;
            match outcome.result {
                Ok(_) => {
                    // Put the tree back before propagating, so a failed rewind does not
                    // leave the engine without its `HybridPmt`. The store goes back to the
                    // engine's current base, and so does its anchor.
                    let anchor = self.anchor_spec(self.base_block_hash, self.base_blue_score);
                    let rewound = hyb.rewind_to_before_with(target_ep, anchor.as_ref(), false);
                    self.hyb = Some(hyb);
                    let triple = rewound?;
                    self.finish_checked_rewind(
                        triple,
                        self.base_triple_cache,
                        self.base_id,
                        anchor,
                    )?;
                }
                Err(e) => {
                    self.hyb = Some(hyb);
                    self.fold_failure = Some(e.clone());
                    return Err(e);
                }
            }
        }

        let earliest_rewindable = self
            .epoch_checkpoints
            .keys()
            .next()
            .map(|ep| ep.saturating_add(1));
        let Some(prev_epoch) = target_epoch_id.checked_sub(1) else {
            return Err(EpmtError::UndoWindowUncovered {
                target_epoch_id,
                earliest_available: earliest_rewindable,
            });
        };
        let Some(cp) = self.epoch_checkpoints.get(&prev_epoch).cloned() else {
            return Err(EpmtError::UndoWindowUncovered {
                target_epoch_id,
                earliest_available: earliest_rewindable,
            });
        };

        let anchor = self.anchor_spec(cp.base_block_hash, cp.base_blue_score);
        let hyb = self
            .hyb
            .as_mut()
            .expect("HybridEpmtEngine owns HybridPmt when idle");
        let triple = hyb.rewind_to_before_with(target_epoch_id, anchor.as_ref(), false)?;
        self.finish_checked_rewind(triple, cp.base_triple_cache, cp.base_id, anchor)?;

        let empty_mmr = MmrState::empty();
        self.epoch_id = cp.epoch_id;
        self.last_blue_score = cp.last_blue_score;
        self.base_triple_cache = triple;
        self.base_block_hash = cp.base_block_hash;
        self.base_blue_score = cp.base_blue_score;
        self.base_id = cp.base_id;
        self.opening_block_hash = cp.opening_block_hash;
        self.opening_blue_score = cp.opening_blue_score;
        if let Some(p) = self.delta_curr_spill_path.take() {
            let _ = std::fs::remove_file(p);
        }
        self.delta_prev_mmr = cp.delta_prev_mmr;
        self.delta_prev_tail = cp.delta_prev_tail;
        self.delta_prev_log = cp.delta_prev_log;
        self.delta_prev_spill_path = cp.delta_prev_spill_path;
        self.delta_curr_mmr = empty_mmr.clone();
        self.delta_curr_tail = empty_mmr.root;
        self.delta_curr_log = None;
        self.delta_curr_gross_mutations = 0;
        self.delta_curr_in_ram_bytes = 0;
        self.delta_curr_spill_len = 0;
        self.delta_curr_spill_digest = SpillDigest::new();
        self.epoch_anchor = cp.epoch_anchor;
        self.utxo_commitment = cp.utxo_commitment;
        self.cancelled_total = cp.cancelled_total;
        let removed_spills: Vec<PathBuf> = self
            .epoch_checkpoints
            .iter()
            .filter(|(&ep, _)| ep > prev_epoch)
            .filter_map(|(_, c)| c.delta_prev_spill_path.clone())
            .collect();
        self.epoch_checkpoints.retain(|&ep, _| ep <= prev_epoch);
        for p in removed_spills {
            if self.delta_prev_spill_path.as_ref() != Some(&p) {
                let _ = std::fs::remove_file(p);
            }
        }
        self.intra_epoch_checkpoints.clear();
        let icp = self.current_intra_checkpoint();
        self.intra_epoch_checkpoints.push(icp);
        Ok(triple)
    }

    /// Checks a rewound tree's root `triple` against the base it must equal and then writes the
    /// anchor of that base, which the rewind left deleted. A mismatch leaves the store without an
    /// anchor (a reopen refuses it) and makes every later call return the error, because the
    /// tree no longer matches the engine's metadata.
    fn finish_checked_rewind(
        &mut self,
        triple: (Hash48, u64, u64),
        expected_triple: (Hash48, u64, u64),
        expected_base_id: Hash48,
        anchor: Option<AnchorSpec>,
    ) -> Result<()> {
        let rebuilt_base_id =
            compute_base_id_from_triple(&triple.0, triple.1, triple.2, None, Phase::Unmetered)?;
        if triple != expected_triple || rebuilt_base_id != expected_base_id {
            let e = EpmtError::BaseIdMismatch {
                expected: expected_base_id,
                actual: rebuilt_base_id,
            };
            self.fold_failure = Some(e.clone());
            return Err(e);
        }
        if let Some(a) = anchor {
            let hyb = self
                .hyb
                .as_mut()
                .expect("HybridEpmtEngine owns HybridPmt when idle");
            let rec = PersistedAnchor {
                block_hash: a.base_block_hash,
                blue_score: a.base_blue_score,
                base_id: rebuilt_base_id,
                pin_depth: hyb.top.pin_depth,
                params_digest: a.params_digest,
            }
            .encode();
            hyb.store.put_meta(&a.key, &rec)?;
        }
        Ok(())
    }

    /// Rewinds the engine to the latest applied state with `last_blue_score <= target_blue_score`.
    ///
    /// - If `target_blue_score` lies inside the current epoch (`>= opening_blue_score`), rolls
    ///   back in O(1) using `intra_epoch_checkpoints` with zero RocksDB I/O and without cancelling
    ///   or blocking on any in-flight background fold.
    /// - Otherwise delegates to `rewind_hybrid_to_before`, landing on the opening of the latest
    ///   retained epoch whose opening block is at or below `target_blue_score` (the epoch
    ///   containing it, or an earlier one when that epoch opened above the target).
    /// - Returns `Err(EpmtError::UndoWindowUncovered { .. })`, changing nothing, when no retained
    ///   state is at or below `target_blue_score` (for example below the construction point).
    pub fn rewind_to_blue_score(&mut self, target_blue_score: u64) -> Result<()> {
        if let Some(e) = &self.fold_failure {
            return Err(e.clone());
        }
        if target_blue_score >= self.last_blue_score {
            return Ok(());
        }
        if let Some(pos) = self
            .intra_epoch_checkpoints
            .iter()
            .rposition(|cp| cp.last_blue_score <= target_blue_score)
        {
            let cp = self.intra_epoch_checkpoints[pos].clone();
            if let Some(ref spill_path) = self.delta_curr_spill_path {
                if cp.delta_curr_spill_len == 0 {
                    let _ = std::fs::remove_file(spill_path);
                    self.delta_curr_spill_path = None;
                } else {
                    truncate_spill_file(
                        spill_path,
                        cp.delta_curr_spill_len,
                        &cp.delta_curr_spill_digest,
                    )?;
                }
            }
            self.last_blue_score = cp.last_blue_score;
            self.delta_curr_mmr = cp.delta_curr_mmr;
            self.delta_curr_tail = cp.delta_curr_tail;
            self.delta_curr_log = cp.delta_curr_log;
            self.delta_curr_gross_mutations = cp.delta_curr_gross_mutations;
            self.delta_curr_in_ram_bytes = cp.delta_curr_in_ram_bytes;
            self.delta_curr_spill_len = cp.delta_curr_spill_len;
            self.delta_curr_spill_digest = cp.delta_curr_spill_digest;
            self.utxo_commitment = cp.utxo_commitment;
            self.intra_epoch_checkpoints.truncate(pos + 1);
            return Ok(());
        }

        let target_epoch = self.schedule.epoch_id(target_blue_score);
        let window_floor = self.epoch_id.saturating_sub(self.max_undo_epochs);
        if target_epoch < window_floor {
            return Err(EpmtError::UndoWindowUncovered {
                target_epoch_id: target_epoch,
                earliest_available: Some(window_floor),
            });
        }
        // An epoch's checkpoint sits at its opening block, which can lie above the target (the
        // target precedes that epoch's first chain block, or the construction point).
        let Some(open_epoch) = self
            .epoch_checkpoints
            .range(..=target_epoch)
            .rev()
            .find(|(_, cp)| cp.last_blue_score <= target_blue_score)
            .map(|(&ep, _)| ep)
        else {
            return Err(EpmtError::UndoWindowUncovered {
                target_epoch_id: target_epoch,
                earliest_available: self.epoch_checkpoints.keys().next().copied(),
            });
        };
        let _ = self.rewind_hybrid_to_before(open_epoch.saturating_add(1))?;
        Ok(())
    }

    pub fn advance_block(
        &mut self,
        block_hash: Hash32,
        blue_score: u64,
        removals: &[Key],
        additions: &[(Key, Vec<u8>)],
        meter: Option<Arc<Meter>>,
    ) -> Result<()> {
        self.advance_block_slices(block_hash, blue_score, removals, additions, meter)
    }

    /// Zero-allocation generic variant of [`HybridEpmtEngine::advance_block`] accepting any
    /// `E: AsRef<[u8]> + Sync` (such as [`crate::InlineEntryBuf`]).
    pub fn advance_block_slices<E: AsRef<[u8]> + Sync>(
        &mut self,
        block_hash: Hash32,
        blue_score: u64,
        removals: &[Key],
        additions: &[(Key, E)],
        meter: Option<Arc<Meter>>,
    ) -> Result<()> {
        if let Some(e) = &self.fold_failure {
            return Err(e.clone());
        }
        if blue_score <= self.last_blue_score {
            return Err(EpmtError::BlueScoreRegression {
                parent: self.last_blue_score,
                child: blue_score,
            });
        }
        let m_ref = meter.as_deref();
        let new_epoch = self.schedule.epoch_id(blue_score);
        if new_epoch < self.epoch_id {
            return Err(EpmtError::EpochRegression {
                parent: self.epoch_id,
                child: new_epoch,
            });
        }
        let de = new_epoch - self.epoch_id;
        if de >= 2 {
            return Err(EpmtError::EpochJumpExceeded {
                parent_epoch: self.epoch_id,
                child_epoch: new_epoch,
            });
        }

        // Non-consensus counter for metrics. There is no epoch mutation cap (Spec Section 8.2): any
        // reachable cap would halt the chain once an epoch reached it.
        let block_muts = (removals.len() + additions.len()) as u64;

        // Stage the block diff locally so any subsequent error leaves `self` unchanged.
        let (diff_root, rems_sorted, hashed_adds) = hash_block_diff_slices(removals, additions, m_ref)?;
        let chunk_bytes = rems_sorted.len() * 36 + hashed_adds.len() * 88;
        let next_curr_mmr = match diff_root {
            None => self.delta_curr_mmr.clone(),
            Some(droot) => self.delta_curr_mmr.append(
                &block_hash,
                blue_score,
                &droot,
                m_ref,
                Phase::Critical,
            ),
        };

        if de == 0 {
            if let Some(droot) = diff_root {
                let would_spill = self.delta_curr_spill_path.is_some()
                    || (self.delta_spill_dir.is_some()
                        && self.delta_curr_in_ram_bytes.saturating_add(chunk_bytes)
                            >= self.delta_spill_threshold_bytes);
                if would_spill {
                    // All-or-nothing: engine fields change only after the record is on disk.
                    let rec = encode_delta_spill_record(
                        &block_hash,
                        blue_score,
                        &rems_sorted,
                        &hashed_adds,
                    );
                    match self.delta_curr_spill_path.clone() {
                        Some(p) => {
                            let mut digest = self.delta_curr_spill_digest.clone();
                            digest.push(&rec);
                            write_spill_record_at(
                                &p,
                                self.delta_curr_spill_len,
                                &rec,
                                &digest.trailer(),
                                &self.delta_curr_spill_digest.trailer(),
                            )?;
                            self.delta_curr_spill_len += rec.len() as u64;
                            self.delta_curr_spill_digest = digest;
                        }
                        None => {
                            let dir = self.delta_spill_dir.as_ref().unwrap();
                            let p = dir.join(format!("delta_ep_{}.bin", self.epoch_id));
                            let (len, digest) = {
                                let existing = collect_delta_chunks(self.delta_curr_log.as_ref());
                                create_spill_file(&p, &existing, &rec)?
                            };
                            self.delta_curr_spill_path = Some(p);
                            self.delta_curr_spill_len = len;
                            self.delta_curr_spill_digest = digest;
                            self.delta_curr_log = None;
                            self.delta_curr_in_ram_bytes = 0;
                        }
                    }
                } else {
                    self.delta_curr_log = Some(Arc::new(DeltaChunk {
                        parent: self.delta_curr_log.clone(),
                        block_hash,
                        blue_score,
                        diff_root: droot,
                        removals: rems_sorted.into_boxed_slice(),
                        hashed_adds: hashed_adds.into_boxed_slice(),
                    }));
                    self.delta_curr_in_ram_bytes += chunk_bytes;
                }
            }
            self.delta_curr_tail = next_curr_mmr.root;
            self.delta_curr_mmr = next_curr_mmr;
            self.last_blue_score = blue_score;
            self.delta_curr_gross_mutations += block_muts;
            self.utxo_commitment = compute_header_commitment(
                &self.epoch_anchor,
                &self.delta_curr_tail,
                m_ref,
                Phase::Critical,
            );
            let icp = self.current_intra_checkpoint();
            self.intra_epoch_checkpoints.push(icp);
            return Ok(());
        }

        // Epoch boundary (de == 1). Stage the promoted delta window `(O_k, O_{k+1}]` first (append
        // the opening block's diff if non-empty; spill-file I/O only), then join the background
        // fold or execute it synchronously, BEFORE mutating `self.delta_curr_*` or header state.
        // A failed fold undoes the staged spill change, so any failure leaves the engine and its
        // delta logs unchanged.
        let prev_fold_input = self.delta_prev_fold_input();
        let (promoted_log, promoted_spill_path, staged) = if let Some(droot) = diff_root {
            if let Some(spill_path) = self.delta_curr_spill_path.clone() {
                let rec =
                    encode_delta_spill_record(&block_hash, blue_score, &rems_sorted, &hashed_adds);
                let mut digest = self.delta_curr_spill_digest.clone();
                digest.push(&rec);
                write_spill_record_at(
                    &spill_path,
                    self.delta_curr_spill_len,
                    &rec,
                    &digest.trailer(),
                    &self.delta_curr_spill_digest.trailer(),
                )?;
                (
                    None,
                    Some(spill_path.clone()),
                    StagedSpill::Appended(spill_path),
                )
            } else if self.delta_spill_dir.is_some()
                && self.delta_curr_in_ram_bytes.saturating_add(chunk_bytes)
                    >= self.delta_spill_threshold_bytes
            {
                let dir = self.delta_spill_dir.as_ref().unwrap();
                let spill_path = dir.join(format!("delta_ep_{}.bin", self.epoch_id));
                let rec =
                    encode_delta_spill_record(&block_hash, blue_score, &rems_sorted, &hashed_adds);
                {
                    let existing = collect_delta_chunks(self.delta_curr_log.as_ref());
                    create_spill_file(&spill_path, &existing, &rec)?;
                }
                (None, Some(spill_path.clone()), StagedSpill::Created(spill_path))
            } else {
                let chunk = Some(Arc::new(DeltaChunk {
                    parent: self.delta_curr_log.clone(),
                    block_hash,
                    blue_score,
                    diff_root: droot,
                    removals: rems_sorted.into_boxed_slice(),
                    hashed_adds: hashed_adds.into_boxed_slice(),
                }));
                (chunk, None, StagedSpill::None)
            }
        } else {
            (
                self.delta_curr_log.clone(),
                self.delta_curr_spill_path.clone(),
                StagedSpill::None,
            )
        };

        let (new_triple, new_base_id, c, fold_elapsed_ms) =
            match self.fold_at_boundary(new_epoch, &prev_fold_input, m_ref) {
                Ok(folded) => folded,
                Err(e) => {
                    match staged {
                        StagedSpill::Appended(p) => {
                            if let Ok(mut f) = std::fs::OpenOptions::new().write(true).open(&p) {
                                let _ = restore_spill_end(
                                    &mut f,
                                    self.delta_curr_spill_len,
                                    &self.delta_curr_spill_digest.trailer(),
                                );
                            }
                        }
                        StagedSpill::Created(p) => {
                            let _ = std::fs::remove_file(p);
                        }
                        StagedSpill::None => {}
                    }
                    return Err(e);
                }
            };

        if let Some(ms) = fold_elapsed_ms {
            self.fold_ms.push(ms);
            if let Some(h) = self.hyb.as_ref() {
                self.fold_io.push(h.last_fold_io);
            }
        }

        let empty_mmr = MmrState::empty();
        self.base_triple_cache = new_triple;
        self.base_id = new_base_id;
        self.cancelled_total += c;
        self.base_block_hash = self.opening_block_hash;
        self.base_blue_score = self.opening_blue_score;
        self.opening_block_hash = block_hash;
        self.opening_blue_score = blue_score;

        self.delta_prev_tail = next_curr_mmr.root;
        self.delta_prev_mmr = next_curr_mmr;
        self.delta_prev_log = promoted_log.clone();
        self.delta_prev_spill_path = promoted_spill_path.clone();
        self.delta_curr_tail = empty_mmr.root;
        self.delta_curr_mmr = empty_mmr;
        self.delta_curr_log = None;
        self.delta_curr_spill_path = None;
        self.delta_curr_gross_mutations = 0;
        self.delta_curr_in_ram_bytes = 0;
        self.delta_curr_spill_len = 0;
        self.delta_curr_spill_digest = SpillDigest::new();

        self.epoch_anchor = compute_epoch_anchor(
            new_epoch,
            &self.base_block_hash,
            self.base_blue_score,
            &self.base_id,
            &self.delta_prev_tail,
            m_ref,
            Phase::Background,
        );
        self.utxo_commitment = compute_header_commitment(
            &self.epoch_anchor,
            &self.delta_curr_tail,
            m_ref,
            Phase::Critical,
        );
        self.epoch_id = new_epoch;
        self.last_blue_score = blue_score;

        let cp = self.current_checkpoint();
        self.epoch_checkpoints.insert(new_epoch, cp);
        if let Some(min_keep) = new_epoch.checked_sub(self.retained_epochs()) {
            let expired_spills: Vec<PathBuf> = self
                .epoch_checkpoints
                .iter()
                .filter(|(&ep, _)| ep < min_keep)
                .filter_map(|(_, c)| c.delta_prev_spill_path.clone())
                .collect();
            self.epoch_checkpoints.retain(|&ep, _| ep >= min_keep);
            for p in expired_spills {
                let _ = std::fs::remove_file(p);
            }
        }
        self.intra_epoch_checkpoints.clear();
        let icp = self.current_intra_checkpoint();
        self.intra_epoch_checkpoints.push(icp);

        let next_fold_input = match promoted_spill_path {
            Some(p) => DeltaFoldInput::SpillFile(p),
            None => DeltaFoldInput::InMemory(promoted_log),
        };
        if self.async_pipeline && !next_fold_input.is_empty() {
            // The fold's result is the post-state of this opening block. It becomes the committed
            // base at the next opening block, when it is joined; until then the base is the
            // previous opening block's state. Its anchor, naming this block, goes into the fold's
            // final batch, so a reopen of that store steps the pages back one epoch with this
            // fold's undo record (`resume`) instead of resuming at this block.
            let anchor = self.anchor_spec(block_hash, blue_score);
            let hyb = self
                .hyb
                .take()
                .expect("HybridEpmtEngine owns HybridPmt before spawning fold");
            self.pending = Some(HybridPendingFold::spawn(
                hyb,
                new_epoch + 1,
                next_fold_input,
                meter,
                anchor,
            ));
        }

        Ok(())
    }

    /// Joins the pending background fold, or folds `prev_fold_input` synchronously, producing
    /// the committed base for `new_epoch`. Returns `(triple, base_id, cancelled, fold_ms)`.
    /// The synchronous path writes the anchor of the current opening block (the new base) in
    /// the fold's final commit.
    fn fold_at_boundary(
        &mut self,
        new_epoch: u64,
        prev_fold_input: &DeltaFoldInput,
        m_ref: Option<&Meter>,
    ) -> Result<((Hash48, u64, u64), Hash48, u64, Option<f64>)> {
        if let Some(pending) = self.pending.take() {
            let outcome = pending.wait();
            self.hyb = Some(outcome.hyb);
            return match outcome.result {
                Ok((t, b, c, ms)) => Ok((t, b, c, Some(ms))),
                Err(e) => {
                    self.fold_failure = Some(e.clone());
                    Err(e)
                }
            };
        }
        // The first boundary after a resume point folds nothing and records no undo: the store
        // keeps whatever record produced the resume block's state.
        let record_undo = self.resume_epoch != Some(self.epoch_id);
        let anchor = self.anchor_spec(self.opening_block_hash, self.opening_blue_score);
        let anchor_write = AnchorWrite::put_or_keep(anchor.as_ref());
        let base_id = self.base_id;
        let hyb = self
            .hyb
            .as_mut()
            .expect("HybridEpmtEngine owns HybridPmt when idle");
        if prev_fold_input.is_empty() {
            let t = hyb.fold_epoch_with(
                new_epoch,
                &[],
                m_ref,
                Phase::Background,
                record_undo,
                anchor_write,
                None,
            )?;
            return Ok((t, base_id, 0, None));
        }
        let t0 = Instant::now();
        let (t, c) = prev_fold_input.fold_into(hyb, new_epoch, m_ref, Phase::Background, anchor_write)?;
        let bid = compute_base_id_from_triple(&t.0, t.1, t.2, m_ref, Phase::Background)?;
        Ok((t, bid, c, Some(t0.elapsed().as_secs_f64() * 1e3)))
    }

    pub fn epoch_opening(&self) -> Result<[u8; 196]> {
        let (h, count, nbytes) = self.base_triple_cache;
        let mut out = [0u8; 196];
        out[0..48].copy_from_slice(&h);
        out[48..54].copy_from_slice(&pack_u48(count)?);
        out[54..60].copy_from_slice(&pack_u48(nbytes)?);
        out[60..92].copy_from_slice(&self.base_block_hash);
        out[92..100].copy_from_slice(&self.base_blue_score.to_le_bytes());
        out[100..148].copy_from_slice(&self.delta_prev_tail);
        out[148..196].copy_from_slice(&self.delta_curr_tail);
        Ok(out)
    }
}

impl<S: SubtreeStore + 'static> Drop for HybridEpmtEngine<S> {
    /// Joins any in-flight background fold, so the store (and any RocksDB lock) is released
    /// before the engine is gone and a fold never outlives its owner.
    fn drop(&mut self) {
        if let Some(pending) = self.pending.take() {
            let _ = pending.wait();
        }
    }
}
