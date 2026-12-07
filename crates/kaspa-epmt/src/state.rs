use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use rayon::prelude::*;

use crate::error::{EpmtError, Result};
use crate::hash::{
    compute_leaf_hashes_into, h32, h48, h48_4way, h48_many_into, Hash32, Hash48, Meter, Phase,
    TAG_DPAGE,
    TAG_DROOT, TAG_EPOCH, TAG_HDR,
};
use crate::mmr::{diff_merkle_root, MmrState};
use crate::tree::{batch_fold, build_pmt_from_map, compute_base_id, root_triple, FoldOp, TreeNode};
use crate::{
    pack_u48, schedule_from_params, validate_epoch_width, EpochSchedule, Key, SegmentParams,
    PAGE_SIZE,
};

const REAPER_CHANNEL_CAP: usize = 64;

/// Blocks with fewer changes (removals + additions) than this are diff-hashed serially. Measured on
/// an Apple M1 Max under heavy load (portable BLAKE2b, no SIMD): a 1,000-change block takes about
/// 0.19 ms serially; fork-join on the global pool gave the same median, a 2x to 3x worse mean and
/// 15% to 55% more CPU, and only beat serial in the best case. Serial time reaches ~1 ms near
/// 4,096 changes, which is where splitting the work starts to be worth a pool wake-up.
const PAR_DIFF_MIN_CHANGES: usize = 4096;

#[derive(Debug, Clone)]
pub struct HashedAdd {
    pub key: Key,
    pub entry_len: u32,
    pub leaf_hash: Hash48,
}

#[derive(Debug)]
pub struct DeltaChunk {
    pub parent: Option<Arc<DeltaChunk>>,
    pub block_hash: Hash32,
    pub blue_score: u64,
    pub diff_root: Hash48,
    pub removals: Box<[Key]>,
    pub hashed_adds: Box<[HashedAdd]>,
}

impl Drop for DeltaChunk {
    // Iterative unlink: a delta log holds one chunk per block, so a recursive drop of a long
    // uniquely-owned chain can overflow the stack of the thread that drops it.
    fn drop(&mut self) {
        let mut cur = self.parent.take();
        while let Some(chunk) = cur {
            match Arc::try_unwrap(chunk) {
                Ok(mut c) => cur = c.parent.take(),
                Err(_) => break,
            }
        }
    }
}

pub fn collect_delta_chunks(tail: Option<&Arc<DeltaChunk>>) -> Vec<&Arc<DeltaChunk>> {
    let mut chain: Vec<&Arc<DeltaChunk>> = Vec::new();
    let mut cur = tail;
    while let Some(chunk) = cur {
        chain.push(chunk);
        cur = chunk.parent.as_ref();
    }
    chain.reverse();
    chain
}

/// Threshold above which `net_delta_log` partitions chronologically into 256 MSD radix buckets
/// by `key[0]` so sorting (`key[1..]`) and netting both run in parallel inside L2 cache.
const RADIX_NET_THRESHOLD: usize = 4096;

/// Bytes of a spill record header: `block_hash[32] || u64le(blue_score) || u32le(n_rems) ||
/// u32le(n_adds)`.
pub(crate) const SPILL_RECORD_HEADER_LEN: usize = 48;
/// Bytes of the trailer that ends every spill file: `magic[8] || u64le(record_count) ||
/// digest[32]`, where `digest` is BLAKE2b-256 (personal `EPMT-delta-spill`) of every record byte
/// before the trailer.
pub(crate) const SPILL_TRAILER_LEN: usize = 48;
const SPILL_TRAILER_MAGIC: &[u8; 8] = b"EPMTDSP1";

/// Serializes one block's removals and hashed additions into a record for optional disk spill.
/// Layout: `block_hash[32] || u64le(blue_score) || u32le(n_rems) || u32le(n_adds) ||
/// rems[n_rems * 36] || adds[n_adds * 88]`. The block fields only name the block in errors.
pub(crate) fn encode_delta_spill_record(
    block_hash: &Hash32,
    blue_score: u64,
    removals: &[Key],
    hashed_adds: &[HashedAdd],
) -> Vec<u8> {
    let mut buf =
        Vec::with_capacity(SPILL_RECORD_HEADER_LEN + removals.len() * 36 + hashed_adds.len() * 88);
    buf.extend_from_slice(block_hash);
    buf.extend_from_slice(&blue_score.to_le_bytes());
    buf.extend_from_slice(&(removals.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(hashed_adds.len() as u32).to_le_bytes());
    for k in removals {
        buf.extend_from_slice(k);
    }
    for a in hashed_adds {
        buf.extend_from_slice(&a.key);
        buf.extend_from_slice(&a.entry_len.to_le_bytes());
        buf.extend_from_slice(&a.leaf_hash);
    }
    buf
}

/// Running integrity state of a spill file: the number of records written and the BLAKE2b-256
/// state over their bytes. `trailer` gives the bytes that end the file.
#[derive(Clone)]
pub(crate) struct SpillDigest {
    records: u64,
    hasher: blake2b_simd::State,
}

impl SpillDigest {
    pub(crate) fn new() -> Self {
        Self {
            records: 0,
            hasher: blake2b_simd::Params::new()
                .hash_length(32)
                .personal(b"EPMT-delta-spill")
                .to_state(),
        }
    }

    pub(crate) fn push(&mut self, rec: &[u8]) {
        self.records += 1;
        self.hasher.update(rec);
    }

    pub(crate) fn trailer(&self) -> [u8; SPILL_TRAILER_LEN] {
        let mut out = [0u8; SPILL_TRAILER_LEN];
        out[0..8].copy_from_slice(SPILL_TRAILER_MAGIC);
        out[8..16].copy_from_slice(&self.records.to_le_bytes());
        out[16..48].copy_from_slice(self.hasher.finalize().as_bytes());
        out
    }
}

/// Streams the records of spill file `path` in order, checking its trailer (magic, record count,
/// digest) once the last record has been read. Any altered, truncated or extended file is an
/// error; `f` may already have seen records of such a file, so a caller acts on them only after
/// this returns `Ok`.
pub(crate) fn for_each_spill_record(
    path: &std::path::Path,
    f: &mut dyn FnMut(&Hash32, u64, &[u8]) -> Result<()>,
) -> Result<()> {
    use std::io::Read;
    let rd_err =
        |e: std::io::Error| EpmtError::Storage(format!("read delta spill {}: {e}", path.display()));
    let bad = |what: &str| {
        EpmtError::Storage(format!(
            "delta spill {} failed its integrity check: {what}",
            path.display()
        ))
    };
    let file = std::fs::File::open(path).map_err(rd_err)?;
    let len = file.metadata().map_err(rd_err)?.len();
    if len < SPILL_TRAILER_LEN as u64 {
        return Err(bad("shorter than its trailer"));
    }
    let data_len = len - SPILL_TRAILER_LEN as u64;
    let mut rd = std::io::BufReader::with_capacity(64 * 1024, file);
    let mut digest = SpillDigest::new();
    let mut pos = 0u64;
    let mut hdr = [0u8; SPILL_RECORD_HEADER_LEN];
    let mut body = Vec::new();
    while pos < data_len {
        if data_len - pos < SPILL_RECORD_HEADER_LEN as u64 {
            return Err(bad("truncated record header"));
        }
        rd.read_exact(&mut hdr).map_err(rd_err)?;
        let n_rems = u32::from_le_bytes(hdr[40..44].try_into().unwrap()) as u64;
        let n_adds = u32::from_le_bytes(hdr[44..48].try_into().unwrap()) as u64;
        let body_len = n_rems * 36 + n_adds * 88;
        if data_len - pos - (SPILL_RECORD_HEADER_LEN as u64) < body_len {
            return Err(bad("truncated record body"));
        }
        body.clear();
        body.extend_from_slice(&hdr);
        body.resize(SPILL_RECORD_HEADER_LEN + body_len as usize, 0);
        rd.read_exact(&mut body[SPILL_RECORD_HEADER_LEN..])
            .map_err(rd_err)?;
        digest.push(&body);
        let block_hash: Hash32 = hdr[0..32].try_into().unwrap();
        let blue_score = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
        f(&block_hash, blue_score, &body)?;
        pos += SPILL_RECORD_HEADER_LEN as u64 + body_len;
    }
    let mut trailer = [0u8; SPILL_TRAILER_LEN];
    rd.read_exact(&mut trailer).map_err(rd_err)?;
    if trailer != digest.trailer() {
        return Err(bad("record count or digest does not match its trailer"));
    }
    Ok(())
}

/// Splits the body of a spill record (as passed by `for_each_spill_record`) into its removals
/// and additions.
pub(crate) fn decode_spill_record(rec: &[u8]) -> (Vec<Key>, Vec<HashedAdd>) {
    let n_rems = u32::from_le_bytes(rec[40..44].try_into().unwrap()) as usize;
    let n_adds = u32::from_le_bytes(rec[44..48].try_into().unwrap()) as usize;
    let mut pos = SPILL_RECORD_HEADER_LEN;
    let mut rems = Vec::with_capacity(n_rems);
    for _ in 0..n_rems {
        rems.push(rec[pos..pos + 36].try_into().unwrap());
        pos += 36;
    }
    let mut adds = Vec::with_capacity(n_adds);
    for _ in 0..n_adds {
        adds.push(HashedAdd {
            key: rec[pos..pos + 36].try_into().unwrap(),
            entry_len: u32::from_le_bytes(rec[pos + 36..pos + 40].try_into().unwrap()),
            leaf_hash: rec[pos + 40..pos + 88].try_into().unwrap(),
        });
        pos += 88;
    }
    (rems, adds)
}

/// Decodes and nets the records of spill file `path` using the same 256-way MSD radix algorithm
/// as `net_delta_log`. Holds the whole log in RAM; the fold streams the spill file through
/// `SpillPartition` instead, and this is kept as the reference for its tests.
#[cfg(test)]
pub(crate) fn net_delta_spill_bytes(path: &std::path::Path) -> Result<(Vec<FoldOp>, u64)> {
    let mut chunks: Vec<(Vec<Key>, Vec<HashedAdd>)> = Vec::new();
    for_each_spill_record(path, &mut |_, _, rec| {
        chunks.push(decode_spill_record(rec));
        Ok(())
    })?;
    let slice_refs: Vec<(&[Key], &[HashedAdd])> = chunks
        .iter()
        .map(|(r, a)| (r.as_slice(), a.as_slice()))
        .collect();
    net_delta_slices(&slice_refs)
}

/// Bytes buffered per `key[0]` bucket before it is appended to its partition file.
const SPILL_PART_FLUSH_BYTES: usize = 8 * 1024;
/// Partition event records: `0x00 || key[36]` (removal) or
/// `0x01 || key[36] || u32le(entry_len) || leaf_hash[48]` (addition).
const SPILL_PART_REM_BYTES: usize = 37;
const SPILL_PART_ADD_BYTES: usize = 89;

/// A delta spill file's events split by `key[0]` into up to 256 bucket files under
/// `<spill file>.part/`, each in chronological order. The fold nets and applies one group of
/// buckets at a time, so fold-time memory follows the largest bucket instead of the whole log.
/// The directory is removed on drop, on success and on every error path.
pub(crate) struct SpillPartition {
    dir: std::path::PathBuf,
}

impl Drop for SpillPartition {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl SpillPartition {
    fn bucket_path(&self, b: usize) -> std::path::PathBuf {
        self.dir.join(format!("{b:02x}"))
    }

    fn append(&self, b: usize, buf: &mut Vec<u8>) -> Result<()> {
        use std::io::Write;
        let path = self.bucket_path(b);
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut f| f.write_all(buf))
            .map_err(|e| EpmtError::Storage(format!("write spill partition {}: {e}", path.display())))?;
        buf.clear();
        Ok(())
    }

    /// Streams `spill_path` once through a bounded reader and writes its events to the bucket
    /// files. Peak memory is the reader buffer, one record and at most 256 flush buffers (about
    /// 2 MiB). The file's trailer is checked before this returns, so an altered or truncated file
    /// is an error and is never folded.
    pub(crate) fn build(spill_path: &std::path::Path) -> Result<Self> {
        let mut dir = spill_path.as_os_str().to_owned();
        dir.push(".part");
        let part = SpillPartition { dir: dir.into() };
        let _ = std::fs::remove_dir_all(&part.dir);
        std::fs::create_dir_all(&part.dir).map_err(|e| {
            EpmtError::Storage(format!(
                "create spill partition {}: {e}",
                part.dir.display()
            ))
        })?;
        let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); 256];
        for_each_spill_record(spill_path, &mut |_, _, rec| {
            let n_rems = u32::from_le_bytes(rec[40..44].try_into().unwrap()) as usize;
            let mut pos = SPILL_RECORD_HEADER_LEN;
            let mut event = |tag: u8, ev: &[u8]| -> Result<()> {
                let b = ev[0] as usize;
                if bufs[b].capacity() == 0 {
                    // Sized so a buffer never reallocates before its flush.
                    bufs[b].reserve_exact(SPILL_PART_FLUSH_BYTES + SPILL_PART_ADD_BYTES);
                }
                bufs[b].push(tag);
                bufs[b].extend_from_slice(ev);
                if bufs[b].len() >= SPILL_PART_FLUSH_BYTES {
                    part.append(b, &mut bufs[b])?;
                }
                Ok(())
            };
            for _ in 0..n_rems {
                event(0x00, &rec[pos..pos + 36])?;
                pos += 36;
            }
            while pos < rec.len() {
                event(0x01, &rec[pos..pos + 88])?;
                pos += 88;
            }
            Ok(())
        })?;
        for (b, buf) in bufs.iter_mut().enumerate() {
            if !buf.is_empty() {
                part.append(b, buf)?;
            }
        }
        Ok(part)
    }

    /// Nets the events whose `key[0]` lies in `lo..=hi`, returning fold ops in key order.
    /// Chronological order is kept per key, so the result equals the matching key range of
    /// `net_delta_log` over the same events (same cancellations, same `RecreatedSpentKey`).
    pub(crate) fn net_range(&self, lo: u8, hi: u8) -> Result<(Vec<FoldOp>, u64)> {
        let mut raw = Vec::new();
        for b in lo as usize..=hi as usize {
            let path = self.bucket_path(b);
            match std::fs::read(&path) {
                Ok(bytes) => raw.extend_from_slice(&bytes),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(EpmtError::Storage(format!(
                        "read spill partition {}: {e}",
                        path.display()
                    )))
                }
            }
        }
        if raw.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let corrupt = || EpmtError::Storage("malformed spill partition record".into());
        let mut adds: Vec<HashedAdd> = Vec::new();
        let mut n_events = 0usize;
        let mut pos = 0usize;
        while pos < raw.len() {
            let len = match raw[pos] {
                0x00 => SPILL_PART_REM_BYTES,
                0x01 => SPILL_PART_ADD_BYTES,
                _ => return Err(corrupt()),
            };
            if pos + len > raw.len() {
                return Err(corrupt());
            }
            if len == SPILL_PART_ADD_BYTES {
                let r = &raw[pos + 1..pos + len];
                adds.push(HashedAdd {
                    key: r[0..36].try_into().unwrap(),
                    entry_len: u32::from_le_bytes(r[36..40].try_into().unwrap()),
                    leaf_hash: r[40..88].try_into().unwrap(),
                });
            }
            n_events += 1;
            pos += len;
        }
        let mut events: Vec<(Key, Option<&HashedAdd>)> = Vec::with_capacity(n_events);
        let mut next_add = adds.iter();
        pos = 0;
        while pos < raw.len() {
            if raw[pos] == 0x00 {
                events.push((raw[pos + 1..pos + 37].try_into().unwrap(), None));
                pos += SPILL_PART_REM_BYTES;
            } else {
                let a = next_add.next().ok_or_else(corrupt)?;
                events.push((a.key, Some(a)));
                pos += SPILL_PART_ADD_BYTES;
            }
        }
        drop(raw);
        events.sort_by(|a, b| a.0.cmp(&b.0));
        let mut ops = Vec::with_capacity(events.len());
        let cancelled = net_sorted_bucket(&events, &mut ops)?;
        Ok((ops, cancelled))
    }
}

#[inline]
fn net_sorted_bucket(
    events: &[(Key, Option<&HashedAdd>)],
    ops_out: &mut Vec<FoldOp>,
) -> Result<u64> {
    let mut cancelled = 0u64;
    for run in events.chunk_by(|a, b| a.0 == b.0) {
        // Per-key net state: `None` absent, `Some(None)` removed, `Some(Some(add))` added.
        let mut net: Option<Option<&HashedAdd>> = None;
        for &(_, ev) in run {
            net = match (net, ev) {
                (Some(Some(_)), None) => {
                    cancelled += 1;
                    None
                }
                (_, None) => Some(None),
                (Some(None), Some(_)) => return Err(EpmtError::RecreatedSpentKey),
                (_, Some(a)) => Some(Some(a)),
            };
        }
        match net {
            Some(None) => ops_out.push(FoldOp::remove(run[0].0)),
            Some(Some(a)) => ops_out.push(FoldOp::add(a.key, a.entry_len, a.leaf_hash)),
            None => {}
        }
    }
    Ok(cancelled)
}

fn net_delta_slices(chunks: &[(&[Key], &[HashedAdd])]) -> Result<(Vec<FoldOp>, u64)> {
    let total: usize = chunks.iter().map(|(r, a)| r.len() + a.len()).sum();
    if total == 0 {
        return Ok((Vec::new(), 0));
    }

    if total < RADIX_NET_THRESHOLD {
        // `None` marks a removal, `Some(add)` an addition; push order is chronological.
        let mut events: Vec<(Key, Option<&HashedAdd>)> = Vec::with_capacity(total);
        for &(rems, adds) in chunks {
            events.extend(rems.iter().map(|&k| (k, None)));
            events.extend(adds.iter().map(|a| (a.key, Some(a))));
        }
        events.sort_by(|a, b| a.0.cmp(&b.0));
        let mut ops = Vec::with_capacity(events.len());
        let cancelled = net_sorted_bucket(&events, &mut ops)?;
        return Ok((ops, cancelled));
    }

    // 256-way MSD radix partition by `key[0]` preserves chronological order within every bucket,
    // eliminates the global merge-sort scratch buffer, and runs both sort (`key[1..]`) and netting
    // in parallel across L2-cache-resident buckets.
    let mut counts = [0usize; 256];
    for &(rems, adds) in chunks {
        for k in rems {
            counts[k[0] as usize] += 1;
        }
        for a in adds {
            counts[a.key[0] as usize] += 1;
        }
    }
    let mut buckets: Vec<Vec<(Key, Option<&HashedAdd>)>> =
        counts.iter().map(|&c| Vec::with_capacity(c)).collect();
    for &(rems, adds) in chunks {
        for &k in rems {
            buckets[k[0] as usize].push((k, None));
        }
        for a in adds {
            buckets[a.key[0] as usize].push((a.key, Some(a)));
        }
    }

    let bucket_results: Result<Vec<(Vec<FoldOp>, u64)>> = buckets
        .into_par_iter()
        .map(|mut b| {
            if b.is_empty() {
                return Ok((Vec::new(), 0u64));
            }
            // Stable sort on bytes 1..36 (byte 0 is identical within the bucket).
            b.sort_by(|x, y| x.0[1..].cmp(&y.0[1..]));
            let mut local_ops = Vec::with_capacity(b.len());
            let local_cancelled = net_sorted_bucket(&b, &mut local_ops)?;
            Ok((local_ops, local_cancelled))
        })
        .collect();
    let bucket_results = bucket_results?;

    let total_ops: usize = bucket_results.iter().map(|(v, _)| v.len()).sum();
    let mut ops = Vec::with_capacity(total_ops);
    let mut cancelled = 0u64;
    for (mut b_ops, b_c) in bucket_results {
        ops.append(&mut b_ops);
        cancelled += b_c;
    }
    Ok((ops, cancelled))
}

/// Chronologically nets a linked `DeltaChunk` chain once when an epoch folds.
/// For epochs with `>= 4,096` events, uses a 256-way MSD radix partition so both stable sorting
/// and run-netting execute in parallel inside L2-cache-sized buckets with no global merge buffer.
/// Rejects recreating a previously removed outpoint within the same delta chain.
pub fn net_delta_log(tail: Option<&Arc<DeltaChunk>>) -> Result<(Vec<FoldOp>, u64)> {
    let chain = collect_delta_chunks(tail);
    let slices: Vec<(&[Key], &[HashedAdd])> = chain
        .iter()
        .map(|c| (c.removals.as_ref(), c.hashed_adds.as_ref()))
        .collect();
    net_delta_slices(&slices)
}

pub fn encode_rem_page(chunk: &[Key]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(2 + chunk.len() * 37);
    buf.push(0x00);
    buf.push(chunk.len() as u8);
    for k in chunk {
        buf.push(0x00);
        buf.extend_from_slice(k);
    }
    buf
}

pub fn encode_add_page(chunk: &[HashedAdd]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(2 + chunk.len() * 89);
    buf.push(0x01);
    buf.push(chunk.len() as u8);
    for a in chunk {
        buf.push(0x01);
        buf.extend_from_slice(&a.key);
        buf.extend_from_slice(&a.entry_len.to_le_bytes());
        buf.extend_from_slice(&a.leaf_hash);
    }
    buf
}

/// Critical-path O(1)-per-mutation diff hashing (Spec v2.4, Merkleized 16-event pages):
/// computes canonical `leaf_hash` ONCE via 4-way SIMD (`KUTXO/leaf_in` for <= 88 B,
/// `KUTXO/rec` + `KUTXO/leaf_h` for > 88 B) and hashes 16-event Merkleized pages from stack buffers.
pub fn hash_block_diff(
    removals: &[Key],
    additions: &[(Key, Vec<u8>)],
    meter: Option<&Meter>,
) -> Result<(Option<Hash48>, Vec<Key>, Vec<HashedAdd>)> {
    hash_block_diff_slices(removals, additions, meter)
}

/// Zero-allocation generic variant of [`hash_block_diff`] accepting any `E: AsRef<[u8]> + Sync`
/// (such as [`crate::InlineEntryBuf`] or `&[u8]`) to avoid per-UTXO heap allocations on the
/// block-validation critical path.
pub fn hash_block_diff_slices<E: AsRef<[u8]> + Sync>(
    removals: &[Key],
    additions: &[(Key, E)],
    meter: Option<&Meter>,
) -> Result<(Option<Hash48>, Vec<Key>, Vec<HashedAdd>)> {
    if removals.is_empty() && additions.is_empty() {
        return Ok((None, Vec::new(), Vec::new()));
    }

    let mut rems: Vec<Key> = removals.to_vec();
    let mut add_indices: Vec<usize> = (0..additions.len()).collect();

    if rems.len() + add_indices.len() >= PAR_DIFF_MIN_CHANGES {
        rayon::join(
            || rems.sort_unstable(),
            || add_indices.sort_unstable_by(|&a, &b| additions[a].0.cmp(&additions[b].0)),
        );
    } else {
        rems.sort_unstable();
        add_indices.sort_unstable_by(|&a, &b| additions[a].0.cmp(&additions[b].0));
    }

    for w in rems.windows(2) {
        if w[0] == w[1] {
            return Err(EpmtError::DuplicateRemovalKey);
        }
    }
    for w in add_indices.windows(2) {
        if additions[w[0]].0 == additions[w[1]].0 {
            return Err(EpmtError::DuplicateAdditionKey);
        }
    }

    let (mut ri, mut ai) = (0usize, 0usize);
    while ri < rems.len() && ai < add_indices.len() {
        match rems[ri].cmp(&additions[add_indices[ai]].0) {
            std::cmp::Ordering::Equal => return Err(EpmtError::OverlappingDiffKey),
            std::cmp::Ordering::Less => ri += 1,
            std::cmp::Ordering::Greater => ai += 1,
        }
    }

    // Spec 6 step 4: a diff whose page list exceeds MAX_DIFF_PAGES could be committed but never
    // proven, so the block is rejected here.
    let n_pages = rems.len().div_ceil(PAGE_SIZE) + add_indices.len().div_ceil(PAGE_SIZE);
    if n_pages > kaspa_epmt_verify::MAX_DIFF_PAGES {
        return Err(EpmtError::DiffTooManyPages {
            pages: n_pages,
            max: kaspa_epmt_verify::MAX_DIFF_PAGES,
        });
    }

    let mut hashed_adds: Vec<HashedAdd> = Vec::with_capacity(add_indices.len());
    for &idx in &add_indices {
        let entry_bytes = additions[idx].1.as_ref();
        // Spec 4.2: only valid entries are committed (checked in key order).
        kaspa_epmt_verify::validate_entry(entry_bytes)?;
        let elen = u32::try_from(entry_bytes.len())
            .map_err(|_| EpmtError::EntryTooLarge(entry_bytes.len()))?;
        hashed_adds.push(HashedAdd {
            key: additions[idx].0,
            entry_len: elen,
            leaf_hash: [0u8; 48],
        });
    }

    // Zero-nested-alloc 4-way SIMD leaf hashing directly into `hashed_adds`, 64 adds per batch
    let hash_leaf_batch = |idx_chunk: &[usize], out_chunk: &mut [HashedAdd]| -> Result<()> {
        let mut pairs = [([0u8; 36], b"" as &[u8]); 64];
        let mut hashes = [[0u8; 48]; 64];
        let len = idx_chunk.len();
        for (slot, &idx) in pairs[..len].iter_mut().zip(idx_chunk.iter()) {
            *slot = (additions[idx].0, additions[idx].1.as_ref());
        }
        compute_leaf_hashes_into(&pairs[..len], &mut hashes[..len], meter, Phase::Critical)?;
        for (dst, lh) in out_chunk.iter_mut().zip(hashes[..len].iter()) {
            dst.leaf_hash = *lh;
        }
        Ok(())
    };
    if add_indices.len() >= PAR_DIFF_MIN_CHANGES / 2 {
        add_indices
            .par_chunks(64)
            .zip(hashed_adds.par_chunks_mut(64))
            .try_for_each(|(idx_chunk, out_chunk)| hash_leaf_batch(idx_chunk, out_chunk))?;
    } else {
        for (idx_chunk, out_chunk) in add_indices.chunks(64).zip(hashed_adds.chunks_mut(64)) {
            hash_leaf_batch(idx_chunk, out_chunk)?;
        }
    }

    // Zero-slab stack-buffered 4-way SIMD diff page hashing (eliminates 5 heap allocs/block).
    let n_rem_pages = rems.len().div_ceil(PAGE_SIZE);
    let n_add_pages = hashed_adds.len().div_ceil(PAGE_SIZE);
    let mut all_pages = vec![[0u8; 48]; n_rem_pages + n_add_pages];
    let (rem_hashes_out, add_hashes_out) = all_pages.split_at_mut(n_rem_pages);
    let use_par = rems.len() + hashed_adds.len() >= PAR_DIFF_MIN_CHANGES;

    hash_rem_pages_stack(&rems, rem_hashes_out, meter, use_par);
    hash_add_pages_stack(&hashed_adds, add_hashes_out, meter, use_par);

    let page_root = diff_merkle_root(&all_pages, meter, Phase::Critical)?;
    let mut droot_pre = [0u8; 56];
    let n_rems_u32 = u32::try_from(rems.len()).map_err(|_| EpmtError::EntryTooLarge(rems.len()))?;
    let n_adds_u32 =
        u32::try_from(hashed_adds.len()).map_err(|_| EpmtError::EntryTooLarge(hashed_adds.len()))?;
    droot_pre[0..4].copy_from_slice(&n_rems_u32.to_le_bytes());
    droot_pre[4..8].copy_from_slice(&n_adds_u32.to_le_bytes());
    droot_pre[8..56].copy_from_slice(&page_root);
    let root = h48(TAG_DROOT, &droot_pre, meter, Phase::Critical);
    Ok((Some(root), rems, hashed_adds))
}

const REM_PAGE_MAX_BYTES: usize = 2 + PAGE_SIZE * 37; // 594 B
const ADD_PAGE_MAX_BYTES: usize = 2 + PAGE_SIZE * 89; // 1,426 B

#[inline]
fn fill_rem_page_buf(chunk: &[Key], buf: &mut [u8; REM_PAGE_MAX_BYTES]) -> usize {
    buf[0] = 0x00;
    buf[1] = chunk.len() as u8;
    let mut pos = 2usize;
    for k in chunk {
        buf[pos] = 0x00;
        buf[pos + 1..pos + 37].copy_from_slice(k);
        pos += 37;
    }
    pos
}

#[inline]
fn fill_add_page_buf(chunk: &[HashedAdd], buf: &mut [u8; ADD_PAGE_MAX_BYTES]) -> usize {
    buf[0] = 0x01;
    buf[1] = chunk.len() as u8;
    let mut pos = 2usize;
    for a in chunk {
        buf[pos] = 0x01;
        buf[pos + 1..pos + 37].copy_from_slice(&a.key);
        buf[pos + 37..pos + 41].copy_from_slice(&a.entry_len.to_le_bytes());
        buf[pos + 41..pos + 89].copy_from_slice(&a.leaf_hash);
        pos += 89;
    }
    pos
}

fn hash_rem_pages_group(rems_group: &[Key], out_group: &mut [Hash48], meter: Option<&Meter>) {
    let mut bufs = [[0u8; REM_PAGE_MAX_BYTES]; 4];
    let mut lens = [0usize; 4];
    let mut n = 0usize;
    for chunk in rems_group.chunks(PAGE_SIZE) {
        lens[n] = fill_rem_page_buf(chunk, &mut bufs[n]);
        n += 1;
    }
    if n == 4 {
        let h = h48_4way(
            TAG_DPAGE,
            [
                &bufs[0][..lens[0]],
                &bufs[1][..lens[1]],
                &bufs[2][..lens[2]],
                &bufs[3][..lens[3]],
            ],
            meter,
            Phase::Critical,
        );
        out_group[..4].copy_from_slice(&h);
    } else if n > 0 {
        let mut slices = [b"" as &[u8]; 4];
        for i in 0..n {
            slices[i] = &bufs[i][..lens[i]];
        }
        h48_many_into(TAG_DPAGE, &slices[..n], &mut out_group[..n], meter, Phase::Critical);
    }
}

fn hash_add_pages_group(adds_group: &[HashedAdd], out_group: &mut [Hash48], meter: Option<&Meter>) {
    let mut bufs = [[0u8; ADD_PAGE_MAX_BYTES]; 4];
    let mut lens = [0usize; 4];
    let mut n = 0usize;
    for chunk in adds_group.chunks(PAGE_SIZE) {
        lens[n] = fill_add_page_buf(chunk, &mut bufs[n]);
        n += 1;
    }
    if n == 4 {
        let h = h48_4way(
            TAG_DPAGE,
            [
                &bufs[0][..lens[0]],
                &bufs[1][..lens[1]],
                &bufs[2][..lens[2]],
                &bufs[3][..lens[3]],
            ],
            meter,
            Phase::Critical,
        );
        out_group[..4].copy_from_slice(&h);
    } else if n > 0 {
        let mut slices = [b"" as &[u8]; 4];
        for i in 0..n {
            slices[i] = &bufs[i][..lens[i]];
        }
        h48_many_into(TAG_DPAGE, &slices[..n], &mut out_group[..n], meter, Phase::Critical);
    }
}

fn hash_rem_pages_stack(rems: &[Key], out: &mut [Hash48], meter: Option<&Meter>, parallel: bool) {
    if rems.is_empty() {
        return;
    }
    let group_elems = PAGE_SIZE * 4;
    if parallel && out.len() >= 16 {
        rems.par_chunks(group_elems)
            .zip(out.par_chunks_mut(4))
            .for_each(|(r_grp, o_grp)| hash_rem_pages_group(r_grp, o_grp, meter));
    } else {
        for (r_grp, o_grp) in rems.chunks(group_elems).zip(out.chunks_mut(4)) {
            hash_rem_pages_group(r_grp, o_grp, meter);
        }
    }
}

fn hash_add_pages_stack(
    adds: &[HashedAdd],
    out: &mut [Hash48],
    meter: Option<&Meter>,
    parallel: bool,
) {
    if adds.is_empty() {
        return;
    }
    let group_elems = PAGE_SIZE * 4;
    if parallel && out.len() >= 16 {
        adds.par_chunks(group_elems)
            .zip(out.par_chunks_mut(4))
            .for_each(|(a_grp, o_grp)| hash_add_pages_group(a_grp, o_grp, meter));
    } else {
        for (a_grp, o_grp) in adds.chunks(group_elems).zip(out.chunks_mut(4)) {
            hash_add_pages_group(a_grp, o_grp, meter);
        }
    }
}

pub fn compute_epoch_anchor(
    epoch_id: u64,
    base_block_hash: &Hash32,
    base_blue_score: u64,
    base_id: &Hash48,
    delta_prev_tail: &Hash48,
    meter: Option<&Meter>,
    phase: Phase,
) -> Hash48 {
    let mut pre = [0u8; 144];
    pre[0..8].copy_from_slice(&epoch_id.to_le_bytes());
    pre[8..40].copy_from_slice(base_block_hash);
    pre[40..48].copy_from_slice(&base_blue_score.to_le_bytes());
    pre[48..96].copy_from_slice(base_id);
    pre[96..144].copy_from_slice(delta_prev_tail);
    h48(TAG_EPOCH, &pre, meter, phase)
}

pub fn compute_header_commitment(
    epoch_anchor: &Hash48,
    delta_curr_tail: &Hash48,
    meter: Option<&Meter>,
    phase: Phase,
) -> Hash32 {
    let mut pre = [0u8; 96];
    pre[0..48].copy_from_slice(epoch_anchor);
    pre[48..96].copy_from_slice(delta_curr_tail);
    h32(TAG_HDR, &pre, meter, phase)
}

pub(crate) fn fold_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::env::var("EPMT_FOLD_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0)
            .unwrap_or(1);
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("epmt-fold-{i}"))
            .build()
            .expect("epmt fold pool")
    })
}

/// Runs a background fold job, turning a panic inside it into `EpmtError::FoldPanicked`. A job
/// spawned on `fold_pool` that panics would otherwise abort the process (the pool has no panic
/// handler) and leave its waiter without a result.
pub(crate) fn catch_fold_panic<T>(job: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).unwrap_or_else(|payload| {
        let msg = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "non-string panic payload".to_string());
        Err(EpmtError::FoldPanicked(msg))
    })
}

enum ReaperMsg {
    DropTrees {
        base_tree: Option<Arc<TreeNode>>,
        delta_prev_log: Option<Arc<DeltaChunk>>,
        delta_curr_log: Option<Arc<DeltaChunk>>,
        pending: Option<Arc<PendingFold>>,
    },
    Barrier(Arc<(Mutex<bool>, Condvar)>),
}

fn reaper_tx() -> &'static Mutex<SyncSender<ReaperMsg>> {
    static TX: OnceLock<Mutex<SyncSender<ReaperMsg>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<ReaperMsg>(REAPER_CHANNEL_CAP);
        std::thread::Builder::new()
            .name("epmt-reaper".into())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        ReaperMsg::DropTrees {
                            base_tree,
                            delta_prev_log,
                            delta_curr_log,
                            pending,
                        } => {
                            drop(pending);
                            drop(delta_curr_log);
                            drop(delta_prev_log);
                            drop(base_tree);
                        }
                        ReaperMsg::Barrier(pair) => {
                            let (lock, cv) = &*pair;
                            let mut done = lock.lock().unwrap();
                            *done = true;
                            cv.notify_all();
                        }
                    }
                }
            })
            .expect("epmt reaper thread");
        Mutex::new(tx)
    })
}

pub fn flush_background_reaper() {
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    let _ = reaper_tx()
        .lock()
        .unwrap()
        .send(ReaperMsg::Barrier(Arc::clone(&pair)));
    let (lock, cv) = &*pair;
    let mut done = lock.lock().unwrap();
    while !*done {
        done = cv.wait(done).unwrap();
    }
}

#[derive(Debug)]
pub struct PendingFold {
    state: Mutex<Option<Result<(Option<Arc<TreeNode>>, Hash48, u64)>>>,
    cv: Condvar,
}

impl PendingFold {
    pub fn spawn(
        base_tree: Option<Arc<TreeNode>>,
        delta_prev_log: Option<Arc<DeltaChunk>>,
        meter: Option<Arc<Meter>>,
    ) -> Arc<Self> {
        let handle = Arc::new(Self {
            state: Mutex::new(None),
            cv: Condvar::new(),
        });
        let worker_handle = Arc::clone(&handle);
        fold_pool().spawn(move || {
            let m_ref = meter.as_deref();
            let res = catch_fold_panic(|| {
                let (ops, cancelled) = net_delta_log(delta_prev_log.as_ref())?;
                let next_tree = batch_fold(base_tree.as_ref(), &ops, m_ref, Phase::Background)?;
                let next_base_id = compute_base_id(next_tree.as_ref(), m_ref, Phase::Background)?;
                Ok((next_tree, next_base_id, cancelled))
            });
            let mut guard = worker_handle.state.lock().unwrap();
            *guard = Some(res);
            worker_handle.cv.notify_all();
        });
        handle
    }

    pub fn wait(&self) -> Result<(Option<Arc<TreeNode>>, Hash48, u64)> {
        let mut guard = self.state.lock().unwrap();
        while guard.is_none() {
            guard = self.cv.wait(guard).unwrap();
        }
        guard.as_ref().unwrap().clone()
    }

    pub fn is_ready(&self) -> bool {
        self.state.lock().unwrap().is_some()
    }
}

#[derive(Debug, Clone)]
pub struct EpmtState {
    /// `epoch_width`, `ghostdag_k` and `finality_depth` are the parameters of the schedule segment
    /// in force at genesis (the `from_genesis` arguments). `schedule` maps blue scores to epochs.
    pub epoch_width: u64,
    pub ghostdag_k: u64,
    pub finality_depth: u64,
    pub schedule: Arc<EpochSchedule>,
    pub epoch_id: u64,
    pub last_blue_score: u64,
    pub base_tree: Option<Arc<TreeNode>>,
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
    pub pending_next_base: Option<Arc<PendingFold>>,
    pub async_pipeline: bool,
}

impl Drop for EpmtState {
    fn drop(&mut self) {
        let should_offload = matches!(self.base_tree, Some(ref a) if Arc::strong_count(a) == 1)
            || matches!(self.delta_prev_log, Some(ref a) if Arc::strong_count(a) == 1)
            || matches!(self.delta_curr_log, Some(ref a) if Arc::strong_count(a) == 1)
            || matches!(self.pending_next_base, Some(ref a) if Arc::strong_count(a) == 1);

        if should_offload {
            let msg = ReaperMsg::DropTrees {
                base_tree: self.base_tree.take(),
                delta_prev_log: self.delta_prev_log.take(),
                delta_curr_log: self.delta_curr_log.take(),
                pending: self.pending_next_base.take(),
            };
            if let Ok(tx) = reaper_tx().lock() {
                let _ = tx.send(msg);
            }
        }
    }
}

impl EpmtState {
    /// Single-segment engine: `epoch_id(b) = b / epoch_width`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_genesis(
        initial_utxos: &BTreeMap<Key, Vec<u8>>,
        genesis_block_hash: Hash32,
        blue_score: u64,
        epoch_width: u64,
        ghostdag_k: u64,
        finality_depth: u64,
        meter: Option<&Meter>,
    ) -> Result<Self> {
        validate_epoch_width(epoch_width, ghostdag_k, finality_depth)?;
        let schedule = EpochSchedule::single(epoch_width)?;
        Self::genesis_inner(
            initial_utxos,
            genesis_block_hash,
            blue_score,
            schedule,
            SegmentParams {
                start_blue_score: 0,
                epoch_width,
                ghostdag_k,
                finality_depth,
            },
            meter,
        )
    }

    /// Engine under a consensus epoch schedule, validated with [`EpochSchedule::new`]
    /// (GHOSTDAG k and finality-depth rules per segment).
    pub fn from_genesis_with_schedule(
        initial_utxos: &BTreeMap<Key, Vec<u8>>,
        genesis_block_hash: Hash32,
        blue_score: u64,
        segments: &[SegmentParams],
        meter: Option<&Meter>,
    ) -> Result<Self> {
        let (schedule, at) = schedule_from_params(segments, blue_score)?;
        Self::genesis_inner(initial_utxos, genesis_block_hash, blue_score, schedule, at, meter)
    }

    fn genesis_inner(
        initial_utxos: &BTreeMap<Key, Vec<u8>>,
        genesis_block_hash: Hash32,
        blue_score: u64,
        schedule: EpochSchedule,
        at: SegmentParams,
        meter: Option<&Meter>,
    ) -> Result<Self> {
        let epoch_id = schedule.epoch_id(blue_score);
        let base_tree = build_pmt_from_map(initial_utxos, meter, Phase::Background)?;
        let base_id = compute_base_id(base_tree.as_ref(), meter, Phase::Background)?;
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
        Ok(Self {
            epoch_width: at.epoch_width,
            ghostdag_k: at.ghostdag_k,
            finality_depth: at.finality_depth,
            schedule: Arc::new(schedule),
            epoch_id,
            last_blue_score: blue_score,
            base_tree,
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
            pending_next_base: None,
            async_pipeline: true,
        })
    }

    pub fn with_async_pipeline(mut self, enabled: bool) -> Self {
        self.async_pipeline = enabled;
        self
    }

    pub fn advance_block(
        &self,
        block_hash: Hash32,
        blue_score: u64,
        removals: &[Key],
        additions: &[(Key, Vec<u8>)],
        meter: Option<Arc<Meter>>,
    ) -> Result<Self> {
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

        let (diff_root, rems_sorted, hashed_adds) = hash_block_diff(removals, additions, m_ref)?;
        let (next_curr_mmr, next_curr_log) = match diff_root {
            None => (self.delta_curr_mmr.clone(), self.delta_curr_log.clone()),
            Some(droot) => {
                let mmr =
                    self.delta_curr_mmr
                        .append(&block_hash, blue_score, &droot, m_ref, Phase::Critical);
                let chunk = Some(Arc::new(DeltaChunk {
                    parent: self.delta_curr_log.clone(),
                    block_hash,
                    blue_score,
                    diff_root: droot,
                    removals: rems_sorted.into_boxed_slice(),
                    hashed_adds: hashed_adds.into_boxed_slice(),
                }));
                (mmr, chunk)
            }
        };

        if de == 0 {
            let next_curr_tail = next_curr_mmr.root;
            let utxo_commitment = compute_header_commitment(
                &self.epoch_anchor,
                &next_curr_tail,
                m_ref,
                Phase::Critical,
            );
            return Ok(Self {
                epoch_width: self.epoch_width,
                ghostdag_k: self.ghostdag_k,
                finality_depth: self.finality_depth,
                schedule: Arc::clone(&self.schedule),
                epoch_id: new_epoch,
                last_blue_score: blue_score,
                base_tree: self.base_tree.clone(),
                base_block_hash: self.base_block_hash,
                base_blue_score: self.base_blue_score,
                base_id: self.base_id,
                opening_block_hash: self.opening_block_hash,
                opening_blue_score: self.opening_blue_score,
                delta_prev_mmr: self.delta_prev_mmr.clone(),
                delta_curr_mmr: next_curr_mmr,
                delta_prev_tail: self.delta_prev_tail,
                delta_curr_tail: next_curr_tail,
                epoch_anchor: self.epoch_anchor,
                utxo_commitment,
                delta_prev_log: self.delta_prev_log.clone(),
                delta_curr_log: next_curr_log,
                delta_curr_gross_mutations: self.delta_curr_gross_mutations + block_muts,
                cancelled_total: self.cancelled_total,
                pending_next_base: self.pending_next_base.clone(),
                async_pipeline: self.async_pipeline,
            });
        }

        let (new_base, new_base_id, c) = if let Some(ref pending) = self.pending_next_base {
            pending.wait()?
        } else if self.delta_prev_log.is_none() {
            (self.base_tree.clone(), self.base_id, 0)
        } else {
            let (ops, c) = net_delta_log(self.delta_prev_log.as_ref())?;
            let t = batch_fold(self.base_tree.as_ref(), &ops, m_ref, Phase::Background)?;
            let bid = compute_base_id(t.as_ref(), m_ref, Phase::Background)?;
            (t, bid, c)
        };

        let new_base_hash = self.opening_block_hash;
        let new_base_bs = self.opening_blue_score;
        let empty_mmr = MmrState::empty();
        let promoted_prev_tail = next_curr_mmr.root;
        let new_anchor = compute_epoch_anchor(
            new_epoch,
            &new_base_hash,
            new_base_bs,
            &new_base_id,
            &promoted_prev_tail,
            m_ref,
            Phase::Background,
        );
        let utxo_commitment =
            compute_header_commitment(&new_anchor, &empty_mmr.root, m_ref, Phase::Critical);

        let pending_next_base = if self.async_pipeline && next_curr_log.is_some() {
            Some(PendingFold::spawn(
                new_base.clone(),
                next_curr_log.clone(),
                meter.clone(),
            ))
        } else {
            None
        };

        Ok(Self {
            epoch_width: self.epoch_width,
            ghostdag_k: self.ghostdag_k,
            finality_depth: self.finality_depth,
            schedule: Arc::clone(&self.schedule),
            epoch_id: new_epoch,
            last_blue_score: blue_score,
            base_tree: new_base,
            base_block_hash: new_base_hash,
            base_blue_score: new_base_bs,
            base_id: new_base_id,
            opening_block_hash: block_hash,
            opening_blue_score: blue_score,
            delta_prev_mmr: next_curr_mmr,
            delta_curr_mmr: empty_mmr.clone(),
            delta_prev_tail: promoted_prev_tail,
            delta_curr_tail: empty_mmr.root,
            epoch_anchor: new_anchor,
            utxo_commitment,
            delta_prev_log: next_curr_log,
            delta_curr_log: None,
            delta_curr_gross_mutations: 0,
            cancelled_total: self.cancelled_total + c,
            pending_next_base,
            async_pipeline: self.async_pipeline,
        })
    }

    pub fn base_triple(&self) -> (Hash48, u64, u64) {
        root_triple(self.base_tree.as_ref())
    }

    pub fn epoch_opening(&self) -> Result<[u8; 196]> {
        let (h, count, nbytes) = self.base_triple();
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

struct CoordinatorInner {
    states: HashMap<Hash32, Arc<EpmtState>>,
    order: VecDeque<Hash32>,
}

pub struct EpochCoordinator {
    inner: RwLock<CoordinatorInner>,
    max_retained: usize,
}

impl EpochCoordinator {
    pub fn new(max_retained: usize) -> Self {
        let cap = max_retained.max(16);
        Self {
            inner: RwLock::new(CoordinatorInner {
                states: HashMap::with_capacity(cap),
                order: VecDeque::with_capacity(cap),
            }),
            max_retained: cap,
        }
    }

    pub fn insert(&self, block_hash: Hash32, state: Arc<EpmtState>) {
        let mut g = self.inner.write().unwrap();
        if g.states.contains_key(&block_hash) {
            g.states.insert(block_hash, state);
            return;
        }
        while g.states.len() >= self.max_retained {
            if let Some(oldest) = g.order.pop_front() {
                g.states.remove(&oldest);
            } else {
                break;
            }
        }
        g.states.insert(block_hash, state);
        g.order.push_back(block_hash);
    }

    pub fn get(&self, block_hash: &Hash32) -> Option<Arc<EpmtState>> {
        self.inner.read().unwrap().states.get(block_hash).cloned()
    }

    pub fn len(&self) -> usize {
        self.inner.read().unwrap().states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use std::collections::hash_map::Entry;

    /// A plain netting implementation (SipHash `HashMap` netting, then collect and sort), used as
    /// the reference for `net_delta_log_matches_hashmap_reference`.
    fn net_delta_log_hashmap(tail: Option<&Arc<DeltaChunk>>) -> Result<(Vec<FoldOp>, u64)> {
        let chain = collect_delta_chunks(tail);

        let approx_cap: usize = chain
            .iter()
            .map(|c| c.removals.len() + c.hashed_adds.len())
            .sum();
        let mut net_map: HashMap<Key, FoldOp> = HashMap::with_capacity(approx_cap);
        let mut cancelled = 0u64;

        for chunk in chain {
            for &k in chunk.removals.iter() {
                match net_map.entry(k) {
                    Entry::Occupied(mut occ) => {
                        if occ.get().is_add {
                            occ.remove();
                            cancelled += 1;
                        } else {
                            occ.insert(FoldOp::remove(k));
                        }
                    }
                    Entry::Vacant(vac) => {
                        vac.insert(FoldOp::remove(k));
                    }
                }
            }
            for a in chunk.hashed_adds.iter() {
                match net_map.entry(a.key) {
                    Entry::Occupied(mut occ) => {
                        if !occ.get().is_add {
                            return Err(EpmtError::RecreatedSpentKey);
                        }
                        occ.insert(FoldOp::add(a.key, a.entry_len, a.leaf_hash));
                    }
                    Entry::Vacant(vac) => {
                        vac.insert(FoldOp::add(a.key, a.entry_len, a.leaf_hash));
                    }
                }
            }
        }

        let mut ops: Vec<FoldOp> = net_map.into_values().collect();
        if ops.len() >= 2048 {
            ops.par_sort_unstable_by(|a, b| a.key.cmp(&b.key));
        } else {
            ops.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        }
        Ok((ops, cancelled))
    }

    fn key_of(i: u32) -> Key {
        let mut k = [0u8; 36];
        k[0] = (i % 7) as u8; // shared prefixes, so ordering is not decided by byte 0 alone
        k[32..36].copy_from_slice(&i.to_be_bytes());
        k
    }

    /// Random chain over a small key universe. With `valid`, an add of a key whose net state is
    /// "removed" is redrawn as a removal, so the chain nets without error; otherwise anything goes
    /// (duplicates inside a chunk, overlaps, recreations).
    fn random_chain(rng: &mut StdRng, universe: u32, chunks: usize, max_per_chunk: usize, valid: bool) -> Option<Arc<DeltaChunk>> {
        let mut tail: Option<Arc<DeltaChunk>> = None;
        let mut net: HashMap<Key, bool> = HashMap::new(); // true = added, false = removed
        for c in 0..chunks {
            let n_rem = rng.gen_range(0..=max_per_chunk);
            let n_add = rng.gen_range(0..=max_per_chunk);
            let mut removals = Vec::with_capacity(n_rem);
            let mut adds = Vec::with_capacity(n_add);
            for _ in 0..n_rem {
                removals.push(key_of(rng.gen_range(0..universe)));
            }
            for _ in 0..n_add {
                let k = key_of(rng.gen_range(0..universe));
                adds.push(HashedAdd { key: k, entry_len: rng.gen(), leaf_hash: [rng.gen(); 48] });
            }
            if valid {
                // Replay this chunk (removals, then adds) against the running net state.
                for &k in &removals {
                    match net.get(&k) {
                        Some(true) => {
                            net.remove(&k);
                        }
                        _ => {
                            net.insert(k, false);
                        }
                    }
                }
                let mut kept = Vec::with_capacity(adds.len());
                for a in adds {
                    if net.get(&a.key) == Some(&false) {
                        continue;
                    }
                    net.insert(a.key, true);
                    kept.push(a);
                }
                adds = kept;
            }
            tail = Some(Arc::new(DeltaChunk {
                parent: tail,
                block_hash: [c as u8; 32],
                blue_score: c as u64 + 1,
                diff_root: [0u8; 48],
                removals: removals.into_boxed_slice(),
                hashed_adds: adds.into_boxed_slice(),
            }));
        }
        tail
    }

    fn same(a: &Result<(Vec<FoldOp>, u64)>, b: &Result<(Vec<FoldOp>, u64)>) -> bool {
        match (a, b) {
            (Ok((oa, ca)), Ok((ob, cb))) => {
                ca == cb
                    && oa.len() == ob.len()
                    && oa.iter().zip(ob).all(|(x, y)| {
                        x.key == y.key && x.is_add == y.is_add && x.entry_len == y.entry_len && x.leaf_hash == y.leaf_hash
                    })
            }
            (Err(ea), Err(eb)) => ea == eb,
            _ => false,
        }
    }

    #[test]
    fn net_delta_log_matches_hashmap_reference() {
        let (mut ok, mut err, mut cancelled_any) = (0, 0, 0);
        for seed in 0..3000u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let large = seed % 100 == 0; // > 2,048 events: exercises the parallel sort path
            let (universe, chunks, per) = if large {
                (rng.gen_range(500..4000), rng.gen_range(8..24), 400)
            } else {
                (rng.gen_range(1..48), rng.gen_range(0..10), 8)
            };
            let tail = random_chain(&mut rng, universe, chunks, per, seed % 3 != 0);
            let new = net_delta_log(tail.as_ref());
            let old = net_delta_log_hashmap(tail.as_ref());
            assert!(same(&new, &old), "seed {seed}: optimised and reference net_delta_log differ");
            match &old {
                Ok((_, c)) => {
                    ok += 1;
                    cancelled_any += (*c > 0) as u32;
                }
                Err(_) => err += 1,
            }
        }
        assert!(ok > 1000 && err > 500 && cancelled_any > 500, "coverage: ok={ok} err={err} cancelled={cancelled_any}");
    }

    /// Writes `chain` as a spill file the way the engine does: records, then the trailer.
    fn write_test_spill(path: &std::path::Path, chain: &[&Arc<DeltaChunk>]) {
        let mut spill = Vec::new();
        let mut digest = SpillDigest::new();
        for c in chain {
            let rec =
                encode_delta_spill_record(&c.block_hash, c.blue_score, &c.removals, &c.hashed_adds);
            digest.push(&rec);
            spill.extend_from_slice(&rec);
        }
        spill.extend_from_slice(&digest.trailer());
        std::fs::write(path, &spill).unwrap();
    }

    #[test]
    fn spill_file_altered_or_truncated_is_rejected() {
        let mut rng = StdRng::seed_from_u64(0x2026_1208);
        let tail = random_chain(&mut rng, 200, 6, 20, false);
        let chain = collect_delta_chunks(tail.as_ref());
        let dir =
            std::env::temp_dir().join(format!("epmt_spill_tamper_unit_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("delta_ep_0.bin");
        write_test_spill(&path, &chain);
        let good = std::fs::read(&path).unwrap();
        assert!(SpillPartition::build(&path).is_ok());
        let first_len = encode_delta_spill_record(
            &chain[0].block_hash,
            chain[0].blue_score,
            &chain[0].removals,
            &chain[0].hashed_adds,
        )
        .len();
        let mut flipped = good.clone();
        flipped[first_len + 60] ^= 1;
        let mut no_last = good[..first_len].to_vec();
        no_last.extend_from_slice(&good[good.len() - SPILL_TRAILER_LEN..]);
        for bad in [
            flipped,
            no_last,
            good[..good.len() - SPILL_TRAILER_LEN].to_vec(),
            good[..good.len() - 1].to_vec(),
            [good.as_slice(), &good[..first_len]].concat(),
        ] {
            std::fs::write(&path, &bad).unwrap();
            assert!(matches!(
                SpillPartition::build(&path),
                Err(EpmtError::Storage(_))
            ));
            assert!(net_delta_spill_bytes(&path).is_err());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn net_delta_spill_bytes_matches_net_delta_log() {
        let mut rng = StdRng::seed_from_u64(0x2026_0971);
        for &(universe, chunks, per) in &[(64u32, 6usize, 12usize), (2500, 16, 400)] {
            let tail = random_chain(&mut rng, universe, chunks, per, false);
            let chain = collect_delta_chunks(tail.as_ref());
            let dir =
                std::env::temp_dir().join(format!("epmt_spill_ref_unit_{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("delta_ep_0.bin");
            write_test_spill(&path, &chain);
            let got = net_delta_spill_bytes(&path);
            let _ = std::fs::remove_dir_all(&dir);
            let want = net_delta_log(tail.as_ref());
            assert!(same(&got, &want));
        }
    }

    #[test]
    fn spill_partition_net_matches_net_delta_log() {
        let dir = std::env::temp_dir().join(format!("epmt_spill_part_unit_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("delta_ep_0.bin");
        let mut seen_err = false;
        for seed in 0..40u64 {
            let mut rng = StdRng::seed_from_u64(0x2026_1207 + seed);
            let (universe, chunks, per) = if seed % 4 == 0 { (3000, 20, 400) } else { (200, 8, 30) };
            let tail = random_chain(&mut rng, universe, chunks, per, seed % 3 != 0);
            write_test_spill(&path, &collect_delta_chunks(tail.as_ref()));
            let want = net_delta_log(tail.as_ref());
            seen_err |= want.is_err();
            // One `key[0]` bucket per group (pin depth >= 8) and groups of 8 (pin depth 5).
            for span in [1usize, 8] {
                let part = SpillPartition::build(&path).unwrap();
                let mut got_ops = Vec::new();
                let mut got_c = 0u64;
                let mut got: Result<(Vec<FoldOp>, u64)> = Ok((Vec::new(), 0));
                for lo in (0..256usize).step_by(span) {
                    match part.net_range(lo as u8, (lo + span - 1) as u8) {
                        Ok((mut ops, c)) => {
                            got_ops.append(&mut ops);
                            got_c += c;
                        }
                        Err(e) => {
                            got = Err(e);
                            break;
                        }
                    }
                }
                if got.is_ok() {
                    got = Ok((got_ops, got_c));
                }
                let part_dir = part.dir.clone();
                drop(part);
                assert!(!part_dir.exists(), "partition directory left behind");
                assert!(same(&got, &want), "seed {seed} span {span}: partitioned netting differs");
            }
        }
        assert!(seen_err, "no chain exercised the remove-then-add rejection");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
