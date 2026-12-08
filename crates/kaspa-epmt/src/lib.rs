#![deny(unsafe_code)]

pub mod error;
pub mod hash;
pub mod hybrid;
pub mod mmr;
pub mod proof;
pub mod snapshot;
pub mod state;
pub mod tree;

pub use error::{EpmtError, Result};
pub use hash::{
    compute_leaf_hash, compute_leaf_hashes_batch, compute_leaf_hashes_into, d_empty, h32, h48,
    h48_4way, h48_many, h48_many_into, t_empty, Hash32,
    Hash48, Meter, MeterSnapshot, Phase, TAG_DNODE, TAG_LEAF_H, TAG_LEAF_IN, TAG_MMR_L,
    TAG_MMR_N, TAG_MMR_R, TAG_REC,
};
#[cfg(feature = "rocksdb")]
pub use hybrid::RocksSubtreeStore;
pub use hybrid::{
    engine_params_digest, recommended_pin_depth, resume_epoch, top_bits, CommitExtras,
    EpochUndoEntry, HybridEpmtEngine, HybridPmt, MemSubtreeStore, PageWrite, PersistedAnchor,
    SubtreeStore, SubtreeTriple, TopArena, UtxoStepBack, DEFAULT_MAX_UNDO_EPOCHS, MAX_UNDO_OPS,
    RESUME_EPOCHS_BELOW_SINK, FoldIo, MAX_LEAVES_PER_PAGE, MAX_PIN_DEPTH, MIN_RECOMMENDED_PIN_DEPTH,
};
pub use mmr::{
    build_diff_merkle_proof, build_mmr_inclusion_proof, diff_merkle_root,
    diff_merkle_sibling_count, hash_diff_node, hash_mmr_leaf, hash_mmr_node, hash_mmr_root,
    mmr_peak_location, MmrPeakLoc, MmrState,
};
pub use proof::{
    generate_batch_proof, generate_delta_event_proof, generate_proof, verify_batch_proof,
    verify_batch_proof_with_schedule, verify_delta_event_proof,
    verify_delta_event_proof_with_schedule, verify_proof, verify_proof_with_schedule,
    DeltaEpochSlot, DeltaEventKind, DeltaEventOutcome, DeltaWindowIndex, ProofOutcome, VerifiedBatchProof,
    VerifiedDeltaEvent, VerifiedProof, MAX_BATCH_KEYS, MAX_DIFF_PAGES,
};
pub use snapshot::{
    decode_expansion_batch, snapshot_sync, snapshot_sync_bounded, snapshot_sync_to_hybrid,
    verify_opening_bytes, verify_opening_bytes_with_schedule, ExpansionEdge, HonestSnapshotPeer,
    SnapshotBudget, SnapshotPeer, SnapshotStats, StreamingSnapshotStats, VerifiedOpening,
    DEFAULT_MAX_FRONTIER_ENTRIES,
};
pub use state::{
    collect_delta_chunks, compute_epoch_anchor, compute_header_commitment, encode_add_page,
    encode_rem_page, flush_background_reaper, hash_block_diff, hash_block_diff_slices,
    net_delta_log, DeltaChunk,
    EpmtState, EpochCoordinator, HashedAdd, PendingFold,
};
pub use tree::{
    batch_fold, build_from_sorted_leaves, build_pmt_from_map, compute_base_id,
    compute_base_id_from_triple, deserialize_incremental_page, make_leaf, make_leaf_from_hash,
    make_node, root_triple, serialize_incremental_page, verify_page_integrity,
    verify_page_integrity_in_bucket, FoldOp,
    InternalNode, LeafNode, TopNode, TreeNode, MAX_PAGE_NODES, PAGE_MAGIC, PAGE_VERSION,
};

pub const KEY_LEN: usize = 36;
pub const PAGE_SIZE: usize = 16;
pub const MAX_U48: u64 = (1u64 << 48) - 1;
/// Entries of 88 bytes or less hash directly into `KUTXO/leaf_in` in 1 BLAKE2b compression (36+4+88=128 B).
pub const INLINE_LEAF_MAX_LEN: usize = 88;

pub const ENTRY_VERSION: u8 = 0x01;
pub const FLAG_IS_COINBASE: u8 = 0x01;
pub const FLAG_HAS_COVENANT_ID: u8 = 0x02;
pub const FLAGS_VALID_MASK: u8 = FLAG_IS_COINBASE | FLAG_HAS_COVENANT_ID;

/// Rate-derived epoch width rule: `E = 100 * BPS`, `finality_depth = 43,200 * BPS`.
/// Yields 432 exact epochs per finality depth at every integer block rate 1..=32 BPS
/// and satisfies `E > ghostdag_k + 1` (e.g. at 10 BPS: `E = 1,000 > 125`, divides 432,000).
/// 100 BPS is a projection: the division also gives 432 there, but rusty-kaspa 68cf8a5
/// `consensus/core/src/config/bps.rs` defines GHOSTDAG k for 1 to 32 BPS only.
pub const EPOCH_SECONDS_TARGET: u64 = 100;
pub const FINALITY_SECONDS_BASE: u64 = 43_200;
pub const DEFAULT_BPS: u64 = 10;
pub const DEFAULT_GHOSTDAG_K: u64 = 124;
pub const DEFAULT_EPOCH_WIDTH: u64 = EPOCH_SECONDS_TARGET * DEFAULT_BPS;
pub const KASPA_FINALITY_DEPTH_10BPS: u64 = FINALITY_SECONDS_BASE * DEFAULT_BPS;

pub type Key = [u8; KEY_LEN];

#[inline]
pub fn epoch_width_for_bps(bps: u64) -> Result<u64> {
    if bps == 0 {
        return Err(EpmtError::InvalidBps(bps));
    }
    bps.checked_mul(EPOCH_SECONDS_TARGET)
        .ok_or(EpmtError::InvalidBps(bps))
}

#[inline]
pub fn finality_depth_for_bps(bps: u64) -> Result<u64> {
    if bps == 0 {
        return Err(EpmtError::InvalidBps(bps));
    }
    bps.checked_mul(FINALITY_SECONDS_BASE)
        .ok_or(EpmtError::InvalidBps(bps))
}

#[inline]
pub fn validate_epoch_width(
    epoch_width: u64,
    ghostdag_k: u64,
    finality_depth: u64,
) -> Result<()> {
    if epoch_width <= ghostdag_k.saturating_add(1) {
        return Err(EpmtError::InvalidEpochWidth {
            epoch_width,
            ghostdag_k,
        });
    }
    if finality_depth == 0 || finality_depth % epoch_width != 0 {
        return Err(EpmtError::EpochDoesNotDivideFinality {
            epoch_width,
            finality_depth,
        });
    }
    Ok(())
}

/// Builds a node-side schedule (full consensus checks) and returns it together with the
/// parameters of the segment in force at `blue_score`.
pub(crate) fn schedule_from_params(
    segments: &[SegmentParams],
    blue_score: u64,
) -> Result<(EpochSchedule, SegmentParams)> {
    let schedule = EpochSchedule::new(segments)?;
    // `new` succeeded, so `segments` is non-empty and segment 0 starts at blue score 0.
    let at = *segments
        .iter()
        .rev()
        .find(|p| p.start_blue_score <= blue_score)
        .unwrap_or(&segments[0]);
    Ok((schedule, at))
}

#[inline]
pub fn pack_u48(val: u64) -> Result<[u8; 6]> {
    if val > MAX_U48 {
        return Err(EpmtError::U48Overflow(val));
    }
    let le = val.to_le_bytes();
    Ok([le[0], le[1], le[2], le[3], le[4], le[5]])
}

#[inline]
pub fn unpack_u48(buf: &[u8]) -> u64 {
    let mut le = [0u8; 8];
    le[0..6].copy_from_slice(&buf[0..6]);
    u64::from_le_bytes(le)
}

#[inline]
pub fn make_key(txid: &[u8; 32], index: u32) -> Key {
    let mut out = [0u8; KEY_LEN];
    out[0..32].copy_from_slice(txid);
    out[32..36].copy_from_slice(&index.to_be_bytes());
    out
}

pub use kaspa_epmt_verify::{encode_entry, DecodedUtxoEntry};
pub use kaspa_epmt_verify::{EpochSchedule, EpochSegment, ScheduleError, SegmentParams};

pub fn decode_entry(data: &[u8]) -> Result<DecodedUtxoEntry> {
    kaspa_epmt_verify::decode_entry(data).map_err(Into::into)
}

#[inline]
pub fn get_bit(key: &Key, d: u16) -> u8 {
    let idx = (d >> 3) as usize;
    let shift = 7 - (d & 7);
    (key[idx] >> shift) & 1
}

#[inline]
pub fn first_diff_bit(k1: &Key, k2: &Key) -> Option<u16> {
    for i in 0..KEY_LEN {
        let x = k1[i] ^ k2[i];
        if x != 0 {
            return Some(((i as u16) << 3) + (x.leading_zeros() as u16));
        }
    }
    None
}

/// Stack-backed UTXO entry buffer avoiding heap allocation for standard entries (<= 128 B,
/// covering 54 B P2PK outputs and 86 B KIP-20 covenant outputs). Spills to `Vec<u8>` only for
/// larger scripts.
#[derive(Debug, Clone)]
pub enum InlineEntryBuf {
    Inline { buf: [u8; 128], len: u8 },
    Heap(Vec<u8>),
}

impl AsRef<[u8]> for InlineEntryBuf {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        match self {
            InlineEntryBuf::Inline { buf, len } => &buf[..*len as usize],
            InlineEntryBuf::Heap(v) => v.as_slice(),
        }
    }
}

/// Zero-heap-allocation version of [`encode_entry`] for entries up to 128 bytes.
#[inline]
pub fn encode_entry_inline(
    amount: u64,
    block_daa_score: u64,
    is_coinbase: bool,
    spk_version: u16,
    covenant_id: Option<&[u8; 32]>,
    script: &[u8],
) -> InlineEntryBuf {
    let cov_len = if covenant_id.is_some() { 32 } else { 0 };
    let total_len = 20 + cov_len + script.len();
    if total_len <= 128 {
        let flags = (if is_coinbase { FLAG_IS_COINBASE } else { 0 })
            | (if covenant_id.is_some() {
                FLAG_HAS_COVENANT_ID
            } else {
                0
            });
        let mut buf = [0u8; 128];
        buf[0] = ENTRY_VERSION;
        buf[1] = flags;
        buf[2..10].copy_from_slice(&amount.to_le_bytes());
        buf[10..18].copy_from_slice(&block_daa_score.to_le_bytes());
        buf[18..20].copy_from_slice(&spk_version.to_le_bytes());
        let mut pos = 20usize;
        if let Some(cid) = covenant_id {
            buf[pos..pos + 32].copy_from_slice(cid);
            pos += 32;
        }
        buf[pos..pos + script.len()].copy_from_slice(script);
        InlineEntryBuf::Inline {
            buf,
            len: total_len as u8,
        }
    } else {
        InlineEntryBuf::Heap(encode_entry(
            amount,
            block_daa_score,
            is_coinbase,
            spk_version,
            covenant_id,
            script,
        ))
    }
}
