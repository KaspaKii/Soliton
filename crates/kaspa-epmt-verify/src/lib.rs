//! Minimal `#![no_std]` (+ `alloc`) verifier for Kaspa E-PMT Spec v2.4 proofs,
//! snapshot openings, expansion batches, and canonical KIP-20 UTXO entry decoding.
//!
//! Designed for light wallets, browser/WASM clients (`--features wasm`), and zkVM guests
//! without pulling in `std`, `rayon`, `rocksdb`, or `serde`.
//!
//! One-block lag (Spec Section 8.5): a chain block `B` carries the commitment to its selected
//! parent's post-state, never its own, because the MMR leaf of `B` holds `B`'s hash. Every
//! verifier here therefore takes `parent_blue_score`, the blue score of the selected parent of
//! the block that carries `header_commitment`, and derives the epoch from it, never from the
//! carrying block's own blue score. In shadow mode, where no block carries the root, it is the
//! blue score of the block at which the root was computed. A light client that holds only the
//! carrying header gets the values to try from [`carried_parent_blue_scores`].

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use blake2b_simd::Params;

#[cfg(feature = "wasm")]
pub mod wasm;

pub type Hash48 = [u8; 48];
pub type Hash32 = [u8; 32];
pub type Key = [u8; KEY_LEN];

pub const KEY_LEN: usize = 36;
pub const PAGE_SIZE: usize = 16;
pub const MAX_U48: u64 = (1u64 << 48) - 1;
pub const INLINE_LEAF_MAX_LEN: usize = 88;
pub const MAX_DIFF_PAGES: usize = 262_144;
pub const MAX_BATCH_KEYS: usize = 4_096;
pub const MAX_WIRE_EXPANSION_EDGES: usize = 4_096;

pub const ENTRY_VERSION: u8 = 0x01;
pub const FLAG_IS_COINBASE: u8 = 0x01;
pub const FLAG_HAS_COVENANT_ID: u8 = 0x02;
pub const FLAGS_VALID_MASK: u8 = FLAG_IS_COINBASE | FLAG_HAS_COVENANT_ID;

pub const TAG_REC: &[u8] = b"KUTXO/rec";
pub const TAG_LEAF_IN: &[u8] = b"KUTXO/leaf_in";
pub const TAG_LEAF_H: &[u8] = b"KUTXO/leaf_h";
pub const TAG_NODE: &[u8] = b"KUTXO/node";
pub const TAG_EMPTY: &[u8] = b"KUTXO/empty";
pub const TAG_BASE: &[u8] = b"KUTXO/base";
pub const TAG_DPAGE: &[u8] = b"KUTXO/dpage";
pub const TAG_DNODE: &[u8] = b"KUTXO/dnode";
pub const TAG_DROOT: &[u8] = b"KUTXO/droot";
pub const TAG_MMR_L: &[u8] = b"KUTXO/mmr_l";
pub const TAG_MMR_N: &[u8] = b"KUTXO/mmr_n";
pub const TAG_MMR_R: &[u8] = b"KUTXO/mmr_r";
pub const TAG_DEMPTY: &[u8] = b"KUTXO/dempty";
pub const TAG_EPOCH: &[u8] = b"KUTXO/epoch";
pub const TAG_HDR: &[u8] = b"KUTXO/hdr";

/// Precomputed `BLAKE2b-384[KUTXO/empty]("")` (Spec v2.4).
pub const T_EMPTY: Hash48 = [
    0xc5, 0xd9, 0x21, 0xb7, 0x9d, 0x3b, 0x37, 0x48, 0x36, 0x85, 0x90, 0x77,
    0x59, 0x9a, 0xe6, 0xc2, 0xa3, 0xef, 0xfc, 0xa4, 0x9f, 0xd3, 0xb1, 0xeb,
    0x4a, 0x59, 0x21, 0x3d, 0x2a, 0x7e, 0x1c, 0x86, 0x8f, 0xad, 0x82, 0x06,
    0xad, 0x57, 0x42, 0x11, 0x02, 0x6e, 0xfe, 0xf2, 0x99, 0xf7, 0x00, 0x34,
];

/// Precomputed `BLAKE2b-384[KUTXO/dempty]("")` (Spec v2.4).
pub const D_EMPTY: Hash48 = [
    0xfe, 0x8c, 0x25, 0x71, 0x9c, 0x83, 0x01, 0x92, 0xdc, 0x45, 0xe2, 0x6a,
    0x23, 0xd3, 0xbf, 0x75, 0x78, 0xe2, 0xcc, 0xa5, 0xd7, 0xa7, 0x8e, 0xec,
    0x82, 0x4b, 0x29, 0x6e, 0xb3, 0x58, 0x2a, 0x7c, 0x59, 0x7d, 0xb4, 0x56,
    0x79, 0x5b, 0x9c, 0x83, 0x1c, 0x72, 0xcc, 0x91, 0x05, 0x38, 0x0f, 0x6a,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyError {
    U48Overflow(u64),
    EntryTooLarge(usize),
    InvalidEntry(&'static str),
    InvalidProof(&'static str),
    Snapshot(&'static str),
    Schedule(ScheduleError),
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VerifyError::U48Overflow(v) => write!(f, "u48 value out of range: {v}"),
            VerifyError::EntryTooLarge(n) => write!(f, "UTXO entry length exceeds u32 bound: {n}"),
            VerifyError::InvalidEntry(msg) => write!(f, "malformed UTXO entry: {msg}"),
            VerifyError::InvalidProof(msg) => write!(f, "malformed proof: {msg}"),
            VerifyError::Snapshot(msg) => write!(f, "snapshot error: {msg}"),
            VerifyError::Schedule(e) => write!(f, "invalid epoch schedule: {e}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for VerifyError {}

impl From<ScheduleError> for VerifyError {
    fn from(err: ScheduleError) -> Self {
        VerifyError::Schedule(err)
    }
}

pub type Result<T> = core::result::Result<T, VerifyError>;

// ---------------------------------------------------------------------------
// Consensus Epoch Schedule (piecewise epoch width across BPS hard forks)
// ---------------------------------------------------------------------------

/// One segment of a consensus epoch schedule: from `start_blue_score` (B_j) on, epochs are
/// `epoch_width` (E_j) blue scores wide and numbered from `start_epoch_id` (e_j).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSegment {
    pub start_blue_score: u64,
    pub start_epoch_id: u64,
    pub epoch_width: u64,
}

/// Node-side consensus parameters of one segment, consumed by [`EpochSchedule::new`].
///
/// `ghostdag_k` is the largest GHOSTDAG k in force for any block whose blue score falls in the
/// segment, and `finality_depth` the finality depth the width must divide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentParams {
    pub start_blue_score: u64,
    pub epoch_width: u64,
    pub ghostdag_k: u64,
    pub finality_depth: u64,
}

/// Typed rejection reasons for an epoch schedule. `index` is the offending segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduleError {
    /// No segments supplied.
    Empty,
    /// Segment 0 must start at blue score 0 with epoch id 0.
    FirstSegmentNotAtGenesis {
        start_blue_score: u64,
        start_epoch_id: u64,
    },
    /// A segment has `epoch_width == 0`.
    ZeroWidth { index: usize },
    /// `start_blue_score` is not strictly greater than the previous segment's.
    NotIncreasing { index: usize },
    /// `(B_j - B_{j-1}) mod E_{j-1} != 0`.
    Misaligned { index: usize },
    /// The supplied `start_epoch_id` differs from `e_{j-1} + (B_j - B_{j-1}) / E_{j-1}`.
    StartEpochMismatch {
        index: usize,
        expected: u64,
        actual: u64,
    },
    /// `E_j <= k_j + 1`.
    WidthNotAboveK {
        index: usize,
        epoch_width: u64,
        ghostdag_k: u64,
    },
    /// `finality_depth_j == 0` or `E_j` does not divide it.
    WidthNotDividingFinality {
        index: usize,
        epoch_width: u64,
        finality_depth: u64,
    },
    /// `E_j <= k_{j-1} + 1`: the first block past the boundary could skip an epoch.
    NextWidthNotAboveK {
        index: usize,
        epoch_width: u64,
        prev_ghostdag_k: u64,
    },
    /// `E_{j-1} <= k_j + 1`: when k rises at the boundary, the first block past it can have its
    /// selected parent two epochs back.
    PrevWidthNotAboveK {
        index: usize,
        prev_epoch_width: u64,
        ghostdag_k: u64,
    },
    /// A flat schedule encoding whose length is not a non-zero multiple of 3.
    FlatLength(usize),
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ScheduleError::Empty => write!(f, "no segments"),
            ScheduleError::FirstSegmentNotAtGenesis {
                start_blue_score,
                start_epoch_id,
            } => write!(
                f,
                "segment 0 must start at blue score 0 and epoch 0 (got {start_blue_score}, {start_epoch_id})"
            ),
            ScheduleError::ZeroWidth { index } => write!(f, "segment {index}: epoch_width is 0"),
            ScheduleError::NotIncreasing { index } => {
                write!(f, "segment {index}: start_blue_score not strictly increasing")
            }
            ScheduleError::Misaligned { index } => write!(
                f,
                "segment {index}: start_blue_score not aligned to the previous epoch width"
            ),
            ScheduleError::StartEpochMismatch {
                index,
                expected,
                actual,
            } => write!(
                f,
                "segment {index}: start_epoch_id {actual} != derived {expected}"
            ),
            ScheduleError::WidthNotAboveK {
                index,
                epoch_width,
                ghostdag_k,
            } => write!(
                f,
                "segment {index}: epoch_width {epoch_width} must be > ghostdag_k + 1 ({ghostdag_k} + 1)"
            ),
            ScheduleError::WidthNotDividingFinality {
                index,
                epoch_width,
                finality_depth,
            } => write!(
                f,
                "segment {index}: epoch_width {epoch_width} does not divide finality_depth {finality_depth}"
            ),
            ScheduleError::NextWidthNotAboveK {
                index,
                epoch_width,
                prev_ghostdag_k,
            } => write!(
                f,
                "segment {index}: epoch_width {epoch_width} must be > previous ghostdag_k + 1 ({prev_ghostdag_k} + 1)"
            ),
            ScheduleError::PrevWidthNotAboveK {
                index,
                prev_epoch_width,
                ghostdag_k,
            } => write!(
                f,
                "segment {index}: previous epoch_width {prev_epoch_width} must be > ghostdag_k + 1 ({ghostdag_k} + 1)"
            ),
            ScheduleError::FlatLength(n) => {
                write!(f, "flat schedule length {n} is not a non-zero multiple of 3")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ScheduleError {}

/// A consensus epoch schedule: a static, non-empty list of segments with
/// `epoch_id(b) = e_j + (b - B_j) / E_j` for the last segment `j` with `B_j <= b`.
///
/// Built only through validating constructors, so every lookup is total and cannot divide by
/// zero or overflow (`e_j <= B_j` by construction, hence `epoch_id(b) <= b`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochSchedule {
    segments: Vec<EpochSegment>,
}

impl EpochSchedule {
    /// The single-segment schedule `[(0, 0, E)]`, for which `epoch_id(b) == b / E`.
    pub fn single(epoch_width: u64) -> core::result::Result<Self, ScheduleError> {
        Self::from_segments(&[EpochSegment {
            start_blue_score: 0,
            start_epoch_id: 0,
            epoch_width,
        }])
    }

    /// Node-side constructor. Derives every `start_epoch_id` and enforces: B_0 = 0; strictly
    /// increasing B_j; (B_{j+1} - B_j) mod E_j == 0; E_j > k_j + 1; E_j divides finality_depth_j;
    /// E_{j+1} > k_j + 1; E_j > k_{j+1} + 1.
    pub fn new(params: &[SegmentParams]) -> core::result::Result<Self, ScheduleError> {
        let first = params.first().ok_or(ScheduleError::Empty)?;
        if first.start_blue_score != 0 {
            return Err(ScheduleError::FirstSegmentNotAtGenesis {
                start_blue_score: first.start_blue_score,
                start_epoch_id: 0,
            });
        }
        let mut segments: Vec<EpochSegment> = Vec::with_capacity(params.len());
        for (index, p) in params.iter().enumerate() {
            if p.epoch_width <= p.ghostdag_k.saturating_add(1) {
                return Err(ScheduleError::WidthNotAboveK {
                    index,
                    epoch_width: p.epoch_width,
                    ghostdag_k: p.ghostdag_k,
                });
            }
            if p.finality_depth == 0 || p.finality_depth % p.epoch_width != 0 {
                return Err(ScheduleError::WidthNotDividingFinality {
                    index,
                    epoch_width: p.epoch_width,
                    finality_depth: p.finality_depth,
                });
            }
            let start_epoch_id = match index.checked_sub(1) {
                None => 0,
                Some(prev_index) => {
                    let prev_p = &params[prev_index];
                    if p.epoch_width <= prev_p.ghostdag_k.saturating_add(1) {
                        return Err(ScheduleError::NextWidthNotAboveK {
                            index,
                            epoch_width: p.epoch_width,
                            prev_ghostdag_k: prev_p.ghostdag_k,
                        });
                    }
                    if prev_p.epoch_width <= p.ghostdag_k.saturating_add(1) {
                        return Err(ScheduleError::PrevWidthNotAboveK {
                            index,
                            prev_epoch_width: prev_p.epoch_width,
                            ghostdag_k: p.ghostdag_k,
                        });
                    }
                    next_start_epoch_id(&segments[prev_index], p.start_blue_score, index)?
                }
            };
            segments.push(EpochSegment {
                start_blue_score: p.start_blue_score,
                start_epoch_id,
                epoch_width: p.epoch_width,
            });
        }
        Ok(Self { segments })
    }

    /// Verifier-side constructor. Checks structure only (a light client does not know k):
    /// B_0 = e_0 = 0, non-zero widths, strictly increasing B_j, alignment, and that every
    /// supplied `start_epoch_id` equals the derived value.
    pub fn from_segments(segments: &[EpochSegment]) -> core::result::Result<Self, ScheduleError> {
        let first = segments.first().ok_or(ScheduleError::Empty)?;
        if first.start_blue_score != 0 || first.start_epoch_id != 0 {
            return Err(ScheduleError::FirstSegmentNotAtGenesis {
                start_blue_score: first.start_blue_score,
                start_epoch_id: first.start_epoch_id,
            });
        }
        for (index, s) in segments.iter().enumerate() {
            if s.epoch_width == 0 {
                return Err(ScheduleError::ZeroWidth { index });
            }
            if index > 0 {
                let expected = next_start_epoch_id(&segments[index - 1], s.start_blue_score, index)?;
                if s.start_epoch_id != expected {
                    return Err(ScheduleError::StartEpochMismatch {
                        index,
                        expected,
                        actual: s.start_epoch_id,
                    });
                }
            }
        }
        Ok(Self {
            segments: segments.to_vec(),
        })
    }

    /// Verifier-side constructor from a flat `[B_0, e_0, E_0, B_1, e_1, E_1, ...]` encoding
    /// (the WASM wire form); same checks as [`EpochSchedule::from_segments`].
    pub fn from_flat_triples(flat: &[u64]) -> core::result::Result<Self, ScheduleError> {
        if flat.is_empty() || flat.len() % 3 != 0 {
            return Err(ScheduleError::FlatLength(flat.len()));
        }
        let segments: Vec<EpochSegment> = flat
            .chunks_exact(3)
            .map(|t| EpochSegment {
                start_blue_score: t[0],
                start_epoch_id: t[1],
                epoch_width: t[2],
            })
            .collect();
        Self::from_segments(&segments)
    }

    pub fn segments(&self) -> &[EpochSegment] {
        &self.segments
    }

    /// The segment in force at `blue_score` (linear scan from the end of a short static list).
    pub fn segment_at(&self, blue_score: u64) -> &EpochSegment {
        self.segments
            .iter()
            .rev()
            .find(|s| s.start_blue_score <= blue_score)
            .unwrap_or(&self.segments[0])
    }

    /// `epoch_id(b) = e_j + (b - B_j) / E_j`.
    pub fn epoch_id(&self, blue_score: u64) -> u64 {
        let s = self.segment_at(blue_score);
        s.start_epoch_id + (blue_score - s.start_blue_score) / s.epoch_width
    }

    /// The epoch width in force at `blue_score`.
    pub fn epoch_width_at(&self, blue_score: u64) -> u64 {
        self.segment_at(blue_score).epoch_width
    }

    /// The first blue score of the epoch containing `blue_score`:
    /// `B_j + ((blue_score - B_j) / E_j) * E_j`. Strictly O(1).
    pub fn epoch_start_blue_score(&self, blue_score: u64) -> u64 {
        let s = self.segment_at(blue_score);
        let offset = blue_score - s.start_blue_score;
        s.start_blue_score + (offset / s.epoch_width) * s.epoch_width
    }
}

/// Checks that `start_blue_score` follows `prev` in increasing, aligned order and returns the
/// derived `e_j = e_{j-1} + (B_j - B_{j-1}) / E_{j-1}` (cannot overflow: `e_{j-1} <= B_{j-1}`).
fn next_start_epoch_id(
    prev: &EpochSegment,
    start_blue_score: u64,
    index: usize,
) -> core::result::Result<u64, ScheduleError> {
    if start_blue_score <= prev.start_blue_score {
        return Err(ScheduleError::NotIncreasing { index });
    }
    let span = start_blue_score - prev.start_blue_score;
    if span % prev.epoch_width != 0 {
        return Err(ScheduleError::Misaligned { index });
    }
    Ok(prev.start_epoch_id + span / prev.epoch_width)
}

#[inline]
pub fn h48(tag: &[u8], data: &[u8]) -> Hash48 {
    let digest = Params::new().hash_length(48).personal(tag).hash(data);
    let mut out = [0u8; 48];
    out.copy_from_slice(digest.as_bytes());
    out
}

#[inline]
pub fn h32(tag: &[u8], data: &[u8]) -> Hash32 {
    let digest = Params::new().hash_length(32).personal(tag).hash(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_bytes());
    out
}

#[inline]
pub fn pack_u48(val: u64) -> Result<[u8; 6]> {
    if val > MAX_U48 {
        return Err(VerifyError::U48Overflow(val));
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedUtxoEntry {
    pub amount: u64,
    pub block_daa_score: u64,
    pub is_coinbase: bool,
    pub spk_version: u16,
    pub covenant_id: Option<[u8; 32]>,
    pub script: Vec<u8>,
}

pub fn encode_entry(
    amount: u64,
    block_daa_score: u64,
    is_coinbase: bool,
    spk_version: u16,
    covenant_id: Option<&[u8; 32]>,
    script: &[u8],
) -> Vec<u8> {
    let flags = (if is_coinbase { FLAG_IS_COINBASE } else { 0 })
        | (if covenant_id.is_some() {
            FLAG_HAS_COVENANT_ID
        } else {
            0
        });
    let cov_len = if covenant_id.is_some() { 32 } else { 0 };
    let mut buf = Vec::with_capacity(20 + cov_len + script.len());
    buf.push(ENTRY_VERSION);
    buf.push(flags);
    buf.extend_from_slice(&amount.to_le_bytes());
    buf.extend_from_slice(&block_daa_score.to_le_bytes());
    buf.extend_from_slice(&spk_version.to_le_bytes());
    if let Some(cid) = covenant_id {
        buf.extend_from_slice(cid);
    }
    buf.extend_from_slice(script);
    buf
}

/// Checks the Section 4.2 validity rules without decoding: the 20-byte header is present, the
/// version is 0x01, the reserved flag bits are zero, and a covenant_id flag is followed by 32
/// bytes. Engines reject a block with an invalid entry, and verifiers reject a proof that would
/// return one, so a returned entry always decodes.
pub fn validate_entry(data: &[u8]) -> Result<()> {
    if data.len() < 20 {
        return Err(VerifyError::InvalidEntry("truncated entry header"));
    }
    if data[0] != ENTRY_VERSION {
        return Err(VerifyError::InvalidEntry("unsupported entry version"));
    }
    let flags = data[1];
    if (flags & !FLAGS_VALID_MASK) != 0 {
        return Err(VerifyError::InvalidEntry("reserved entry flag bits set"));
    }
    if (flags & FLAG_HAS_COVENANT_ID) != 0 && data.len() < 52 {
        return Err(VerifyError::InvalidEntry("truncated covenant_id"));
    }
    Ok(())
}

pub fn decode_entry(data: &[u8]) -> Result<DecodedUtxoEntry> {
    validate_entry(data)?;
    let flags = data[1];
    let amount = u64::from_le_bytes(data[2..10].try_into().unwrap());
    let block_daa_score = u64::from_le_bytes(data[10..18].try_into().unwrap());
    let spk_version = u16::from_le_bytes([data[18], data[19]]);
    let is_coinbase = (flags & FLAG_IS_COINBASE) != 0;

    let (covenant_id, script_start) = if (flags & FLAG_HAS_COVENANT_ID) != 0 {
        let mut cid = [0u8; 32];
        cid.copy_from_slice(&data[20..52]);
        (Some(cid), 52)
    } else {
        (None, 20)
    };

    Ok(DecodedUtxoEntry {
        amount,
        block_daa_score,
        is_coinbase,
        spk_version,
        covenant_id,
        script: data[script_start..].to_vec(),
    })
}

#[inline]
pub fn compute_leaf_hash(key: &Key, entry: &[u8]) -> Result<Hash48> {
    let elen = u32::try_from(entry.len()).map_err(|_| VerifyError::EntryTooLarge(entry.len()))?;
    if entry.len() <= INLINE_LEAF_MAX_LEN {
        let mut pre = [0u8; 128];
        pre[0..36].copy_from_slice(key);
        pre[36..40].copy_from_slice(&elen.to_le_bytes());
        pre[40..40 + entry.len()].copy_from_slice(entry);
        Ok(h48(TAG_LEAF_IN, &pre[..40 + entry.len()]))
    } else {
        let v = h48(TAG_REC, entry);
        let mut pre = [0u8; 88];
        pre[0..36].copy_from_slice(key);
        pre[36..40].copy_from_slice(&elen.to_le_bytes());
        pre[40..88].copy_from_slice(&v);
        Ok(h48(TAG_LEAF_H, &pre))
    }
}

#[inline]
pub fn compute_base_id_from_triple(h: &Hash48, count: u64, nbytes: u64) -> Result<Hash48> {
    let mut pre = [0u8; 60];
    pre[0..48].copy_from_slice(h);
    pre[48..54].copy_from_slice(&pack_u48(count)?);
    pre[54..60].copy_from_slice(&pack_u48(nbytes)?);
    Ok(h48(TAG_BASE, &pre))
}

#[inline]
pub fn compute_epoch_anchor(
    epoch_id: u64,
    base_block_hash: &Hash32,
    base_blue_score: u64,
    base_id: &Hash48,
    delta_prev_tail: &Hash48,
) -> Hash48 {
    let mut pre = [0u8; 144];
    pre[0..8].copy_from_slice(&epoch_id.to_le_bytes());
    pre[8..40].copy_from_slice(base_block_hash);
    pre[40..48].copy_from_slice(&base_blue_score.to_le_bytes());
    pre[48..96].copy_from_slice(base_id);
    pre[96..144].copy_from_slice(delta_prev_tail);
    h48(TAG_EPOCH, &pre)
}

#[inline]
pub fn compute_header_commitment(epoch_anchor: &Hash48, delta_curr_tail: &Hash48) -> Hash32 {
    let mut pre = [0u8; 96];
    pre[0..48].copy_from_slice(epoch_anchor);
    pre[48..96].copy_from_slice(delta_curr_tail);
    h32(TAG_HDR, &pre)
}

// ---------------------------------------------------------------------------
// MMR & Diff Merkle Primitives (Spec v2.4)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmrPeakLoc {
    pub peak_slot: usize,
    pub total_peaks: usize,
    pub peak_height: usize,
    pub local_index: u64,
}

#[inline]
pub fn hash_mmr_leaf(
    leaf_index: u64,
    block_hash: &Hash32,
    blue_score: u64,
    diff_root: &Hash48,
) -> Hash48 {
    let mut pre = [0u8; 96];
    pre[0..8].copy_from_slice(&leaf_index.to_le_bytes());
    pre[8..40].copy_from_slice(block_hash);
    pre[40..48].copy_from_slice(&blue_score.to_le_bytes());
    pre[48..96].copy_from_slice(diff_root);
    h48(TAG_MMR_L, &pre)
}

#[inline]
pub fn hash_mmr_node(height: u8, left: &Hash48, right: &Hash48) -> Hash48 {
    let mut pre = [0u8; 97];
    pre[0] = height;
    pre[1..49].copy_from_slice(left);
    pre[49..97].copy_from_slice(right);
    h48(TAG_MMR_N, &pre)
}

pub fn hash_mmr_root(leaf_count: u64, peaks: &[Hash48]) -> Result<Hash48> {
    if leaf_count == 0 {
        return Ok(D_EMPTY);
    }
    if peaks.len() != leaf_count.count_ones() as usize {
        return Err(VerifyError::InvalidProof("MMR peak count mismatch"));
    }
    let mut pre = Vec::with_capacity(8 + peaks.len() * 48);
    pre.extend_from_slice(&leaf_count.to_le_bytes());
    for p in peaks {
        pre.extend_from_slice(p);
    }
    Ok(h48(TAG_MMR_R, &pre))
}

pub fn mmr_peak_location(leaf_count: u64, leaf_index: u64) -> Result<MmrPeakLoc> {
    if leaf_count == 0 || leaf_index >= leaf_count {
        return Err(VerifyError::InvalidProof("MMR leaf_index out of range"));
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
    Err(VerifyError::InvalidProof("MMR peak location failed"))
}

#[inline]
pub fn hash_diff_node(level: u8, left: &Hash48, right: &Hash48) -> Hash48 {
    let mut pre = [0u8; 97];
    pre[0] = level;
    pre[1..49].copy_from_slice(left);
    pre[49..97].copy_from_slice(right);
    h48(TAG_DNODE, &pre)
}

pub fn diff_merkle_sibling_count(total_pages: usize, leaf_index: usize) -> Result<usize> {
    if total_pages == 0 || leaf_index >= total_pages {
        return Err(VerifyError::InvalidProof("diff page index out of bounds"));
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

// ---------------------------------------------------------------------------
// Proof Reader
// ---------------------------------------------------------------------------

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(VerifyError::InvalidProof("length overflow"))?;
        if end > self.data.len() {
            return Err(VerifyError::InvalidProof("truncated proof"));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn take_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn take_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn take_u48(&mut self) -> Result<u64> {
        Ok(unpack_u48(self.take(6)?))
    }

    fn take_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn take_h32(&mut self) -> Result<Hash32> {
        let b = self.take(32)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(b);
        Ok(out)
    }

    fn take_h48(&mut self) -> Result<Hash48> {
        let b = self.take(48)?;
        let mut out = [0u8; 48];
        out.copy_from_slice(b);
        Ok(out)
    }

    fn ensure_eof(&self) -> Result<()> {
        if self.pos != self.data.len() {
            return Err(VerifyError::InvalidProof("trailing bytes in proof"));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Light-Client Parent Blue Score (Spec Section 8.5)
// ---------------------------------------------------------------------------

/// Light-client rule (Spec Section 8.5): the values to try as `parent_blue_score` when only the
/// carrying block's own blue score is known. GHOSTDAG gives a block the blue score of its selected
/// parent plus 1 to K + 1 (`rusty-kaspa` 68cf8a5, `consensus/src/processes/ghostdag/protocol.rs`
/// L153 and L248 to L250), so the parent's blue score lies in
/// `[carrier_blue_score - (K + 1), carrier_blue_score - 1]`, which spans at most two epochs when
/// every epoch is wider than K + 1. Returns `carrier_blue_score - 1` and, if that range crosses an
/// epoch boundary, the last blue score of the earlier epoch. Each is the largest blue score the
/// parent could have in its epoch, so the blue-score bounds in the verifiers stay valid. Openings
/// and base, batch and `DeltaPrev` proofs recompute the epoch anchor, and a `DeltaCurr` proof's
/// committed block must lie in the epoch tried, so at most one candidate verifies a given proof;
/// accept the proof if one does. `ghostdag_k` is the largest K in force at the carrying block.
pub fn carried_parent_blue_scores(
    carrier_blue_score: u64,
    ghostdag_k: u64,
    epoch_width: u64,
) -> Result<(u64, Option<u64>)> {
    if epoch_width == 0 {
        return Err(VerifyError::InvalidProof("epoch_width must be > 0"));
    }
    carried_parent_blue_scores_core(
        carrier_blue_score,
        ghostdag_k,
        &|b| b / epoch_width,
        &|b| (b / epoch_width) * epoch_width,
    )
}

/// As [`carried_parent_blue_scores`], mapping blue scores to epochs through `schedule`.
pub fn carried_parent_blue_scores_with_schedule(
    carrier_blue_score: u64,
    ghostdag_k: u64,
    schedule: &EpochSchedule,
) -> Result<(u64, Option<u64>)> {
    carried_parent_blue_scores_core(
        carrier_blue_score,
        ghostdag_k,
        &|b| schedule.epoch_id(b),
        &|b| schedule.epoch_start_blue_score(b),
    )
}

/// Strictly O(1) candidate computation across arbitrary `u64` inputs (no linear scan over `K`).
fn carried_parent_blue_scores_core(
    carrier_blue_score: u64,
    ghostdag_k: u64,
    epoch_of: &dyn Fn(u64) -> u64,
    epoch_start_of: &dyn Fn(u64) -> u64,
) -> Result<(u64, Option<u64>)> {
    if carrier_blue_score == 0 {
        return Err(VerifyError::InvalidProof(
            "a block at blue score 0 has no selected parent",
        ));
    }
    let latest = carrier_blue_score - 1;
    let lowest = carrier_blue_score.saturating_sub(ghostdag_k.saturating_add(1));
    let latest_epoch = epoch_of(latest);
    if epoch_of(lowest) == latest_epoch {
        return Ok((latest, None));
    }
    let latest_epoch_start = epoch_start_of(latest);
    let earlier = latest_epoch_start.checked_sub(1).ok_or(VerifyError::InvalidProof(
        "epoch start underflow in light-client candidate lookup",
    ))?;
    if epoch_of(lowest) != epoch_of(earlier) {
        return Err(VerifyError::InvalidProof(
            "parent blue score range spans more than two epochs (epoch width must exceed K + 1)",
        ));
    }
    Ok((latest, Some(earlier)))
}

// ---------------------------------------------------------------------------
// Single-Key Base Proof Verification (Spec v2.4)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProofOutcome {
    Member(Vec<u8>),
    Absent,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedProof {
    pub outcome: ProofOutcome,
    pub base_block_hash: Hash32,
    pub base_blue_score: u64,
}

/// Verifies a single-key base proof under a fixed `epoch_width` (single-segment schedule).
pub fn verify_proof(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    key: &Key,
    proof: &[u8],
) -> Result<VerifiedProof> {
    if epoch_width == 0 {
        return Err(VerifyError::InvalidProof("epoch_width must be > 0"));
    }
    verify_proof_at_epoch(
        header_commitment,
        parent_blue_score,
        parent_blue_score / epoch_width,
        key,
        proof,
    )
}

/// Verifies a single-key base proof, mapping `parent_blue_score` to its epoch through `schedule`.
pub fn verify_proof_with_schedule(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    schedule: &EpochSchedule,
    key: &Key,
    proof: &[u8],
) -> Result<VerifiedProof> {
    verify_proof_at_epoch(
        header_commitment,
        parent_blue_score,
        schedule.epoch_id(parent_blue_score),
        key,
        proof,
    )
}

fn verify_proof_at_epoch(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    parent_epoch_id: u64,
    key: &Key,
    proof: &[u8],
) -> Result<VerifiedProof> {
    let mut r = Reader::new(proof);
    let total_count = r.take_u48()?;
    let total_bytes = r.take_u48()?;
    let base_block_hash = r.take_h32()?;
    let base_blue_score = r.take_u64()?;
    let delta_prev_tail = r.take_h48()?;
    let delta_curr_tail = r.take_h48()?;
    let term_tag = r.take(1)?[0];

    if base_blue_score > parent_blue_score {
        return Err(VerifyError::InvalidProof(
            "base_blue_score exceeds parent_blue_score",
        ));
    }

    let mut h: Hash48;
    let mut c: u64;
    let mut b: u64;
    let mut outcome = ProofOutcome::Absent;
    let mut k_prime: Option<Key> = None;

    match term_tag {
        0x00 => {
            h = T_EMPTY;
            c = 0;
            b = 0;
        }
        0x01 => {
            let elen = r.take_u32()? as usize;
            let entry = r.take(elen)?;
            validate_entry(entry)?;
            h = compute_leaf_hash(key, entry)?;
            c = 1;
            b = elen as u64;
            outcome = ProofOutcome::Member(entry.to_vec());
        }
        0x02 => {
            let kp_slice = r.take(KEY_LEN)?;
            let mut kp = [0u8; KEY_LEN];
            kp.copy_from_slice(kp_slice);
            if &kp == key {
                return Err(VerifyError::InvalidProof(
                    "0x02 non-membership terminal key equals queried key",
                ));
            }
            let elen = r.take_u32()?;
            if (elen as usize) <= INLINE_LEAF_MAX_LEN {
                let entry_p = r.take(elen as usize)?;
                let mut pre = [0u8; 128];
                pre[0..36].copy_from_slice(&kp);
                pre[36..40].copy_from_slice(&elen.to_le_bytes());
                pre[40..40 + entry_p.len()].copy_from_slice(entry_p);
                h = h48(TAG_LEAF_IN, &pre[..40 + entry_p.len()]);
            } else {
                let v_prime = r.take_h48()?;
                let mut pre = [0u8; 88];
                pre[0..36].copy_from_slice(&kp);
                pre[36..40].copy_from_slice(&elen.to_le_bytes());
                pre[40..88].copy_from_slice(&v_prime);
                h = h48(TAG_LEAF_H, &pre);
            }
            c = 1;
            b = elen as u64;
            k_prime = Some(kp);
        }
        _ => return Err(VerifyError::InvalidProof("unknown terminal tag")),
    }

    let n_steps = r.take_u16()?;
    if n_steps > 288 {
        return Err(VerifyError::InvalidProof("step count exceeds 288"));
    }
    if term_tag == 0x00 && (n_steps != 0 || total_count != 0 || total_bytes != 0) {
        return Err(VerifyError::InvalidProof("non-zero fields on empty-set proof"));
    }

    let mut prev_d: u16 = 288;
    for _ in 0..n_steps {
        let d = r.take_u16()?;
        let c_sib = r.take_u48()?;
        let b_sib = r.take_u48()?;
        let sib_h = r.take_h48()?;

        if d >= 288 || d >= prev_d {
            return Err(VerifyError::InvalidProof(
                "split depth out of bounds or not strictly decreasing",
            ));
        }
        if c_sib < 1 {
            return Err(VerifyError::InvalidProof("sibling count must be >= 1"));
        }
        if let Some(ref kp) = k_prime {
            if get_bit(kp, d) != get_bit(key, d) {
                return Err(VerifyError::InvalidProof(
                    "terminal key disagrees with queried key at split depth",
                ));
            }
        }
        let next_c = c
            .checked_add(c_sib)
            .ok_or(VerifyError::InvalidProof("count overflow"))?;
        let next_b = b
            .checked_add(b_sib)
            .ok_or(VerifyError::InvalidProof("bytes overflow"))?;
        if next_c > MAX_U48 || next_b > MAX_U48 {
            return Err(VerifyError::InvalidProof(
                "accumulated count/bytes overflow u48",
            ));
        }

        let (c_l, b_l, h_l, c_r, b_r, h_r) = if get_bit(key, d) == 0 {
            (c, b, h, c_sib, b_sib, sib_h)
        } else {
            (c_sib, b_sib, sib_h, c, b, h)
        };

        let mut pre = [0u8; 122];
        pre[0..2].copy_from_slice(&d.to_le_bytes());
        pre[2..8].copy_from_slice(&pack_u48(c_l)?);
        pre[8..14].copy_from_slice(&pack_u48(b_l)?);
        pre[14..20].copy_from_slice(&pack_u48(c_r)?);
        pre[20..26].copy_from_slice(&pack_u48(b_r)?);
        pre[26..74].copy_from_slice(&h_l);
        pre[74..122].copy_from_slice(&h_r);
        h = h48(TAG_NODE, &pre);
        c = next_c;
        b = next_b;
        prev_d = d;
    }

    r.ensure_eof()?;

    if c != total_count || b != total_bytes {
        return Err(VerifyError::InvalidProof(
            "accumulated totals mismatch proof totals",
        ));
    }

    let base_id = compute_base_id_from_triple(&h, c, b)?;
    let anchor = compute_epoch_anchor(
        parent_epoch_id,
        &base_block_hash,
        base_blue_score,
        &base_id,
        &delta_prev_tail,
    );
    let commit = compute_header_commitment(&anchor, &delta_curr_tail);
    if &commit != header_commitment {
        return Err(VerifyError::InvalidProof(
            "recomputed header commitment mismatch",
        ));
    }

    Ok(VerifiedProof {
        outcome,
        base_block_hash,
        base_blue_score,
    })
}

// ---------------------------------------------------------------------------
// Deduplicated Multi-Key Batch Base Proof Verification (Spec v2.4)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedBatchProof {
    pub outcomes: Vec<ProofOutcome>,
    pub base_block_hash: Hash32,
    pub base_blue_score: u64,
}

pub fn validate_batch_keys(keys: &[Key]) -> Result<()> {
    if keys.is_empty() || keys.len() > MAX_BATCH_KEYS {
        return Err(VerifyError::InvalidProof("batch key count out of range"));
    }
    for w in keys.windows(2) {
        if w[1] <= w[0] {
            return Err(VerifyError::InvalidProof(
                "batch keys must be strictly sorted and unique",
            ));
        }
    }
    Ok(())
}

/// Verifies a deduplicated batch base proof under a fixed `epoch_width` (single-segment schedule).
pub fn verify_batch_proof(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    keys: &[Key],
    proof: &[u8],
) -> Result<VerifiedBatchProof> {
    if epoch_width == 0 {
        return Err(VerifyError::InvalidProof("epoch_width must be > 0"));
    }
    verify_batch_proof_at_epoch(
        header_commitment,
        parent_blue_score,
        parent_blue_score / epoch_width,
        keys,
        proof,
    )
}

/// Verifies a deduplicated batch base proof, mapping `parent_blue_score` through `schedule`.
pub fn verify_batch_proof_with_schedule(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    schedule: &EpochSchedule,
    keys: &[Key],
    proof: &[u8],
) -> Result<VerifiedBatchProof> {
    verify_batch_proof_at_epoch(
        header_commitment,
        parent_blue_score,
        schedule.epoch_id(parent_blue_score),
        keys,
        proof,
    )
}

fn verify_batch_proof_at_epoch(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    parent_epoch_id: u64,
    keys: &[Key],
    proof: &[u8],
) -> Result<VerifiedBatchProof> {
    validate_batch_keys(keys)?;

    let mut r = Reader::new(proof);
    let total_count = r.take_u48()?;
    let total_bytes = r.take_u48()?;
    let base_block_hash = r.take_h32()?;
    let base_blue_score = r.take_u64()?;
    let delta_prev_tail = r.take_h48()?;
    let delta_curr_tail = r.take_h48()?;
    let root_tag = r.take(1)?[0];

    if base_blue_score > parent_blue_score {
        return Err(VerifyError::InvalidProof(
            "base_blue_score exceeds parent_blue_score",
        ));
    }

    let mut outcomes: Vec<ProofOutcome> = vec![ProofOutcome::Absent; keys.len()];

    let (h, c, b) = match root_tag {
        0x00 => {
            if total_count != 0 || total_bytes != 0 {
                return Err(VerifyError::InvalidProof(
                    "non-zero totals on empty batch proof",
                ));
            }
            (T_EMPTY, 0u64, 0u64)
        }
        0x01 => {
            fn read_stub(r: &mut Reader<'_>) -> Result<(Hash48, u64, u64)> {
                if r.take(1)?[0] != 0x03 {
                    return Err(VerifyError::InvalidProof("expected 0x03 pruned subtree stub"));
                }
                let sc = r.take_u48()?;
                let sb = r.take_u48()?;
                let sh = r.take_h48()?;
                if sc < 1 {
                    return Err(VerifyError::InvalidProof("stub count must be >= 1"));
                }
                Ok((sh, sc, sb))
            }

            /// An internal node whose children are still being read. The query keys routed to
            /// it occupy `order[.. hi]` from some start: bit `d` is 0 for those before `mid` (left)
            /// and 1 for those from `mid` (right). `left` is set once the left child is complete.
            struct Pending {
                d: u16,
                mid: usize,
                hi: usize,
                left: Option<(Hash48, u64, u64)>,
            }

            /// Stable in-place partition of `slot` by bit `d`: keys with bit 0 first, then keys
            /// with bit 1, each side in its original order. Returns the size of the 0 side.
            fn partition_by_bit(
                slot: &mut [u32],
                scratch: &mut Vec<u32>,
                keys: &[Key],
                d: u16,
            ) -> usize {
                scratch.clear();
                let mut zeros = 0;
                for i in 0..slot.len() {
                    let ix = slot[i];
                    if get_bit(&keys[ix as usize], d) == 0 {
                        slot[zeros] = ix;
                        zeros += 1;
                    } else {
                        scratch.push(ix);
                    }
                }
                slot[zeros..].copy_from_slice(scratch);
                zeros
            }

            fn combine(
                d: u16,
                (h_l, c_l, b_l): (Hash48, u64, u64),
                (h_r, c_r, b_r): (Hash48, u64, u64),
            ) -> Result<(Hash48, u64, u64)> {
                let tot_c = c_l
                    .checked_add(c_r)
                    .ok_or(VerifyError::InvalidProof("batch count overflow"))?;
                let tot_b = b_l
                    .checked_add(b_r)
                    .ok_or(VerifyError::InvalidProof("batch bytes overflow"))?;
                if tot_c > MAX_U48 || tot_b > MAX_U48 {
                    return Err(VerifyError::InvalidProof("batch proof u48 overflow"));
                }

                let mut pre = [0u8; 122];
                pre[0..2].copy_from_slice(&d.to_le_bytes());
                pre[2..8].copy_from_slice(&pack_u48(c_l)?);
                pre[8..14].copy_from_slice(&pack_u48(b_l)?);
                pre[14..20].copy_from_slice(&pack_u48(c_r)?);
                pre[20..26].copy_from_slice(&pack_u48(b_r)?);
                pre[26..74].copy_from_slice(&h_l);
                pre[74..122].copy_from_slice(&h_r);
                let nh = h48(TAG_NODE, &pre);
                Ok((nh, tot_c, tot_b))
            }

            // The tree is read in pre-order with an explicit stack (`path`) instead of recursion,
            // and the keys routed to each node are a range of one index array that is partitioned
            // in place, so memory is O(|K| + depth) and stack use is constant for any proof.
            let mut order: Vec<u32> = (0..keys.len() as u32).collect();
            let mut scratch: Vec<u32> = Vec::with_capacity(keys.len());
            let mut path: Vec<Pending> = Vec::new();
            let (mut lo, mut hi) = (0usize, keys.len());
            'parse: loop {
                // Read the node whose routed keys are `order[lo..hi]` (never empty).
                let tag = r.take(1)?[0];
                let mut done = match tag {
                    0x00 => {
                        let d = r.take_u16()?;
                        if d >= 288 || path.last().is_some_and(|p| d <= p.d) {
                            return Err(VerifyError::InvalidProof(
                                "split depth out of bounds or not strictly increasing",
                            ));
                        }
                        let mid = lo + partition_by_bit(&mut order[lo..hi], &mut scratch, keys, d);
                        if mid == lo {
                            let stub = read_stub(&mut r)?;
                            path.push(Pending { d, mid, hi, left: Some(stub) });
                            lo = mid;
                        } else {
                            path.push(Pending { d, mid, hi, left: None });
                            hi = mid;
                        }
                        continue 'parse;
                    }
                    0x01 => {
                        let match_idx = r.take_u32()? as usize;
                        let elen = r.take_u32()? as usize;
                        if match_idx >= hi - lo {
                            return Err(VerifyError::InvalidProof(
                                "batch member match_idx out of bounds",
                            ));
                        }
                        let entry = r.take(elen)?;
                        validate_entry(entry)?;
                        let orig_idx = order[lo + match_idx] as usize;
                        let lh = compute_leaf_hash(&keys[orig_idx], entry)?;
                        outcomes[orig_idx] = ProofOutcome::Member(entry.to_vec());
                        (lh, 1, elen as u64)
                    }
                    0x02 => {
                        let kp_slice = r.take(KEY_LEN)?;
                        let mut kp = [0u8; KEY_LEN];
                        kp.copy_from_slice(kp_slice);
                        for &ix in &order[lo..hi] {
                            if kp == keys[ix as usize] {
                                return Err(VerifyError::InvalidProof(
                                    "0x02 absence terminal equals queried key",
                                ));
                            }
                        }
                        // Each ancestor constrains bit d: 0 while its left child is being read,
                        // 1 once the left child is complete.
                        for p in &path {
                            let cbit = u8::from(p.left.is_some());
                            if get_bit(&kp, p.d) != cbit {
                                return Err(VerifyError::InvalidProof(
                                    "0x02 terminal disagrees with ancestor split bit",
                                ));
                            }
                        }
                        let elen = r.take_u32()?;
                        let lh = if (elen as usize) <= INLINE_LEAF_MAX_LEN {
                            let entry_p = r.take(elen as usize)?;
                            let mut pre = [0u8; 128];
                            pre[0..36].copy_from_slice(&kp);
                            pre[36..40].copy_from_slice(&elen.to_le_bytes());
                            pre[40..40 + entry_p.len()].copy_from_slice(entry_p);
                            h48(TAG_LEAF_IN, &pre[..40 + entry_p.len()])
                        } else {
                            let v_prime = r.take_h48()?;
                            let mut pre = [0u8; 88];
                            pre[0..36].copy_from_slice(&kp);
                            pre[36..40].copy_from_slice(&elen.to_le_bytes());
                            pre[40..88].copy_from_slice(&v_prime);
                            h48(TAG_LEAF_H, &pre)
                        };
                        (lh, 1, elen as u64)
                    }
                    _ => return Err(VerifyError::InvalidProof("unknown batch node tag")),
                };

                // Hand the finished subtree to its parent; climb while parents are complete.
                loop {
                    let Some(top) = path.last_mut() else {
                        break 'parse done;
                    };
                    match top.left {
                        None => {
                            top.left = Some(done);
                            if top.mid < top.hi {
                                lo = top.mid;
                                hi = top.hi;
                                continue 'parse;
                            }
                            let right = read_stub(&mut r)?;
                            done = combine(top.d, done, right)?;
                        }
                        Some(left) => {
                            done = combine(top.d, left, done)?;
                        }
                    }
                    path.pop();
                }
            }
        }
        _ => return Err(VerifyError::InvalidProof("unknown batch root tag")),
    };

    r.ensure_eof()?;

    if c != total_count || b != total_bytes {
        return Err(VerifyError::InvalidProof(
            "accumulated totals mismatch proof totals",
        ));
    }

    let base_id = compute_base_id_from_triple(&h, c, b)?;
    let anchor = compute_epoch_anchor(
        parent_epoch_id,
        &base_block_hash,
        base_blue_score,
        &base_id,
        &delta_prev_tail,
    );
    let commit = compute_header_commitment(&anchor, &delta_curr_tail);
    if &commit != header_commitment {
        return Err(VerifyError::InvalidProof(
            "recomputed header commitment mismatch",
        ));
    }

    Ok(VerifiedBatchProof {
        outcomes,
        base_block_hash,
        base_blue_score,
    })
}

// ---------------------------------------------------------------------------
// Sub-Epoch Merkleized MMR Delta Event Proof Verification (Spec v2.4)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaEpochSlot {
    DeltaPrev = 0,
    DeltaCurr = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaEventKind {
    Removal = 0,
    Addition = 1,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeltaEventOutcome {
    Removed,
    Added(Vec<u8>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedDeltaEvent {
    pub epoch_slot: DeltaEpochSlot,
    pub outcome: DeltaEventOutcome,
    pub block_hash: Hash32,
    pub block_blue_score: u64,
}

/// Verifies a Spec v2.4 sub-epoch `DeltaEventProof` against a confirmed header commitment.
///
/// Inclusion-only semantics: a valid proof shows that the removal or addition occurred in the
/// identified block inside `DeltaCurr` or `DeltaPrev`; it does NOT show that an added coin is
/// still unspent in later blocks.
pub fn verify_delta_event_proof(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    key: &Key,
    proof: &[u8],
) -> Result<VerifiedDeltaEvent> {
    if epoch_width == 0 {
        return Err(VerifyError::InvalidProof("epoch_width must be > 0"));
    }
    verify_delta_event_proof_core(
        header_commitment,
        parent_blue_score,
        &|b| b / epoch_width,
        key,
        proof,
    )
}

/// As [`verify_delta_event_proof`], mapping the header and event block blue scores to epochs
/// through `schedule`, so a `DeltaPrev` block may sit in an epoch of a different width.
pub fn verify_delta_event_proof_with_schedule(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    schedule: &EpochSchedule,
    key: &Key,
    proof: &[u8],
) -> Result<VerifiedDeltaEvent> {
    verify_delta_event_proof_core(
        header_commitment,
        parent_blue_score,
        &|b| schedule.epoch_id(b),
        key,
        proof,
    )
}

fn verify_delta_event_proof_core(
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_of: &dyn Fn(u64) -> u64,
    key: &Key,
    proof: &[u8],
) -> Result<VerifiedDeltaEvent> {
    let mut r = Reader::new(proof);
    enum SlotCtx {
        Curr {
            epoch_anchor: Hash48,
        },
        Prev {
            base_bh: Hash32,
            base_bs: u64,
            base_id: Hash48,
            delta_curr_tail: Hash48,
        },
    }

    let slot_byte = r.take(1)?[0];
    let (epoch_slot, slot_ctx) = match slot_byte {
        0x00 => {
            let base_bh = r.take_h32()?;
            let base_bs = r.take_u64()?;
            let base_id = r.take_h48()?;
            let delta_curr_tail = r.take_h48()?;
            if base_bs > parent_blue_score {
                return Err(VerifyError::InvalidProof(
                    "base_blue_score exceeds parent_blue_score",
                ));
            }
            (
                DeltaEpochSlot::DeltaPrev,
                SlotCtx::Prev {
                    base_bh,
                    base_bs,
                    base_id,
                    delta_curr_tail,
                },
            )
        }
        0x01 => {
            let epoch_anchor = r.take_h48()?;
            (DeltaEpochSlot::DeltaCurr, SlotCtx::Curr { epoch_anchor })
        }
        _ => return Err(VerifyError::InvalidProof("unknown delta epoch_slot")),
    };

    let leaf_count = r.take_u64()?;
    let leaf_index = r.take_u64()?;
    let block_hash = r.take_h32()?;
    let block_blue_score = r.take_u64()?;

    let parent_epoch = epoch_of(parent_blue_score);
    if block_blue_score > parent_blue_score {
        return Err(VerifyError::InvalidProof(
            "block_blue_score exceeds parent_blue_score",
        ));
    }
    match slot_ctx {
        SlotCtx::Curr { .. } => {
            if epoch_of(block_blue_score) != parent_epoch {
                return Err(VerifyError::InvalidProof(
                    "DeltaCurr block outside header epoch",
                ));
            }
        }
        SlotCtx::Prev { base_bs, .. } => {
            if block_blue_score <= base_bs {
                return Err(VerifyError::InvalidProof(
                    "DeltaPrev block_blue_score <= base_blue_score",
                ));
            }
            let blk_ep = epoch_of(block_blue_score);
            if blk_ep != parent_epoch && blk_ep.saturating_add(1) != parent_epoch {
                return Err(VerifyError::InvalidProof(
                    "DeltaPrev block outside previous/opening epoch",
                ));
            }
        }
    }

    let loc = mmr_peak_location(leaf_count, leaf_index)?;
    let other_peak_count = loc.total_peaks - 1;
    let mmr_hashes_needed = loc
        .peak_height
        .checked_add(other_peak_count)
        .and_then(|n| n.checked_mul(48))
        .ok_or(VerifyError::InvalidProof("MMR proof size overflow"))?;
    if proof.len().saturating_sub(r.pos) < mmr_hashes_needed {
        return Err(VerifyError::InvalidProof("truncated MMR proof"));
    }

    let mut siblings = Vec::with_capacity(loc.peak_height);
    for _ in 0..loc.peak_height {
        siblings.push(r.take_h48()?);
    }
    let mut other_peaks = Vec::with_capacity(other_peak_count);
    for _ in 0..other_peak_count {
        other_peaks.push(r.take_h48()?);
    }

    let kind_byte = r.take(1)?[0];
    let event_kind = match kind_byte {
        0x00 => DeltaEventKind::Removal,
        0x01 => DeltaEventKind::Addition,
        _ => return Err(VerifyError::InvalidProof("unknown delta event_kind")),
    };
    let n_rems = r.take_u32()? as usize;
    let n_adds = r.take_u32()? as usize;
    let page_index = r.take_u32()? as usize;
    let event_in_page = r.take(1)?[0] as usize;
    let page_len = r.take_u32()? as usize;
    if page_len > 2 + PAGE_SIZE * 89 {
        return Err(VerifyError::InvalidProof("opened page exceeds maximum size"));
    }
    let opened_page = r.take(page_len)?;

    let n_rem_pages = n_rems.div_ceil(PAGE_SIZE);
    let n_add_pages = n_adds.div_ceil(PAGE_SIZE);
    let total_pages = n_rem_pages
        .checked_add(n_add_pages)
        .ok_or(VerifyError::InvalidProof("diff page count overflow"))?;
    if total_pages == 0 || total_pages > MAX_DIFF_PAGES {
        return Err(VerifyError::InvalidProof("invalid diff page count"));
    }

    let (opened_global_slot, add_meta): (usize, Option<(usize, Hash48)>) = match event_kind {
        DeltaEventKind::Removal => {
            if n_rems == 0 || page_index >= n_rem_pages {
                return Err(VerifyError::InvalidProof("invalid removal page index"));
            }
            let exp_cnt = if page_index + 1 < n_rem_pages {
                PAGE_SIZE
            } else {
                n_rems - page_index * PAGE_SIZE
            };
            if opened_page.len() != 2 + exp_cnt * 37
                || opened_page[0] != 0x00
                || opened_page[1] as usize != exp_cnt
            {
                return Err(VerifyError::InvalidProof("malformed removal page"));
            }
            if event_in_page >= exp_cnt {
                return Err(VerifyError::InvalidProof("event_in_page out of bounds"));
            }
            let mut prev_k: Option<&[u8]> = None;
            for i in 0..exp_cnt {
                let off = 2 + i * 37;
                if opened_page[off] != 0x00 {
                    return Err(VerifyError::InvalidProof("bad removal record tag"));
                }
                let k_i = &opened_page[off + 1..off + 37];
                if let Some(pk) = prev_k {
                    if k_i <= pk {
                        return Err(VerifyError::InvalidProof("unsorted removal page"));
                    }
                }
                prev_k = Some(k_i);
                if i == event_in_page && k_i != key.as_slice() {
                    return Err(VerifyError::InvalidProof(
                        "queried key mismatch in removal page",
                    ));
                }
            }
            (page_index, None)
        }
        DeltaEventKind::Addition => {
            if n_adds == 0 || page_index >= n_add_pages {
                return Err(VerifyError::InvalidProof("invalid addition page index"));
            }
            let exp_cnt = if page_index + 1 < n_add_pages {
                PAGE_SIZE
            } else {
                n_adds - page_index * PAGE_SIZE
            };
            if opened_page.len() != 2 + exp_cnt * 89
                || opened_page[0] != 0x01
                || opened_page[1] as usize != exp_cnt
            {
                return Err(VerifyError::InvalidProof("malformed addition page"));
            }
            if event_in_page >= exp_cnt {
                return Err(VerifyError::InvalidProof("event_in_page out of bounds"));
            }
            let mut prev_k: Option<&[u8]> = None;
            let mut found_meta: Option<(usize, Hash48)> = None;
            for i in 0..exp_cnt {
                let off = 2 + i * 89;
                if opened_page[off] != 0x01 {
                    return Err(VerifyError::InvalidProof("bad addition record tag"));
                }
                let k_i = &opened_page[off + 1..off + 37];
                if let Some(pk) = prev_k {
                    if k_i <= pk {
                        return Err(VerifyError::InvalidProof("unsorted addition page"));
                    }
                }
                prev_k = Some(k_i);
                if i == event_in_page {
                    if k_i != key.as_slice() {
                        return Err(VerifyError::InvalidProof(
                            "queried key mismatch in addition page",
                        ));
                    }
                    let elen = u32::from_le_bytes(
                        opened_page[off + 37..off + 41].try_into().unwrap(),
                    ) as usize;
                    let mut lh = [0u8; 48];
                    lh.copy_from_slice(&opened_page[off + 41..off + 89]);
                    found_meta = Some((elen, lh));
                }
            }
            (n_rem_pages + page_index, found_meta)
        }
    };

    let n_diff_sibs = diff_merkle_sibling_count(total_pages, opened_global_slot)?;
    let diff_sib_bytes = n_diff_sibs
        .checked_mul(48)
        .ok_or(VerifyError::InvalidProof("diff sibling length overflow"))?;
    if proof.len().saturating_sub(r.pos) < diff_sib_bytes {
        return Err(VerifyError::InvalidProof("truncated diff merkle siblings"));
    }
    let mut diff_siblings = Vec::with_capacity(n_diff_sibs);
    for _ in 0..n_diff_sibs {
        diff_siblings.push(r.take_h48()?);
    }

    let outcome = match add_meta {
        None => DeltaEventOutcome::Removed,
        Some((exp_entry_len, exp_leaf_hash)) => {
            let entry = r.take(exp_entry_len)?;
            validate_entry(entry)?;
            if compute_leaf_hash(key, entry)? != exp_leaf_hash {
                return Err(VerifyError::InvalidProof("added entry leaf_hash mismatch"));
            }
            DeltaEventOutcome::Added(entry.to_vec())
        }
    };

    r.ensure_eof()?;

    let mut cur_p = h48(TAG_DPAGE, opened_page);
    let mut idx_p = opened_global_slot;
    let mut n_p = total_pages;
    let mut lvl_p = 1u8;
    let mut sib_pos = 0usize;
    while n_p > 1 {
        if !((idx_p & 1) == 0 && idx_p + 1 == n_p) {
            let sib = &diff_siblings[sib_pos];
            sib_pos += 1;
            if (idx_p & 1) == 0 {
                cur_p = hash_diff_node(lvl_p, &cur_p, sib);
            } else {
                cur_p = hash_diff_node(lvl_p, sib, &cur_p);
            }
        }
        idx_p >>= 1;
        n_p = n_p.div_ceil(2);
        lvl_p += 1;
    }
    let mut droot_pre = [0u8; 56];
    droot_pre[0..4].copy_from_slice(&(n_rems as u32).to_le_bytes());
    droot_pre[4..8].copy_from_slice(&(n_adds as u32).to_le_bytes());
    droot_pre[8..56].copy_from_slice(&cur_p);
    let diff_root = h48(TAG_DROOT, &droot_pre);

    let mut cur = hash_mmr_leaf(leaf_index, &block_hash, block_blue_score, &diff_root);
    let mut idx_cur = loc.local_index;
    for (lvl, sib) in siblings.iter().enumerate() {
        if (idx_cur & 1) == 0 {
            cur = hash_mmr_node((lvl + 1) as u8, &cur, sib);
        } else {
            cur = hash_mmr_node((lvl + 1) as u8, sib, &cur);
        }
        idx_cur >>= 1;
    }

    let mut all_peaks = Vec::with_capacity(loc.total_peaks);
    all_peaks.extend_from_slice(&other_peaks[..loc.peak_slot]);
    all_peaks.push(cur);
    all_peaks.extend_from_slice(&other_peaks[loc.peak_slot..]);
    let mmr_root = hash_mmr_root(leaf_count, &all_peaks)?;

    let commit = match slot_ctx {
        SlotCtx::Curr { epoch_anchor } => compute_header_commitment(&epoch_anchor, &mmr_root),
        SlotCtx::Prev {
            base_bh,
            base_bs,
            base_id,
            delta_curr_tail,
        } => {
            let anchor = compute_epoch_anchor(parent_epoch, &base_bh, base_bs, &base_id, &mmr_root);
            compute_header_commitment(&anchor, &delta_curr_tail)
        }
    };

    if &commit != header_commitment {
        return Err(VerifyError::InvalidProof(
            "recomputed header commitment mismatch",
        ));
    }

    Ok(VerifiedDeltaEvent {
        epoch_slot,
        outcome,
        block_hash,
        block_blue_score,
    })
}

// ---------------------------------------------------------------------------
// Snapshot Opening & Expansion Batch Decoding (Spec v2.4)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpansionEdge {
    pub parent_hash: Hash48,
    pub d: u16,
    pub c_left: u64,
    pub b_left: u64,
    pub h_left: Hash48,
    pub c_right: u64,
    pub b_right: u64,
    pub h_right: Hash48,
}

impl ExpansionEdge {
    pub const WIRE_LEN: usize = 170;

    pub fn encode(&self) -> Result<[u8; Self::WIRE_LEN]> {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..48].copy_from_slice(&self.parent_hash);
        out[48..50].copy_from_slice(&self.d.to_le_bytes());
        out[50..56].copy_from_slice(&pack_u48(self.c_left)?);
        out[56..62].copy_from_slice(&pack_u48(self.b_left)?);
        out[62..110].copy_from_slice(&self.h_left);
        out[110..116].copy_from_slice(&pack_u48(self.c_right)?);
        out[116..122].copy_from_slice(&pack_u48(self.b_right)?);
        out[122..170].copy_from_slice(&self.h_right);
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        if buf.len() != Self::WIRE_LEN {
            return Err(VerifyError::Snapshot("invalid expansion edge wire length"));
        }
        let mut parent_hash = [0u8; 48];
        parent_hash.copy_from_slice(&buf[0..48]);
        let d = u16::from_le_bytes([buf[48], buf[49]]);
        let c_left = unpack_u48(&buf[50..56]);
        let b_left = unpack_u48(&buf[56..62]);
        let mut h_left = [0u8; 48];
        h_left.copy_from_slice(&buf[62..110]);
        let c_right = unpack_u48(&buf[110..116]);
        let b_right = unpack_u48(&buf[116..122]);
        let mut h_right = [0u8; 48];
        h_right.copy_from_slice(&buf[122..170]);
        Ok(Self {
            parent_hash,
            d,
            c_left,
            b_left,
            h_left,
            c_right,
            b_right,
            h_right,
        })
    }
}

pub fn decode_expansion_batch(data: &[u8]) -> Result<Vec<ExpansionEdge>> {
    if data.len() < 4 {
        return Err(VerifyError::Snapshot("truncated expansion batch header"));
    }
    let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let remaining = data.len() - 4;
    if count > MAX_WIRE_EXPANSION_EDGES || count > remaining / ExpansionEdge::WIRE_LEN {
        return Err(VerifyError::Snapshot("expansion edge count exceeds buffer"));
    }
    let expected_len = 4 + count * ExpansionEdge::WIRE_LEN;
    if data.len() != expected_len {
        return Err(VerifyError::Snapshot("trailing bytes in expansion batch"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = 4 + i * ExpansionEdge::WIRE_LEN;
        out.push(ExpansionEdge::decode(&data[off..off + ExpansionEdge::WIRE_LEN])?);
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedOpening {
    pub base_root: Hash48,
    pub base_count: u64,
    pub base_bytes: u64,
    pub base_block_hash: Hash32,
    pub base_blue_score: u64,
}

pub fn verify_opening_bytes(
    raw: &[u8],
    header_commitment: &Hash32,
    parent_blue_score: u64,
    epoch_width: u64,
    expected_base_block_hash: Option<&Hash32>,
) -> Result<VerifiedOpening> {
    if epoch_width == 0 {
        return Err(VerifyError::Snapshot("epoch_width must be > 0"));
    }
    verify_opening_at_epoch(
        raw,
        header_commitment,
        parent_blue_score,
        parent_blue_score / epoch_width,
        expected_base_block_hash,
    )
}

/// As [`verify_opening_bytes`], mapping `parent_blue_score` to its epoch through `schedule`.
pub fn verify_opening_bytes_with_schedule(
    raw: &[u8],
    header_commitment: &Hash32,
    parent_blue_score: u64,
    schedule: &EpochSchedule,
    expected_base_block_hash: Option<&Hash32>,
) -> Result<VerifiedOpening> {
    verify_opening_at_epoch(
        raw,
        header_commitment,
        parent_blue_score,
        schedule.epoch_id(parent_blue_score),
        expected_base_block_hash,
    )
}

fn verify_opening_at_epoch(
    raw: &[u8],
    header_commitment: &Hash32,
    parent_blue_score: u64,
    parent_epoch_id: u64,
    expected_base_block_hash: Option<&Hash32>,
) -> Result<VerifiedOpening> {
    if raw.len() != 196 {
        return Err(VerifyError::Snapshot("invalid opening byte length"));
    }
    let mut base_h = [0u8; 48];
    base_h.copy_from_slice(&raw[0..48]);
    let base_c = unpack_u48(&raw[48..54]);
    let base_b = unpack_u48(&raw[54..60]);
    let mut base_bh = [0u8; 32];
    base_bh.copy_from_slice(&raw[60..92]);
    let base_bs = u64::from_le_bytes(raw[92..100].try_into().unwrap());
    let mut dprev = [0u8; 48];
    dprev.copy_from_slice(&raw[100..148]);
    let mut dcurr = [0u8; 48];
    dcurr.copy_from_slice(&raw[148..196]);

    if base_bs > parent_blue_score {
        return Err(VerifyError::Snapshot("base_blue_score > parent_blue_score"));
    }
    if let Some(exp_bh) = expected_base_block_hash {
        if &base_bh != exp_bh {
            return Err(VerifyError::Snapshot("opening base_block_hash mismatch"));
        }
    }

    let base_id = compute_base_id_from_triple(&base_h, base_c, base_b)?;
    let anchor = compute_epoch_anchor(parent_epoch_id, &base_bh, base_bs, &base_id, &dprev);
    let commit = compute_header_commitment(&anchor, &dcurr);
    if &commit != header_commitment {
        return Err(VerifyError::Snapshot("opening commitment mismatch"));
    }
    if base_c == 0 && (base_b != 0 || base_h != T_EMPTY) {
        return Err(VerifyError::Snapshot("malformed empty base"));
    }
    Ok(VerifiedOpening {
        base_root: base_h,
        base_count: base_c,
        base_bytes: base_b,
        base_block_hash: base_bh,
        base_blue_score: base_bs,
    })
}
