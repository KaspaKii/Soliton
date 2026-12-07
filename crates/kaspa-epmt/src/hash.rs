use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use blake2b_simd::many::{hash_many, HashManyJob};
use blake2b_simd::Params;

use crate::error::{EpmtError, Result};
use crate::{Key, INLINE_LEAF_MAX_LEN};

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[allow(unsafe_code)]
mod neon;

/// Environment variable that forces the portable BLAKE2b path on aarch64.
#[cfg_attr(not(all(target_arch = "aarch64", target_endian = "little")), allow(dead_code))]
pub(crate) const PORTABLE_SWITCH: &str = "EPMT_PORTABLE_BLAKE2B";

/// True when a value of `EPMT_PORTABLE_BLAKE2B` asks for the portable path: `1`, `true` or `yes`,
/// ignoring ASCII case. Unset, empty or any other value (`0`, `false`, `no`) leaves the choice to
/// CPU detection.
#[cfg_attr(not(all(target_arch = "aarch64", target_endian = "little")), allow(dead_code))]
fn portable_switch_forces(value: Option<&std::ffi::OsStr>) -> bool {
    match value.and_then(|v| v.to_str()) {
        Some(v) => ["1", "true", "yes"].iter().any(|w| v.eq_ignore_ascii_case(w)),
        None => false,
    }
}

/// BLAKE2b implementation used by the batched hash functions (`h48_4way`, `h48_many*`,
/// `compute_leaf_hashes_*`). Digests are identical on both.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blake2bBackend {
    /// Multi-message NEON with the SHA3 extension (little-endian aarch64).
    Neon,
    /// `blake2b_simd`.
    Portable,
}

/// Which backend this process uses. Fixed at the first call (the switch is read once).
#[doc(hidden)]
pub fn blake2b_backend() -> Blake2bBackend {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if neon::enabled() {
        return Blake2bBackend::Neon;
    }
    Blake2bBackend::Portable
}

pub type Hash48 = [u8; 48];
pub type Hash32 = [u8; 32];

// 16-byte zero-padded BLAKE2b personalization tags (zero extra compressions)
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

#[inline]
fn make_params48(tag: &[u8]) -> Params {
    let mut p = Params::new();
    p.hash_length(48).personal(tag);
    p
}

#[inline]
fn make_params32(tag: &[u8]) -> Params {
    let mut p = Params::new();
    p.hash_length(32).personal(tag);
    p
}

struct CachedParams {
    rec: Params,
    leaf_in: Params,
    leaf_h: Params,
    node: Params,
    empty: Params,
    base: Params,
    dpage: Params,
    dnode: Params,
    droot: Params,
    mmr_l: Params,
    mmr_n: Params,
    mmr_r: Params,
    dempty: Params,
    epoch: Params,
    hdr32: Params,
}

#[inline]
fn cached_params() -> &'static CachedParams {
    static CACHE: OnceLock<CachedParams> = OnceLock::new();
    CACHE.get_or_init(|| CachedParams {
        rec: make_params48(TAG_REC),
        leaf_in: make_params48(TAG_LEAF_IN),
        leaf_h: make_params48(TAG_LEAF_H),
        node: make_params48(TAG_NODE),
        empty: make_params48(TAG_EMPTY),
        base: make_params48(TAG_BASE),
        dpage: make_params48(TAG_DPAGE),
        dnode: make_params48(TAG_DNODE),
        droot: make_params48(TAG_DROOT),
        mmr_l: make_params48(TAG_MMR_L),
        mmr_n: make_params48(TAG_MMR_N),
        mmr_r: make_params48(TAG_MMR_R),
        dempty: make_params48(TAG_DEMPTY),
        epoch: make_params48(TAG_EPOCH),
        hdr32: make_params32(TAG_HDR),
    })
}

#[inline]
fn lookup_params48(tag: &[u8]) -> Option<&'static Params> {
    let c = cached_params();
    match tag {
        TAG_NODE => Some(&c.node),
        TAG_LEAF_IN => Some(&c.leaf_in),
        TAG_DPAGE => Some(&c.dpage),
        TAG_DNODE => Some(&c.dnode),
        TAG_REC => Some(&c.rec),
        TAG_LEAF_H => Some(&c.leaf_h),
        TAG_DROOT => Some(&c.droot),
        TAG_MMR_L => Some(&c.mmr_l),
        TAG_MMR_N => Some(&c.mmr_n),
        TAG_MMR_R => Some(&c.mmr_r),
        TAG_BASE => Some(&c.base),
        TAG_EPOCH => Some(&c.epoch),
        TAG_EMPTY => Some(&c.empty),
        TAG_DEMPTY => Some(&c.dempty),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Critical,
    Background,
    Unmetered,
}

/// Thread-safe compression meter matching the Python reference model.
#[derive(Debug, Default)]
pub struct Meter {
    pub crit_comp: AtomicU64,
    pub bg_comp: AtomicU64,
    pub crit_hashes: AtomicU64,
    pub bg_hashes: AtomicU64,
}

impl Meter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&self) {
        self.crit_comp.store(0, Ordering::Relaxed);
        self.bg_comp.store(0, Ordering::Relaxed);
        self.crit_hashes.store(0, Ordering::Relaxed);
        self.bg_hashes.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn charge(&self, nbytes: usize, phase: Phase) {
        let comps = if nbytes == 0 {
            1u64
        } else {
            ((nbytes + 127) >> 7) as u64
        };
        match phase {
            Phase::Critical => {
                self.crit_comp.fetch_add(comps, Ordering::Relaxed);
                self.crit_hashes.fetch_add(1, Ordering::Relaxed);
            }
            Phase::Background => {
                self.bg_comp.fetch_add(comps, Ordering::Relaxed);
                self.bg_hashes.fetch_add(1, Ordering::Relaxed);
            }
            Phase::Unmetered => {}
        }
    }

    pub fn snapshot(&self) -> MeterSnapshot {
        MeterSnapshot {
            crit_comp: self.crit_comp.load(Ordering::Relaxed),
            bg_comp: self.bg_comp.load(Ordering::Relaxed),
            crit_hashes: self.crit_hashes.load(Ordering::Relaxed),
            bg_hashes: self.bg_hashes.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MeterSnapshot {
    pub crit_comp: u64,
    pub bg_comp: u64,
    pub crit_hashes: u64,
    pub bg_hashes: u64,
}

#[inline]
pub fn h48(tag: &[u8], data: &[u8], meter: Option<&Meter>, phase: Phase) -> Hash48 {
    if let Some(m) = meter {
        m.charge(data.len(), phase);
    }
    let digest = if let Some(p) = lookup_params48(tag) {
        p.hash(data)
    } else {
        make_params48(tag).hash(data)
    };
    let mut out = [0u8; 48];
    out.copy_from_slice(digest.as_bytes());
    out
}

#[inline]
pub fn h32(tag: &[u8], data: &[u8], meter: Option<&Meter>, phase: Phase) -> Hash32 {
    if let Some(m) = meter {
        m.charge(data.len(), phase);
    }
    let digest = if tag == TAG_HDR {
        cached_params().hdr32.hash(data)
    } else {
        make_params32(tag).hash(data)
    };
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_bytes());
    out
}

/// Zero-allocation 4-way SIMD BLAKE2b-384 hashing for exactly 4 inputs on the stack.
#[inline]
pub fn h48_4way(
    tag: &[u8],
    inputs: [&[u8]; 4],
    meter: Option<&Meter>,
    phase: Phase,
) -> [Hash48; 4] {
    if let Some(m) = meter {
        for inp in inputs {
            m.charge(inp.len(), phase);
        }
    }
    let owned;
    let params = match lookup_params48(tag) {
        Some(p) => p,
        None => {
            owned = make_params48(tag);
            &owned
        }
    };
    let mut out = [[0u8; 48]; 4];
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if neon::enabled() {
        neon_hash48_4(tag, params, inputs, &mut out);
        return out;
    }
    let mut jobs = [
        HashManyJob::new(params, inputs[0]),
        HashManyJob::new(params, inputs[1]),
        HashManyJob::new(params, inputs[2]),
        HashManyJob::new(params, inputs[3]),
    ];
    hash_many(jobs.iter_mut());
    for (slot, job) in out.iter_mut().zip(jobs.iter()) {
        slot.copy_from_slice(job.to_hash().as_bytes());
    }
    out
}

/// aarch64 with SHA3: four inputs through the NEON path, falling back to pairs and then to
/// single hashes when block counts differ. Same digests as `blake2b_simd`.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn neon_hash48_4(tag: &[u8], params: &Params, inputs: [&[u8]; 4], out: &mut [Hash48; 4]) {
    let init = neon::init_h(48, tag);
    if neon::hash4(&init, inputs, out) {
        return;
    }
    for (a, b) in [(0usize, 1usize), (2, 3)] {
        let mut two = [[0u8; 48]; 2];
        if neon::hash2(&init, [inputs[a], inputs[b]], &mut two) {
            out[a] = two[0];
            out[b] = two[1];
        } else {
            out[a].copy_from_slice(params.hash(inputs[a]).as_bytes());
            out[b].copy_from_slice(params.hash(inputs[b]).as_bytes());
        }
    }
}

/// Stack-chunked 4-way SIMD BLAKE2b-384 hashing into a caller-provided slice (zero heap allocs).
pub fn h48_many_into(
    tag: &[u8],
    inputs: &[&[u8]],
    out: &mut [Hash48],
    meter: Option<&Meter>,
    phase: Phase,
) {
    debug_assert_eq!(inputs.len(), out.len());
    if inputs.is_empty() {
        return;
    }
    if let Some(m) = meter {
        for inp in inputs {
            m.charge(inp.len(), phase);
        }
    }
    let owned;
    let params = match lookup_params48(tag) {
        Some(p) => p,
        None => {
            owned = make_params48(tag);
            &owned
        }
    };

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if neon::enabled() {
        // Groups of four, then a pair, then one: a two-lane call costs as much per message as a
        // four-lane one, so a remainder never pays for idle lanes.
        let init = neon::init_h(48, tag);
        let mut i = 0usize;
        while i + 4 <= inputs.len() {
            let mut four = [[0u8; 48]; 4];
            neon_hash48_4(tag, params, [inputs[i], inputs[i + 1], inputs[i + 2], inputs[i + 3]], &mut four);
            out[i..i + 4].copy_from_slice(&four);
            i += 4;
        }
        if inputs.len() - i >= 2 {
            let mut two = [[0u8; 48]; 2];
            if neon::hash2(&init, [inputs[i], inputs[i + 1]], &mut two) {
                out[i..i + 2].copy_from_slice(&two);
            } else {
                out[i].copy_from_slice(params.hash(inputs[i]).as_bytes());
                out[i + 1].copy_from_slice(params.hash(inputs[i + 1]).as_bytes());
            }
            i += 2;
        }
        if i < inputs.len() {
            out[i].copy_from_slice(params.hash(inputs[i]).as_bytes());
        }
        return;
    }

    let mut i = 0usize;
    while i + 4 <= inputs.len() {
        let mut jobs = [
            HashManyJob::new(params, inputs[i]),
            HashManyJob::new(params, inputs[i + 1]),
            HashManyJob::new(params, inputs[i + 2]),
            HashManyJob::new(params, inputs[i + 3]),
        ];
        hash_many(jobs.iter_mut());
        for k in 0..4 {
            out[i + k].copy_from_slice(jobs[k].to_hash().as_bytes());
        }
        i += 4;
    }
    let rem = inputs.len() - i;
    if rem == 1 {
        let d = params.hash(inputs[i]);
        out[i].copy_from_slice(d.as_bytes());
    } else if rem == 2 {
        let mut jobs = [
            HashManyJob::new(params, inputs[i]),
            HashManyJob::new(params, inputs[i + 1]),
        ];
        hash_many(jobs.iter_mut());
        out[i].copy_from_slice(jobs[0].to_hash().as_bytes());
        out[i + 1].copy_from_slice(jobs[1].to_hash().as_bytes());
    } else if rem == 3 {
        let mut jobs = [
            HashManyJob::new(params, inputs[i]),
            HashManyJob::new(params, inputs[i + 1]),
            HashManyJob::new(params, inputs[i + 2]),
        ];
        hash_many(jobs.iter_mut());
        for k in 0..3 {
            out[i + k].copy_from_slice(jobs[k].to_hash().as_bytes());
        }
    }
}

/// 4-way SIMD batched BLAKE2b-384 hashing using `blake2b_simd::many::hash_many`.
pub fn h48_many(
    tag: &[u8],
    inputs: &[&[u8]],
    meter: Option<&Meter>,
    phase: Phase,
) -> Vec<Hash48> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let mut out = vec![[0u8; 48]; inputs.len()];
    h48_many_into(tag, inputs, &mut out, meter, phase);
    out
}

/// Spec v2.2/v2.4 single-pass leaf hash:
///   - `entry.len() <= 88`: `H[KUTXO/leaf_in](key[36] || u32le(len) || entry)` (<= 128 B = 1 comp)
///   - `entry.len() >  88`: `H[KUTXO/leaf_h](key[36] || u32le(len) || H[KUTXO/rec](entry))`
#[inline]
pub fn compute_leaf_hash(
    key: &Key,
    entry: &[u8],
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Hash48> {
    let elen = u32::try_from(entry.len()).map_err(|_| EpmtError::EntryTooLarge(entry.len()))?;
    if entry.len() <= INLINE_LEAF_MAX_LEN {
        let mut pre = [0u8; 128];
        pre[0..36].copy_from_slice(key);
        pre[36..40].copy_from_slice(&elen.to_le_bytes());
        pre[40..40 + entry.len()].copy_from_slice(entry);
        Ok(h48(TAG_LEAF_IN, &pre[..40 + entry.len()], meter, phase))
    } else {
        let v = h48(TAG_REC, entry, meter, phase);
        let mut pre = [0u8; 88];
        pre[0..36].copy_from_slice(key);
        pre[36..40].copy_from_slice(&elen.to_le_bytes());
        pre[40..88].copy_from_slice(&v);
        Ok(h48(TAG_LEAF_H, &pre, meter, phase))
    }
}

/// Zero-heap-allocation 4-way SIMD leaf hashing into `out` for a slice of `(Key, &[u8])`.
/// Uses fixed stack staging buffers (4 inline slots, 4 hashed slots) to eliminate per-chunk heap
/// allocations on the block-validation critical path.
pub fn compute_leaf_hashes_into(
    items: &[(Key, &[u8])],
    out: &mut [Hash48],
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<()> {
    debug_assert_eq!(items.len(), out.len());
    if items.is_empty() {
        return Ok(());
    }

    let mut in_bufs = [[0u8; 128]; 4];
    let mut in_lens = [0usize; 4];
    let mut in_idxs = [0usize; 4];
    let mut in_cnt = 0usize;

    let mut ha_entries: [&[u8]; 4] = [b""; 4];
    let mut ha_idxs = [0usize; 4];
    let mut ha_cnt = 0usize;

    let flush_inline = |cnt: usize,
                        bufs: &[[u8; 128]; 4],
                        lens: &[usize; 4],
                        idxs: &[usize; 4],
                        out: &mut [Hash48]| {
        if cnt == 4 {
            let digests = h48_4way(
                TAG_LEAF_IN,
                [
                    &bufs[0][..lens[0]],
                    &bufs[1][..lens[1]],
                    &bufs[2][..lens[2]],
                    &bufs[3][..lens[3]],
                ],
                meter,
                phase,
            );
            for k in 0..4 {
                out[idxs[k]] = digests[k];
            }
        } else if cnt > 0 {
            let mut slices = [b"" as &[u8]; 4];
            let mut digests = [[0u8; 48]; 4];
            for k in 0..cnt {
                slices[k] = &bufs[k][..lens[k]];
            }
            h48_many_into(TAG_LEAF_IN, &slices[..cnt], &mut digests[..cnt], meter, phase);
            for k in 0..cnt {
                out[idxs[k]] = digests[k];
            }
        }
    };

    let flush_hashed = |cnt: usize,
                        entries: &[&[u8]; 4],
                        idxs: &[usize; 4],
                        items: &[(Key, &[u8])],
                        out: &mut [Hash48]| {
        if cnt == 0 {
            return;
        }
        let mut rec_digests = [[0u8; 48]; 4];
        h48_many_into(TAG_REC, &entries[..cnt], &mut rec_digests[..cnt], meter, phase);
        let mut leaf_bufs = [[0u8; 88]; 4];
        for k in 0..cnt {
            let (ref key, entry) = items[idxs[k]];
            leaf_bufs[k][0..36].copy_from_slice(key);
            leaf_bufs[k][36..40].copy_from_slice(&(entry.len() as u32).to_le_bytes());
            leaf_bufs[k][40..88].copy_from_slice(&rec_digests[k]);
        }
        let mut slices = [b"" as &[u8]; 4];
        let mut leaf_digests = [[0u8; 48]; 4];
        for k in 0..cnt {
            slices[k] = &leaf_bufs[k];
        }
        h48_many_into(
            TAG_LEAF_H,
            &slices[..cnt],
            &mut leaf_digests[..cnt],
            meter,
            phase,
        );
        for k in 0..cnt {
            out[idxs[k]] = leaf_digests[k];
        }
    };

    for (i, (k, entry)) in items.iter().enumerate() {
        let elen = u32::try_from(entry.len()).map_err(|_| EpmtError::EntryTooLarge(entry.len()))?;
        if entry.len() <= INLINE_LEAF_MAX_LEN {
            in_bufs[in_cnt][0..36].copy_from_slice(k);
            in_bufs[in_cnt][36..40].copy_from_slice(&elen.to_le_bytes());
            in_bufs[in_cnt][40..40 + entry.len()].copy_from_slice(entry);
            in_lens[in_cnt] = 40 + entry.len();
            in_idxs[in_cnt] = i;
            in_cnt += 1;
            if in_cnt == 4 {
                flush_inline(4, &in_bufs, &in_lens, &in_idxs, out);
                in_cnt = 0;
            }
        } else {
            ha_entries[ha_cnt] = entry;
            ha_idxs[ha_cnt] = i;
            ha_cnt += 1;
            if ha_cnt == 4 {
                flush_hashed(4, &ha_entries, &ha_idxs, items, out);
                ha_cnt = 0;
            }
        }
    }

    flush_inline(in_cnt, &in_bufs, &in_lens, &in_idxs, out);
    flush_hashed(ha_cnt, &ha_entries, &ha_idxs, items, out);
    Ok(())
}

/// 4-way SIMD batched version of `compute_leaf_hash` for slices of `(Key, &[u8])`.
pub fn compute_leaf_hashes_batch(
    items: &[(Key, &[u8])],
    meter: Option<&Meter>,
    phase: Phase,
) -> Result<Vec<Hash48>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = vec![[0u8; 48]; items.len()];
    compute_leaf_hashes_into(items, &mut out, meter, phase)?;
    Ok(out)
}

pub fn t_empty() -> Hash48 {
    kaspa_epmt_verify::T_EMPTY
}

pub fn d_empty() -> Hash48 {
    kaspa_epmt_verify::D_EMPTY
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xs(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn reference(tag: &[u8], x: &[u8]) -> Hash48 {
        let mut out = [0u8; 48];
        out.copy_from_slice(make_params48(tag).hash(x).as_bytes());
        out
    }

    /// The batched paths (NEON on aarch64 with SHA3, `hash_many` elsewhere) must give the same
    /// digests as one-at-a-time `blake2b_simd`, for every tag, mixed block counts and every
    /// remainder size.
    #[test]
    fn batched_h48_matches_reference() {
        let tags = [
            TAG_REC, TAG_LEAF_IN, TAG_LEAF_H, TAG_NODE, TAG_EMPTY, TAG_BASE, TAG_DPAGE, TAG_DNODE,
            TAG_DROOT, TAG_MMR_L, TAG_MMR_N, TAG_MMR_R, TAG_DEMPTY, TAG_EPOCH, b"KUTXO/unlisted",
        ];
        let mut s = 0x2026_1207_u64;
        for round in 0..4000 {
            let tag = tags[round % tags.len()];
            let n = (xs(&mut s) % 14) as usize;
            // Mostly one-block inputs, as in the engine, with some up to five blocks.
            let bufs: Vec<Vec<u8>> = (0..n.max(4))
                .map(|_| {
                    let len = if xs(&mut s) % 4 == 0 { xs(&mut s) % 641 } else { xs(&mut s) % 129 };
                    (0..len).map(|_| xs(&mut s) as u8).collect()
                })
                .collect();
            let refs: Vec<&[u8]> = bufs.iter().map(|b| b.as_slice()).collect();
            let want: Vec<Hash48> = refs.iter().map(|x| reference(tag, x)).collect();

            let four = h48_4way(tag, [refs[0], refs[1], refs[2], refs[3]], None, Phase::Unmetered);
            assert_eq!(&four[..], &want[..4], "h48_4way, tag {:?}", tag);

            let mut out = vec![[0u8; 48]; n];
            h48_many_into(tag, &refs[..n], &mut out, None, Phase::Unmetered);
            assert_eq!(out, want[..n].to_vec(), "h48_many_into, n {n}, tag {:?}", tag);
        }
    }

    #[test]
    fn batched_h48_block_boundaries() {
        // Lengths at and around block edges, all lanes equal and all lanes different.
        let lens = [0usize, 1, 127, 128, 129, 255, 256, 257, 383, 384, 385];
        for &a in &lens {
            for &b in &lens {
                let bufs: Vec<Vec<u8>> = [a, b, b, a]
                    .iter()
                    .enumerate()
                    .map(|(k, &l)| (0..l).map(|i| (i * 31 + k * 7) as u8).collect())
                    .collect();
                let refs: Vec<&[u8]> = bufs.iter().map(|v| v.as_slice()).collect();
                let got = h48_4way(TAG_DPAGE, [refs[0], refs[1], refs[2], refs[3]], None, Phase::Unmetered);
                for k in 0..4 {
                    assert_eq!(got[k], reference(TAG_DPAGE, refs[k]), "lens {a} {b} lane {k}");
                }
            }
        }
    }

    #[test]
    fn portable_switch_accepts_only_explicit_yes_values() {
        use std::ffi::OsStr;
        for v in ["1", "true", "TRUE", "True", "yes", "YES", "Yes"] {
            assert!(portable_switch_forces(Some(OsStr::new(v))), "{v:?} must force portable");
        }
        for v in ["", "0", "false", "FALSE", "no", "off", " 1", "1 ", "2", "y", "on", "truthy"] {
            assert!(!portable_switch_forces(Some(OsStr::new(v))), "{v:?} must leave auto");
        }
        assert!(!portable_switch_forces(None));
    }

    const ALL_TAGS: [&[u8]; 15] = [
        TAG_REC, TAG_LEAF_IN, TAG_LEAF_H, TAG_NODE, TAG_EMPTY, TAG_BASE, TAG_DPAGE, TAG_DNODE,
        TAG_DROOT, TAG_MMR_L, TAG_MMR_N, TAG_MMR_R, TAG_DEMPTY, TAG_EPOCH, TAG_HDR,
    ];

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    fn reference_len(tag: &[u8], outlen: usize, x: &[u8]) -> Vec<u8> {
        let mut p = Params::new();
        p.hash_length(outlen).personal(tag);
        p.hash(x).as_bytes().to_vec()
    }

    fn filled(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        (0..len).map(|_| xs(&mut s) as u8).collect()
    }

    /// On little-endian aarch64 with SHA3 the batched functions must use NEON unless the switch
    /// asks for the portable path; everywhere else they must use the portable path.
    #[test]
    fn blake2b_backend_follows_switch_and_cpu() {
        let forced = portable_switch_forces(std::env::var_os(PORTABLE_SWITCH).as_deref());
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let cpu = std::arch::is_aarch64_feature_detected!("sha3");
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        let cpu = false;
        // Every Apple aarch64 CPU has SHA3; the target enables it at compile time.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        assert!(cpu, "aarch64 macOS without SHA3");
        let want = if cpu && !forced { Blake2bBackend::Neon } else { Blake2bBackend::Portable };
        eprintln!("blake2b backend: {:?} (cpu sha3: {cpu}, portable switch: {forced})", blake2b_backend());
        assert_eq!(blake2b_backend(), want);
    }

    /// The NEON kernel against `blake2b_simd`: every tag, 48- and 32-byte digests, every length
    /// 0..=1100 and long inputs, in four- and two-lane calls whose lanes share a block count but
    /// differ in length and content.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn neon_kernel_matches_portable_every_length_tag_and_size() {
        if !neon::enabled() {
            eprintln!("NEON path disabled in this process; kernel comparison skipped");
            return;
        }
        let long = [1152usize, 1280, 2048, 4095, 4096, 4097, 65535, 65536, 65537];
        let lens: Vec<usize> = (0..=1100).chain(long).collect();
        let mut calls = 0u64;
        for (ti, tag) in ALL_TAGS.iter().enumerate() {
            for outlen in [48usize, 32] {
                let init = neon::init_h(outlen, tag);
                for &len in &lens {
                    // Lanes of the same block count: len, the block's first and last lengths, and
                    // one in between.
                    let nb = len.div_ceil(128).max(1);
                    let first = if len == 0 { 0 } else { (nb - 1) * 128 + 1 };
                    let last = nb * 128;
                    let lane_lens = [len, first, last, (first + last) / 2];
                    let bufs: Vec<Vec<u8>> = lane_lens
                        .iter()
                        .enumerate()
                        .map(|(k, &l)| filled(l, (ti * 1_000_003 + len * 7 + k) as u64))
                        .collect();
                    let mut out4 = [[0u8; 48]; 4];
                    let x4 = [&bufs[0][..], &bufs[1][..], &bufs[2][..], &bufs[3][..]];
                    assert!(neon::hash4(&init, x4, &mut out4), "hash4 refused len {len}");
                    let mut out2 = [[0u8; 48]; 2];
                    assert!(neon::hash2(&init, [x4[3], x4[0]], &mut out2), "hash2 refused len {len}");
                    for k in 0..4 {
                        let want = reference_len(tag, outlen, x4[k]);
                        assert_eq!(&out4[k][..outlen], &want[..], "hash4 tag {tag:?} out {outlen} len {}", x4[k].len());
                    }
                    assert_eq!(&out2[0][..outlen], &reference_len(tag, outlen, x4[3])[..]);
                    assert_eq!(&out2[1][..outlen], &reference_len(tag, outlen, x4[0])[..]);
                    calls += 2;
                }
            }
        }
        assert!(calls > 0);
    }

    /// The public batched functions against one-at-a-time `blake2b_simd` for every batch size
    /// 1..=9, with all lanes of one length and with mixed lengths, including long inputs.
    #[test]
    fn batched_h48_matches_reference_batches_one_to_nine() {
        let lens = [
            0usize, 1, 88, 127, 128, 129, 255, 256, 257, 640, 641, 768, 1024, 1100, 1280, 4096,
            65537,
        ];
        let mut s = 0x0aa6_4b1a_u64;
        for (ti, tag) in ALL_TAGS.iter().enumerate() {
            for n in 1..=9usize {
                // Equal lengths.
                for &len in &lens {
                    let bufs: Vec<Vec<u8>> =
                        (0..n).map(|k| filled(len, (ti * 977 + n * 31 + k) as u64 + len as u64)).collect();
                    check_batch(tag, &bufs);
                }
                // Mixed lengths: from the list, and random lengths up to five blocks.
                for _ in 0..12 {
                    let bufs: Vec<Vec<u8>> = (0..n)
                        .map(|_| {
                            let len = if xs(&mut s) % 2 == 0 {
                                lens[(xs(&mut s) % lens.len() as u64) as usize]
                            } else {
                                (xs(&mut s) % 641) as usize
                            };
                            filled(len, xs(&mut s))
                        })
                        .collect();
                    check_batch(tag, &bufs);
                }
            }
        }
    }

    fn check_batch(tag: &[u8], bufs: &[Vec<u8>]) {
        let refs: Vec<&[u8]> = bufs.iter().map(|b| b.as_slice()).collect();
        let want: Vec<Hash48> = refs.iter().map(|x| reference(tag, x)).collect();
        let mut out = vec![[0u8; 48]; refs.len()];
        h48_many_into(tag, &refs, &mut out, None, Phase::Unmetered);
        assert_eq!(out, want, "h48_many_into tag {tag:?} lens {:?}", lens_of(&refs));
        assert_eq!(h48_many(tag, &refs, None, Phase::Unmetered), want, "h48_many tag {tag:?}");
        if refs.len() >= 4 {
            let four = h48_4way(tag, [refs[0], refs[1], refs[2], refs[3]], None, Phase::Unmetered);
            assert_eq!(&four[..], &want[..4], "h48_4way tag {tag:?} lens {:?}", lens_of(&refs[..4]));
        }
    }

    fn lens_of(refs: &[&[u8]]) -> Vec<usize> {
        refs.iter().map(|x| x.len()).collect()
    }

    #[test]
    fn meter_counts_unchanged_by_dispatch() {
        let m = Meter::new();
        let xs: Vec<Vec<u8>> = (0..7).map(|k| vec![k as u8; 100 + 40 * k]).collect();
        let refs: Vec<&[u8]> = xs.iter().map(|v| v.as_slice()).collect();
        let mut out = vec![[0u8; 48]; 7];
        h48_many_into(TAG_NODE, &refs, &mut out, Some(&m), Phase::Critical);
        let expect: u64 = refs.iter().map(|x| ((x.len() + 127) >> 7) as u64).sum();
        let snap = m.snapshot();
        assert_eq!(snap.crit_comp, expect);
        assert_eq!(snap.crit_hashes, 7);
    }
}
