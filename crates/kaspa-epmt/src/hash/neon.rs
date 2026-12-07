//! Multi-message BLAKE2b for aarch64 using NEON and the SHA3 extension (`XAR`, `EOR3`).
//!
//! Each 128-bit vector holds the same state word of two independent messages, so the
//! message schedule needs no shuffles, and `XAR` does the xor-and-rotate of a G step in one
//! instruction. Two such states are interleaved to hide latency: four messages per call.
//! Output is bit-identical to `blake2b_simd` (checked by the tests at the end of `hash.rs`).
//!
//! Used only when the CPU reports the SHA3 extension at run time and the environment variable
//! `EPMT_PORTABLE_BLAKE2B` is not `1`, `true` or `yes` (any case). The variable is read once, at
//! the first batched hash of the process. The `unsafe` blocks below are reached only after that
//! check.
//!
//! Little-endian only: `load_m` reinterprets 16 loaded bytes as two native-endian `u64` words,
//! and BLAKE2b message words are little-endian. `hash.rs` compiles this module only for
//! `target_endian = "little"`; big-endian aarch64 takes the portable path.

use core::arch::aarch64::*;
use std::sync::OnceLock;

const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// True when the multi-message NEON path may be used.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !super::portable_switch_forces(std::env::var_os(super::PORTABLE_SWITCH).as_deref())
            && std::arch::is_aarch64_feature_detected!("sha3")
    })
}

/// Initial chaining value of unkeyed, unsalted BLAKE2b with an `outlen`-byte digest and a
/// zero-padded personalization of at most 16 bytes (RFC 7693 parameter block, BLAKE2 paper).
pub fn init_h(outlen: usize, personal: &[u8]) -> [u64; 8] {
    assert!(outlen >= 1 && outlen <= 64 && personal.len() <= 16);
    let mut p = [0u8; 16];
    p[..personal.len()].copy_from_slice(personal);
    let mut h = IV;
    h[0] ^= 0x0101_0000 ^ outlen as u64;
    h[6] ^= u64::from_le_bytes(p[0..8].try_into().unwrap());
    h[7] ^= u64::from_le_bytes(p[8..16].try_into().unwrap());
    h
}

#[inline]
fn nblocks(len: usize) -> usize {
    if len == 0 {
        1
    } else {
        len.div_ceil(128)
    }
}

macro_rules! g2 {
    ($v:ident, $w:ident, $a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr, $x2:expr, $y2:expr) => {
        $v[$a] = vaddq_u64(vaddq_u64($v[$a], $v[$b]), $x);
        $w[$a] = vaddq_u64(vaddq_u64($w[$a], $w[$b]), $x2);
        $v[$d] = vxarq_u64::<32>($v[$d], $v[$a]);
        $w[$d] = vxarq_u64::<32>($w[$d], $w[$a]);
        $v[$c] = vaddq_u64($v[$c], $v[$d]);
        $w[$c] = vaddq_u64($w[$c], $w[$d]);
        $v[$b] = vxarq_u64::<24>($v[$b], $v[$c]);
        $w[$b] = vxarq_u64::<24>($w[$b], $w[$c]);
        $v[$a] = vaddq_u64(vaddq_u64($v[$a], $v[$b]), $y);
        $w[$a] = vaddq_u64(vaddq_u64($w[$a], $w[$b]), $y2);
        $v[$d] = vxarq_u64::<16>($v[$d], $v[$a]);
        $w[$d] = vxarq_u64::<16>($w[$d], $w[$a]);
        $v[$c] = vaddq_u64($v[$c], $v[$d]);
        $w[$c] = vaddq_u64($w[$c], $w[$d]);
        $v[$b] = vxarq_u64::<63>($v[$b], $v[$c]);
        $w[$b] = vxarq_u64::<63>($w[$b], $w[$c]);
    };
}

macro_rules! g1 {
    ($v:ident, $a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {
        $v[$a] = vaddq_u64(vaddq_u64($v[$a], $v[$b]), $x);
        $v[$d] = vxarq_u64::<32>($v[$d], $v[$a]);
        $v[$c] = vaddq_u64($v[$c], $v[$d]);
        $v[$b] = vxarq_u64::<24>($v[$b], $v[$c]);
        $v[$a] = vaddq_u64(vaddq_u64($v[$a], $v[$b]), $y);
        $v[$d] = vxarq_u64::<16>($v[$d], $v[$a]);
        $v[$c] = vaddq_u64($v[$c], $v[$d]);
        $v[$b] = vxarq_u64::<63>($v[$b], $v[$c]);
    };
}

/// One BLAKE2b round on two interleaved states, message permutation `s` (RFC 7693 SIGMA).
macro_rules! round2 {
    ($v:ident, $w:ident, $m:ident, $n:ident, [$s0:expr, $s1:expr, $s2:expr, $s3:expr, $s4:expr, $s5:expr, $s6:expr, $s7:expr, $s8:expr, $s9:expr, $s10:expr, $s11:expr, $s12:expr, $s13:expr, $s14:expr, $s15:expr]) => {
        g2!($v, $w, 0, 4, 8, 12, $m[$s0], $m[$s1], $n[$s0], $n[$s1]);
        g2!($v, $w, 1, 5, 9, 13, $m[$s2], $m[$s3], $n[$s2], $n[$s3]);
        g2!($v, $w, 2, 6, 10, 14, $m[$s4], $m[$s5], $n[$s4], $n[$s5]);
        g2!($v, $w, 3, 7, 11, 15, $m[$s6], $m[$s7], $n[$s6], $n[$s7]);
        g2!($v, $w, 0, 5, 10, 15, $m[$s8], $m[$s9], $n[$s8], $n[$s9]);
        g2!($v, $w, 1, 6, 11, 12, $m[$s10], $m[$s11], $n[$s10], $n[$s11]);
        g2!($v, $w, 2, 7, 8, 13, $m[$s12], $m[$s13], $n[$s12], $n[$s13]);
        g2!($v, $w, 3, 4, 9, 14, $m[$s14], $m[$s15], $n[$s14], $n[$s15]);
    };
}

macro_rules! round1 {
    ($v:ident, $m:ident, [$s0:expr, $s1:expr, $s2:expr, $s3:expr, $s4:expr, $s5:expr, $s6:expr, $s7:expr, $s8:expr, $s9:expr, $s10:expr, $s11:expr, $s12:expr, $s13:expr, $s14:expr, $s15:expr]) => {
        g1!($v, 0, 4, 8, 12, $m[$s0], $m[$s1]);
        g1!($v, 1, 5, 9, 13, $m[$s2], $m[$s3]);
        g1!($v, 2, 6, 10, 14, $m[$s4], $m[$s5]);
        g1!($v, 3, 7, 11, 15, $m[$s6], $m[$s7]);
        g1!($v, 0, 5, 10, 15, $m[$s8], $m[$s9]);
        g1!($v, 1, 6, 11, 12, $m[$s10], $m[$s11]);
        g1!($v, 2, 7, 8, 13, $m[$s12], $m[$s13]);
        g1!($v, 3, 4, 9, 14, $m[$s14], $m[$s15]);
    };
}

/// The twelve rounds, SIGMA rows 0 to 9 then 0 and 1 again.
macro_rules! rounds {
    ($r:ident, $($args:tt)*) => {
        $r!($($args)*, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
        $r!($($args)*, [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3]);
        $r!($($args)*, [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4]);
        $r!($($args)*, [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8]);
        $r!($($args)*, [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13]);
        $r!($($args)*, [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9]);
        $r!($($args)*, [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11]);
        $r!($($args)*, [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10]);
        $r!($($args)*, [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5]);
        $r!($($args)*, [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0]);
        $r!($($args)*, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
        $r!($($args)*, [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3]);
    };
}

/// Message words of two blocks, transposed: vector `i` is `[word i of a, word i of b]`.
#[inline(always)]
unsafe fn load_m(a: &[u8; 128], b: &[u8; 128]) -> [uint64x2_t; 16] {
    let mut m = [vdupq_n_u64(0); 16];
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    while i < 8 {
        let x = vreinterpretq_u64_u8(vld1q_u8(pa.add(16 * i)));
        let y = vreinterpretq_u64_u8(vld1q_u8(pb.add(16 * i)));
        m[2 * i] = vtrn1q_u64(x, y);
        m[2 * i + 1] = vtrn2q_u64(x, y);
        i += 1;
    }
    m
}

#[inline(always)]
unsafe fn init_v(h: &[uint64x2_t; 8], t: [u64; 2], last: bool) -> [uint64x2_t; 16] {
    let tv = vld1q_u64(t.as_ptr());
    let f = vdupq_n_u64(if last { !0u64 } else { 0 });
    [
        h[0],
        h[1],
        h[2],
        h[3],
        h[4],
        h[5],
        h[6],
        h[7],
        vdupq_n_u64(IV[0]),
        vdupq_n_u64(IV[1]),
        vdupq_n_u64(IV[2]),
        vdupq_n_u64(IV[3]),
        veorq_u64(vdupq_n_u64(IV[4]), tv),
        vdupq_n_u64(IV[5]),
        veorq_u64(vdupq_n_u64(IV[6]), f),
        vdupq_n_u64(IV[7]),
    ]
}

/// Four compressions: lanes of `h0` take blocks 0 and 1, lanes of `h1` blocks 2 and 3.
#[target_feature(enable = "neon,sha3")]
unsafe fn compress4(
    h0: &mut [uint64x2_t; 8],
    h1: &mut [uint64x2_t; 8],
    b: [&[u8; 128]; 4],
    t: [u64; 4],
    last: bool,
) {
    let m = load_m(b[0], b[1]);
    let n = load_m(b[2], b[3]);
    let mut v = init_v(h0, [t[0], t[1]], last);
    let mut w = init_v(h1, [t[2], t[3]], last);
    rounds!(round2, v, w, m, n);
    for k in 0..8 {
        h0[k] = veor3q_u64(h0[k], v[k], v[k + 8]);
        h1[k] = veor3q_u64(h1[k], w[k], w[k + 8]);
    }
}

/// Two compressions, one per lane.
#[target_feature(enable = "neon,sha3")]
unsafe fn compress2(h: &mut [uint64x2_t; 8], b: [&[u8; 128]; 2], t: [u64; 2], last: bool) {
    let m = load_m(b[0], b[1]);
    let mut v = init_v(h, t, last);
    rounds!(round1, v, m);
    for k in 0..8 {
        h[k] = veor3q_u64(h[k], v[k], v[k + 8]);
    }
}

/// Block `blk` of `x` (not the last one) as a 128-byte array.
#[inline(always)]
fn full_block(x: &[u8], blk: usize) -> &[u8; 128] {
    x[blk * 128..blk * 128 + 128].try_into().unwrap()
}

/// Zero-padded last block of `x`, which has `nb` blocks.
#[inline(always)]
fn last_block(x: &[u8], nb: usize, buf: &mut [u8; 128]) {
    let start = (nb - 1) * 128;
    *buf = [0u8; 128];
    buf[..x.len() - start].copy_from_slice(&x[start..]);
}

#[inline(always)]
unsafe fn store48(h: &[uint64x2_t; 8], lane0: &mut [u8; 48], lane1: &mut [u8; 48]) {
    for k in 0..6 {
        let mut w = [0u64; 2];
        vst1q_u64(w.as_mut_ptr(), h[k]);
        lane0[8 * k..8 * k + 8].copy_from_slice(&w[0].to_le_bytes());
        lane1[8 * k..8 * k + 8].copy_from_slice(&w[1].to_le_bytes());
    }
}

#[target_feature(enable = "neon,sha3")]
unsafe fn hash4_impl(init: &[u64; 8], nb: usize, x: [&[u8]; 4], out: &mut [[u8; 48]; 4]) {
    let mut h0 = [vdupq_n_u64(0); 8];
    for k in 0..8 {
        h0[k] = vdupq_n_u64(init[k]);
    }
    let mut h1 = h0;
    for blk in 0..nb - 1 {
        let t = ((blk + 1) * 128) as u64;
        compress4(
            &mut h0,
            &mut h1,
            [full_block(x[0], blk), full_block(x[1], blk), full_block(x[2], blk), full_block(x[3], blk)],
            [t; 4],
            false,
        );
    }
    let mut lb = [[0u8; 128]; 4];
    for k in 0..4 {
        last_block(x[k], nb, &mut lb[k]);
    }
    let t = [x[0].len() as u64, x[1].len() as u64, x[2].len() as u64, x[3].len() as u64];
    compress4(&mut h0, &mut h1, [&lb[0], &lb[1], &lb[2], &lb[3]], t, true);
    let [o0, o1, o2, o3] = out;
    store48(&h0, o0, o1);
    store48(&h1, o2, o3);
}

#[target_feature(enable = "neon,sha3")]
unsafe fn hash2_impl(init: &[u64; 8], nb: usize, x: [&[u8]; 2], out: &mut [[u8; 48]; 2]) {
    let mut h = [vdupq_n_u64(0); 8];
    for k in 0..8 {
        h[k] = vdupq_n_u64(init[k]);
    }
    for blk in 0..nb - 1 {
        let t = ((blk + 1) * 128) as u64;
        compress2(&mut h, [full_block(x[0], blk), full_block(x[1], blk)], [t; 2], false);
    }
    let mut lb = [[0u8; 128]; 2];
    for k in 0..2 {
        last_block(x[k], nb, &mut lb[k]);
    }
    compress2(&mut h, [&lb[0], &lb[1]], [x[0].len() as u64, x[1].len() as u64], true);
    let [o0, o1] = out;
    store48(&h, o0, o1);
}

/// 48-byte BLAKE2b of four inputs that need the same number of blocks. Returns `false`, and
/// leaves `out` untouched, if the path is disabled or the block counts differ.
pub fn hash4(init: &[u64; 8], x: [&[u8]; 4], out: &mut [[u8; 48]; 4]) -> bool {
    let nb = nblocks(x[0].len());
    if !enabled() || x.iter().any(|s| nblocks(s.len()) != nb) {
        return false;
    }
    // SAFETY: `enabled()` confirmed NEON and SHA3 at run time; all slicing is bounds-checked.
    unsafe { hash4_impl(init, nb, x, out) };
    true
}

/// 48-byte BLAKE2b of two inputs that need the same number of blocks; as `hash4`.
pub fn hash2(init: &[u64; 8], x: [&[u8]; 2], out: &mut [[u8; 48]; 2]) -> bool {
    let nb = nblocks(x[0].len());
    if !enabled() || nblocks(x[1].len()) != nb {
        return false;
    }
    // SAFETY: as in `hash4`.
    unsafe { hash2_impl(init, nb, x, out) };
    true
}
