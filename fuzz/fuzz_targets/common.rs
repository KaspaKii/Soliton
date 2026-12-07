//! Shared helpers for the structure-aware fuzz targets: a forgiving byte reader, a seeded
//! generator, and honest UTXO sets whose key layout the input chooses.
#![allow(dead_code)]

use std::collections::BTreeMap;

use kaspa_epmt::{encode_entry, EpmtState, Key, DEFAULT_EPOCH_WIDTH, DEFAULT_GHOSTDAG_K, KASPA_FINALITY_DEPTH_10BPS};

/// Reads little-endian integers from the input; missing bytes read as zero.
pub struct Input<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Input<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn u8(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos = self.pos.saturating_add(1);
        b
    }

    pub fn u16(&mut self) -> u16 {
        u16::from_le_bytes([self.u8(), self.u8()])
    }

    pub fn u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        for x in &mut b {
            *x = self.u8();
        }
        u64::from_le_bytes(b)
    }

    pub fn array<const N: usize>(&mut self) -> [u8; N] {
        let mut b = [0u8; N];
        for x in &mut b {
            *x = self.u8();
        }
        b
    }

    /// The unread bytes.
    pub fn rest(&self) -> &'a [u8] {
        &self.data[self.pos.min(self.data.len())..]
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
}

/// xorshift64* generator; deterministic for a given seed.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15 | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next() % n
        }
    }

    pub fn key(&mut self) -> Key {
        let mut k = [0u8; 36];
        for c in k.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
        k
    }
}

/// Flips bit `d` (0 = most significant bit of byte 0) of a 288-bit key.
pub fn flip_bit(k: &Key, d: usize) -> Key {
    let mut o = *k;
    o[d / 8] ^= 0x80 >> (d % 8);
    o
}

/// `n` distinct keys in one of four layouts: random; one long shared prefix; a chain where each
/// key differs from a base in one bit (a trie up to 288 levels deep); or close pairs.
pub fn gen_keys(rng: &mut Rng, n: usize, layout: u8) -> Vec<Key> {
    let base = rng.key();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let k = match layout % 4 {
            0 => rng.key(),
            1 => {
                let mut k = base;
                let tail = rng.next().to_le_bytes();
                k[32..36].copy_from_slice(&tail[..4]);
                k
            }
            2 => {
                if i == 0 {
                    base
                } else {
                    flip_bit(&base, 288 - ((i - 1) % 288) - 1)
                }
            }
            _ => {
                if i % 2 == 0 {
                    rng.key()
                } else {
                    flip_bit(&out[i - 1], 200 + rng.below(88) as usize)
                }
            }
        };
        out.push(k);
    }
    out
}

/// A valid canonical entry; scripts longer than the inline limit give hashed leaves.
pub fn gen_entry(rng: &mut Rng) -> Vec<u8> {
    let script_len = match rng.below(4) {
        0 => rng.below(8),
        1 => 34,
        2 => rng.below(120),
        _ => 120 + rng.below(400),
    } as usize;
    let script: Vec<u8> = (0..script_len).map(|_| rng.next() as u8).collect();
    let cov = if rng.below(8) == 0 { Some([rng.next() as u8; 32]) } else { None };
    encode_entry(
        rng.below(1 << 40),
        rng.below(1 << 40),
        rng.below(2) == 1,
        0,
        cov.as_ref(),
        &script,
    )
}

pub fn gen_utxos(rng: &mut Rng, n: usize, layout: u8) -> BTreeMap<Key, Vec<u8>> {
    let mut m = BTreeMap::new();
    for k in gen_keys(rng, n, layout) {
        let e = gen_entry(rng);
        m.insert(k, e);
    }
    m
}

/// Honest state over `utxos` at `blue_score` with the default consensus parameters.
pub fn honest_state(utxos: &BTreeMap<Key, Vec<u8>>, block_hash: [u8; 32], blue_score: u64) -> EpmtState {
    EpmtState::from_genesis(
        utxos,
        block_hash,
        blue_score,
        DEFAULT_EPOCH_WIDTH,
        DEFAULT_GHOSTDAG_K,
        KASPA_FINALITY_DEPTH_10BPS,
        None,
    )
    .expect("honest genesis state")
}
