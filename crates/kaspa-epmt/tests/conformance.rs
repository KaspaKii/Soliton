//! Conformance tests for Spec v2.2 consensus invariants:
//!   1. Bijective field conformance against rusty-kaspa's `write_utxo` (MuHash3072 input fields)
//!      including KIP-20 `covenant_id`, single-bit sensitivity on every field, and strict decoding.
//!   2. Single-pass leaf boundary: <= 88 B executes 1 BLAKE2b compression, 89 B executes 2.
//!   3. Rate-derived epoch width `E = 100 * BPS` divides `finality_depth = 43,200 * BPS` for
//!      every rate 1..=32 BPS, and satisfies `E > k + 1`. The 100 BPS case is a projection:
//!      rusty-kaspa 68cf8a5 `consensus/core/src/config/bps.rs` defines GHOSTDAG k for 1 to
//!      32 BPS only, so that case checks the divisibility arithmetic alone.
//!   4. Strict rejection of `de >= 2`, intra-epoch `blue_score` regression, and non-divisors.
use std::collections::BTreeMap;

use kaspa_epmt::{
    compute_leaf_hash, decode_entry, encode_entry, epoch_width_for_bps, finality_depth_for_bps,
    flush_background_reaper, make_key, make_leaf, validate_epoch_width, DecodedUtxoEntry,
    EpmtError, EpmtState, Meter, Phase, DEFAULT_EPOCH_WIDTH, DEFAULT_GHOSTDAG_K, ENTRY_VERSION,
    FLAG_HAS_COVENANT_ID, FLAG_IS_COINBASE, INLINE_LEAF_MAX_LEN, KASPA_FINALITY_DEPTH_10BPS,
};

#[derive(Clone)]
struct RustyKaspaWriteUtxoModel {
    txid: [u8; 32],
    index: u32,
    block_daa_score: u64,
    is_coinbase: bool,
    amount: u64,
    spk_version: u16,
    script: Vec<u8>,
    covenant_id: Option<[u8; 32]>,
}

impl RustyKaspaWriteUtxoModel {
    fn to_epmt_leaf_hash(&self) -> [u8; 48] {
        let key = make_key(&self.txid, self.index);
        let entry = encode_entry(
            self.amount,
            self.block_daa_score,
            self.is_coinbase,
            self.spk_version,
            self.covenant_id.as_ref(),
            &self.script,
        );
        make_leaf(key, &entry, None, Phase::Unmetered)
            .unwrap()
            .hash()
    }
}

#[test]
fn rusty_kaspa_write_utxo_field_conformance_and_single_pass_boundary() {
    let base = RustyKaspaWriteUtxoModel {
        txid: [0x11u8; 32],
        index: 7,
        block_daa_score: 98_765_432,
        is_coinbase: true,
        amount: 500_000_000,
        spk_version: 2,
        script: vec![0xaa, 0xbb, 0xcc, 0xdd, 0xee],
        covenant_id: Some([0x44u8; 32]),
    };

    let encoded = encode_entry(
        base.amount,
        base.block_daa_score,
        base.is_coinbase,
        base.spk_version,
        base.covenant_id.as_ref(),
        &base.script,
    );
    assert_eq!(encoded[0], ENTRY_VERSION);
    assert_eq!(encoded[1], FLAG_IS_COINBASE | FLAG_HAS_COVENANT_ID);
    assert_eq!(encoded.len(), 20 + 32 + base.script.len());

    let decoded = decode_entry(&encoded).unwrap();
    assert_eq!(
        decoded,
        DecodedUtxoEntry {
            amount: base.amount,
            block_daa_score: base.block_daa_score,
            is_coinbase: base.is_coinbase,
            spk_version: base.spk_version,
            covenant_id: base.covenant_id,
            script: base.script.clone(),
        }
    );

    // Verify 88 B boundary (1 compression) vs 89 B (2 compressions: rec + leaf_h)
    let key = make_key(&[0x22u8; 32], 0);
    let e88 = encode_entry(1, 1, false, 0, None, &[0x55u8; 68]);
    let e89 = encode_entry(1, 1, false, 0, None, &[0x55u8; 69]);
    assert_eq!(e88.len(), INLINE_LEAF_MAX_LEN);
    assert_eq!(e89.len(), INLINE_LEAF_MAX_LEN + 1);
    let m88 = Meter::new();
    let m89 = Meter::new();
    let h88 = compute_leaf_hash(&key, &e88, Some(&m88), Phase::Critical).unwrap();
    let h89 = compute_leaf_hash(&key, &e89, Some(&m89), Phase::Critical).unwrap();
    assert_eq!(m88.snapshot().crit_comp, 1);
    assert_eq!(m89.snapshot().crit_comp, 2);
    assert_ne!(h88, h89);

    let base_h = base.to_epmt_leaf_hash();
    let mut m = base.clone();
    m.txid[31] ^= 1;
    assert_ne!(m.to_epmt_leaf_hash(), base_h);
    let mut m = base.clone();
    m.index ^= 1;
    assert_ne!(m.to_epmt_leaf_hash(), base_h);
    let mut m = base.clone();
    m.block_daa_score ^= 1;
    assert_ne!(m.to_epmt_leaf_hash(), base_h);
    let mut m = base.clone();
    m.is_coinbase = false;
    assert_ne!(m.to_epmt_leaf_hash(), base_h);
    let mut m = base.clone();
    m.amount ^= 1;
    assert_ne!(m.to_epmt_leaf_hash(), base_h);
    let mut m = base.clone();
    m.spk_version ^= 1;
    assert_ne!(m.to_epmt_leaf_hash(), base_h);
    let mut m = base.clone();
    m.script[0] ^= 1;
    assert_ne!(m.to_epmt_leaf_hash(), base_h);
    let mut m = base.clone();
    m.covenant_id.as_mut().unwrap()[0] ^= 1;
    assert_ne!(m.to_epmt_leaf_hash(), base_h);
    let mut m = base.clone();
    m.covenant_id = None;
    assert_ne!(m.to_epmt_leaf_hash(), base_h);

    let mut bad_ver = encoded.clone();
    bad_ver[0] = 0x02;
    assert!(decode_entry(&bad_ver).is_err());
    let mut bad_flags = encoded.clone();
    bad_flags[1] |= 0x04;
    assert!(decode_entry(&bad_flags).is_err());
    assert!(decode_entry(&encoded[..30]).is_err());
}

#[test]
fn rate_derived_epoch_width_finality_and_guards() {
    assert_eq!(epoch_width_for_bps(0).unwrap_err(), EpmtError::InvalidBps(0));
    assert_eq!(
        finality_depth_for_bps(0).unwrap_err(),
        EpmtError::InvalidBps(0)
    );

    // E = 100 * BPS divides finality_depth = 43,200 * BPS cleanly (432 epochs) at 1..=32 BPS.
    // 100 BPS (projection) is included for the arithmetic only: rusty-kaspa 68cf8a5
    // `consensus/core/src/config/bps.rs` defines GHOSTDAG k for 1 to 32 BPS only.
    for bps in (1u64..=32).chain(std::iter::once(100)) {
        let ew = epoch_width_for_bps(bps).unwrap();
        let fd = finality_depth_for_bps(bps).unwrap();
        assert_eq!(fd / ew, 432);
        assert_eq!(fd % ew, 0);
        // Conservative upper bound on GHOSTDAG k at rate bps is well below 100 * bps - 1
        let k_est = if bps == 1 { 18 } else { bps * 13 };
        assert!(validate_epoch_width(ew, k_est, fd).is_ok());
    }
    assert_eq!(epoch_width_for_bps(10).unwrap(), DEFAULT_EPOCH_WIDTH);
    assert_eq!(finality_depth_for_bps(10).unwrap(), KASPA_FINALITY_DEPTH_10BPS);

    assert_eq!(
        validate_epoch_width(DEFAULT_GHOSTDAG_K + 1, DEFAULT_GHOSTDAG_K, KASPA_FINALITY_DEPTH_10BPS)
            .unwrap_err(),
        EpmtError::InvalidEpochWidth {
            epoch_width: DEFAULT_GHOSTDAG_K + 1,
            ghostdag_k: DEFAULT_GHOSTDAG_K,
        }
    );
    assert_eq!(
        validate_epoch_width(1_024, DEFAULT_GHOSTDAG_K, KASPA_FINALITY_DEPTH_10BPS).unwrap_err(),
        EpmtError::EpochDoesNotDivideFinality {
            epoch_width: 1_024,
            finality_depth: KASPA_FINALITY_DEPTH_10BPS,
        }
    );

    let state = EpmtState::from_genesis(
        &BTreeMap::new(),
        [0u8; 32],
        0,
        DEFAULT_EPOCH_WIDTH,
        DEFAULT_GHOSTDAG_K,
        KASPA_FINALITY_DEPTH_10BPS,
        None,
    )
    .unwrap();
    assert_eq!(
        state
            .advance_block([1u8; 32], DEFAULT_EPOCH_WIDTH * 2, &[], &[], None)
            .unwrap_err(),
        EpmtError::EpochJumpExceeded {
            parent_epoch: 0,
            child_epoch: 2,
        }
    );
    let s1 = state.advance_block([1u8; 32], 50, &[], &[], None).unwrap();
    assert_eq!(
        s1.advance_block([2u8; 32], 50, &[], &[], None).unwrap_err(),
        EpmtError::BlueScoreRegression {
            parent: 50,
            child: 50
        }
    );
    assert_eq!(
        s1.advance_block([2u8; 32], 49, &[], &[], None).unwrap_err(),
        EpmtError::BlueScoreRegression {
            parent: 50,
            child: 49
        }
    );

    drop(s1);
    drop(state);
    flush_background_reaper();
}
