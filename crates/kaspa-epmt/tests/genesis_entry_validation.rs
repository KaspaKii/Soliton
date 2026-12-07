//! Initial-set entry points validate every entry against the Section 4.2 validity rules, as block
//! intake and snapshot records do; and a window holding both a removal of an absent key and a
//! later re-creation of it is classified identically by both engines.

use std::collections::BTreeMap;

use kaspa_epmt::{
    build_pmt_from_map, encode_entry, make_key, EpmtError, EpmtState, HybridEpmtEngine,
    HybridPmt, Key, MemSubtreeStore, Phase,
};

const E: u64 = 10;
const K: u64 = 3;

fn valid_entry(amount: u64) -> Vec<u8> {
    encode_entry(amount, 1, false, 0, None, &[0x51; 34])
}

fn invalid_entries() -> Vec<(&'static str, Vec<u8>)> {
    let mut bad_version = valid_entry(1);
    bad_version[0] = 0x02;
    let mut reserved = valid_entry(1);
    reserved[1] |= 0x80;
    let mut short_cov = encode_entry(1, 1, false, 0, None, &[0x51; 31]);
    short_cov[1] |= 0x02;
    vec![
        ("empty", vec![]),
        ("2 bytes", vec![0xff, 0xff]),
        ("version 0x02", bad_version),
        ("reserved flag 0x80", reserved),
        ("covenant flag with 31 bytes after the header", short_cov),
    ]
}

fn genesis_with(bad: &[u8], n: u32) -> BTreeMap<Key, Vec<u8>> {
    let mut g: BTreeMap<Key, Vec<u8>> =
        (0..n).map(|i| (make_key(&[0x10; 32], i), valid_entry(i as u64 + 1))).collect();
    g.insert(make_key(&[0x11; 32], 0), bad.to_vec());
    g
}

#[test]
fn genesis_entry_points_reject_invalid_entries() {
    // 3 entries use the serial path, 200 the parallel path of the map builders.
    for n in [3u32, 200] {
        for (name, bad) in invalid_entries() {
            let g = genesis_with(&bad, n);
            let r = build_pmt_from_map(&g, None, Phase::Background);
            assert!(matches!(r, Err(EpmtError::InvalidEntry(_))), "{name} n={n}: build_pmt_from_map");
            let r = EpmtState::from_genesis(&g, [7u8; 32], 5, E, K, 432 * E, None);
            assert!(matches!(r, Err(EpmtError::InvalidEntry(_))), "{name} n={n}: EpmtState");
            let r = HybridPmt::from_map(&g, 8, MemSubtreeStore::new(), None, Phase::Background);
            assert!(matches!(r, Err(EpmtError::InvalidEntry(_))), "{name} n={n}: from_map");
            let r = HybridPmt::from_unsorted_iter(
                g.iter().map(|(k, v)| (*k, v.clone())),
                8,
                MemSubtreeStore::new(),
                None,
                Phase::Background,
            );
            assert!(matches!(r, Err(EpmtError::InvalidEntry(_))), "{name} n={n}: from_unsorted_iter");
            let r = HybridEpmtEngine::from_genesis(
                &g,
                8,
                MemSubtreeStore::new(),
                [7u8; 32],
                5,
                E,
                K,
                432 * E,
                None,
            );
            assert!(matches!(r, Err(EpmtError::InvalidEntry(_))), "{name} n={n}: engine");
        }
    }
}

fn root_kind(e: &EpmtError) -> &EpmtError {
    match e {
        EpmtError::InvalidBlockDiff { reason, .. } => root_kind(reason),
        other => other,
    }
}

#[test]
fn removal_of_absent_key_then_recreation_is_classified_alike() {
    let g: BTreeMap<Key, Vec<u8>> =
        (0..20u32).map(|i| (make_key(&[0x10; 32], i), valid_entry(i as u64 + 1))).collect();
    let mut st = EpmtState::from_genesis(&g, [7u8; 32], 5, E, K, 432 * E, None).unwrap();
    let mut hy = HybridEpmtEngine::from_genesis(
        &g,
        8,
        MemSubtreeStore::new(),
        [7u8; 32],
        5,
        E,
        K,
        432 * E,
        None,
    )
    .unwrap();
    let x = make_key(&[0x30; 32], 0);
    let mut st_err = None;
    let mut hy_err = None;
    for score in 6..80u64 {
        let mut h = [0u8; 32];
        h[..8].copy_from_slice(&score.to_le_bytes());
        let (rems, adds): (Vec<Key>, Vec<(Key, Vec<u8>)>) = match score {
            6 => (vec![x], vec![]),
            7 => (vec![], vec![(x, valid_entry(5))]),
            _ => (vec![], vec![(make_key(&[0x40; 32], score as u32), valid_entry(score))]),
        };
        if st_err.is_none() {
            match st.advance_block(h, score, &rems, &adds, None) {
                Ok(n) => st = n,
                Err(e) => st_err = Some((score, e)),
            }
        }
        if hy_err.is_none() {
            if let Err(e) = hy.advance_block(h, score, &rems, &adds, None) {
                hy_err = Some((score, e));
            }
        }
        if st_err.is_some() && hy_err.is_some() {
            break;
        }
    }
    let (ss, se) = st_err.expect("EpmtState rejects");
    let (hs, he) = hy_err.expect("hybrid rejects");
    assert_eq!(ss, hs, "same rejecting block");
    assert_eq!(root_kind(&se), &EpmtError::RecreatedSpentKey);
    assert_eq!(root_kind(&he), &EpmtError::RecreatedSpentKey);
}
