//! Block intake checks shared by both engines: every added entry must be a valid Section 4.2
//! entry, and a block's diff must fit in MAX_DIFF_PAGES pages (Section 6), since a larger one
//! could be committed but never proven.

use std::collections::BTreeMap;

use kaspa_epmt::{
    encode_entry, hash_block_diff, make_key, EpmtError, EpmtState, HybridEpmtEngine, Key,
    MemSubtreeStore, MAX_DIFF_PAGES, PAGE_SIZE,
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

fn genesis() -> BTreeMap<Key, Vec<u8>> {
    (0..20u32).map(|i| (make_key(&[0x10; 32], i), valid_entry(i as u64 + 1))).collect()
}

#[test]
fn engines_reject_a_block_adding_an_invalid_entry() {
    let g = genesis();
    let st = EpmtState::from_genesis(&g, [7u8; 32], 5, E, K, 432 * E, None).unwrap();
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
    assert_eq!(st.utxo_commitment, hy.utxo_commitment);
    let rems = [make_key(&[0x10; 32], 0)];
    for (name, bad) in invalid_entries() {
        // One valid and one invalid addition: the block is refused as a whole.
        let adds = vec![
            (make_key(&[0x20; 32], 0), valid_entry(9)),
            (make_key(&[0x20; 32], 1), bad.clone()),
        ];
        let err = st.advance_block([8u8; 32], 6, &rems, &adds, None).err();
        assert!(matches!(err, Some(EpmtError::InvalidEntry(_))), "{name}: {err:?}");
        let before = hy.utxo_commitment;
        let err = hy.advance_block([8u8; 32], 6, &rems, &adds, None).err();
        assert!(matches!(err, Some(EpmtError::InvalidEntry(_))), "{name}: {err:?}");
        assert_eq!(hy.utxo_commitment, before, "{name}: rejected block must not change state");
    }
    // The same block with the invalid entry replaced is accepted by both, identically.
    let adds = vec![
        (make_key(&[0x20; 32], 0), valid_entry(9)),
        (make_key(&[0x20; 32], 1), encode_entry(3, 1, true, 0, Some(&[0x77; 32]), &[])),
    ];
    let st2 = st.advance_block([8u8; 32], 6, &rems, &adds, None).unwrap();
    hy.advance_block([8u8; 32], 6, &rems, &adds, None).unwrap();
    assert_eq!(st2.utxo_commitment, hy.utxo_commitment);
}

fn removal_keys(n: usize) -> Vec<Key> {
    (0..n as u64)
        .map(|i| {
            let mut t = [0u8; 32];
            t[..8].copy_from_slice(&i.to_be_bytes());
            make_key(&t, 0)
        })
        .collect()
}

#[test]
fn block_diff_is_limited_to_max_diff_pages() {
    // Exactly MAX_DIFF_PAGES pages (one removal page short of full, plus one addition page).
    let mut rems = removal_keys((MAX_DIFF_PAGES - 1) * PAGE_SIZE);
    let adds = vec![(make_key(&[0xee; 32], 0), valid_entry(1))];
    assert!(hash_block_diff(&rems, &adds, None).unwrap().0.is_some());
    // One more removal opens page MAX_DIFF_PAGES + 1.
    rems.push(make_key(&[0xff; 32], 0));
    assert_eq!(
        hash_block_diff(&rems, &adds, None).err(),
        Some(EpmtError::DiffTooManyPages {
            pages: MAX_DIFF_PAGES + 1,
            max: MAX_DIFF_PAGES
        })
    );
}
