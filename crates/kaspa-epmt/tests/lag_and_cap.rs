//! Checks for the one-block lag, the verifier's epoch source and the absence of an epoch
//! mutation cap.
use std::collections::BTreeMap;

use kaspa_epmt::{
    encode_entry, generate_proof, make_key, verify_opening_bytes, verify_proof, EpmtState,
    HybridEpmtEngine, Key, MemSubtreeStore, ProofOutcome,
};

const E: u64 = 5;
const K: u64 = 3;
const FINALITY: u64 = 432_000;

fn entry(v: u64) -> Vec<u8> {
    encode_entry(v, 1, false, 0, None, &[0x51u8; 20])
}

fn block_hash(tag: u8, bs: u64) -> [u8; 32] {
    let mut h = [tag; 32];
    h[..8].copy_from_slice(&bs.to_le_bytes());
    h
}

/// A chain block's post-state commitment covers its own hash through its MMR leaf, so no
/// block can carry its own root. Two blocks that differ only in hash give different commitments
/// for a non-empty diff (every Kaspa chain block's diff is non-empty).
#[test]
fn f1_post_state_commitment_depends_on_own_block_hash() {
    let mut utxos = BTreeMap::new();
    utxos.insert(make_key(&[1u8; 32], 0), entry(10));
    let g = EpmtState::from_genesis(&utxos, [0u8; 32], 0, E, K, FINALITY, None).unwrap();
    let adds = vec![(make_key(&[2u8; 32], 0), entry(20))];

    let a = g.advance_block([0xAA; 32], 1, &[], &adds, None).unwrap();
    let b = g.advance_block([0xBB; 32], 1, &[], &adds, None).unwrap();
    assert_ne!(a.utxo_commitment, b.utxo_commitment);

    // An empty diff appends no leaf, so the hash does not enter; Kaspa chain blocks never have one.
    let a0 = g.advance_block([0xAA; 32], 1, &[], &[], None).unwrap();
    let b0 = g.advance_block([0xBB; 32], 1, &[], &[], None).unwrap();
    assert_eq!(a0.utxo_commitment, b0.utxo_commitment);
}

/// Block B carries C(S(SP(B))). A verifier must take the epoch from the selected
/// parent's blue score. Taking it from B's own blue score fails exactly when B opens an epoch.
#[test]
fn f13_lagged_commitment_verifies_only_with_parent_blue_score() {
    let mut genesis = BTreeMap::new();
    for i in 0..8u32 {
        genesis.insert(make_key(&[3u8; 32], i), entry(100 + i as u64));
    }
    let probe: Key = make_key(&[3u8; 32], 2);

    let mut parent = EpmtState::from_genesis(&genesis, [0u8; 32], 0, E, K, FINALITY, None).unwrap();
    let mut boundary_rejections = 0;
    let mut checked_base_proof = false;
    for (i, bs) in [1u64, 2, 4, 5, 6, 9, 10, 11, 13, 15, 16]
        .into_iter()
        .enumerate()
    {
        let adds = vec![(make_key(&[4u8; 32], i as u32), entry(bs))];
        let hash = block_hash(0x40, bs);

        // What the child block carries, and what its verifier is given.
        let carried = parent.utxo_commitment;
        let opening = parent.epoch_opening().unwrap();
        let parent_bs = parent.last_blue_score;

        verify_opening_bytes(&opening, &carried, parent_bs, E, None).unwrap();
        let own = verify_opening_bytes(&opening, &carried, bs, E, None);
        if bs / E == parent_bs / E {
            own.unwrap();
        } else {
            assert!(
                own.is_err(),
                "own blue score {bs} must not verify the lagged root"
            );
            boundary_rejections += 1;
        }

        // Base proof at the first boundary, while the base set is still the genesis set.
        if bs / E != parent_bs / E && parent.base_block_hash == [0u8; 32] {
            let proof = generate_proof(&parent, &probe, &genesis).unwrap();
            let ok = verify_proof(&carried, parent_bs, E, &probe, &proof).unwrap();
            assert_eq!(ok.outcome, ProofOutcome::Member(genesis[&probe].clone()));
            assert!(verify_proof(&carried, bs, E, &probe, &proof).is_err());
            checked_base_proof = true;
        }

        parent = parent.advance_block(hash, bs, &[], &adds, None).unwrap();
    }
    assert_eq!(boundary_rejections, 3);
    assert!(checked_base_proof);
}

/// One epoch of 4,000,004 gross changes, above a cap of 4,000,000, is accepted, and
/// the chain crosses two boundaries (the second folds the heavy epoch). The in-RAM state and the
/// hybrid engine agree on every commitment. Heavy: run with `--release -- --ignored`.
#[test]
#[ignore]
fn f2_epoch_above_old_cap_is_accepted_and_folds() {
    const N: u32 = 1_000_001;
    const WIDE_E: u64 = 1_000;
    let mut genesis = BTreeMap::new();
    genesis.insert(make_key(&[5u8; 32], 0), entry(1));
    let e = entry(7);
    let keys =
        |round: u8| -> Vec<Key> { (0..N).map(|i| make_key(&[0x60 + round; 32], i)).collect() };
    // (blue_score, round, add?) for the heavy epoch, then two openings with one addition each.
    let heavy = [
        (1u64, 0u8, true),
        (2, 0, false),
        (3, 1, true),
        (4, 1, false),
    ];
    let openings = [1_000u64, 2_000];

    let mut state =
        EpmtState::from_genesis(&genesis, [0u8; 32], 0, WIDE_E, 124, FINALITY, None).unwrap();
    let mut roots = Vec::new();
    for &(bs, round, add) in &heavy {
        let ks = keys(round);
        state = if add {
            let adds: Vec<(Key, Vec<u8>)> = ks.into_iter().map(|k| (k, e.clone())).collect();
            state.advance_block(block_hash(0x70, bs), bs, &[], &adds, None)
        } else {
            state.advance_block(block_hash(0x70, bs), bs, &ks, &[], None)
        }
        .unwrap();
        roots.push(state.utxo_commitment);
    }
    assert_eq!(state.delta_curr_gross_mutations, 4 * N as u64);
    assert!(state.delta_curr_gross_mutations > 4_000_000);
    for (j, &bs) in openings.iter().enumerate() {
        let adds = vec![(make_key(&[0x7F; 32], j as u32), e.clone())];
        state = state
            .advance_block(block_hash(0x70, bs), bs, &[], &adds, None)
            .unwrap();
        roots.push(state.utxo_commitment);
    }
    assert_eq!(state.epoch_id, 2);
    // Every heavy-epoch coin was created and spent inside the epoch, so the fold nets to zero.
    assert_eq!(state.epoch_opening().unwrap()[48..54], [2, 0, 0, 0, 0, 0]);
    drop(state);

    let mut engine = HybridEpmtEngine::from_genesis(
        &genesis,
        4,
        MemSubtreeStore::new(),
        [0u8; 32],
        0,
        WIDE_E,
        124,
        FINALITY,
        None,
    )
    .unwrap();
    let mut i = 0;
    for &(bs, round, add) in &heavy {
        let ks = keys(round);
        if add {
            let adds: Vec<(Key, Vec<u8>)> = ks.into_iter().map(|k| (k, e.clone())).collect();
            engine.advance_block(block_hash(0x70, bs), bs, &[], &adds, None)
        } else {
            engine.advance_block(block_hash(0x70, bs), bs, &ks, &[], None)
        }
        .unwrap();
        assert_eq!(engine.utxo_commitment, roots[i]);
        i += 1;
    }
    assert_eq!(engine.delta_curr_gross_mutations, 4 * N as u64);
    for (j, &bs) in openings.iter().enumerate() {
        let adds = vec![(make_key(&[0x7F; 32], j as u32), e.clone())];
        engine
            .advance_block(block_hash(0x70, bs), bs, &[], &adds, None)
            .unwrap();
        assert_eq!(engine.utxo_commitment, roots[i]);
        i += 1;
    }
}
