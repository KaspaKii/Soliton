//! The delta-window index serves the same proofs as the one-shot generator, keeps the MMR peaks
//! the epoch MMR holds, and follows a growing tail by hashing only the new blocks.

use std::collections::BTreeMap;

use kaspa_epmt::{
    encode_entry, generate_delta_event_proof, make_key, verify_delta_event_proof, DeltaEpochSlot,
    DeltaEventKind, DeltaWindowIndex, EpmtState, Key,
};

const E: u64 = 16;

fn entry(n: u64) -> Vec<u8> {
    encode_entry(n, 1, false, 0, None, &[0x51; 34])
}

fn genesis() -> BTreeMap<Key, Vec<u8>> {
    (0..64u32).map(|i| (make_key(&[0x10; 32], i), entry(i as u64 + 1))).collect()
}

/// Blocks 1..=n, each removing one genesis coin and adding two; keys repeat across blocks so the
/// latest-occurrence rule is exercised. Returns every state along the way.
fn chain(n: u64) -> (Vec<EpmtState>, Vec<Key>, Vec<Key>) {
    let g = genesis();
    let mut st = EpmtState::from_genesis(&g, [7u8; 32], 0, E, 3, 40 * E, None).unwrap();
    let mut states = vec![st.clone()];
    let mut removed = Vec::new();
    let mut added = Vec::new();
    let a1_key = |b: u64| make_key(&[0x20; 32], b as u32);
    for bs in 1..=n {
        // First 64 blocks spend a genesis coin; later ones spend the coin added 60 blocks back.
        let rem = if bs <= 64 { make_key(&[0x10; 32], bs as u32 - 1) } else { a1_key(bs - 60) };
        // From block 66 the second addition re-creates a coin removed in the previous block.
        let a1 = a1_key(bs);
        let a2 = if bs >= 66 { a1_key(bs - 61) } else { make_key(&[0x30; 32], bs as u32) };
        let adds = vec![(a1, entry(bs)), (a2, entry(bs + 1000))];
        let bh = {
            let mut h = [0u8; 32];
            h[..8].copy_from_slice(&bs.to_le_bytes());
            h
        };
        st = st.advance_block(bh, bs, &[rem], &adds, None).unwrap();
        removed.push(rem);
        added.extend([a1, a2]);
        states.push(st.clone());
    }
    (states, removed, added)
}

/// Digest over every proof the one-shot generator produces for one state.
fn proofs_digest(st: &EpmtState, removed: &[Key], added: &[Key]) -> String {
    let mut h = blake2b_simd::Params::new().hash_length(32).to_state();
    for slot in [DeltaEpochSlot::DeltaCurr, DeltaEpochSlot::DeltaPrev] {
        for k in removed {
            if let Ok(p) = generate_delta_event_proof(st, slot, k, DeltaEventKind::Removal, None) {
                h.update(&[slot as u8, 0]);
                h.update(&p);
            }
        }
        for k in added {
            let lookup: BTreeMap<Key, Vec<u8>> = BTreeMap::from([(*k, entry(5))]);
            if let Ok(p) =
                generate_delta_event_proof(st, slot, k, DeltaEventKind::Addition, Some(&lookup))
            {
                h.update(&[slot as u8, 1]);
                h.update(&p);
            }
        }
    }
    hex::encode(h.finalize().as_bytes())
}

#[test]
fn one_shot_proofs_are_unchanged() {
    let (states, removed, added) = chain(70);
    let mut all = String::new();
    for n in [1usize, 5, 16, 17, 31, 33, 47, 70] {
        all.push_str(&proofs_digest(&states[n], &removed, &added));
    }
    let h = blake2b_simd::Params::new().hash_length(32).hash(all.as_bytes());
    assert_eq!(hex::encode(h.as_bytes()), "1ba2643c41d76020bea2f4a6bcbd4ba16341437dec28c9ef2eb92b7a6bb1021a");
}

fn tail(st: &EpmtState, slot: DeltaEpochSlot) -> Option<&std::sync::Arc<kaspa_epmt::state::DeltaChunk>> {
    match slot {
        DeltaEpochSlot::DeltaCurr => st.delta_curr_log.as_ref(),
        DeltaEpochSlot::DeltaPrev => st.delta_prev_log.as_ref(),
    }
}

#[test]
fn indexed_proofs_match_one_shot_proofs_and_verify() {
    let (states, removed, added) = chain(70);
    let mut checked = 0;
    for n in [1usize, 5, 16, 17, 31, 33, 47, 70] {
        let st = &states[n];
        for slot in [DeltaEpochSlot::DeltaCurr, DeltaEpochSlot::DeltaPrev] {
            let mut idx = DeltaWindowIndex::new();
            idx.sync(tail(st, slot));
            for k in &removed {
                let a = generate_delta_event_proof(st, slot, k, DeltaEventKind::Removal, None);
                let b = idx.generate_proof(st, slot, k, DeltaEventKind::Removal, None);
                assert_eq!(a.is_ok(), b.is_ok());
                if let (Ok(a), Ok(b)) = (a, b) {
                    assert_eq!(a, b);
                    verify_delta_event_proof(&st.utxo_commitment, st.last_blue_score, E, k, &b)
                        .unwrap();
                    checked += 1;
                }
            }
            for k in &added {
                let lookup: BTreeMap<Key, Vec<u8>> = BTreeMap::from([(*k, entry(5))]);
                let a = generate_delta_event_proof(st, slot, k, DeltaEventKind::Addition, Some(&lookup));
                let b = idx.generate_proof(st, slot, k, DeltaEventKind::Addition, Some(&lookup));
                assert_eq!(a.is_ok(), b.is_ok());
                if let (Ok(a), Ok(b)) = (a, b) {
                    assert_eq!(a, b);
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 200, "only {checked} proofs compared");
}

#[test]
fn index_peaks_are_the_epoch_mmr_peaks() {
    let (states, _, _) = chain(70);
    for st in &states {
        let mut idx = DeltaWindowIndex::new();
        idx.sync(tail(st, DeltaEpochSlot::DeltaCurr));
        let want: Vec<[u8; 48]> = st.delta_curr_mmr.peaks.iter().map(|(_, h)| *h).collect();
        assert_eq!(idx.peaks(), want);
        let mut idx = DeltaWindowIndex::new();
        idx.sync(tail(st, DeltaEpochSlot::DeltaPrev));
        let want: Vec<[u8; 48]> = st.delta_prev_mmr.peaks.iter().map(|(_, h)| *h).collect();
        assert_eq!(idx.peaks(), want);
    }
}

#[test]
fn following_the_tail_hashes_only_new_blocks_and_a_reorg_rebuilds() {
    let (states, _, _) = chain(15);
    // One long epoch (E = 16, 15 blocks): the window only grows.
    let slot = DeltaEpochSlot::DeltaCurr;
    let mut idx = DeltaWindowIndex::new();
    let mut last = 0;
    for st in &states {
        idx.sync(tail(st, slot));
        let delta = idx.hash_count() - last;
        // A block costs one leaf plus the nodes it completes: at most 1 + log2(window) hashes.
        assert!(delta <= 1 + 5, "{delta} hashes for one block");
        last = idx.hash_count();
    }
    let full = idx.hash_count();
    // Syncing to the same tail is free; moving back to an ancestor rebuilds that shorter window.
    idx.sync(tail(&states[states.len() - 1], slot));
    assert_eq!(idx.hash_count(), full);
    idx.sync(tail(&states[8], slot));
    assert_eq!(idx.len(), 8);
    assert!(idx.hash_count() > full);
}
