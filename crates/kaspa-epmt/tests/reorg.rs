//! Randomized reorg, branch-switch, rollback-vs-fresh-replay, and storage fault-injection tests.
use std::collections::BTreeMap;
use std::sync::Arc;

use kaspa_epmt::{
    build_pmt_from_map, compute_base_id_from_triple, compute_epoch_anchor,
    compute_header_commitment, compute_leaf_hash, deserialize_incremental_page, encode_entry,
    flush_background_reaper, make_key, net_delta_log, root_triple, serialize_incremental_page,
    top_bits, verify_opening_bytes, verify_opening_bytes_with_schedule, verify_page_integrity,
    DeltaChunk, EpmtError, EpmtState, EpochCoordinator, EpochSchedule, EpochUndoEntry, FoldOp,
    HashedAdd, Hash32, HybridEpmtEngine, HybridPmt, Key, MemSubtreeStore, PageWrite, Phase,
    SegmentParams, SubtreeStore,
};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};

#[derive(Clone)]
struct BlockRecord {
    hash: Hash32,
    blue_score: u64,
    removals: Vec<Key>,
    additions: Vec<(Key, Vec<u8>)>,
}

fn block_hash_for(branch: u64, seq: u64) -> Hash32 {
    let mut pre = [0u8; 16];
    pre[0..8].copy_from_slice(&branch.to_le_bytes());
    pre[8..16].copy_from_slice(&seq.to_le_bytes());
    let d = blake2b_simd::Params::new().hash_length(32).hash(&pre);
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_bytes());
    out
}

fn rand_utxo(rng: &mut StdRng, daa: u64) -> (Key, Vec<u8>) {
    let txid: [u8; 32] = rng.gen();
    let idx = rng.gen_range(0..4u32);
    let slen = if rng.gen_ratio(1, 5) { 96 } else { 34 };
    let mut script = vec![0u8; slen];
    rng.fill_bytes(&mut script);
    let cov: Option<[u8; 32]> = if rng.gen_ratio(1, 3) {
        Some(rng.gen())
    } else {
        None
    };
    (
        make_key(&txid, idx),
        encode_entry(
            rng.gen_range(1..1_000_000_000),
            daa,
            false,
            0,
            cov.as_ref(),
            &script,
        ),
    )
}

fn gen_block(
    rng: &mut StdRng,
    branch: u64,
    blue_score: u64,
    live: &mut BTreeMap<Key, Vec<u8>>,
) -> BlockRecord {
    let keys: Vec<Key> = live.keys().copied().collect();
    let n_rem = rng.gen_range(0..=keys.len().min(6));
    let mut removals = Vec::with_capacity(n_rem);
    let mut picked = std::collections::HashSet::new();
    while removals.len() < n_rem && picked.len() < keys.len() {
        let k = keys[rng.gen_range(0..keys.len())];
        if picked.insert(k) {
            removals.push(k);
        }
    }
    let n_add = rng.gen_range(0..=8usize);
    let mut additions = Vec::with_capacity(n_add);
    while additions.len() < n_add {
        let (k, e) = rand_utxo(rng, blue_score);
        if !live.contains_key(&k) && !picked.contains(&k) {
            picked.insert(k);
            additions.push((k, e));
        }
    }
    for k in &removals {
        live.remove(k);
    }
    for (k, e) in &additions {
        live.insert(*k, e.clone());
    }
    BlockRecord {
        hash: block_hash_for(branch, blue_score),
        blue_score,
        removals,
        additions,
    }
}

fn replay_from_genesis(
    genesis: &BTreeMap<Key, Vec<u8>>,
    gen_hash: Hash32,
    epoch_width: u64,
    chain: &[BlockRecord],
) -> EpmtState {
    let mut s = EpmtState::from_genesis(genesis, gen_hash, 0, epoch_width, 2, 432_000, None)
        .unwrap()
        .with_async_pipeline(false);
    for blk in chain {
        s = s
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
    }
    s
}

#[test]
fn randomized_branch_switches_and_rollbacks_match_fresh_replay() {
    let mut rng = StdRng::seed_from_u64(0x2026_0606);
    let epoch_width = 10u64;
    let gen_hash = block_hash_for(0, 0);

    let mut genesis = BTreeMap::new();
    for _ in 0..80 {
        let (k, e) = rand_utxo(&mut rng, 0);
        genesis.insert(k, e);
    }

    let coord = EpochCoordinator::new(256);
    let gen_state = Arc::new(
        EpmtState::from_genesis(&genesis, gen_hash, 0, epoch_width, 2, 432_000, None).unwrap(),
    );
    coord.insert(gen_hash, Arc::clone(&gen_state));

    let mut active_chain: Vec<BlockRecord> = Vec::new();
    let mut active_live = genesis.clone();
    let mut active_state = gen_state;

    // Also keep a synchronized HybridPmt across epoch rollbacks and re-folds
    let mut hyb = HybridPmt::from_map(&genesis, 6, MemSubtreeStore::new(), None, Phase::Unmetered)
        .unwrap();
    let mut hyb_epoch_history: Vec<(u64, BTreeMap<Key, Vec<u8>>)> = vec![(0, genesis.clone())];

    let mut branch_id = 1u64;
    for round in 0..25u64 {
        // Advance 3..14 blocks on the active branch (crossing epoch boundaries)
        let steps = rng.gen_range(3..=14usize);
        for _ in 0..steps {
            let next_bs = active_chain.last().map(|b| b.blue_score).unwrap_or(0)
                + rng.gen_range(1..=3u64);
            let blk = gen_block(&mut rng, branch_id, next_bs, &mut active_live);
            let next_state = Arc::new(
                active_state
                    .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
                    .unwrap(),
            );
            coord.insert(blk.hash, Arc::clone(&next_state));
            active_state = next_state;
            active_chain.push(blk);

            // Mirror epoch folds into HybridPmt whenever an epoch opens
            let ep = active_state.epoch_id;
            if ep > hyb_epoch_history.last().unwrap().0 {
                // Fold diff from last stored hybrid live map to current active_live
                let prev_live = &hyb_epoch_history.last().unwrap().1;
                let mut ops = Vec::new();
                for k in prev_live.keys() {
                    if !active_live.contains_key(k) {
                        ops.push(FoldOp::remove(*k));
                    }
                }
                for (k, e) in &active_live {
                    if !prev_live.contains_key(k) {
                        let lh = compute_leaf_hash(k, e, None, Phase::Unmetered).unwrap();
                        ops.push(FoldOp::add(*k, e.len() as u32, lh));
                    }
                }
                ops.sort_unstable_by(|a, b| a.key.cmp(&b.key));
                let triple = hyb
                    .batch_fold_epoch(ep, &ops, None, Phase::Unmetered, true)
                    .unwrap();
                let rebuilt = build_pmt_from_map(&active_live, None, Phase::Unmetered).unwrap();
                assert_eq!(triple, root_triple(rebuilt.as_ref()));
                hyb_epoch_history.push((ep, active_live.clone()));
            }
        }

        // Check active EpmtState matches a completely fresh replay from genesis!
        let fresh = replay_from_genesis(&genesis, gen_hash, epoch_width, &active_chain);
        assert_eq!(
            active_state.utxo_commitment, fresh.utxo_commitment,
            "commitment mismatch on round {round}"
        );
        assert_eq!(active_state.base_triple(), fresh.base_triple());
        assert_eq!(active_state.base_block_hash, fresh.base_block_hash);
        assert_eq!(active_state.base_blue_score, fresh.base_blue_score);

        // Perform a random reorg back 1..=min(20, len) blocks (often crossing 1-3 epochs!)
        if !active_chain.is_empty() {
            let cut = rng.gen_range(0..active_chain.len());
            // Cap rewind depth to 6 epochs so HybridPmt's 8-epoch undo journal always covers it
            let min_allowed_ep = hyb_epoch_history
                .last()
                .unwrap()
                .0
                .saturating_sub(6);
            let target_cut = active_chain
                .iter()
                .enumerate()
                .skip(cut)
                .find(|(_, b)| b.blue_score / epoch_width >= min_allowed_ep)
                .map(|(i, _)| i)
                .unwrap_or(active_chain.len() - 1);

            active_chain.truncate(target_cut);
            let fork_hash = active_chain.last().map(|b| b.hash).unwrap_or(gen_hash);
            active_state = coord.get(&fork_hash).expect("fork point retained in coordinator");

            // Recompute active_live at fork point
            active_live = genesis.clone();
            for b in &active_chain {
                for k in &b.removals {
                    active_live.remove(k);
                }
                for (k, e) in &b.additions {
                    active_live.insert(*k, e.clone());
                }
            }

            // Rewind HybridPmt to match the fork epoch
            let fork_ep = active_state.epoch_id;
            let rewind_target = fork_ep + 1;
            let rewound_triple = hyb.rewind_to_before(rewind_target).unwrap();
            while hyb_epoch_history.len() > 1 && hyb_epoch_history.last().unwrap().0 >= rewind_target {
                hyb_epoch_history.pop();
            }
            let expected_hyb_live = &hyb_epoch_history.last().unwrap().1;
            let rebuilt = build_pmt_from_map(expected_hyb_live, None, Phase::Unmetered).unwrap();
            assert_eq!(
                rewound_triple,
                root_triple(rebuilt.as_ref()),
                "HybridPmt inverse-op rewind mismatch on round {round}"
            );

            // Switch to a new competing branch ID
            branch_id += 1;
        }
    }
    flush_background_reaper();
}

#[test]
fn fault_injection_corrupt_page_oversized_decode_and_recreate_spent() {
    // 1. Oversized advertised counts rejected immediately without OOM
    let mut bad_undo = Vec::new();
    bad_undo.extend_from_slice(&1u64.to_le_bytes());
    bad_undo.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(EpochUndoEntry::decode(&bad_undo).is_err());

    let mut bad_page = Vec::new();
    bad_page.extend_from_slice(&0x4550u16.to_le_bytes());
    bad_page.extend_from_slice(&3u16.to_le_bytes());
    bad_page.extend_from_slice(&0u32.to_le_bytes());
    bad_page.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(deserialize_incremental_page(&bad_page).is_err());

    // 2. Corrupted page root hash detected immediately by HybridPmt's zero-hash TopArena check
    let mut rng = StdRng::seed_from_u64(99);
    let mut init = BTreeMap::new();
    for _ in 0..40 {
        let (k, e) = rand_utxo(&mut rng, 0);
        init.insert(k, e);
    }
    let mut hyb = HybridPmt::from_map(&init, 4, MemSubtreeStore::new(), None, Phase::Unmetered)
        .unwrap();
    let victim_key = *init.keys().next().unwrap();
    let victim_bid = top_bits(&victim_key, 4);

    // Tamper 1 bit of the serialized page's root hash in MemSubtreeStore
    let mut raw = hyb.store.get_page(victim_bid).unwrap().unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0x01;
    // Offline scrubber also catches internal/root corruption when internal node is modified
    hyb.store.insert_raw_page_for_test(victim_bid, raw);

    let err = hyb
        .batch_fold_epoch(1, &[FoldOp::remove(victim_key)], None, Phase::Unmetered, true)
        .unwrap_err();
    assert_eq!(
        err,
        EpmtError::PageIntegrityMismatch {
            bucket_id: victim_bid
        }
    );

    // 3. Offline verify_page_integrity catches corrupt internal node hash
    let tree = build_pmt_from_map(&init, None, Phase::Unmetered)
        .unwrap()
        .unwrap();
    let mut pblob = serialize_incremental_page(&tree).unwrap();
    assert!(verify_page_integrity(&pblob).is_ok());
    let tail = pblob.len() - 1;
    pblob[tail] ^= 0x80; // flip bit in root internal node's hash
    assert!(verify_page_integrity(&pblob).is_err());

    // 4. net_delta_log rejects recreating a previously removed outpoint
    let k = make_key(&[0x55u8; 32], 0);
    let c1 = Arc::new(DeltaChunk {
        parent: None,
        block_hash: [0x01u8; 32],
        blue_score: 1,
        diff_root: [0xaa; 48],
        removals: vec![k].into_boxed_slice(),
        hashed_adds: Vec::new().into_boxed_slice(),
    });
    let c2 = Arc::new(DeltaChunk {
        parent: Some(c1),
        block_hash: [0x02u8; 32],
        blue_score: 2,
        diff_root: [0xbb; 48],
        removals: Vec::new().into_boxed_slice(),
        hashed_adds: vec![HashedAdd {
            key: k,
            entry_len: 54,
            leaf_hash: [0x11u8; 48],
        }]
        .into_boxed_slice(),
    });
    assert_eq!(
        net_delta_log(Some(&c2)).unwrap_err(),
        EpmtError::RecreatedSpentKey
    );
}


#[test]
fn cold_reopen_hybrid_store_matches_live_root_and_scrubs_corruption() {
    let mut rng = StdRng::seed_from_u64(0x2026_0808);
    let mut init = BTreeMap::new();
    for _ in 0..150 {
        let (k, e) = rand_utxo(&mut rng, 0);
        init.insert(k, e);
    }

    let mut hyb =
        HybridPmt::from_map(&init, 6, MemSubtreeStore::new(), None, Phase::Unmetered).unwrap();
    let live_triple = hyb.root_triple();

    // Cold reopen WITHOUT scrub (zero-hash TopArena rebuild)
    let live_bid = compute_base_id_from_triple(&live_triple.0, live_triple.1, live_triple.2, None, Phase::Unmetered).unwrap();
    let fast_reopen = HybridPmt::reopen_from_store(6, hyb.store.clone(), false, Some(&live_bid)).unwrap();
    assert_eq!(fast_reopen.root_triple(), live_triple);

    // Cold reopen WITH full cryptographic scrub
    let scrubbed_reopen = HybridPmt::reopen_from_store(6, hyb.store.clone(), true, Some(&live_bid)).unwrap();
    assert_eq!(scrubbed_reopen.root_triple(), live_triple);

    // Inject 1-bit internal hash corruption inside a multi-leaf bucket -> scrub MUST reject!
    let corrupt_bid = hyb
        .store
        .scan_pages()
        .unwrap()
        .into_iter()
        .find(|(_, blob)| blob.len() > 12 + 89)
        .expect("at least one multi-leaf page")
        .0;
    let mut raw = hyb.store.get_page(corrupt_bid).unwrap().unwrap();
    let tail = raw.len() - 1;
    raw[tail] ^= 0x01;
    hyb.store.insert_raw_page_for_test(corrupt_bid, raw);

    assert!(HybridPmt::reopen_from_store(6, hyb.store.clone(), true, Some(&live_bid)).is_err());
}


#[test]
fn cold_reopen_rejects_cross_bucket_swap_wrong_pin_depth_and_dead_nodes() {
    let mut rng = StdRng::seed_from_u64(0x2026_0909);
    let mut init = BTreeMap::new();
    for _ in 0..200 {
        let (k, e) = rand_utxo(&mut rng, 0);
        init.insert(k, e);
    }

    let hyb =
        HybridPmt::from_map(&init, 6, MemSubtreeStore::new(), None, Phase::Unmetered).unwrap();
    let pages = hyb.store.scan_pages().unwrap();
    assert!(pages.len() >= 2);

    // 1. Cross-bucket page swap MUST be rejected by BOTH fast reopen and scrubbed reopen!
    let mut swapped_store = hyb.store.clone();
    let (bid_a, blob_a) = pages[0].clone();
    let (bid_b, blob_b) = pages[1].clone();
    swapped_store.insert_raw_page_for_test(bid_a, blob_b);
    swapped_store.insert_raw_page_for_test(bid_b, blob_a);
    assert!(HybridPmt::reopen_from_store(6, swapped_store.clone(), false, None).is_err());
    assert!(HybridPmt::reopen_from_store(6, swapped_store, true, None).is_err());

    // 2. Reopening with wrong (smaller) pin_depth where bid >= (1 << pin_depth) MUST fail!
    assert!(HybridPmt::reopen_from_store(4, hyb.store.clone(), false, None).is_err());
    assert!(HybridPmt::reopen_from_store(4, hyb.store.clone(), true, None).is_err());

    // 3. Injecting an unreachable dead leaf into a valid page MUST be rejected by verify_page_integrity!
    let (valid_bid, valid_blob) = pages[0].clone();
    let orig_root = u32::from_le_bytes(valid_blob[4..8].try_into().unwrap());
    let orig_cnt = u32::from_le_bytes(valid_blob[8..12].try_into().unwrap());
    let mut dead_blob = valid_blob.clone();
    dead_blob[8..12].copy_from_slice(&(orig_cnt + 1).to_le_bytes());
    dead_blob[4..8].copy_from_slice(&orig_root.to_le_bytes());
    // Append a syntactically valid 89 B leaf node that is never referenced from root_idx
    dead_blob.push(0x01);
    dead_blob.extend_from_slice(&[0x00u8; 36]);
    dead_blob.extend_from_slice(&54u32.to_le_bytes());
    dead_blob.extend_from_slice(&[0xaa; 48]);
    assert!(verify_page_integrity(&dead_blob).is_err());

    let mut dead_store = hyb.store.clone();
    dead_store.insert_raw_page_for_test(valid_bid, dead_blob);
    assert!(HybridPmt::reopen_from_store(6, dead_store, true, None).is_err());
}

#[test]
fn async_hybrid_epmt_engine_matches_in_ram_and_rewinds_cleanly() {
    let mut rng = StdRng::seed_from_u64(0x2026_0910);
    let epoch_width = 10u64;
    let gen_hash = block_hash_for(7, 0);

    let mut genesis = BTreeMap::new();
    for _ in 0..120 {
        let (k, e) = rand_utxo(&mut rng, 0);
        genesis.insert(k, e);
    }

    let mut in_ram = EpmtState::from_genesis(&genesis, gen_hash, 0, epoch_width, 2, 432_000, None)
        .unwrap()
        .with_async_pipeline(true);
    let mut engine = HybridEpmtEngine::from_genesis(
        &genesis,
        6,
        MemSubtreeStore::new(),
        gen_hash,
        0,
        epoch_width,
        2,
        432_000,
        None,
    )
    .unwrap()
    .with_async_pipeline(true);
    assert_eq!(in_ram.utxo_commitment, engine.utxo_commitment);

    let mut live = genesis.clone();
    let mut saved_base_triples = BTreeMap::new();
    saved_base_triples.insert(0u64, engine.base_triple());

    for bs in 1..=45u64 {
        let blk = gen_block(&mut rng, 7, bs, &mut live);
        in_ram = in_ram
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        engine
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        assert_eq!(in_ram.utxo_commitment, engine.utxo_commitment);
        assert_eq!(in_ram.base_triple(), engine.base_triple());
        assert_eq!(in_ram.epoch_opening().unwrap(), engine.epoch_opening().unwrap());
        saved_base_triples.entry(engine.epoch_id).or_insert_with(|| engine.base_triple());
    }

    let mut saved_openings: BTreeMap<u64, (Hash32, u64, [u8; 48], [u8; 196])> = BTreeMap::new();
    // Replay saved epoch 2 opening from scratch to cross-check full engine state after rewind
    let mut replay_check =
        EpmtState::from_genesis(&genesis, gen_hash, 0, epoch_width, 2, 432_000, None)
            .unwrap()
            .with_async_pipeline(false);
    let mut rng_replay = StdRng::seed_from_u64(0x2026_0910);
    let mut g2 = BTreeMap::new();
    for _ in 0..120 {
        let (k, e) = rand_utxo(&mut rng_replay, 0);
        g2.insert(k, e);
    }
    let mut live2 = g2;
    for bs in 1..=20u64 {
        let blk = gen_block(&mut rng_replay, 7, bs, &mut live2);
        replay_check = replay_check
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        if bs == 20 {
            saved_openings.insert(
                replay_check.epoch_id,
                (
                    replay_check.utxo_commitment,
                    replay_check.last_blue_score,
                    replay_check.base_id,
                    replay_check.epoch_opening().unwrap(),
                ),
            );
        }
    }

    // Rewind even while an async speculative fold may be running -> matches saved epoch 2 completely!
    let rewound = engine.rewind_hybrid_to_before(3).unwrap();
    assert_eq!(rewound, saved_base_triples[&2]);
    assert_eq!(engine.epoch_id, 2);
    assert_eq!(engine.last_blue_score, 20);
    assert_eq!(engine.base_triple(), rewound);

    let expected_base_id = compute_base_id_from_triple(
        &rewound.0,
        rewound.1,
        rewound.2,
        None,
        Phase::Unmetered,
    )
    .unwrap();
    assert_eq!(engine.base_id, expected_base_id);

    let recomputed_anchor = compute_epoch_anchor(
        engine.epoch_id,
        &engine.base_block_hash,
        engine.base_blue_score,
        &engine.base_id,
        &engine.delta_prev_tail,
        None,
        Phase::Unmetered,
    );
    assert_eq!(engine.epoch_anchor, recomputed_anchor);
    let recomputed_commit = compute_header_commitment(
        &engine.epoch_anchor,
        &engine.delta_curr_tail,
        None,
        Phase::Unmetered,
    );
    assert_eq!(engine.utxo_commitment, recomputed_commit);

    let opening = engine.epoch_opening().unwrap();
    let verified_op = verify_opening_bytes(
        &opening,
        &engine.utxo_commitment,
        engine.last_blue_score,
        engine.epoch_width,
        Some(&engine.base_block_hash),
    )
    .unwrap();
    assert_eq!(verified_op.base_root, rewound.0);
    assert_eq!(verified_op.base_count, rewound.1);
    assert_eq!(verified_op.base_bytes, rewound.2);

    let (ep2_commit, ep2_bs, ep2_bid, ep2_opening) = saved_openings.remove(&2).unwrap();
    assert_eq!(engine.utxo_commitment, ep2_commit);
    assert_eq!(engine.last_blue_score, ep2_bs);
    assert_eq!(engine.base_id, ep2_bid);
    assert_eq!(opening, ep2_opening);

    // Uncovered target (epoch 0 has no predecessor checkpoint / undo) returns Err without mutating engine
    assert!(matches!(
        engine.rewind_hybrid_to_before(0),
        Err(EpmtError::UndoWindowUncovered {
            target_epoch_id: 0,
            ..
        })
    ));
    assert_eq!(engine.epoch_id, 2);
    assert_eq!(engine.utxo_commitment, ep2_commit);

    // Continuing forward on a new fork from the rewound epoch 2 opening matches fresh EpmtState
    for bs in 21..=35u64 {
        let blk = gen_block(&mut rng_replay, 8, bs, &mut live2);
        replay_check = replay_check
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        engine
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        assert_eq!(engine.utxo_commitment, replay_check.utxo_commitment);
        assert_eq!(engine.base_id, replay_check.base_id);
        assert_eq!(engine.base_triple(), replay_check.base_triple());
    }

    flush_background_reaper();
}

#[test]
fn hybrid_rewind_rejects_uncovered_target_without_mutating_tree() {
    let mut rng = StdRng::seed_from_u64(0x2026_0912);
    let mut live = BTreeMap::new();
    for _ in 0..80 {
        let (k, e) = rand_utxo(&mut rng, 0);
        live.insert(k, e);
    }
    let mut hyb =
        HybridPmt::from_map(&live, 5, MemSubtreeStore::new(), None, Phase::Unmetered).unwrap();
    hyb.max_undo_epochs = 3;

    // Fold 6 epochs (1..=6); with max_undo_epochs = 3, undo covers only 3..=6 (prune_before = 6 - 3 = 3)
    for ep in 1..=6u64 {
        let victim = *live.keys().next().unwrap();
        live.remove(&victim);
        let (nk, ne) = rand_utxo(&mut rng, ep);
        let nlh = compute_leaf_hash(&nk, &ne, None, Phase::Unmetered).unwrap();
        live.insert(nk, ne.clone());
        let mut ops = vec![FoldOp::remove(victim), FoldOp::add(nk, ne.len() as u32, nlh)];
        ops.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        hyb.batch_fold_epoch(ep, &ops, None, Phase::Unmetered, true)
            .unwrap();
    }

    let before_triple = hyb.root_triple();
    let before_undos = hyb.store.undo_epoch_ids().unwrap();
    assert_eq!(before_undos, vec![3, 4, 5, 6]);

    // Target epoch 2 is outside the retained undo window -> MUST fail BEFORE modifying tree or store
    let err = hyb.rewind_to_before(2).unwrap_err();
    assert_eq!(
        err,
        EpmtError::UndoWindowUncovered {
            target_epoch_id: 2,
            earliest_available: Some(3),
        }
    );
    assert_eq!(hyb.root_triple(), before_triple);
    assert_eq!(hyb.store.undo_epoch_ids().unwrap(), before_undos);

    // Target epoch 0 is also uncovered
    assert!(matches!(
        hyb.rewind_to_before(0),
        Err(EpmtError::UndoWindowUncovered {
            target_epoch_id: 0,
            ..
        })
    ));
    assert_eq!(hyb.root_triple(), before_triple);
}

/// `MemSubtreeStore` wrapper that fails one chosen `commit_epoch_batch` call.
#[derive(Default)]
struct FailNthCommitStore {
    inner: MemSubtreeStore,
    commits: usize,
    fail_at: Option<usize>,
}

impl SubtreeStore for FailNthCommitStore {
    type Page<'a> = &'a [u8];

    fn get_page(&self, bucket_id: u32) -> kaspa_epmt::Result<Option<Vec<u8>>> {
        self.inner.get_page(bucket_id)
    }
    fn multi_get_pages<'a>(&'a self, bucket_ids: &[u32]) -> kaspa_epmt::Result<Vec<Option<&'a [u8]>>> {
        self.inner.multi_get_pages(bucket_ids)
    }
    fn commit_epoch_batch(
        &mut self,
        writes: &[PageWrite],
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
    ) -> kaspa_epmt::Result<()> {
        self.commits += 1;
        if self.fail_at == Some(self.commits) {
            return Err(EpmtError::Storage("injected commit failure".into()));
        }
        self.inner.commit_epoch_batch(writes, undo, prune_undo_before)
    }
    fn get_undo(&self, epoch_id: u64) -> kaspa_epmt::Result<Option<EpochUndoEntry>> {
        self.inner.get_undo(epoch_id)
    }
    fn delete_undo(&mut self, epoch_id: u64) -> kaspa_epmt::Result<()> {
        self.inner.delete_undo(epoch_id)
    }
    fn undo_epoch_ids(&self) -> kaspa_epmt::Result<Vec<u64>> {
        self.inner.undo_epoch_ids()
    }
    fn for_each_page_chunk(
        &self,
        chunk_size: usize,
        f: &mut dyn FnMut(&[(u32, Vec<u8>)]) -> kaspa_epmt::Result<()>,
    ) -> kaspa_epmt::Result<()> {
        self.inner.for_each_page_chunk(chunk_size, f)
    }
    fn page_count(&self) -> usize {
        self.inner.page_count()
    }
    fn stored_bytes(&self) -> usize {
        self.inner.stored_bytes()
    }
    fn undo_bytes(&self) -> usize {
        self.inner.undo_bytes()
    }
}

#[test]
fn hybrid_rewind_resumes_after_mid_rewind_store_failure() {
    let mut rng = StdRng::seed_from_u64(0x2026_0920);
    let mut live = BTreeMap::new();
    for _ in 0..80 {
        let (k, e) = rand_utxo(&mut rng, 0);
        live.insert(k, e);
    }
    let mut hyb = HybridPmt::from_map(
        &live,
        5,
        FailNthCommitStore::default(),
        None,
        Phase::Unmetered,
    )
    .unwrap();

    let mut triples = vec![hyb.root_triple()];
    for ep in 1..=4u64 {
        let victim = *live.keys().next().unwrap();
        live.remove(&victim);
        let (nk, ne) = rand_utxo(&mut rng, ep);
        let nlh = compute_leaf_hash(&nk, &ne, None, Phase::Unmetered).unwrap();
        live.insert(nk, ne.clone());
        let mut ops = vec![FoldOp::remove(victim), FoldOp::add(nk, ne.len() as u32, nlh)];
        ops.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        triples.push(
            hyb.batch_fold_epoch(ep, &ops, None, Phase::Unmetered, true)
                .unwrap(),
        );
    }

    // Rewinding to before epoch 2 applies undos 4, 3, 2. Fail the second one (epoch 3).
    hyb.store.fail_at = Some(hyb.store.commits + 2);
    let err = hyb.rewind_to_before(2).unwrap_err();
    assert_eq!(err, EpmtError::Storage("injected commit failure".into()));
    assert_eq!(hyb.root_triple(), triples[3]);
    assert_eq!(hyb.store.undo_epoch_ids().unwrap(), vec![1, 2, 3]);

    // The retry resumes from epoch 3 instead of reporting `UndoWindowUncovered`.
    assert_eq!(hyb.rewind_to_before(2).unwrap(), triples[1]);
    assert_eq!(hyb.store.undo_epoch_ids().unwrap(), vec![1]);
}

#[test]
fn hybrid_engine_advance_block_is_atomic_on_fold_error_and_rewind_propagates_pending_error() {
    let mut rng = StdRng::seed_from_u64(0x2026_0913);
    let epoch_width = 5u64;
    let gen_hash = block_hash_for(11, 0);

    let mut genesis = BTreeMap::new();
    for _ in 0..40 {
        let (k, e) = rand_utxo(&mut rng, 0);
        genesis.insert(k, e);
    }
    let victim_key = *genesis.keys().next().unwrap();
    let victim_entry = genesis[&victim_key].clone();

    // Case 1: synchronous fold error at epoch boundary leaves engine completely unchanged
    let mut sync_engine = HybridEpmtEngine::from_genesis(
        &genesis,
        4,
        MemSubtreeStore::new(),
        gen_hash,
        0,
        epoch_width,
        1,
        432_000,
        None,
    )
    .unwrap()
    .with_async_pipeline(false);

    // Epoch 0: remove victim in bs=1, then illegally recreate it in bs=2 (detected at net_delta_log on epoch 2 boundary)
    sync_engine
        .advance_block(block_hash_for(11, 1), 1, &[victim_key], &[], None)
        .unwrap();
    sync_engine
        .advance_block(
            block_hash_for(11, 2),
            2,
            &[],
            &[(victim_key, victim_entry.clone())],
            None,
        )
        .unwrap();
    // Open epoch 1 at bs=5 (promotes bad epoch-0 delta to delta_prev_log)
    sync_engine
        .advance_block(block_hash_for(11, 5), 5, &[], &[], None)
        .unwrap();
    // Add a valid block inside epoch 1 at bs=6
    let (k6, e6) = rand_utxo(&mut rng, 6);
    sync_engine
        .advance_block(block_hash_for(11, 6), 6, &[], &[(k6, e6)], None)
        .unwrap();

    let snap_epoch = sync_engine.epoch_id;
    let snap_bs = sync_engine.last_blue_score;
    let snap_commit = sync_engine.utxo_commitment;
    let snap_curr_tail = sync_engine.delta_curr_tail;
    let snap_curr_leaves = sync_engine.delta_curr_mmr.leaf_count;
    let snap_gross = sync_engine.delta_curr_gross_mutations;

    // Boundary block bs=10 with non-empty diff triggers fold of bad delta_prev_log -> Err(RecreatedSpentKey)
    let (k10, e10) = rand_utxo(&mut rng, 10);
    let err = sync_engine
        .advance_block(block_hash_for(11, 10), 10, &[], &[(k10, e10)], None)
        .unwrap_err();
    // The error names the block that re-created the key, not the boundary block.
    assert_eq!(
        err,
        EpmtError::InvalidBlockDiff {
            block_hash: block_hash_for(11, 2),
            blue_score: 2,
            reason: Box::new(EpmtError::RecreatedSpentKey),
        }
    );

    // Engine state MUST be completely unchanged (no half-applied block)
    assert_eq!(sync_engine.epoch_id, snap_epoch);
    assert_eq!(sync_engine.last_blue_score, snap_bs);
    assert_eq!(sync_engine.utxo_commitment, snap_commit);
    assert_eq!(sync_engine.delta_curr_tail, snap_curr_tail);
    assert_eq!(sync_engine.delta_curr_mmr.leaf_count, snap_curr_leaves);
    assert_eq!(sync_engine.delta_curr_gross_mutations, snap_gross);

    // Case 2: async pending fold failure is propagated by rewind_hybrid_to_before (never silently dropped)
    let mut async_engine = HybridEpmtEngine::from_genesis(
        &genesis,
        4,
        MemSubtreeStore::new(),
        gen_hash,
        0,
        epoch_width,
        1,
        432_000,
        None,
    )
    .unwrap()
    .with_async_pipeline(true);

    async_engine
        .advance_block(block_hash_for(12, 1), 1, &[victim_key], &[], None)
        .unwrap();
    async_engine
        .advance_block(
            block_hash_for(12, 2),
            2,
            &[],
            &[(victim_key, victim_entry)],
            None,
        )
        .unwrap();
    // Opening epoch 1 spawns background fold for epoch 2 on the bad delta_prev_log
    async_engine
        .advance_block(block_hash_for(12, 5), 5, &[], &[], None)
        .unwrap();

    let named = EpmtError::InvalidBlockDiff {
        block_hash: block_hash_for(12, 2),
        blue_score: 2,
        reason: Box::new(EpmtError::RecreatedSpentKey),
    };
    let rewind_err = async_engine.rewind_hybrid_to_before(1).unwrap_err();
    assert_eq!(rewind_err, named);
    // The failure is not consumed: the same call, a block rewind and the next block return it.
    assert_eq!(async_engine.rewind_hybrid_to_before(1), Err(named.clone()));
    assert_eq!(async_engine.rewind_to_blue_score(1), Err(named.clone()));
    assert_eq!(
        async_engine.advance_block(block_hash_for(12, 6), 6, &[], &[], None),
        Err(named)
    );
}

#[test]
fn cold_reopen_rejects_stale_page_when_expected_base_id_is_supplied() {
    let mut rng = StdRng::seed_from_u64(0x2026_0914);
    let mut init = BTreeMap::new();
    for _ in 0..150 {
        let (k, e) = rand_utxo(&mut rng, 0);
        init.insert(k, e);
    }

    let mut hyb =
        HybridPmt::from_map(&init, 6, MemSubtreeStore::new(), None, Phase::Unmetered).unwrap();
    let stale_store = hyb.store.clone();

    // Advance by one epoch so at least one bucket page changes
    let victim = *init.keys().next().unwrap();
    let victim_bid = top_bits(&victim, 6);
    let stale_page = stale_store.get_page(victim_bid).unwrap().unwrap();
    let new_triple = hyb
        .batch_fold_epoch(1, &[FoldOp::remove(victim)], None, Phase::Unmetered, true)
        .unwrap();
    let expected_bid = compute_base_id_from_triple(
        &new_triple.0,
        new_triple.1,
        new_triple.2,
        None,
        Phase::Unmetered,
    )
    .unwrap();

    // Reopening the up-to-date store with expected_base_id succeeds
    let ok = HybridPmt::reopen_from_store(6, hyb.store.clone(), true, Some(&expected_bid)).unwrap();
    assert_eq!(ok.root_triple(), new_triple);

    // Replace the updated bucket page with its internally valid stale version from epoch 0:
    // page-level scrub alone would accept it, so expected_base_id MUST catch it!
    let mut stale_mixed = hyb.store.clone();
    stale_mixed.insert_raw_page_for_test(victim_bid, stale_page);
    let err = match HybridPmt::reopen_from_store(6, stale_mixed, true, Some(&expected_bid)) {
        Ok(_) => panic!("expected BaseIdMismatch on stale bucket page"),
        Err(e) => e,
    };
    assert!(matches!(err, EpmtError::BaseIdMismatch { expected, .. } if expected == expected_bid));
}

// ---------------------------------------------------------------------------
// Two-segment epoch schedule: k = 2, segments (0, 0, 5) and (20, 4, 8)
// ---------------------------------------------------------------------------

fn sched_params() -> Vec<SegmentParams> {
    vec![
        SegmentParams {
            start_blue_score: 0,
            epoch_width: 5,
            ghostdag_k: 2,
            finality_depth: 40,
        },
        SegmentParams {
            start_blue_score: 20,
            epoch_width: 8,
            ghostdag_k: 2,
            finality_depth: 40,
        },
    ]
}

/// Main chain: blue-score steps of 1 to 3 (<= k + 1), crossing the boundary from 19 to 21.
const SCHED_MAIN_SCORES: [u64; 26] = [
    1, 2, 4, 5, 7, 9, 10, 13, 15, 16, 18, 19, 21, 22, 24, 26, 28, 29, 31, 34, 36, 37, 39, 42, 44,
    45,
];

fn sched_replay_from_genesis(
    genesis: &BTreeMap<Key, Vec<u8>>,
    gen_hash: Hash32,
    chain: &[BlockRecord],
) -> EpmtState {
    let mut s = EpmtState::from_genesis_with_schedule(genesis, gen_hash, 0, &sched_params(), None)
        .unwrap()
        .with_async_pipeline(false);
    for blk in chain {
        s = s
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
    }
    s
}

fn live_after(genesis: &BTreeMap<Key, Vec<u8>>, chain: &[BlockRecord]) -> BTreeMap<Key, Vec<u8>> {
    let mut live = genesis.clone();
    for b in chain {
        for k in &b.removals {
            live.remove(k);
        }
        for (k, e) in &b.additions {
            live.insert(*k, e.clone());
        }
    }
    live
}

fn assert_engine_matches(engine: &HybridEpmtEngine<MemSubtreeStore>, s: &EpmtState, ctx: &str) {
    assert_eq!(engine.epoch_id, s.epoch_id, "{ctx}");
    assert_eq!(engine.last_blue_score, s.last_blue_score, "{ctx}");
    assert_eq!(engine.utxo_commitment, s.utxo_commitment, "{ctx}");
    assert_eq!(engine.base_triple(), s.base_triple(), "{ctx}");
    assert_eq!(engine.base_block_hash, s.base_block_hash, "{ctx}");
    assert_eq!(engine.base_blue_score, s.base_blue_score, "{ctx}");
    assert_eq!(engine.epoch_opening().unwrap(), s.epoch_opening().unwrap(), "{ctx}");
}

/// Rewinds the async hybrid engine (fold possibly in flight) to before e_1 - 1, e_1 and e_1 + 1
/// (e_1 = 4 is the first width-8 epoch), checks it against replay from genesis and the in-RAM
/// engine, then replays a competing branch whose boundary-crossing block has a different blue
/// score (on the boundary itself, or past it at 22) and compares again at every block.
#[test]
fn schedule_reorg_across_boundary_with_fold_in_flight_matches_replay_and_in_ram() {
    let params = sched_params();
    let schedule = EpochSchedule::new(&params).unwrap();
    // (rewind target, branch blue scores after the fork block)
    let cases: [(u64, &[u64]); 3] = [
        (3, &[12, 14, 17, 20, 23, 26, 28, 31, 33, 36]),
        (4, &[16, 19, 22, 24, 27, 29, 32, 35, 37]),
        (5, &[23, 26, 29, 30, 33, 36, 38]),
    ];
    for (target, branch_scores) in cases {
        let mut rng = StdRng::seed_from_u64(0x2026_1206 + target);
        let gen_hash = block_hash_for(20, 0);
        let mut genesis = BTreeMap::new();
        for _ in 0..100 {
            let (k, e) = rand_utxo(&mut rng, 0);
            genesis.insert(k, e);
        }

        let mut engine = HybridEpmtEngine::from_genesis_with_schedule(
            &genesis,
            6,
            MemSubtreeStore::new(),
            gen_hash,
            0,
            &params,
            None,
        )
        .unwrap()
        .with_async_pipeline(true);
        let gen_state = Arc::new(
            EpmtState::from_genesis_with_schedule(&genesis, gen_hash, 0, &params, None)
                .unwrap()
                .with_async_pipeline(true),
        );
        assert_eq!(engine.utxo_commitment, gen_state.utxo_commitment);

        let mut live = genesis.clone();
        let mut chain: Vec<BlockRecord> = Vec::new();
        let mut states: Vec<Arc<EpmtState>> = Vec::new();
        let mut cur = Arc::clone(&gen_state);
        for bs in SCHED_MAIN_SCORES {
            let blk = gen_block(&mut rng, 20, bs, &mut live);
            cur = Arc::new(
                cur.advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
                    .unwrap(),
            );
            engine
                .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
                .unwrap();
            assert_eq!(cur.epoch_id, schedule.epoch_id(bs));
            assert_engine_matches(&engine, &cur, &format!("main bs={bs}"));
            states.push(Arc::clone(&cur));
            chain.push(blk);
        }
        assert_eq!(engine.epoch_id, 7);
        // The epoch-7 opening spawned a speculative fold that owns the tree until joined.
        assert!(engine.hybrid_if_idle().is_none(), "speculative fold in flight");

        // Rewind (joins and undoes the speculative fold) to the opening state of epoch target - 1.
        let rewound = engine.rewind_hybrid_to_before(target).unwrap();
        let fork_idx = chain
            .iter()
            .position(|b| schedule.epoch_id(b.blue_score) == target - 1)
            .unwrap();
        let prefix = chain[..=fork_idx].to_vec();
        let fresh = sched_replay_from_genesis(&genesis, gen_hash, &prefix);
        assert_eq!(rewound, fresh.base_triple());
        assert_eq!(engine.epoch_id, target - 1);
        assert_engine_matches(&engine, &fresh, &format!("rewind target={target}"));
        assert_engine_matches(&engine, &states[fork_idx], &format!("rewind target={target} in-RAM"));
        verify_opening_bytes_with_schedule(
            &engine.epoch_opening().unwrap(),
            &engine.utxo_commitment,
            engine.last_blue_score,
            &engine.schedule,
            Some(&engine.base_block_hash),
        )
        .unwrap();

        // Replay a competing branch from the fork block.
        let mut branch = prefix;
        let mut branch_live = live_after(&genesis, &branch);
        let mut in_ram = Arc::clone(&states[fork_idx]);
        let crossing_main = 21u64;
        let mut crossing_branch = None;
        for &bs in branch_scores {
            let prev_bs = branch.last().unwrap().blue_score;
            assert!(bs > prev_bs && bs - prev_bs <= 3);
            if prev_bs < 20 && bs >= 20 {
                crossing_branch = Some(bs);
            }
            let blk = gen_block(&mut rng, 100 + target, bs, &mut branch_live);
            in_ram = Arc::new(
                in_ram
                    .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
                    .unwrap(),
            );
            engine
                .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
                .unwrap();
            branch.push(blk);
            let fresh = sched_replay_from_genesis(&genesis, gen_hash, &branch);
            assert_eq!(in_ram.utxo_commitment, fresh.utxo_commitment);
            assert_engine_matches(&engine, &fresh, &format!("branch target={target} bs={bs}"));
            assert_engine_matches(&engine, &in_ram, &format!("branch target={target} bs={bs} in-RAM"));
        }
        if target < 5 {
            let c = crossing_branch.expect("branch crosses the boundary");
            assert_ne!(c, crossing_main);
            assert_eq!(schedule.epoch_id(c), 4);
        }
    }
    flush_background_reaper();
}

/// Hands the store back at the engine's base (base in the width-5 segment), cold-reopens it from
/// pages with a full scrub, replays across the boundary next to the in-RAM engine, and rewinds the
/// reopened engine back across the boundary.
#[test]
fn schedule_cold_reopen_replays_across_boundary_and_rewinds() {
    let params = sched_params();
    let schedule = EpochSchedule::new(&params).unwrap();
    let mut rng = StdRng::seed_from_u64(0x2026_1207);
    let gen_hash = block_hash_for(30, 0);
    let mut genesis = BTreeMap::new();
    for _ in 0..100 {
        let (k, e) = rand_utxo(&mut rng, 0);
        genesis.insert(k, e);
    }
    let mut engine = HybridEpmtEngine::from_genesis_with_schedule(
        &genesis,
        6,
        MemSubtreeStore::new(),
        gen_hash,
        0,
        &params,
        None,
    )
    .unwrap()
    .with_async_pipeline(true);
    let mut in_ram = EpmtState::from_genesis_with_schedule(&genesis, gen_hash, 0, &params, None)
        .unwrap()
        .with_async_pipeline(true);

    let mut live = genesis.clone();
    let mut chain: Vec<BlockRecord> = Vec::new();
    let mut states: Vec<EpmtState> = Vec::new();
    for &bs in SCHED_MAIN_SCORES.iter().filter(|&&b| b <= 22) {
        let blk = gen_block(&mut rng, 30, bs, &mut live);
        in_ram = in_ram
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        engine
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        states.push(in_ram.clone());
        chain.push(blk);
    }
    // Tip 22 is in epoch 4 (width 8); its base is the opening block of epoch 3 (blue score 15).
    assert_eq!(engine.epoch_id, 4);
    assert_eq!(engine.base_blue_score, 15);
    let (base_bh, base_bs, base_id, base_triple) = (
        engine.base_block_hash,
        engine.base_blue_score,
        engine.base_id,
        engine.base_triple(),
    );
    let hyb = engine.into_hybrid_at_base().unwrap();
    assert_eq!(hyb.root_triple(), base_triple);
    let reopened = HybridPmt::reopen_from_store(6, hyb.store.clone(), true, Some(&base_id)).unwrap();
    assert_eq!(reopened.root_triple(), base_triple);
    let mut cold =
        HybridEpmtEngine::from_hybrid_with_schedule(reopened, base_bh, base_bs, &params, None)
            .unwrap()
            .with_async_pipeline(true);
    assert_eq!(cold.epoch_id, schedule.epoch_id(base_bs));
    assert_eq!(cold.epoch_id, 3);

    // Replay the blocks after the base, then extend the chain to blue score 45. From the first
    // boundary after the reopen (blue score 21, the crossing block) the cold engine's commitment
    // equals the live one.
    let replay: Vec<BlockRecord> = chain.iter().filter(|b| b.blue_score > base_bs).cloned().collect();
    for blk in &replay {
        cold.advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        let s = &states[chain.iter().position(|b| b.hash == blk.hash).unwrap()];
        if blk.blue_score >= 21 {
            assert_engine_matches(&cold, s, &format!("cold replay bs={}", blk.blue_score));
        }
    }
    for &bs in SCHED_MAIN_SCORES.iter().filter(|&&b| b > 22) {
        let blk = gen_block(&mut rng, 30, bs, &mut live);
        in_ram = in_ram
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        cold.advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        assert_engine_matches(&cold, &in_ram, &format!("cold extend bs={bs}"));
        chain.push(blk);
    }

    // Rewind the reopened engine to before epoch 5: the opening state of epoch 4, whose opening
    // block is the crossing block at blue score 21.
    cold.rewind_hybrid_to_before(5).unwrap();
    let prefix: Vec<BlockRecord> = chain.iter().filter(|b| b.blue_score <= 21).cloned().collect();
    let fresh = sched_replay_from_genesis(&genesis, gen_hash, &prefix);
    assert_eq!(cold.epoch_id, 4);
    assert_engine_matches(&cold, &fresh, "cold rewind to before 5");
    flush_background_reaper();
}

#[test]
fn hybrid_engine_o1_intra_epoch_rollback_and_delta_spill_match_in_ram() {
    let mut rng = StdRng::seed_from_u64(0x2026_0972);
    let epoch_width = 10u64;
    let gen_hash = block_hash_for(21, 0);

    let mut genesis = BTreeMap::new();
    for _ in 0..80 {
        let (k, e) = rand_utxo(&mut rng, 0);
        genesis.insert(k, e);
    }

    let spill_dir = std::env::temp_dir().join(format!(
        "epmt_v097_spill_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&spill_dir);

    let mut engine = HybridEpmtEngine::from_genesis(
        &genesis,
        5,
        MemSubtreeStore::new(),
        gen_hash,
        0,
        epoch_width,
        2,
        432_000,
        None,
    )
    .unwrap()
    .with_async_pipeline(true)
    .with_delta_spill_dir(&spill_dir, 0)
    .unwrap();

    // Advance into epoch 1 (bs=1..=15) so a background fold for epoch 2 is in flight
    let mut live = genesis.clone();
    let mut chain: Vec<BlockRecord> = Vec::new();
    for bs in 1..=15u64 {
        let blk = gen_block(&mut rng, 21, bs, &mut live);
        engine
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        chain.push(blk);
    }
    assert_eq!(engine.epoch_id, 1);
    assert_eq!(engine.last_blue_score, 15);

    // Intra-epoch rollback back to bs=12 (inside epoch 1): O(1), zero RocksDB undo,
    // and keeps the engine in epoch 1 without touching `base_*`!
    engine.rewind_to_blue_score(12).unwrap();
    assert_eq!(engine.epoch_id, 1);
    assert_eq!(engine.last_blue_score, 12);

    // Truncate chain to bs <= 12, recompute live set, and advance on a new fork through epoch 3
    chain.retain(|b| b.blue_score <= 12);
    live = genesis.clone();
    for b in &chain {
        for k in &b.removals {
            live.remove(k);
        }
        for (k, e) in &b.additions {
            live.insert(*k, e.clone());
        }
    }
    let fresh_at_12 = replay_from_genesis(&genesis, gen_hash, epoch_width, &chain);
    assert_eq!(engine.utxo_commitment, fresh_at_12.utxo_commitment);

    for bs in 13..=34u64 {
        let blk = gen_block(&mut rng, 22, bs, &mut live);
        engine
            .advance_block(blk.hash, blk.blue_score, &blk.removals, &blk.additions, None)
            .unwrap();
        chain.push(blk);
    }
    let fresh_at_34 = replay_from_genesis(&genesis, gen_hash, epoch_width, &chain);
    assert_eq!(engine.utxo_commitment, fresh_at_34.utxo_commitment);
    assert_eq!(engine.base_triple(), fresh_at_34.base_triple());

    // Cross-epoch rollback via `rewind_to_blue_score(23)` falls through cleanly to epoch 2 opening (bs=20)
    engine.rewind_to_blue_score(23).unwrap();
    assert_eq!(engine.epoch_id, 2);
    assert_eq!(engine.last_blue_score, 20);
    chain.retain(|b| b.blue_score <= 20);
    let fresh_at_20 = replay_from_genesis(&genesis, gen_hash, epoch_width, &chain);
    assert_eq!(engine.utxo_commitment, fresh_at_20.utxo_commitment);

    let _ = std::fs::remove_dir_all(&spill_dir);
    flush_background_reaper();
}

#[test]
fn crash_safe_incomplete_commit_from_unsorted_iter_and_inline_entries() {
    let mut rng = StdRng::seed_from_u64(0x2026_0980);
    let mut map = BTreeMap::new();
    let mut unsorted = Vec::new();
    for _ in 0..250 {
        let (k, e) = rand_utxo(&mut rng, 0);
        map.insert(k, e.clone());
        unsorted.push((k, e));
    }
    // Shuffle order deterministically by reversing + rotating
    unsorted.reverse();
    unsorted.rotate_left(37);

    let from_map =
        HybridPmt::from_map(&map, 6, MemSubtreeStore::new(), None, Phase::Unmetered).unwrap();
    let from_iter =
        HybridPmt::from_unsorted_iter(unsorted, 6, MemSubtreeStore::new(), None, Phase::Unmetered)
            .unwrap();
    assert_eq!(from_iter.root_triple(), from_map.root_triple());

    // Crash-torn marker MUST be rejected immediately by `reopen_from_store`
    let mut torn_store = from_iter.store.clone();
    torn_store.set_fold_in_progress_for_test(7);
    assert!(matches!(
        HybridPmt::reopen_from_store(6, torn_store, false, None),
        Err(EpmtError::IncompleteEpochCommit { epoch_id: 7 })
    ));

    // InlineEntryBuf + advance_block_slices matches Vec<u8> advance_block bit-for-bit
    let k_in = make_key(&[0xaa; 32], 0);
    let k_big = make_key(&[0xbb; 32], 1);
    let script_small = [0x51u8; 34];
    let script_big = [0x52u8; 140];
    let cov = [0x77u8; 32];
    let e_small_vec = encode_entry(500, 1, false, 0, Some(&cov), &script_small);
    let e_big_vec = encode_entry(600, 1, true, 1, None, &script_big);
    let e_small_in = kaspa_epmt::encode_entry_inline(500, 1, false, 0, Some(&cov), &script_small);
    let e_big_in = kaspa_epmt::encode_entry_inline(600, 1, true, 1, None, &script_big);
    assert_eq!(e_small_in.as_ref(), e_small_vec.as_slice());
    assert_eq!(e_big_in.as_ref(), e_big_vec.as_slice());

    let gen_bh = block_hash_for(30, 0);
    let mut eng_vec = HybridEpmtEngine::from_genesis(
        &map,
        6,
        MemSubtreeStore::new(),
        gen_bh,
        0,
        10,
        2,
        432_000,
        None,
    )
    .unwrap();
    let mut eng_in = HybridEpmtEngine::from_genesis(
        &map,
        6,
        MemSubtreeStore::new(),
        gen_bh,
        0,
        10,
        2,
        432_000,
        None,
    )
    .unwrap();
    eng_vec
        .advance_block(
            block_hash_for(30, 1),
            1,
            &[],
            &[(k_in, e_small_vec), (k_big, e_big_vec)],
            None,
        )
        .unwrap();
    eng_in
        .advance_block_slices(
            block_hash_for(30, 1),
            1,
            &[],
            &[(k_in, e_small_in), (k_big, e_big_in)],
            None,
        )
        .unwrap();
    assert_eq!(eng_in.utxo_commitment, eng_vec.utxo_commitment);

    // Recommended pin_depth scaling ladder
    assert_eq!(kaspa_epmt::recommended_pin_depth(1_000_000), 16);
    assert_eq!(kaspa_epmt::recommended_pin_depth(5_000_000), 18);
    assert_eq!(kaspa_epmt::recommended_pin_depth(10_000_000), 20);
    assert_eq!(kaspa_epmt::recommended_pin_depth(50_000_000), 21);
}

#[test]
fn top_arena_parallel_simd_l18_and_persisted_anchor_meta_parity() {
    let mut rng = StdRng::seed_from_u64(0x2026_0990);
    let mut init = BTreeMap::new();
    for _ in 0..600 {
        let (k, e) = rand_utxo(&mut rng, 0);
        init.insert(k, e);
    }

    // L = 18 with 600 coins produces >= 128 dirty nodes per lower TopArena layer,
    // exercising the Rayon + 4-way SIMD `rehash_dirty_layers` path directly!
    let m_full = kaspa_epmt::Meter::new();
    let m_hyb = kaspa_epmt::Meter::new();
    let full_tree = build_pmt_from_map(&init, Some(&m_full), Phase::Background).unwrap();
    let hyb_l18 = HybridPmt::from_map(
        &init,
        18,
        MemSubtreeStore::new(),
        Some(&m_hyb),
        Phase::Background,
    )
    .unwrap();
    assert_eq!(hyb_l18.root_triple(), root_triple(full_tree.as_ref()));
    assert_eq!(m_hyb.snapshot().bg_comp, m_full.snapshot().bg_comp);

    // Persisted anchor metadata updates automatically across epoch folds and rewinds
    let gen_hash = block_hash_for(40, 0);
    let mut engine = HybridEpmtEngine::from_hybrid(hyb_l18, gen_hash, 0, 10, 2, 432_000, None)
        .unwrap()
        .with_async_pipeline(false)
        .with_persisted_anchor_meta(b"test_anchor".to_vec())
        .unwrap();

    let mut live = init.clone();
    for bs in 1..=20u64 {
        let blk = gen_block(&mut rng, 40, bs, &mut live);
        engine
            .advance_block(
                blk.hash,
                blk.blue_score,
                &blk.removals,
                &blk.additions,
                None,
            )
            .unwrap();
    }
    assert_eq!(engine.epoch_id, 2);
    let raw = engine
        .hybrid_if_idle()
        .unwrap()
        .store
        .get_meta(b"test_anchor")
        .unwrap()
        .expect("anchor persisted");
    let anchor = kaspa_epmt::PersistedAnchor::decode(&raw).expect("current anchor format");
    assert_eq!(anchor.block_hash, engine.base_block_hash);
    assert_eq!(anchor.blue_score, engine.base_blue_score);
    assert_eq!(anchor.base_id, engine.base_id);
    assert_eq!(anchor.pin_depth, 18);
    let segment = kaspa_epmt::SegmentParams {
        start_blue_score: 0,
        epoch_width: 10,
        ghostdag_k: 2,
        finality_depth: 432_000,
    };
    assert_eq!(
        anchor.params_digest,
        kaspa_epmt::engine_params_digest(&[segment])
    );

    // Cold reopen using persisted anchor passes base_id verification
    let store_clone = engine.hybrid_if_idle().unwrap().store.clone();
    let reopened =
        HybridPmt::reopen_from_store(18, store_clone, true, Some(&engine.base_id)).unwrap();
    assert_eq!(reopened.root_triple(), engine.base_triple());
}
