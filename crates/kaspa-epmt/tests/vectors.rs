use std::collections::BTreeMap;
use std::sync::Arc;

use kaspa_epmt::{
    batch_fold, build_pmt_from_map, compute_leaf_hash, d_empty, deserialize_incremental_page,
    encode_entry, flush_background_reaper, generate_batch_proof, generate_delta_event_proof,
    generate_proof,
    hash_block_diff, make_key, root_triple,
    serialize_incremental_page, snapshot_sync_bounded, snapshot_sync_to_hybrid, t_empty,
    verify_page_integrity,
    verify_batch_proof, verify_delta_event_proof, verify_proof, DeltaEpochSlot, DeltaEventKind,
    DeltaEventOutcome,
    EpmtError, EpmtState, EpochCoordinator, FoldOp, HonestSnapshotPeer, HybridPmt,
    Key, MemSubtreeStore, Meter, Phase, ProofOutcome, SnapshotBudget, SnapshotPeer, SubtreeStore,
    VerifiedBatchProof, VerifiedDeltaEvent, VerifiedProof,
};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use serde::Deserialize;

#[derive(Deserialize)]
struct BlockVec {
    block_hash: String,
    blue_score: u64,
    removals: Vec<String>,
    additions: Vec<(String, String)>,
    expected_epoch_id: u64,
    expected_base_root: String,
    expected_base_count: u64,
    expected_base_bytes: u64,
    expected_base_block_hash: String,
    expected_base_blue_score: u64,
    expected_delta_prev_tail: String,
    expected_delta_curr_tail: String,
    expected_utxo_commitment: String,
    expected_epoch_opening: String,
}

#[derive(Deserialize)]
struct Vectors {
    spec_version: String,
    epoch_width: u64,
    ghostdag_k: u64,
    finality_depth: u64,
    t_empty: String,
    d_empty: String,
    genesis_block_hash: String,
    genesis_blue_score: u64,
    genesis_utxos: Vec<(String, String)>,
    genesis_commitment: String,
    empty_block_hash: String,
    empty_commitment: String,
    blocks: Vec<BlockVec>,
    proof_header_blue_score: u64,
    proof_header_commitment: String,
    proof_base_block_hash: String,
    proof_base_blue_score: u64,
    member_inline_key: String,
    member_inline_entry: String,
    member_inline_proof: String,
    member_hashed_key: String,
    member_hashed_entry: String,
    member_hashed_proof: String,
    absent_inline_key: String,
    absent_inline_proof: String,
    absent_hashed_key: String,
    absent_hashed_proof: String,
    empty_proof: String,
    batch_keys: Vec<String>,
    batch_expected_entries: Vec<Option<String>>,
    batch_proof: String,
    empty_batch_proof: String,
    delta_curr_rem_key: String,
    delta_curr_rem_block_hash: String,
    delta_curr_rem_blue_score: u64,
    delta_curr_rem_proof: String,
    delta_curr_add_key: String,
    delta_curr_add_entry: String,
    delta_curr_add_block_hash: String,
    delta_curr_add_blue_score: u64,
    delta_curr_add_proof: String,
    delta_prev_rem_key: String,
    delta_prev_rem_block_hash: String,
    delta_prev_rem_blue_score: u64,
    delta_prev_rem_proof: String,
    delta_prev_add_key: String,
    delta_prev_add_entry: String,
    delta_prev_add_block_hash: String,
    delta_prev_add_blue_score: u64,
    delta_prev_add_proof: String,
}

fn dec_key(s: &str) -> Key {
    let b = hex::decode(s).unwrap();
    let mut k = [0u8; 36];
    k.copy_from_slice(&b);
    k
}

fn dec_32(s: &str) -> [u8; 32] {
    let b = hex::decode(s).unwrap();
    let mut out = [0u8; 32];
    out.copy_from_slice(&b);
    out
}

#[test]
fn differential_parity_with_v24_python_vectors_async_and_sync() {
    let raw = include_str!("../../../vectors/epmt_vectors.json");
    let vecs: Vectors = serde_json::from_str(raw).unwrap();
    assert_eq!(vecs.spec_version, "2.4");

    assert_eq!(hex::encode(t_empty()), vecs.t_empty);
    assert_eq!(hex::encode(d_empty()), vecs.d_empty);

    let empty_bh = dec_32(&vecs.empty_block_hash);
    let empty_state = EpmtState::from_genesis(
        &BTreeMap::new(),
        empty_bh,
        0,
        vecs.epoch_width,
        vecs.ghostdag_k,
        vecs.finality_depth,
        None,
    )
    .unwrap();
    assert_eq!(hex::encode(empty_state.utxo_commitment), vecs.empty_commitment);

    let mut genesis = BTreeMap::new();
    for (k_hex, e_hex) in &vecs.genesis_utxos {
        genesis.insert(dec_key(k_hex), hex::decode(e_hex).unwrap());
    }
    let gen_bh = dec_32(&vecs.genesis_block_hash);

    for async_mode in [false, true] {
        let mut state = EpmtState::from_genesis(
            &genesis,
            gen_bh,
            vecs.genesis_blue_score,
            vecs.epoch_width,
            vecs.ghostdag_k,
            vecs.finality_depth,
            None,
        )
        .unwrap()
        .with_async_pipeline(async_mode);
        assert_eq!(hex::encode(state.utxo_commitment), vecs.genesis_commitment);

        let mut live = genesis.clone();
        let mut all_entries = genesis.clone();
        let mut snapshots: BTreeMap<u64, BTreeMap<Key, Vec<u8>>> = BTreeMap::new();
        snapshots.insert(0, live.clone());

        for blk in &vecs.blocks {
            let bh = dec_32(&blk.block_hash);
            let rems: Vec<Key> = blk.removals.iter().map(|s| dec_key(s)).collect();
            let adds: Vec<(Key, Vec<u8>)> = blk
                .additions
                .iter()
                .map(|(k, e)| (dec_key(k), hex::decode(e).unwrap()))
                .collect();

            state = state
                .advance_block(bh, blk.blue_score, &rems, &adds, None)
                .unwrap();

            for k in &rems {
                live.remove(k);
            }
            for (k, e) in &adds {
                live.insert(*k, e.clone());
                all_entries.insert(*k, e.clone());
            }
            snapshots.insert(blk.blue_score, live.clone());

            let (rh, bc, bb) = state.base_triple();
            assert_eq!(state.epoch_id, blk.expected_epoch_id);
            assert_eq!(hex::encode(rh), blk.expected_base_root);
            assert_eq!(bc, blk.expected_base_count);
            assert_eq!(bb, blk.expected_base_bytes);
            assert_eq!(hex::encode(state.base_block_hash), blk.expected_base_block_hash);
            assert_eq!(state.base_blue_score, blk.expected_base_blue_score);
            assert_eq!(hex::encode(state.delta_prev_tail), blk.expected_delta_prev_tail);
            assert_eq!(hex::encode(state.delta_curr_tail), blk.expected_delta_curr_tail);
            assert_eq!(hex::encode(state.utxo_commitment), blk.expected_utxo_commitment);
            assert_eq!(
                hex::encode(state.epoch_opening().unwrap()),
                blk.expected_epoch_opening
            );
        }

        let hdr = dec_32(&vecs.proof_header_commitment);
        let expected_base_bh = dec_32(&vecs.proof_base_block_hash);
        let base_utxos = snapshots.get(&vecs.proof_base_blue_score).unwrap();

        let mi_k = dec_key(&vecs.member_inline_key);
        let mi_e = hex::decode(&vecs.member_inline_entry).unwrap();
        let mi_p = hex::decode(&vecs.member_inline_proof).unwrap();
        assert_eq!(mi_e.len(), 88);
        assert_eq!(
            verify_proof(&hdr, vecs.proof_header_blue_score, vecs.epoch_width, &mi_k, &mi_p)
                .unwrap(),
            VerifiedProof {
                outcome: ProofOutcome::Member(mi_e),
                base_block_hash: expected_base_bh,
                base_blue_score: vecs.proof_base_blue_score,
            }
        );
        assert_eq!(generate_proof(&state, &mi_k, base_utxos).unwrap(), mi_p);

        let mh_k = dec_key(&vecs.member_hashed_key);
        let mh_e = hex::decode(&vecs.member_hashed_entry).unwrap();
        let mh_p = hex::decode(&vecs.member_hashed_proof).unwrap();
        assert_eq!(mh_e.len(), 89);
        assert_eq!(
            verify_proof(&hdr, vecs.proof_header_blue_score, vecs.epoch_width, &mh_k, &mh_p)
                .unwrap(),
            VerifiedProof {
                outcome: ProofOutcome::Member(mh_e),
                base_block_hash: expected_base_bh,
                base_blue_score: vecs.proof_base_blue_score,
            }
        );
        assert_eq!(generate_proof(&state, &mh_k, base_utxos).unwrap(), mh_p);

        let ai_k = dec_key(&vecs.absent_inline_key);
        let ai_p = hex::decode(&vecs.absent_inline_proof).unwrap();
        assert_eq!(
            verify_proof(&hdr, vecs.proof_header_blue_score, vecs.epoch_width, &ai_k, &ai_p)
                .unwrap(),
            VerifiedProof {
                outcome: ProofOutcome::Absent,
                base_block_hash: expected_base_bh,
                base_blue_score: vecs.proof_base_blue_score,
            }
        );
        assert_eq!(generate_proof(&state, &ai_k, base_utxos).unwrap(), ai_p);

        let ah_k = dec_key(&vecs.absent_hashed_key);
        let ah_p = hex::decode(&vecs.absent_hashed_proof).unwrap();
        assert_eq!(
            verify_proof(&hdr, vecs.proof_header_blue_score, vecs.epoch_width, &ah_k, &ah_p)
                .unwrap(),
            VerifiedProof {
                outcome: ProofOutcome::Absent,
                base_block_hash: expected_base_bh,
                base_blue_score: vecs.proof_base_blue_score,
            }
        );
        assert_eq!(generate_proof(&state, &ah_k, base_utxos).unwrap(), ah_p);

        let ep_p = hex::decode(&vecs.empty_proof).unwrap();
        assert_eq!(
            verify_proof(&empty_state.utxo_commitment, 0, vecs.epoch_width, &ai_k, &ep_p).unwrap(),
            VerifiedProof {
                outcome: ProofOutcome::Absent,
                base_block_hash: empty_bh,
                base_blue_score: 0,
            }
        );

        // Spec v2.4 deduplicated multi-key BatchProof differential parity
        let b_keys: Vec<Key> = vecs.batch_keys.iter().map(|s| dec_key(s)).collect();
        let b_expected: Vec<ProofOutcome> = vecs
            .batch_expected_entries
            .iter()
            .map(|opt| match opt {
                Some(h) => ProofOutcome::Member(hex::decode(h).unwrap()),
                None => ProofOutcome::Absent,
            })
            .collect();
        let b_proof = hex::decode(&vecs.batch_proof).unwrap();
        assert_eq!(
            verify_batch_proof(
                &hdr,
                vecs.proof_header_blue_score,
                vecs.epoch_width,
                &b_keys,
                &b_proof,
            )
            .unwrap(),
            VerifiedBatchProof {
                outcomes: b_expected,
                base_block_hash: expected_base_bh,
                base_blue_score: vecs.proof_base_blue_score,
            }
        );
        assert_eq!(
            generate_batch_proof(&state, &b_keys, base_utxos).unwrap(),
            b_proof
        );

        let eb_keys = [ai_k, ah_k];
        let eb_proof = hex::decode(&vecs.empty_batch_proof).unwrap();
        assert_eq!(
            verify_batch_proof(
                &empty_state.utxo_commitment,
                0,
                vecs.epoch_width,
                &eb_keys,
                &eb_proof,
            )
            .unwrap(),
            VerifiedBatchProof {
                outcomes: vec![ProofOutcome::Absent, ProofOutcome::Absent],
                base_block_hash: empty_bh,
                base_blue_score: 0,
            }
        );
        assert_eq!(
            generate_batch_proof(&empty_state, &eb_keys, &BTreeMap::new()).unwrap(),
            eb_proof
        );

        // Spec v2.4 Merkleized sub-epoch MMR DeltaEventProof differential parity (all 4 variants!)
        let dcr_k = dec_key(&vecs.delta_curr_rem_key);
        let dcr_p = hex::decode(&vecs.delta_curr_rem_proof).unwrap();
        assert_eq!(
            verify_delta_event_proof(&hdr, vecs.proof_header_blue_score, vecs.epoch_width, &dcr_k, &dcr_p).unwrap(),
            VerifiedDeltaEvent {
                epoch_slot: DeltaEpochSlot::DeltaCurr,
                outcome: DeltaEventOutcome::Removed,
                block_hash: dec_32(&vecs.delta_curr_rem_block_hash),
                block_blue_score: vecs.delta_curr_rem_blue_score,
            }
        );
        assert_eq!(
            generate_delta_event_proof(&state, DeltaEpochSlot::DeltaCurr, &dcr_k, DeltaEventKind::Removal, None).unwrap(),
            dcr_p
        );

        let dca_k = dec_key(&vecs.delta_curr_add_key);
        let dca_e = hex::decode(&vecs.delta_curr_add_entry).unwrap();
        let dca_p = hex::decode(&vecs.delta_curr_add_proof).unwrap();
        assert_eq!(
            verify_delta_event_proof(&hdr, vecs.proof_header_blue_score, vecs.epoch_width, &dca_k, &dca_p).unwrap(),
            VerifiedDeltaEvent {
                epoch_slot: DeltaEpochSlot::DeltaCurr,
                outcome: DeltaEventOutcome::Added(dca_e),
                block_hash: dec_32(&vecs.delta_curr_add_block_hash),
                block_blue_score: vecs.delta_curr_add_blue_score,
            }
        );
        assert_eq!(
            generate_delta_event_proof(&state, DeltaEpochSlot::DeltaCurr, &dca_k, DeltaEventKind::Addition, Some(&all_entries)).unwrap(),
            dca_p
        );

        let dpr_k = dec_key(&vecs.delta_prev_rem_key);
        let dpr_p = hex::decode(&vecs.delta_prev_rem_proof).unwrap();
        assert_eq!(
            verify_delta_event_proof(&hdr, vecs.proof_header_blue_score, vecs.epoch_width, &dpr_k, &dpr_p).unwrap(),
            VerifiedDeltaEvent {
                epoch_slot: DeltaEpochSlot::DeltaPrev,
                outcome: DeltaEventOutcome::Removed,
                block_hash: dec_32(&vecs.delta_prev_rem_block_hash),
                block_blue_score: vecs.delta_prev_rem_blue_score,
            }
        );
        assert_eq!(
            generate_delta_event_proof(&state, DeltaEpochSlot::DeltaPrev, &dpr_k, DeltaEventKind::Removal, None).unwrap(),
            dpr_p
        );

        let dpa_k = dec_key(&vecs.delta_prev_add_key);
        let dpa_e = hex::decode(&vecs.delta_prev_add_entry).unwrap();
        let dpa_p = hex::decode(&vecs.delta_prev_add_proof).unwrap();
        assert_eq!(
            verify_delta_event_proof(&hdr, vecs.proof_header_blue_score, vecs.epoch_width, &dpa_k, &dpa_p).unwrap(),
            VerifiedDeltaEvent {
                epoch_slot: DeltaEpochSlot::DeltaPrev,
                outcome: DeltaEventOutcome::Added(dpa_e),
                block_hash: dec_32(&vecs.delta_prev_add_block_hash),
                block_blue_score: vecs.delta_prev_add_blue_score,
            }
        );
        assert_eq!(
            generate_delta_event_proof(&state, DeltaEpochSlot::DeltaPrev, &dpa_k, DeltaEventKind::Addition, Some(&all_entries)).unwrap(),
            dpa_p
        );

        if let Some(ref root) = state.base_tree {
            let blob = serialize_incremental_page(root).unwrap();
            let rebuilt = deserialize_incremental_page(&blob).unwrap();
            assert_eq!(rebuilt.hash(), root.hash());
            assert_eq!(
                verify_page_integrity(&blob).unwrap(),
                (root.hash(), root.count(), root.nbytes())
            );
        }
    }
    flush_background_reaper();
}

#[test]
fn incremental_hybrid_exact_hash_parity_and_8_epoch_undo_journal() {
    let mut rng = StdRng::seed_from_u64(20261206);
    let mut init_utxos = BTreeMap::new();
    for i in 0..400u32 {
        let txid: [u8; 32] = rng.gen();
        let idx = rng.gen_range(0..4u32);
        let slen = if i % 5 == 0 { 96 } else { 34 };
        let mut script = vec![0u8; slen];
        rng.fill_bytes(&mut script);
        let cov: Option<[u8; 32]> = if i % 3 == 0 { Some(rng.gen()) } else { None };
        init_utxos.insert(
            make_key(&txid, idx),
            encode_entry(
                rng.gen_range(1..1_000_000),
                0,
                i == 0,
                0,
                cov.as_ref(),
                &script,
            ),
        );
    }

    for pin_depth in [1u16, 4, 8, 12] {
        let m_full = Meter::new();
        let m_hyb = Meter::new();
        let mut full_tree =
            build_pmt_from_map(&init_utxos, Some(&m_full), Phase::Background).unwrap();
        let mut hyb = HybridPmt::from_map(
            &init_utxos,
            pin_depth,
            MemSubtreeStore::new(),
            Some(&m_hyb),
            Phase::Background,
        )
        .unwrap();
        assert_eq!(hyb.root_triple(), root_triple(full_tree.as_ref()));
        assert_eq!(m_hyb.snapshot().bg_comp, m_full.snapshot().bg_comp);

        let mut live = init_utxos.clone();
        let mut saved_triples = BTreeMap::new();
        saved_triples.insert(0u64, hyb.root_triple());

        for ep in 1..=5u64 {
            m_full.reset();
            m_hyb.reset();

            let keys: Vec<Key> = live.keys().copied().collect();
            let mut ops = Vec::new();
            for k in keys.iter().step_by(9).take(35) {
                live.remove(k);
                ops.push(FoldOp::remove(*k));
            }
            for j in 0..35u32 {
                let txid: [u8; 32] = rng.gen();
                let k = make_key(&txid, rng.gen_range(0..4));
                if live.contains_key(&k) {
                    continue;
                }
                let slen = if j % 4 == 0 { 96 } else { 34 };
                let mut script = vec![0u8; slen];
                rng.fill_bytes(&mut script);
                let cov: Option<[u8; 32]> = if j % 2 == 0 { Some(rng.gen()) } else { None };
                let e = encode_entry(
                    rng.gen_range(1..1_000_000),
                    ep,
                    false,
                    0,
                    cov.as_ref(),
                    &script,
                );
                let lh = compute_leaf_hash(&k, &e, None, Phase::Unmetered).unwrap();
                ops.push(FoldOp::add(k, e.len() as u32, lh));
                live.insert(k, e);
            }
            ops.sort_unstable_by(|a, b| a.key.cmp(&b.key));

            full_tree =
                batch_fold(full_tree.as_ref(), &ops, Some(&m_full), Phase::Background).unwrap();
            let t_hyb = hyb
                .batch_fold_epoch(ep, &ops, Some(&m_hyb), Phase::Background, true)
                .unwrap();

            assert_eq!(t_hyb, root_triple(full_tree.as_ref()));
            assert_eq!(m_hyb.snapshot().bg_comp, m_full.snapshot().bg_comp);
            saved_triples.insert(ep, t_hyb);
        }

        assert!(
            hyb.store.undo_bytes() > 0 && hyb.store.undo_bytes() < 30_000,
            "undo journal should be O(changes), got {} B",
            hyb.store.undo_bytes()
        );
        assert_eq!(hyb.rewind_to_before(3).unwrap(), saved_triples[&2]);
        assert_eq!(hyb.rewind_to_before(1).unwrap(), saved_triples[&0]);

        let mut drain: Vec<FoldOp> = init_utxos.keys().map(|k| FoldOp::remove(*k)).collect();
        drain.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        assert_eq!(
            hyb.batch_fold_epoch(99, &drain, None, Phase::Unmetered, false)
                .unwrap(),
            (t_empty(), 0, 0)
        );
        assert_eq!(hyb.top.live_nodes(), 0);
        assert_eq!(hyb.store.page_count(), 0);
        assert_eq!(hyb.store.stored_bytes(), 0);
        assert_eq!(hyb.store.undo_bytes(), 0);
    }
}

#[test]
fn enforces_malformed_diffs_no_mutation_cap_and_fifo_coordinator() {
    let k = make_key(&[0x11u8; 32], 0);
    let e = encode_entry(100, 1, false, 0, None, &[0x51u8; 20]);

    assert_eq!(
        hash_block_diff(&[k, k], &[], None).unwrap_err(),
        EpmtError::DuplicateRemovalKey
    );
    assert_eq!(
        hash_block_diff(&[], &[(k, e.clone()), (k, e.clone())], None).unwrap_err(),
        EpmtError::DuplicateAdditionKey
    );
    assert_eq!(
        hash_block_diff(&[k], &[(k, e.clone())], None).unwrap_err(),
        EpmtError::OverlappingDiffKey
    );

    let state = EpmtState::from_genesis(&BTreeMap::new(), [0u8; 32], 0, 1_000, 124, 432_000, None)
        .unwrap();
    let adds = vec![
        (make_key(&[1u8; 32], 0), e.clone()),
        (make_key(&[2u8; 32], 0), e.clone()),
        (make_key(&[3u8; 32], 0), e),
    ];
    // No epoch mutation cap: a cap of 2 would reject this block, and any reachable cap halts the
    // chain. The gross counter is kept for metrics only.
    let next = state.advance_block([1u8; 32], 1, &[], &adds, None).unwrap();
    assert_eq!(next.delta_curr_gross_mutations, 3);

    let coord = EpochCoordinator::new(16);
    let base = Arc::new(state);
    for i in 0u8..32 {
        let mut h = [0u8; 32];
        h[0] = i;
        coord.insert(h, Arc::clone(&base));
    }
    assert_eq!(coord.len(), 16);
    assert!(coord.get(&[0u8; 32]).is_none());
    let mut latest = [0u8; 32];
    latest[0] = 31;
    assert!(coord.get(&latest).is_some());
}

#[test]
fn snapshot_sync_with_oversized_utxo_expected_base_and_byzantine_peers() {
    let mut utxos = BTreeMap::new();
    let shared_txid = [0x42u8; 32];
    for idx in 0..320u32 {
        let cov = if idx % 5 == 0 { Some([0x33u8; 32]) } else { None };
        utxos.insert(
            make_key(&shared_txid, idx),
            encode_entry(
                1000 + idx as u64,
                10,
                false,
                0,
                cov.as_ref(),
                &[0x51u8; 20],
            ),
        );
    }
    let big_txid = [0x99u8; 32];
    utxos.insert(
        make_key(&big_txid, 0),
        encode_entry(50_000, 10, false, 0, None, &vec![0x77u8; 2048]),
    );

    let bh = [0x7au8; 32];
    let state = EpmtState::from_genesis(&utxos, bh, 1_000, 1_000, 124, 432_000, None).unwrap();
    let honest = HonestSnapshotPeer::new(&state, utxos.clone()).unwrap();

    struct GriefingPeer;
    impl SnapshotPeer for GriefingPeer {
        fn get_opening(&self) -> kaspa_epmt::Result<[u8; 196]> {
            Err(EpmtError::Snapshot("timeout"))
        }
        fn expand(
            &self,
            _: &[u8; 48],
            _: usize,
            _: u64,
            _: u64,
        ) -> kaspa_epmt::Result<Vec<kaspa_epmt::ExpansionEdge>> {
            Err(EpmtError::Snapshot("timeout"))
        }
        fn get_records(&self, _: &[u8; 48]) -> kaspa_epmt::Result<Vec<(Key, Vec<u8>)>> {
            Err(EpmtError::Snapshot("timeout"))
        }
    }

    struct LyingPeer<'a>(&'a HonestSnapshotPeer);
    impl<'a> SnapshotPeer for LyingPeer<'a> {
        fn get_opening(&self) -> kaspa_epmt::Result<[u8; 196]> {
            self.0.get_opening()
        }
        fn expand(
            &self,
            h: &[u8; 48],
            m: usize,
            cc: u64,
            bc: u64,
        ) -> kaspa_epmt::Result<Vec<kaspa_epmt::ExpansionEdge>> {
            self.0.expand(h, m, cc, bc)
        }
        fn get_records(&self, h: &[u8; 48]) -> kaspa_epmt::Result<Vec<(Key, Vec<u8>)>> {
            let mut recs = self.0.get_records(h)?;
            recs.pop();
            Ok(recs)
        }
    }

    let grief = GriefingPeer;
    let liar = LyingPeer(&honest);
    let peers: Vec<&dyn SnapshotPeer> = vec![&grief, &liar, &honest];

    // Wrong expected_base_block_hash MUST fail
    assert!(snapshot_sync_bounded(
        &state.utxo_commitment,
        1_000,
        1_000,
        &[&honest],
        64,
        1024,
        4,
        Some(&[0xffu8; 32]),
        SnapshotBudget::default(),
    )
    .is_err());

    let stats = snapshot_sync_bounded(
        &state.utxo_commitment,
        1_000,
        1_000,
        &peers,
        64,
        1024,
        4,
        Some(&bh),
        SnapshotBudget::default(),
    )
    .unwrap();
    assert_eq!(stats.recovered, utxos);
    assert_eq!(stats.base_block_hash, bh);
    assert_eq!(stats.base_blue_score, 1_000);
    assert_eq!(stats.faulted_peers, 2);
}


#[test]
fn streaming_snapshot_sync_to_hybrid_zero_btreemap_and_cold_reopen() {
    let mut rng = StdRng::seed_from_u64(0x2026_0911);
    let mut utxos = BTreeMap::new();
    for i in 0..500u32 {
        let txid: [u8; 32] = rng.gen();
        let idx = rng.gen_range(0..4u32);
        let slen = if i % 6 == 0 { 110 } else { 34 };
        let mut script = vec![0u8; slen];
        rng.fill_bytes(&mut script);
        let cov: Option<[u8; 32]> = if i % 3 == 0 { Some(rng.gen()) } else { None };
        utxos.insert(
            make_key(&txid, idx),
            encode_entry(rng.gen_range(1..1_000_000), 10, false, 0, cov.as_ref(), &script),
        );
    }

    let bh = [0x9au8; 32];
    let state = EpmtState::from_genesis(&utxos, bh, 1_000, 1_000, 124, 432_000, None).unwrap();
    let honest = HonestSnapshotPeer::new(&state, utxos.clone()).unwrap();

    for pin_depth in [1u16, 4, 8, 12] {
        let mut streamed_map = BTreeMap::new();
        let mut prev_key: Option<Key> = None;
        let stats = snapshot_sync_to_hybrid(
            &state.utxo_commitment,
            1_000,
            1_000,
            &[&honest],
            32,
            4096,
            3,
            Some(&bh),
            SnapshotBudget::default(),
            pin_depth,
            MemSubtreeStore::new(),
            |k, e| {
                // Verify strict ascending key arrival across all chunks!
                if let Some(pk) = prev_key {
                    assert!(k > pk, "streaming snapshot keys must arrive strictly sorted");
                }
                prev_key = Some(k);
                streamed_map.insert(k, e);
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(stats.recovered_coins, utxos.len() as u64);
        assert_eq!(stats.hybrid.root_triple(), state.base_triple());
        assert_eq!(streamed_map, utxos);

        // Verify cold reopen + full cryptographic bucket scrub on the streamed store!
        let reopened =
            HybridPmt::reopen_from_store(pin_depth, stats.hybrid.store.clone(), true, Some(&state.base_id)).unwrap();
        assert_eq!(reopened.root_triple(), state.base_triple());
    }
    flush_background_reaper();
}

#[derive(Deserialize)]
struct SchedParamsVec {
    start_blue_score: u64,
    epoch_width: u64,
    ghostdag_k: u64,
    finality_depth: u64,
}

#[derive(Deserialize)]
struct SchedBaseProofVec {
    key: String,
    expected_entry: Option<String>,
    proof: String,
}

#[derive(Deserialize)]
struct SchedDeltaProofVec {
    label: String,
    slot: String,
    kind: String,
    key: String,
    entry: Option<String>,
    block_hash: String,
    block_blue_score: u64,
    proof: String,
}

#[derive(Deserialize)]
struct SchedHeaderVec {
    header_blue_score: u64,
    header_epoch_id: u64,
    header_commitment: String,
    base_block_hash: String,
    base_blue_score: u64,
    base_proofs: Vec<SchedBaseProofVec>,
    batch_keys: Vec<String>,
    batch_expected_entries: Vec<Option<String>>,
    batch_proof: String,
    delta_proofs: Vec<SchedDeltaProofVec>,
}

#[derive(Deserialize)]
struct SchedVectors {
    spec_version: String,
    segment_params: Vec<SchedParamsVec>,
    schedule: Vec<[u64; 3]>,
    genesis_block_hash: String,
    genesis_blue_score: u64,
    genesis_utxos: Vec<(String, String)>,
    genesis_commitment: String,
    blocks: Vec<BlockVec>,
    headers: Vec<SchedHeaderVec>,
}

/// Reproduces every derived byte of `vectors/epmt_schedule_vectors.json` (per-block commitments,
/// openings, base triples and tails; base, batch and delta proofs) from the Rust engines under the
/// two-segment schedule, and verifies the proofs with the schedule-aware verifiers.
#[test]
fn schedule_vectors_reproduced_byte_for_byte_by_rust_engines() {
    use kaspa_epmt::{
        verify_batch_proof_with_schedule, verify_delta_event_proof_with_schedule,
        verify_opening_bytes_with_schedule, verify_proof_with_schedule, EpochSegment,
        HybridEpmtEngine, SegmentParams,
    };

    let v: SchedVectors =
        serde_json::from_str(include_str!("../../../vectors/epmt_schedule_vectors.json")).unwrap();
    assert_eq!(v.spec_version, "2.4");
    let params: Vec<SegmentParams> = v
        .segment_params
        .iter()
        .map(|p| SegmentParams {
            start_blue_score: p.start_blue_score,
            epoch_width: p.epoch_width,
            ghostdag_k: p.ghostdag_k,
            finality_depth: p.finality_depth,
        })
        .collect();
    let mut genesis = BTreeMap::new();
    for (k_hex, e_hex) in &v.genesis_utxos {
        genesis.insert(dec_key(k_hex), hex::decode(e_hex).unwrap());
    }
    let gen_bh = dec_32(&v.genesis_block_hash);

    for async_mode in [false, true] {
        let mut state =
            EpmtState::from_genesis_with_schedule(&genesis, gen_bh, v.genesis_blue_score, &params, None)
                .unwrap()
                .with_async_pipeline(async_mode);
        let segs: Vec<[u64; 3]> = state
            .schedule
            .segments()
            .iter()
            .map(|s: &EpochSegment| [s.start_blue_score, s.start_epoch_id, s.epoch_width])
            .collect();
        assert_eq!(segs, v.schedule);
        assert_eq!(hex::encode(state.utxo_commitment), v.genesis_commitment);
        let mut hyb = HybridEpmtEngine::from_genesis_with_schedule(
            &genesis,
            4,
            MemSubtreeStore::new(),
            gen_bh,
            v.genesis_blue_score,
            &params,
            None,
        )
        .unwrap()
        .with_async_pipeline(async_mode);
        assert_eq!(hyb.utxo_commitment, state.utxo_commitment);

        let mut live = genesis.clone();
        let mut all_entries = genesis.clone();
        let mut snapshots: BTreeMap<u64, BTreeMap<Key, Vec<u8>>> = BTreeMap::new();
        snapshots.insert(v.genesis_blue_score, live.clone());
        let mut at_header: BTreeMap<u64, EpmtState> = BTreeMap::new();

        for blk in &v.blocks {
            let bh = dec_32(&blk.block_hash);
            let rems: Vec<Key> = blk.removals.iter().map(|s| dec_key(s)).collect();
            let adds: Vec<(Key, Vec<u8>)> = blk
                .additions
                .iter()
                .map(|(k, e)| (dec_key(k), hex::decode(e).unwrap()))
                .collect();
            state = state.advance_block(bh, blk.blue_score, &rems, &adds, None).unwrap();
            hyb.advance_block(bh, blk.blue_score, &rems, &adds, None).unwrap();
            for k in &rems {
                live.remove(k);
            }
            for (k, e) in &adds {
                live.insert(*k, e.clone());
                all_entries.insert(*k, e.clone());
            }
            snapshots.insert(blk.blue_score, live.clone());

            let (rh, bc, bb) = state.base_triple();
            assert_eq!(state.epoch_id, blk.expected_epoch_id);
            assert_eq!(hex::encode(rh), blk.expected_base_root);
            assert_eq!(bc, blk.expected_base_count);
            assert_eq!(bb, blk.expected_base_bytes);
            assert_eq!(hex::encode(state.base_block_hash), blk.expected_base_block_hash);
            assert_eq!(state.base_blue_score, blk.expected_base_blue_score);
            assert_eq!(hex::encode(state.delta_prev_tail), blk.expected_delta_prev_tail);
            assert_eq!(hex::encode(state.delta_curr_tail), blk.expected_delta_curr_tail);
            assert_eq!(hex::encode(state.utxo_commitment), blk.expected_utxo_commitment);
            let opening = state.epoch_opening().unwrap();
            assert_eq!(hex::encode(opening), blk.expected_epoch_opening);
            assert_eq!(hyb.epoch_id, state.epoch_id);
            assert_eq!(hyb.utxo_commitment, state.utxo_commitment);
            assert_eq!(hyb.epoch_opening().unwrap(), opening);
            verify_opening_bytes_with_schedule(
                &opening,
                &state.utxo_commitment,
                blk.blue_score,
                &state.schedule,
                Some(&state.base_block_hash),
            )
            .unwrap();
            if v.headers.iter().any(|h| h.header_blue_score == blk.blue_score) {
                at_header.insert(blk.blue_score, state.clone());
            }
        }

        for h in &v.headers {
            let st = &at_header[&h.header_blue_score];
            let hbs = h.header_blue_score;
            let hdr = dec_32(&h.header_commitment);
            assert_eq!(st.utxo_commitment, hdr);
            assert_eq!(st.epoch_id, h.header_epoch_id);
            assert_eq!(st.schedule.epoch_id(hbs), h.header_epoch_id);
            assert_eq!(hex::encode(st.base_block_hash), h.base_block_hash);
            assert_eq!(st.base_blue_score, h.base_blue_score);
            let base_utxos = &snapshots[&h.base_blue_score];

            for bp in &h.base_proofs {
                let k = dec_key(&bp.key);
                let p = generate_proof(st, &k, base_utxos).unwrap();
                assert_eq!(hex::encode(&p), bp.proof);
                let want = match &bp.expected_entry {
                    Some(e) => ProofOutcome::Member(hex::decode(e).unwrap()),
                    None => ProofOutcome::Absent,
                };
                assert_eq!(
                    verify_proof_with_schedule(&hdr, hbs, &st.schedule, &k, &p).unwrap(),
                    VerifiedProof {
                        outcome: want,
                        base_block_hash: st.base_block_hash,
                        base_blue_score: st.base_blue_score,
                    }
                );
            }

            let keys: Vec<Key> = h.batch_keys.iter().map(|s| dec_key(s)).collect();
            let bp = generate_batch_proof(st, &keys, base_utxos).unwrap();
            assert_eq!(hex::encode(&bp), h.batch_proof);
            let want: Vec<ProofOutcome> = h
                .batch_expected_entries
                .iter()
                .map(|o| match o {
                    Some(e) => ProofOutcome::Member(hex::decode(e).unwrap()),
                    None => ProofOutcome::Absent,
                })
                .collect();
            assert_eq!(
                verify_batch_proof_with_schedule(&hdr, hbs, &st.schedule, &keys, &bp).unwrap(),
                VerifiedBatchProof {
                    outcomes: want,
                    base_block_hash: st.base_block_hash,
                    base_blue_score: st.base_blue_score,
                }
            );

            for dp in &h.delta_proofs {
                let k = dec_key(&dp.key);
                let slot = match dp.slot.as_str() {
                    "delta_prev" => DeltaEpochSlot::DeltaPrev,
                    _ => DeltaEpochSlot::DeltaCurr,
                };
                let kind = match dp.kind.as_str() {
                    "addition" => DeltaEventKind::Addition,
                    _ => DeltaEventKind::Removal,
                };
                let p = generate_delta_event_proof(st, slot, &k, kind, Some(&all_entries)).unwrap();
                assert_eq!(hex::encode(&p), dp.proof, "{}", dp.label);
                let want = match &dp.entry {
                    Some(e) => DeltaEventOutcome::Added(hex::decode(e).unwrap()),
                    None => DeltaEventOutcome::Removed,
                };
                assert_eq!(
                    verify_delta_event_proof_with_schedule(&hdr, hbs, &st.schedule, &k, &p)
                        .unwrap(),
                    VerifiedDeltaEvent {
                        epoch_slot: slot,
                        outcome: want,
                        block_hash: dec_32(&dp.block_hash),
                        block_blue_score: dp.block_blue_score,
                    },
                    "{}",
                    dp.label
                );
            }
        }
    }
    flush_background_reaper();
}
