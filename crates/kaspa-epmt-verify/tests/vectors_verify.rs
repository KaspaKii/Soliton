//! Standalone Spec v2.4 verification test for `kaspa-epmt-verify` against cross-language vectors.
use kaspa_epmt_verify::{
    carried_parent_blue_scores, carried_parent_blue_scores_with_schedule, decode_entry,
    encode_entry, h48, verify_batch_proof, verify_batch_proof_with_schedule,
    verify_delta_event_proof, verify_delta_event_proof_with_schedule, verify_opening_bytes,
    verify_opening_bytes_with_schedule, verify_proof, verify_proof_with_schedule, DeltaEpochSlot,
    DeltaEventOutcome, EpochSchedule, EpochSegment, Key, ProofOutcome, VerifiedBatchProof,
    VerifiedDeltaEvent, VerifiedProof, D_EMPTY, TAG_DEMPTY, TAG_EMPTY, T_EMPTY,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct BlockVec {
    blue_score: u64,
    expected_base_root: String,
    expected_base_count: u64,
    expected_base_bytes: u64,
    expected_base_block_hash: String,
    expected_base_blue_score: u64,
    expected_utxo_commitment: String,
    expected_epoch_opening: String,
}

#[derive(Deserialize)]
struct Vecs {
    spec_version: String,
    epoch_width: u64,
    t_empty: String,
    d_empty: String,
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
    let mut k = [0u8; 36];
    k.copy_from_slice(&hex::decode(s).unwrap());
    k
}

fn dec_32(s: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&hex::decode(s).unwrap());
    out
}

#[test]
fn nostd_verifier_matches_all_v24_vectors() {
    let v: Vecs = serde_json::from_str(include_str!("../../../vectors/epmt_vectors.json")).unwrap();
    assert_eq!(v.spec_version, "2.4");
    assert_eq!(T_EMPTY, h48(TAG_EMPTY, b""));
    assert_eq!(D_EMPTY, h48(TAG_DEMPTY, b""));
    assert_eq!(hex::encode(T_EMPTY), v.t_empty);
    assert_eq!(hex::encode(D_EMPTY), v.d_empty);

    for blk in &v.blocks {
        let raw_op = hex::decode(&blk.expected_epoch_opening).unwrap();
        let hdr = dec_32(&blk.expected_utxo_commitment);
        let base_bh = dec_32(&blk.expected_base_block_hash);
        let op = verify_opening_bytes(&raw_op, &hdr, blk.blue_score, v.epoch_width, Some(&base_bh))
            .unwrap();
        assert_eq!(hex::encode(op.base_root), blk.expected_base_root);
        assert_eq!(op.base_count, blk.expected_base_count);
        assert_eq!(op.base_bytes, blk.expected_base_bytes);
        assert_eq!(op.base_blue_score, blk.expected_base_blue_score);
    }

    let hdr = dec_32(&v.proof_header_commitment);
    let base_bh = dec_32(&v.proof_base_block_hash);
    let ehdr = dec_32(&v.empty_commitment);
    let empty_bh = dec_32(&v.empty_block_hash);

    let mie = hex::decode(&v.member_inline_entry).unwrap();
    let dec = decode_entry(&mie).unwrap();
    assert_eq!(
        encode_entry(
            dec.amount,
            dec.block_daa_score,
            dec.is_coinbase,
            dec.spk_version,
            dec.covenant_id.as_ref(),
            &dec.script
        ),
        mie
    );

    assert_eq!(
        verify_proof(
            &hdr,
            v.proof_header_blue_score,
            v.epoch_width,
            &dec_key(&v.member_inline_key),
            &hex::decode(&v.member_inline_proof).unwrap()
        )
        .unwrap(),
        VerifiedProof {
            outcome: ProofOutcome::Member(mie),
            base_block_hash: base_bh,
            base_blue_score: v.proof_base_blue_score,
        }
    );
    assert_eq!(
        verify_proof(
            &hdr,
            v.proof_header_blue_score,
            v.epoch_width,
            &dec_key(&v.member_hashed_key),
            &hex::decode(&v.member_hashed_proof).unwrap()
        )
        .unwrap(),
        VerifiedProof {
            outcome: ProofOutcome::Member(hex::decode(&v.member_hashed_entry).unwrap()),
            base_block_hash: base_bh,
            base_blue_score: v.proof_base_blue_score,
        }
    );
    assert_eq!(
        verify_proof(
            &hdr,
            v.proof_header_blue_score,
            v.epoch_width,
            &dec_key(&v.absent_inline_key),
            &hex::decode(&v.absent_inline_proof).unwrap()
        )
        .unwrap(),
        VerifiedProof {
            outcome: ProofOutcome::Absent,
            base_block_hash: base_bh,
            base_blue_score: v.proof_base_blue_score,
        }
    );
    assert_eq!(
        verify_proof(
            &hdr,
            v.proof_header_blue_score,
            v.epoch_width,
            &dec_key(&v.absent_hashed_key),
            &hex::decode(&v.absent_hashed_proof).unwrap()
        )
        .unwrap(),
        VerifiedProof {
            outcome: ProofOutcome::Absent,
            base_block_hash: base_bh,
            base_blue_score: v.proof_base_blue_score,
        }
    );
    assert_eq!(
        verify_proof(
            &ehdr,
            0,
            v.epoch_width,
            &dec_key(&v.absent_inline_key),
            &hex::decode(&v.empty_proof).unwrap()
        )
        .unwrap(),
        VerifiedProof {
            outcome: ProofOutcome::Absent,
            base_block_hash: empty_bh,
            base_blue_score: 0,
        }
    );

    let b_keys: Vec<Key> = v.batch_keys.iter().map(|s| dec_key(s)).collect();
    let b_expected: Vec<ProofOutcome> = v
        .batch_expected_entries
        .iter()
        .map(|o| match o {
            Some(h) => ProofOutcome::Member(hex::decode(h).unwrap()),
            None => ProofOutcome::Absent,
        })
        .collect();
    assert_eq!(
        verify_batch_proof(
            &hdr,
            v.proof_header_blue_score,
            v.epoch_width,
            &b_keys,
            &hex::decode(&v.batch_proof).unwrap()
        )
        .unwrap(),
        VerifiedBatchProof {
            outcomes: b_expected,
            base_block_hash: base_bh,
            base_blue_score: v.proof_base_blue_score,
        }
    );
    assert_eq!(
        verify_batch_proof(
            &ehdr,
            0,
            v.epoch_width,
            &[dec_key(&v.absent_inline_key), dec_key(&v.absent_hashed_key)],
            &hex::decode(&v.empty_batch_proof).unwrap()
        )
        .unwrap(),
        VerifiedBatchProof {
            outcomes: vec![ProofOutcome::Absent, ProofOutcome::Absent],
            base_block_hash: empty_bh,
            base_blue_score: 0,
        }
    );

    assert_eq!(
        verify_delta_event_proof(
            &hdr,
            v.proof_header_blue_score,
            v.epoch_width,
            &dec_key(&v.delta_curr_rem_key),
            &hex::decode(&v.delta_curr_rem_proof).unwrap()
        )
        .unwrap(),
        VerifiedDeltaEvent {
            epoch_slot: DeltaEpochSlot::DeltaCurr,
            outcome: DeltaEventOutcome::Removed,
            block_hash: dec_32(&v.delta_curr_rem_block_hash),
            block_blue_score: v.delta_curr_rem_blue_score,
        }
    );
    assert_eq!(
        verify_delta_event_proof(
            &hdr,
            v.proof_header_blue_score,
            v.epoch_width,
            &dec_key(&v.delta_curr_add_key),
            &hex::decode(&v.delta_curr_add_proof).unwrap()
        )
        .unwrap(),
        VerifiedDeltaEvent {
            epoch_slot: DeltaEpochSlot::DeltaCurr,
            outcome: DeltaEventOutcome::Added(hex::decode(&v.delta_curr_add_entry).unwrap()),
            block_hash: dec_32(&v.delta_curr_add_block_hash),
            block_blue_score: v.delta_curr_add_blue_score,
        }
    );
    assert_eq!(
        verify_delta_event_proof(
            &hdr,
            v.proof_header_blue_score,
            v.epoch_width,
            &dec_key(&v.delta_prev_rem_key),
            &hex::decode(&v.delta_prev_rem_proof).unwrap()
        )
        .unwrap(),
        VerifiedDeltaEvent {
            epoch_slot: DeltaEpochSlot::DeltaPrev,
            outcome: DeltaEventOutcome::Removed,
            block_hash: dec_32(&v.delta_prev_rem_block_hash),
            block_blue_score: v.delta_prev_rem_blue_score,
        }
    );
    assert_eq!(
        verify_delta_event_proof(
            &hdr,
            v.proof_header_blue_score,
            v.epoch_width,
            &dec_key(&v.delta_prev_add_key),
            &hex::decode(&v.delta_prev_add_proof).unwrap()
        )
        .unwrap(),
        VerifiedDeltaEvent {
            epoch_slot: DeltaEpochSlot::DeltaPrev,
            outcome: DeltaEventOutcome::Added(hex::decode(&v.delta_prev_add_entry).unwrap()),
            block_hash: dec_32(&v.delta_prev_add_block_hash),
            block_blue_score: v.delta_prev_add_blue_score,
        }
    );
}

/// Every Spec v2.4 vector, plus header shifts of one epoch either way, gives identical results
/// (accept or the same error) through the scalar path and the single-segment schedule path.
#[test]
fn legacy_and_single_segment_schedule_paths_agree_on_all_vectors() {
    let v: Vecs = serde_json::from_str(include_str!("../../../vectors/epmt_vectors.json")).unwrap();
    let e = v.epoch_width;
    let single = EpochSchedule::single(e).unwrap();
    let shifts = |bs: u64| [bs, bs + e, bs.saturating_sub(e)];

    for blk in &v.blocks {
        let raw = hex::decode(&blk.expected_epoch_opening).unwrap();
        let hdr = dec_32(&blk.expected_utxo_commitment);
        for bs in shifts(blk.blue_score) {
            assert_eq!(
                verify_opening_bytes(&raw, &hdr, bs, e, None),
                verify_opening_bytes_with_schedule(&raw, &hdr, bs, &single, None)
            );
        }
    }

    let hdr = dec_32(&v.proof_header_commitment);
    let ehdr = dec_32(&v.empty_commitment);
    let base = [
        (hdr, v.proof_header_blue_score, &v.member_inline_key, &v.member_inline_proof),
        (hdr, v.proof_header_blue_score, &v.member_hashed_key, &v.member_hashed_proof),
        (hdr, v.proof_header_blue_score, &v.absent_inline_key, &v.absent_inline_proof),
        (hdr, v.proof_header_blue_score, &v.absent_hashed_key, &v.absent_hashed_proof),
        (ehdr, 0, &v.absent_inline_key, &v.empty_proof),
    ];
    for (h, hbs, k, p) in base {
        let (k, p) = (dec_key(k), hex::decode(p).unwrap());
        for bs in shifts(hbs) {
            assert_eq!(
                verify_proof(&h, bs, e, &k, &p),
                verify_proof_with_schedule(&h, bs, &single, &k, &p)
            );
        }
    }

    let b_keys: Vec<Key> = v.batch_keys.iter().map(|s| dec_key(s)).collect();
    let b_proof = hex::decode(&v.batch_proof).unwrap();
    let eb_keys = [dec_key(&v.absent_inline_key), dec_key(&v.absent_hashed_key)];
    let eb_proof = hex::decode(&v.empty_batch_proof).unwrap();
    for (h, hbs, ks, p) in [
        (hdr, v.proof_header_blue_score, &b_keys[..], &b_proof),
        (ehdr, 0, &eb_keys[..], &eb_proof),
    ] {
        for bs in shifts(hbs) {
            assert_eq!(
                verify_batch_proof(&h, bs, e, ks, p),
                verify_batch_proof_with_schedule(&h, bs, &single, ks, p)
            );
        }
    }

    for (k, p) in [
        (&v.delta_curr_rem_key, &v.delta_curr_rem_proof),
        (&v.delta_curr_add_key, &v.delta_curr_add_proof),
        (&v.delta_prev_rem_key, &v.delta_prev_rem_proof),
        (&v.delta_prev_add_key, &v.delta_prev_add_proof),
    ] {
        let (k, p) = (dec_key(k), hex::decode(p).unwrap());
        for bs in shifts(v.proof_header_blue_score) {
            assert_eq!(
                verify_delta_event_proof(&hdr, bs, e, &k, &p),
                verify_delta_event_proof_with_schedule(&hdr, bs, &single, &k, &p)
            );
        }
    }
}

/// One-block lag (Spec Section 8.5): along the Annex A chain each block
/// carries its selected parent's commitment. Every carried opening verifies with the parent's
/// blue score; with the carrying block's own blue score it is rejected exactly at the three
/// epoch-opening blocks (blue scores 5, 10 and 15).
#[test]
fn lagged_openings_verify_with_parent_blue_score_only() {
    let v: Vecs = serde_json::from_str(include_str!("../../../vectors/epmt_vectors.json")).unwrap();
    let e = v.epoch_width;
    let mut rejected_at = Vec::new();
    for pair in v.blocks.windows(2) {
        let (parent, child) = (&pair[0], &pair[1]);
        let raw = hex::decode(&parent.expected_epoch_opening).unwrap();
        let carried = dec_32(&parent.expected_utxo_commitment);
        verify_opening_bytes(&raw, &carried, parent.blue_score, e, None).unwrap();
        let own = verify_opening_bytes(&raw, &carried, child.blue_score, e, None);
        if child.blue_score / e == parent.blue_score / e {
            own.unwrap();
        } else {
            assert!(own.is_err());
            rejected_at.push(child.blue_score);
        }
    }
    assert_eq!(rejected_at, vec![5, 10, 15]);
}

#[derive(Deserialize)]
struct LagCarrier {
    carrier_index: usize,
    carrier_blue_score: u64,
    parent_blue_score: u64,
    parent_epoch_id: u64,
    candidate_parent_blue_scores: Vec<u64>,
    carried_utxo_commitment: String,
    carried_epoch_opening: String,
}

#[derive(Deserialize)]
struct LagVecs {
    epoch_width: u64,
    ghostdag_k: u64,
    carriers: Vec<LagCarrier>,
}

/// Light-client rule (Spec Section 8.5) on the Annex A lag vectors: the candidates match Python,
/// the carried values are the parent's post-state from `epmt_vectors.json`, and exactly one
/// candidate, the one in the parent's epoch, verifies each carried opening.
#[test]
fn lag_vectors_light_client_candidates_verify_exactly_one() {
    let v: Vecs = serde_json::from_str(include_str!("../../../vectors/epmt_vectors.json")).unwrap();
    let lag: LagVecs =
        serde_json::from_str(include_str!("../../../vectors/epmt_lag_vectors.json")).unwrap();
    let (e, k) = (lag.epoch_width, lag.ghostdag_k);
    assert_eq!(e, v.epoch_width);
    assert_eq!(lag.carriers.len(), v.blocks.len());
    let mut two_candidates = 0;
    for c in &lag.carriers {
        assert_eq!(v.blocks[c.carrier_index].blue_score, c.carrier_blue_score);
        let (latest, earlier) = carried_parent_blue_scores(c.carrier_blue_score, k, e).unwrap();
        let mut cands = vec![latest];
        cands.extend(earlier);
        assert_eq!(cands, c.candidate_parent_blue_scores);
        if c.carrier_index > 0 {
            let parent = &v.blocks[c.carrier_index - 1];
            assert_eq!(parent.blue_score, c.parent_blue_score);
            assert_eq!(parent.expected_utxo_commitment, c.carried_utxo_commitment);
            assert_eq!(parent.expected_epoch_opening, c.carried_epoch_opening);
        }
        let raw = hex::decode(&c.carried_epoch_opening).unwrap();
        let carried = dec_32(&c.carried_utxo_commitment);
        verify_opening_bytes(&raw, &carried, c.parent_blue_score, e, None).unwrap();
        let ok: Vec<u64> = cands
            .iter()
            .copied()
            .filter(|&p| verify_opening_bytes(&raw, &carried, p, e, None).is_ok())
            .collect();
        assert_eq!(ok.len(), 1, "carrier {}", c.carrier_blue_score);
        assert_eq!(ok[0] / e, c.parent_epoch_id);
        assert!(ok[0] >= c.parent_blue_score);
        two_candidates += usize::from(earlier.is_some());
    }
    assert_eq!(two_candidates, 6);
}

#[test]
fn carried_parent_blue_scores_schedule_and_limits() {
    // Epochs of width 5 to blue score 10, then width 8: [0,4] [5,9] [10,17] [18,25].
    let schedule = EpochSchedule::from_segments(&[
        EpochSegment {
            start_blue_score: 0,
            start_epoch_id: 0,
            epoch_width: 5,
        },
        EpochSegment {
            start_blue_score: 10,
            start_epoch_id: 2,
            epoch_width: 8,
        },
    ])
    .unwrap();
    let with = |b| carried_parent_blue_scores_with_schedule(b, 3, &schedule).unwrap();
    assert_eq!(with(10), (9, None));
    assert_eq!(with(11), (10, Some(9)));
    assert_eq!(with(14), (13, None));
    assert_eq!(with(19), (18, Some(17)));
    assert_eq!(carried_parent_blue_scores(1, 3, 5).unwrap(), (0, None));
    assert!(carried_parent_blue_scores(0, 3, 5).is_err());
    assert!(carried_parent_blue_scores(7, 3, 0).is_err());
    // An epoch no wider than K + 1 can put the parent range across three epochs.
    assert!(carried_parent_blue_scores(12, 10, 5).is_err());
    // Constant time even for very large K and E (no linear scan).
    assert_eq!(
        carried_parent_blue_scores(2_000_000_000, 999_999_998, 1_000_000_000).unwrap(),
        (1_999_999_999, None)
    );
    assert_eq!(
        carried_parent_blue_scores(2_000_000_001, 500_000_000, 1_000_000_000).unwrap(),
        (2_000_000_000, Some(1_999_999_999))
    );
    assert!(carried_parent_blue_scores(2_000_000_001, 1_500_000_000, 1_000_000_000).is_err());
}

/// Light-client rule on every Annex A proof type. The proofs are against the state after the block
/// at `proof_header_blue_score` (18), which a child at blue score 19 to 22 carries. Exactly one
/// candidate verifies each proof, also for the children at 21 and 22, which get two candidates.
/// A `DeltaCurr` proof does not recompute the epoch anchor; its committed block's blue score must
/// lie in the epoch tried, which rules out the other candidate.
#[test]
fn light_client_candidates_verify_every_proof_type_exactly_once() {
    let v: Vecs = serde_json::from_str(include_str!("../../../vectors/epmt_vectors.json")).unwrap();
    let lag: LagVecs =
        serde_json::from_str(include_str!("../../../vectors/epmt_lag_vectors.json")).unwrap();
    let (e, k) = (v.epoch_width, lag.ghostdag_k);
    let hdr = dec_32(&v.proof_header_commitment);
    let parent = v.proof_header_blue_score;
    let base = [
        (&v.member_inline_key, &v.member_inline_proof),
        (&v.member_hashed_key, &v.member_hashed_proof),
        (&v.absent_inline_key, &v.absent_inline_proof),
        (&v.absent_hashed_key, &v.absent_hashed_proof),
    ];
    let delta = [
        (&v.delta_curr_rem_key, &v.delta_curr_rem_proof),
        (&v.delta_curr_add_key, &v.delta_curr_add_proof),
        (&v.delta_prev_rem_key, &v.delta_prev_rem_proof),
        (&v.delta_prev_add_key, &v.delta_prev_add_proof),
    ];
    let b_keys: Vec<Key> = v.batch_keys.iter().map(|s| dec_key(s)).collect();
    let batch = hex::decode(&v.batch_proof).unwrap();
    let mut two_candidates = 0;
    for carrier in parent + 1..=parent + k + 1 {
        let (latest, earlier) = carried_parent_blue_scores(carrier, k, e).unwrap();
        let mut cands = vec![latest];
        cands.extend(earlier);
        two_candidates += usize::from(earlier.is_some());
        let exactly_one = |verifies: &dyn Fn(u64) -> bool| {
            let ok: Vec<u64> = cands.iter().copied().filter(|&p| verifies(p)).collect();
            assert_eq!(ok.len(), 1, "carrier {carrier}");
            assert_eq!(ok[0] / e, parent / e);
        };
        for (key, proof) in base {
            let (key, proof) = (dec_key(key), hex::decode(proof).unwrap());
            exactly_one(&|p| verify_proof(&hdr, p, e, &key, &proof).is_ok());
        }
        exactly_one(&|p| verify_batch_proof(&hdr, p, e, &b_keys, &batch).is_ok());
        for (key, proof) in delta {
            let (key, proof) = (dec_key(key), hex::decode(proof).unwrap());
            exactly_one(&|p| verify_delta_event_proof(&hdr, p, e, &key, &proof).is_ok());
        }
    }
    assert_eq!(two_candidates, 2);
}
