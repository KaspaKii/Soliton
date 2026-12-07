//! Consensus epoch schedule: lookup properties, constructor rejections, and the two-segment
//! cross-language vectors (`vectors/epmt_schedule_vectors.json`) verified with the `no_std` verifier.
use kaspa_epmt_verify::{
    verify_batch_proof, verify_batch_proof_with_schedule, verify_delta_event_proof,
    verify_delta_event_proof_with_schedule, verify_opening_bytes_with_schedule, verify_proof,
    verify_proof_with_schedule, DeltaEpochSlot, DeltaEventOutcome, EpochSchedule, EpochSegment,
    Key, ProofOutcome, ScheduleError, SegmentParams, VerifyError,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct ParamsVec {
    start_blue_score: u64,
    epoch_width: u64,
    ghostdag_k: u64,
    finality_depth: u64,
}

#[derive(Deserialize)]
struct BlockVec {
    blue_score: u64,
    expected_epoch_id: u64,
    expected_base_root: String,
    expected_base_count: u64,
    expected_base_bytes: u64,
    expected_base_block_hash: String,
    expected_base_blue_score: u64,
    expected_utxo_commitment: String,
    expected_epoch_opening: String,
}

#[derive(Deserialize)]
struct BaseProofVec {
    key: String,
    expected_entry: Option<String>,
    proof: String,
    scalar_widths_accepting: Vec<u64>,
}

#[derive(Deserialize)]
struct DeltaProofVec {
    label: String,
    slot: String,
    key: String,
    entry: Option<String>,
    block_hash: String,
    block_blue_score: u64,
    proof: String,
    scalar_widths_accepting: Vec<u64>,
}

#[derive(Deserialize)]
struct HeaderVec {
    header_blue_score: u64,
    header_epoch_id: u64,
    header_commitment: String,
    base_block_hash: String,
    base_blue_score: u64,
    base_proofs: Vec<BaseProofVec>,
    batch_keys: Vec<String>,
    batch_expected_entries: Vec<Option<String>>,
    batch_proof: String,
    batch_scalar_widths_accepting: Vec<u64>,
    delta_proofs: Vec<DeltaProofVec>,
}

#[derive(Deserialize)]
struct SchedVecs {
    spec_version: String,
    segment_params: Vec<ParamsVec>,
    schedule: Vec<[u64; 3]>,
    scalar_widths_checked: Vec<u64>,
    blocks: Vec<BlockVec>,
    headers: Vec<HeaderVec>,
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

fn sp(start_blue_score: u64, epoch_width: u64, ghostdag_k: u64, finality_depth: u64) -> SegmentParams {
    SegmentParams {
        start_blue_score,
        epoch_width,
        ghostdag_k,
        finality_depth,
    }
}

fn seg(start_blue_score: u64, start_epoch_id: u64, epoch_width: u64) -> EpochSegment {
    EpochSegment {
        start_blue_score,
        start_epoch_id,
        epoch_width,
    }
}

#[test]
fn single_segment_epoch_id_equals_division() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for e in [1u64, 2, 3, 5, 8, 100, 1_000, 3_200, 10_000, u64::MAX] {
        let s = EpochSchedule::single(e).unwrap();
        assert_eq!(s.segments(), &[seg(0, 0, e)]);
        for b in [0u64, 1, e - 1, e, e.saturating_add(1), u64::MAX - 1, u64::MAX] {
            assert_eq!(s.epoch_id(b), b / e, "E={e} b={b}");
            assert_eq!(s.epoch_width_at(b), e);
        }
        for _ in 0..2_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            assert_eq!(s.epoch_id(x), x / e, "E={e} b={x}");
        }
    }
    assert_eq!(EpochSchedule::single(0), Err(ScheduleError::ZeroWidth { index: 0 }));
}

#[test]
fn two_segment_schedule_derives_start_epoch_and_maps_scores() {
    let s = EpochSchedule::new(&[sp(0, 5, 2, 40), sp(20, 8, 2, 40)]).unwrap();
    assert_eq!(s.segments(), &[seg(0, 0, 5), seg(20, 4, 8)]);
    let expect = [
        (0, 0),
        (4, 0),
        (5, 1),
        (19, 3),
        (20, 4),
        (21, 4),
        (27, 4),
        (28, 5),
        (36, 6),
        (u64::MAX, 4 + (u64::MAX - 20) / 8),
    ];
    for (b, e) in expect {
        assert_eq!(s.epoch_id(b), e, "b={b}");
    }
    assert_eq!(s.epoch_width_at(19), 5);
    assert_eq!(s.epoch_width_at(20), 8);
    // Contiguous ids across the boundary and never more than one epoch per blue-score step of
    // at most k + 1 = 3.
    for b in 0..200u64 {
        let d = s.epoch_id(b + 1) - s.epoch_id(b);
        assert!(d <= 1);
        assert!(s.epoch_id(b + 3) - s.epoch_id(b) <= 1, "b={b}");
    }
    // The verifier-side constructors accept exactly the derived triples.
    assert_eq!(EpochSchedule::from_segments(s.segments()).unwrap(), s);
    assert_eq!(EpochSchedule::from_flat_triples(&[0, 0, 5, 20, 4, 8]).unwrap(), s);
    // Three segments with the 10 and 32 BPS figures from rusty-kaspa 68cf8a5
    // `consensus/core/src/config/bps.rs` (arithmetic illustration; computed e_1 = 1,000 and
    // e_2 = 1,000 + 3,200,000 / 3,200 = 2,000).
    let s3 = EpochSchedule::new(&[
        sp(0, 1_000, 124, 432_000),
        sp(1_000_000, 3_200, 362, 1_382_400),
        sp(4_200_000, 1_000, 124, 432_000),
    ])
    .unwrap();
    assert_eq!(
        s3.segments(),
        &[seg(0, 0, 1_000), seg(1_000_000, 1_000, 3_200), seg(4_200_000, 2_000, 1_000)]
    );
}

#[test]
fn new_rejects_every_rule_with_a_typed_error() {
    use ScheduleError::*;
    let cases: Vec<(Vec<SegmentParams>, ScheduleError)> = vec![
        (vec![], Empty),
        (
            vec![sp(1, 5, 2, 40)],
            FirstSegmentNotAtGenesis {
                start_blue_score: 1,
                start_epoch_id: 0,
            },
        ),
        (
            vec![sp(0, 3, 2, 40)],
            WidthNotAboveK {
                index: 0,
                epoch_width: 3,
                ghostdag_k: 2,
            },
        ),
        (
            vec![sp(0, 0, 0, 40)],
            WidthNotAboveK {
                index: 0,
                epoch_width: 0,
                ghostdag_k: 0,
            },
        ),
        (
            vec![sp(0, 5, u64::MAX, 40)],
            WidthNotAboveK {
                index: 0,
                epoch_width: 5,
                ghostdag_k: u64::MAX,
            },
        ),
        (
            vec![sp(0, 5, 2, 42)],
            WidthNotDividingFinality {
                index: 0,
                epoch_width: 5,
                finality_depth: 42,
            },
        ),
        (
            vec![sp(0, 5, 2, 0)],
            WidthNotDividingFinality {
                index: 0,
                epoch_width: 5,
                finality_depth: 0,
            },
        ),
        (
            vec![sp(0, 5, 2, 40), sp(0, 8, 2, 40)],
            NotIncreasing { index: 1 },
        ),
        (
            vec![sp(0, 5, 2, 40), sp(20, 8, 2, 40), sp(15, 5, 2, 40)],
            NotIncreasing { index: 2 },
        ),
        (vec![sp(0, 5, 2, 40), sp(22, 8, 2, 40)], Misaligned { index: 1 }),
        (
            vec![sp(0, 5, 2, 40), sp(20, 8, 7, 40)],
            WidthNotAboveK {
                index: 1,
                epoch_width: 8,
                ghostdag_k: 7,
            },
        ),
        (
            vec![sp(0, 5, 2, 40), sp(20, 8, 2, 44)],
            WidthNotDividingFinality {
                index: 1,
                epoch_width: 8,
                finality_depth: 44,
            },
        ),
        (
            vec![sp(0, 8, 6, 40), sp(24, 5, 2, 40)],
            NextWidthNotAboveK {
                index: 1,
                epoch_width: 5,
                prev_ghostdag_k: 6,
            },
        ),
        // k rises at the crossing (2 -> 6): the crossing block's selected parent may be 7 back,
        // past the whole last epoch of width 5, so its parent epoch is two behind.
        (
            vec![sp(0, 5, 2, 40), sp(20, 8, 6, 40)],
            PrevWidthNotAboveK {
                index: 1,
                prev_epoch_width: 5,
                ghostdag_k: 6,
            },
        ),
        // Computed: 10 -> 25 BPS with E = 100 x BPS fails divisibility of the 10 BPS finality
        // depth still in force at the start of the new segment (432,000 mod 2,500 = 2,000).
        (
            vec![sp(0, 1_000, 124, 432_000), sp(1_000_000, 2_500, 288, 432_000)],
            WidthNotDividingFinality {
                index: 1,
                epoch_width: 2_500,
                finality_depth: 432_000,
            },
        ),
        // Computed: 1 -> 10 BPS lag case. If the 10 BPS k (124) may apply before the width
        // switch, segment 0 must carry k = 124 and E_0 = 100 fails E_0 > k + 1.
        (
            vec![sp(0, 100, 124, 43_200), sp(100_000, 1_000, 124, 432_000)],
            WidthNotAboveK {
                index: 0,
                epoch_width: 100,
                ghostdag_k: 124,
            },
        ),
    ];
    for (params, want) in cases {
        assert_eq!(EpochSchedule::new(&params), Err(want), "{params:?}");
    }
}

#[test]
fn verifier_side_constructors_check_structure_only() {
    use ScheduleError::*;
    // k is unknown to a light client: a width that violates E > k + 1 for any k >= 0 still
    // passes structural checks as long as it is non-zero.
    assert!(EpochSchedule::from_segments(&[seg(0, 0, 1), seg(7, 7, 2)]).is_ok());
    let cases: Vec<(Vec<EpochSegment>, ScheduleError)> = vec![
        (vec![], Empty),
        (
            vec![seg(0, 1, 5)],
            FirstSegmentNotAtGenesis {
                start_blue_score: 0,
                start_epoch_id: 1,
            },
        ),
        (
            vec![seg(5, 0, 5)],
            FirstSegmentNotAtGenesis {
                start_blue_score: 5,
                start_epoch_id: 0,
            },
        ),
        (vec![seg(0, 0, 0)], ZeroWidth { index: 0 }),
        (vec![seg(0, 0, 5), seg(20, 4, 0)], ZeroWidth { index: 1 }),
        (vec![seg(0, 0, 5), seg(0, 0, 8)], NotIncreasing { index: 1 }),
        (vec![seg(0, 0, 5), seg(21, 4, 8)], Misaligned { index: 1 }),
        (
            vec![seg(0, 0, 5), seg(20, 3, 8)],
            StartEpochMismatch {
                index: 1,
                expected: 4,
                actual: 3,
            },
        ),
        (
            vec![seg(0, 0, 5), seg(20, 4, 8), seg(36, 7, 4)],
            StartEpochMismatch {
                index: 2,
                expected: 6,
                actual: 7,
            },
        ),
    ];
    for (segs, want) in cases {
        assert_eq!(EpochSchedule::from_segments(&segs), Err(want), "{segs:?}");
    }
    assert_eq!(EpochSchedule::from_flat_triples(&[]), Err(FlatLength(0)));
    assert_eq!(EpochSchedule::from_flat_triples(&[0, 0, 5, 20]), Err(FlatLength(4)));
    assert_eq!(
        EpochSchedule::from_flat_triples(&[0, 0, 5, 20, 5, 8]),
        Err(StartEpochMismatch {
            index: 1,
            expected: 4,
            actual: 5,
        })
    );
    // Errors convert into the verifier error type.
    assert_eq!(VerifyError::from(Empty), VerifyError::Schedule(Empty));
}

fn scalar_accepting<F: Fn(u64) -> bool>(widths: &[u64], ok: F) -> Vec<u64> {
    widths.iter().copied().filter(|w| ok(*w)).collect()
}

#[test]
fn schedule_vectors_verify_and_scalar_widths_behave_as_recorded() {
    let v: SchedVecs =
        serde_json::from_str(include_str!("../../../vectors/epmt_schedule_vectors.json")).unwrap();
    assert_eq!(v.spec_version, "2.4");
    let params: Vec<SegmentParams> = v
        .segment_params
        .iter()
        .map(|p| sp(p.start_blue_score, p.epoch_width, p.ghostdag_k, p.finality_depth))
        .collect();
    let schedule = EpochSchedule::new(&params).unwrap();
    let flat: Vec<u64> = v.schedule.iter().flatten().copied().collect();
    assert_eq!(EpochSchedule::from_flat_triples(&flat).unwrap(), schedule);
    let widths = &v.scalar_widths_checked;

    for blk in &v.blocks {
        assert_eq!(schedule.epoch_id(blk.blue_score), blk.expected_epoch_id);
        let raw = hex::decode(&blk.expected_epoch_opening).unwrap();
        let hdr = dec_32(&blk.expected_utxo_commitment);
        let base_bh = dec_32(&blk.expected_base_block_hash);
        let op =
            verify_opening_bytes_with_schedule(&raw, &hdr, blk.blue_score, &schedule, Some(&base_bh))
                .unwrap();
        assert_eq!(hex::encode(op.base_root), blk.expected_base_root);
        assert_eq!(op.base_count, blk.expected_base_count);
        assert_eq!(op.base_bytes, blk.expected_base_bytes);
        assert_eq!(op.base_blue_score, blk.expected_base_blue_score);
    }

    let mut cross_checked = 0;
    for h in &v.headers {
        let hdr = dec_32(&h.header_commitment);
        let hbs = h.header_blue_score;
        let base_bh = dec_32(&h.base_block_hash);
        assert_eq!(schedule.epoch_id(hbs), h.header_epoch_id);

        for bp in &h.base_proofs {
            let k = dec_key(&bp.key);
            let p = hex::decode(&bp.proof).unwrap();
            let out = verify_proof_with_schedule(&hdr, hbs, &schedule, &k, &p).unwrap();
            let want = match &bp.expected_entry {
                Some(e) => ProofOutcome::Member(hex::decode(e).unwrap()),
                None => ProofOutcome::Absent,
            };
            assert_eq!(out.outcome, want);
            assert_eq!(out.base_block_hash, base_bh);
            assert_eq!(out.base_blue_score, h.base_blue_score);
            assert_eq!(
                scalar_accepting(widths, |w| verify_proof(&hdr, hbs, w, &k, &p).is_ok()),
                bp.scalar_widths_accepting
            );
        }

        let keys: Vec<Key> = h.batch_keys.iter().map(|s| dec_key(s)).collect();
        let bp = hex::decode(&h.batch_proof).unwrap();
        let out = verify_batch_proof_with_schedule(&hdr, hbs, &schedule, &keys, &bp).unwrap();
        let want: Vec<ProofOutcome> = h
            .batch_expected_entries
            .iter()
            .map(|o| match o {
                Some(e) => ProofOutcome::Member(hex::decode(e).unwrap()),
                None => ProofOutcome::Absent,
            })
            .collect();
        assert_eq!(out.outcomes, want);
        assert_eq!(out.base_blue_score, h.base_blue_score);
        assert_eq!(
            scalar_accepting(widths, |w| verify_batch_proof(&hdr, hbs, w, &keys, &bp).is_ok()),
            h.batch_scalar_widths_accepting
        );

        for dp in &h.delta_proofs {
            let k = dec_key(&dp.key);
            let p = hex::decode(&dp.proof).unwrap();
            let out = verify_delta_event_proof_with_schedule(&hdr, hbs, &schedule, &k, &p).unwrap();
            let slot = if dp.slot == "delta_prev" {
                DeltaEpochSlot::DeltaPrev
            } else {
                DeltaEpochSlot::DeltaCurr
            };
            assert_eq!(out.epoch_slot, slot, "{}", dp.label);
            assert_eq!(out.block_hash, dec_32(&dp.block_hash));
            assert_eq!(out.block_blue_score, dp.block_blue_score);
            let want = match &dp.entry {
                Some(e) => DeltaEventOutcome::Added(hex::decode(e).unwrap()),
                None => DeltaEventOutcome::Removed,
            };
            assert_eq!(out.outcome, want);
            assert_eq!(
                scalar_accepting(widths, |w| verify_delta_event_proof(&hdr, hbs, w, &k, &p).is_ok()),
                dp.scalar_widths_accepting,
                "{}",
                dp.label
            );
            if slot == DeltaEpochSlot::DeltaPrev
                && schedule.epoch_width_at(dp.block_blue_score) != schedule.epoch_width_at(hbs)
            {
                // Block in a width-5 epoch under a width-8 header: only the schedule accepts.
                assert!(dp.scalar_widths_accepting.is_empty(), "{}", dp.label);
                cross_checked += 1;
            }
        }
    }
    assert!(cross_checked >= 1);
}
