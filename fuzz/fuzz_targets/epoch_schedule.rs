#![no_main]
//! `EpochSchedule` constructors and lookups, and the light-client candidate functions, on
//! input-chosen segment lists. Valid schedules must round-trip through the verifier-side
//! constructors and satisfy the lookup invariants at every probed blue score.
use kaspa_epmt::{EpochSchedule, SegmentParams};
use kaspa_epmt_verify::{carried_parent_blue_scores, carried_parent_blue_scores_with_schedule};
use libfuzzer_sys::fuzz_target;

#[path = "common.rs"]
mod common;
use common::Input;

/// A u64 that is usually small or near a power of two, sometimes raw.
fn value(inp: &mut Input) -> u64 {
    match inp.u8() % 4 {
        0 => inp.u8() as u64,
        1 => inp.u16() as u64,
        2 => (1u64 << (inp.u8() % 64)).wrapping_add(inp.u8() as u64).wrapping_sub(128),
        _ => inp.u64(),
    }
}

/// Segment lists that are often valid: aligned starts, widths above k + 1 that divide finality.
pub fn segment_params(inp: &mut Input) -> Vec<SegmentParams> {
    let n = inp.u8() as usize % 9;
    let mut out: Vec<SegmentParams> = Vec::with_capacity(n);
    for _ in 0..n {
        let raw = inp.u8();
        let p = if raw % 8 == 0 {
            SegmentParams {
                start_blue_score: value(inp),
                epoch_width: value(inp),
                ghostdag_k: value(inp),
                finality_depth: value(inp),
            }
        } else {
            let k = (inp.u8() % 32) as u64;
            let width = k + 2 + inp.u16() as u64 % 4096;
            let finality = width.saturating_mul(1 + inp.u8() as u64 % 8);
            let start = match out.last() {
                None => 0,
                Some(prev) => prev
                    .start_blue_score
                    .saturating_add(prev.epoch_width.saturating_mul(1 + inp.u16() as u64)),
            };
            SegmentParams { start_blue_score: start, epoch_width: width, ghostdag_k: k, finality_depth: finality }
        };
        out.push(p);
    }
    out
}

fn check_lookups(s: &EpochSchedule, b: u64) {
    let e = s.epoch_id(b);
    let st = s.epoch_start_blue_score(b);
    let w = s.epoch_width_at(b);
    assert!(e <= b, "epoch id above blue score");
    assert!(st <= b && b - st < w, "epoch start out of range");
    assert_eq!(s.epoch_id(st), e, "epoch start in another epoch");
    if st > 0 {
        assert_eq!(s.epoch_id(st - 1) + 1, e, "epochs not contiguous");
    } else {
        assert_eq!(e, 0);
    }
    if b < u64::MAX {
        let next = s.epoch_id(b + 1);
        assert!(next == e || next == e + 1, "epoch id jumps");
    }
}

fn check_candidates(s: &EpochSchedule, b: u64, k: u64) {
    let res = carried_parent_blue_scores_with_schedule(b, k, s);
    if b == 0 {
        assert!(res.is_err());
        return;
    }
    let latest = b - 1;
    let lowest = b.saturating_sub(k.saturating_add(1));
    match res {
        Ok((l, None)) => {
            assert_eq!(l, latest);
            assert_eq!(s.epoch_id(lowest), s.epoch_id(latest));
        }
        Ok((l, Some(earlier))) => {
            assert_eq!(l, latest);
            assert_eq!(earlier + 1, s.epoch_start_blue_score(latest));
            assert_eq!(s.epoch_id(earlier) + 1, s.epoch_id(latest));
            assert_eq!(s.epoch_id(lowest), s.epoch_id(earlier));
        }
        Err(_) => assert!(s.epoch_id(lowest) + 1 < s.epoch_id(latest), "rejected a range of at most two epochs"),
    }
}

fuzz_target!(|data: &[u8]| {
    let mut inp = Input::new(data);
    let params = segment_params(&mut inp);
    let mut probes: Vec<u64> = vec![0, 1, u64::MAX, u64::MAX - 1];
    let ks = [inp.u8() as u64, value(&mut inp), 0, 124];
    while inp.remaining() >= 1 && probes.len() < 64 {
        probes.push(value(&mut inp));
    }

    let schedule = match EpochSchedule::new(&params) {
        Ok(s) => s,
        Err(_) => {
            // Rejected lists still exercise the verifier-side constructors.
            let flat: Vec<u64> = params
                .iter()
                .flat_map(|p| [p.start_blue_score, p.ghostdag_k, p.epoch_width])
                .collect();
            match EpochSchedule::from_flat_triples(&flat) {
                Ok(s) => s,
                Err(_) => return,
            }
        }
    };

    for p in &params {
        if schedule.segments().iter().any(|s| s.start_blue_score == p.start_blue_score) {
            for d in [0u64, 1] {
                probes.push(p.start_blue_score.saturating_sub(d));
                probes.push(p.start_blue_score.saturating_add(d));
            }
        }
    }

    let segs = schedule.segments().to_vec();
    assert_eq!(EpochSchedule::from_segments(&segs).as_ref(), Ok(&schedule));
    let flat: Vec<u64> = segs.iter().flat_map(|s| [s.start_blue_score, s.start_epoch_id, s.epoch_width]).collect();
    assert_eq!(EpochSchedule::from_flat_triples(&flat).as_ref(), Ok(&schedule));

    let single_width = if segs.len() == 1 { Some(segs[0].epoch_width) } else { None };
    for &b in &probes {
        check_lookups(&schedule, b);
        for &k in &ks {
            check_candidates(&schedule, b, k);
            if let Some(w) = single_width {
                assert_eq!(
                    carried_parent_blue_scores(b, k, w).ok(),
                    carried_parent_blue_scores_with_schedule(b, k, &schedule).ok(),
                    "single-width and schedule candidates differ"
                );
                assert_eq!(schedule.epoch_id(b), b / w);
            }
        }
    }
});
