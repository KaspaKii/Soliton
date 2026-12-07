#![no_main]
//! Light-client check of an opening carried by a block: only the carrier's blue score is known,
//! so the client tries every candidate parent blue score. For an honest opening exactly one
//! candidate must verify, in the true parent's epoch; after any one-byte change to the opening
//! or the commitment, or with a wrong expected base block hash, none may verify.
use kaspa_epmt::{EpochSchedule, SegmentParams};
use kaspa_epmt_verify::{
    carried_parent_blue_scores, carried_parent_blue_scores_with_schedule, compute_base_id_from_triple,
    compute_epoch_anchor, compute_header_commitment, pack_u48, verify_opening_bytes,
    verify_opening_bytes_with_schedule, MAX_U48,
};
use libfuzzer_sys::fuzz_target;

#[path = "common.rs"]
mod common;
use common::Input;

fn params(inp: &mut Input) -> Vec<SegmentParams> {
    let n = 1 + inp.u8() as usize % 4;
    let mut out: Vec<SegmentParams> = Vec::with_capacity(n);
    for _ in 0..n {
        let k = (inp.u8() % 64) as u64;
        let width = k + 2 + inp.u16() as u64 % 2048;
        let start = match out.last() {
            None => 0,
            Some(prev) => prev.start_blue_score + prev.epoch_width * (1 + inp.u8() as u64 % 16),
        };
        out.push(SegmentParams {
            start_blue_score: start,
            epoch_width: width,
            ghostdag_k: k,
            finality_depth: width * (1 + inp.u8() as u64 % 4),
        });
    }
    out
}

fuzz_target!(|data: &[u8]| {
    let mut inp = Input::new(data);
    let ps = params(&mut inp);
    let Ok(schedule) = EpochSchedule::new(&ps) else { return };
    let last_start = ps.last().map(|p| p.start_blue_score).unwrap_or(0);
    let parent = inp.u64() % ((last_start + 1) << 20);
    let carrier_k = |b: u64| ps.iter().rev().find(|p| p.start_blue_score <= b).map(|p| p.ghostdag_k).unwrap_or(0);
    let gap = inp.u8() as u64;
    let k_guess = carrier_k(parent + 1 + gap);
    let carrier = parent + 1 + gap % (k_guess + 1);
    let k = carrier_k(carrier);
    if carrier - parent > k + 1 {
        return;
    }

    let base_bs = parent - inp.u64() % (parent + 1);
    let base_count = 1 + inp.u64() % MAX_U48;
    let base_bytes = inp.u64() % (MAX_U48 + 1);
    let base_root: [u8; 48] = inp.array();
    let base_bh: [u8; 32] = inp.array();
    let dprev: [u8; 48] = inp.array();
    let dcurr: [u8; 48] = inp.array();
    let edit_at = inp.u8() as usize;
    let edit_val = inp.u8() | 1;
    let edit_kind = inp.u8() % 3;

    let mut opening = [0u8; 196];
    opening[0..48].copy_from_slice(&base_root);
    opening[48..54].copy_from_slice(&pack_u48(base_count).unwrap());
    opening[54..60].copy_from_slice(&pack_u48(base_bytes).unwrap());
    opening[60..92].copy_from_slice(&base_bh);
    opening[92..100].copy_from_slice(&base_bs.to_le_bytes());
    opening[100..148].copy_from_slice(&dprev);
    opening[148..196].copy_from_slice(&dcurr);
    let base_id = compute_base_id_from_triple(&base_root, base_count, base_bytes).unwrap();
    let anchor = compute_epoch_anchor(schedule.epoch_id(parent), &base_bh, base_bs, &base_id, &dprev);
    let commitment = compute_header_commitment(&anchor, &dcurr);

    let Ok((latest, earlier)) = carried_parent_blue_scores_with_schedule(carrier, k, &schedule) else {
        return;
    };
    let candidates: Vec<u64> = core::iter::once(latest).chain(earlier).collect();
    let verifies = |raw: &[u8], c: &[u8; 32], bh: Option<&[u8; 32]>| -> Vec<u64> {
        candidates
            .iter()
            .copied()
            .filter(|&p| verify_opening_bytes_with_schedule(raw, c, p, &schedule, bh).is_ok())
            .collect()
    };

    let ok = verifies(&opening, &commitment, Some(&base_bh));
    assert_eq!(ok.len(), 1, "honest carried opening: {} candidates verify", ok.len());
    assert_eq!(schedule.epoch_id(ok[0]), schedule.epoch_id(parent));
    let v = verify_opening_bytes_with_schedule(&opening, &commitment, ok[0], &schedule, None).unwrap();
    assert_eq!((v.base_count, v.base_bytes, v.base_blue_score), (base_count, base_bytes, base_bs));

    if ps.len() == 1 {
        let w = ps[0].epoch_width;
        let single = carried_parent_blue_scores(carrier, k, w).unwrap();
        assert_eq!(single, (latest, earlier));
        let n = candidates.iter().filter(|&&p| verify_opening_bytes(&opening, &commitment, p, w, None).is_ok()).count();
        assert_eq!(n, 1);
    }

    let mut bad_opening = opening;
    let mut bad_commitment = commitment;
    let mut bad_bh = base_bh;
    match edit_kind {
        0 => bad_opening[edit_at % 196] ^= edit_val,
        1 => bad_commitment[edit_at % 32] ^= edit_val,
        _ => bad_bh[edit_at % 32] ^= edit_val,
    }
    let bad = verifies(&bad_opening, &bad_commitment, Some(&bad_bh));
    assert!(bad.is_empty(), "edited carried opening verified at {bad:?}");
});
