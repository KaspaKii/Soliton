//! Exhaustive adversarial checks on Spec v2.4 verifiers (all 11 proof forms: 5 base + 2 batch + 4 Merkleized MMR delta):
//!   1. Base-snapshot verifier: every single-bit flip, truncation, trailing byte, cross-epoch replay,
//!      and key substitution across all 5 proof forms (88 B inline & 89 B hashed member/absence + empty).
//!   2. Sub-epoch MMR delta verifier: every single-bit flip, truncation, trailing byte, cross-epoch
//!      replay, and key substitution across all 4 DeltaEventProof forms (DeltaCurr/DeltaPrev x Removal/Addition).
use kaspa_epmt::{
    verify_batch_proof, verify_batch_proof_with_schedule, verify_delta_event_proof,
    verify_delta_event_proof_with_schedule, verify_proof, verify_proof_with_schedule,
    DeltaEpochSlot, DeltaEventOutcome, EpochSchedule, Key, ProofOutcome, VerifiedBatchProof,
    VerifiedDeltaEvent, VerifiedProof,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct V {
    epoch_width: u64,
    empty_block_hash: String,
    empty_commitment: String,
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

fn key(s: &str) -> Key {
    let mut k = [0u8; 36];
    k.copy_from_slice(&hex::decode(s).unwrap());
    k
}

fn h32(s: &str) -> [u8; 32] {
    let mut k = [0u8; 32];
    k.copy_from_slice(&hex::decode(s).unwrap());
    k
}

#[test]
fn verifier_resists_tampering_on_base_and_mmr_delta_proofs() {
    let v: V = serde_json::from_str(include_str!("../../../vectors/epmt_vectors.json")).unwrap();
    let hdr = h32(&v.proof_header_commitment);
    let ehdr = h32(&v.empty_commitment);
    let base_bh = h32(&v.proof_base_block_hash);
    let empty_bh = h32(&v.empty_block_hash);

    let mik = key(&v.member_inline_key);
    let mie = hex::decode(&v.member_inline_entry).unwrap();
    let mip = hex::decode(&v.member_inline_proof).unwrap();

    let mhk = key(&v.member_hashed_key);
    let mhe = hex::decode(&v.member_hashed_entry).unwrap();
    let mhp = hex::decode(&v.member_hashed_proof).unwrap();

    let aik = key(&v.absent_inline_key);
    let aip = hex::decode(&v.absent_inline_proof).unwrap();

    let ahk = key(&v.absent_hashed_key);
    let ahp = hex::decode(&v.absent_hashed_proof).unwrap();

    let ep = hex::decode(&v.empty_proof).unwrap();

    let base_cases: Vec<(&str, [u8; 32], u64, Key, &[u8], VerifiedProof)> = vec![
        (
            "member_inline_88B",
            hdr,
            v.proof_header_blue_score,
            mik,
            &mip,
            VerifiedProof {
                outcome: ProofOutcome::Member(mie),
                base_block_hash: base_bh,
                base_blue_score: v.proof_base_blue_score,
            },
        ),
        (
            "member_hashed_89B",
            hdr,
            v.proof_header_blue_score,
            mhk,
            &mhp,
            VerifiedProof {
                outcome: ProofOutcome::Member(mhe),
                base_block_hash: base_bh,
                base_blue_score: v.proof_base_blue_score,
            },
        ),
        (
            "absent_inline_neighbor_88B",
            hdr,
            v.proof_header_blue_score,
            aik,
            &aip,
            VerifiedProof {
                outcome: ProofOutcome::Absent,
                base_block_hash: base_bh,
                base_blue_score: v.proof_base_blue_score,
            },
        ),
        (
            "absent_hashed_neighbor_89B",
            hdr,
            v.proof_header_blue_score,
            ahk,
            &ahp,
            VerifiedProof {
                outcome: ProofOutcome::Absent,
                base_block_hash: base_bh,
                base_blue_score: v.proof_base_blue_score,
            },
        ),
        (
            "empty",
            ehdr,
            0,
            aik,
            &ep,
            VerifiedProof {
                outcome: ProofOutcome::Absent,
                base_block_hash: empty_bh,
                base_blue_score: 0,
            },
        ),
    ];

    let mut accepted_mutants = Vec::new();
    let mut checked = 0usize;

    for (name, h, bs, k, proof, want) in &base_cases {
        assert_eq!(
            &verify_proof(h, *bs, v.epoch_width, k, proof).unwrap(),
            want,
            "{name} baseline"
        );
        for i in 0..proof.len() {
            for bit in 0..8 {
                let mut p = proof.to_vec();
                p[i] ^= 1 << bit;
                checked += 1;
                if let Ok(out) = verify_proof(h, *bs, v.epoch_width, k, &p) {
                    accepted_mutants.push(format!("{name}: byte {i} bit {bit} -> {out:?}"));
                }
            }
        }
        for n in 0..proof.len() {
            checked += 1;
            assert!(verify_proof(h, *bs, v.epoch_width, k, &proof[..n]).is_err());
        }
        let mut with_tail = proof.to_vec();
        with_tail.push(0x00);
        checked += 1;
        assert!(verify_proof(h, *bs, v.epoch_width, k, &with_tail).is_err());
        assert!(verify_proof(h, *bs + v.epoch_width, v.epoch_width, k, proof).is_err());
    }

    assert!(verify_proof(&hdr, v.proof_header_blue_score, v.epoch_width, &mik, &aip).is_err());
    assert!(verify_proof(&hdr, v.proof_header_blue_score, v.epoch_width, &mhk, &ahp).is_err());
    assert!(verify_proof(&hdr, v.proof_header_blue_score, v.epoch_width, &aik, &mip).is_err());
    assert!(verify_proof(&hdr, v.proof_header_blue_score, v.epoch_width, &ahk, &mhp).is_err());

    // Exhaustive tampering on Spec v2.4 Multi-Key BatchProofs (non-empty + empty)!
    let b_keys: Vec<Key> = v.batch_keys.iter().map(|s| key(s)).collect();
    let b_expected: Vec<ProofOutcome> = v
        .batch_expected_entries
        .iter()
        .map(|opt| match opt {
            Some(h) => ProofOutcome::Member(hex::decode(h).unwrap()),
            None => ProofOutcome::Absent,
        })
        .collect();
    let b_proof = hex::decode(&v.batch_proof).unwrap();
    let eb_keys = vec![aik, ahk];
    let eb_proof = hex::decode(&v.empty_batch_proof).unwrap();

    let batch_cases: Vec<(&str, [u8; 32], u64, &[Key], &[u8], VerifiedBatchProof)> = vec![
        (
            "batch_8_keys",
            hdr,
            v.proof_header_blue_score,
            &b_keys,
            &b_proof,
            VerifiedBatchProof {
                outcomes: b_expected,
                base_block_hash: base_bh,
                base_blue_score: v.proof_base_blue_score,
            },
        ),
        (
            "batch_empty",
            ehdr,
            0,
            &eb_keys,
            &eb_proof,
            VerifiedBatchProof {
                outcomes: vec![ProofOutcome::Absent, ProofOutcome::Absent],
                base_block_hash: empty_bh,
                base_blue_score: 0,
            },
        ),
    ];

    for (name, h, bs, ks, proof, want) in &batch_cases {
        assert_eq!(
            &verify_batch_proof(h, *bs, v.epoch_width, ks, proof).unwrap(),
            want,
            "{name} baseline"
        );
        for i in 0..proof.len() {
            for bit in 0..8 {
                let mut p = proof.to_vec();
                p[i] ^= 1 << bit;
                checked += 1;
                if let Ok(out) = verify_batch_proof(h, *bs, v.epoch_width, ks, &p) {
                    accepted_mutants.push(format!("{name}: byte {i} bit {bit} -> {out:?}"));
                }
            }
        }
        for n in 0..proof.len() {
            checked += 1;
            assert!(verify_batch_proof(h, *bs, v.epoch_width, ks, &proof[..n]).is_err());
        }
        let mut with_tail = proof.to_vec();
        with_tail.push(0x00);
        checked += 1;
        assert!(verify_batch_proof(h, *bs, v.epoch_width, ks, &with_tail).is_err());
        assert!(verify_batch_proof(h, *bs + v.epoch_width, v.epoch_width, ks, proof).is_err());
        // Subset omission fails on non-empty trie; empty-tree 0x00 proof legitimately proves any subset absent
        if *name == "batch_empty" {
            let sub_ok = verify_batch_proof(h, *bs, v.epoch_width, &ks[..1], proof).unwrap();
            assert_eq!(sub_ok.outcomes, vec![ProofOutcome::Absent]);
        } else {
            assert!(verify_batch_proof(h, *bs, v.epoch_width, &ks[..1], proof).is_err());
        }
    }

    // Exhaustive tampering on ALL 4 Merkleized sub-epoch MMR DeltaEventProofs!
    let dcr_k = key(&v.delta_curr_rem_key);
    let dcr_p = hex::decode(&v.delta_curr_rem_proof).unwrap();
    let dca_k = key(&v.delta_curr_add_key);
    let dca_e = hex::decode(&v.delta_curr_add_entry).unwrap();
    let dca_p = hex::decode(&v.delta_curr_add_proof).unwrap();
    let dpr_k = key(&v.delta_prev_rem_key);
    let dpr_p = hex::decode(&v.delta_prev_rem_proof).unwrap();
    let dpa_k = key(&v.delta_prev_add_key);
    let dpa_e = hex::decode(&v.delta_prev_add_entry).unwrap();
    let dpa_p = hex::decode(&v.delta_prev_add_proof).unwrap();

    let delta_cases: Vec<(&str, Key, &[u8], VerifiedDeltaEvent)> = vec![
        (
            "delta_curr_rem",
            dcr_k,
            &dcr_p,
            VerifiedDeltaEvent {
                epoch_slot: DeltaEpochSlot::DeltaCurr,
                outcome: DeltaEventOutcome::Removed,
                block_hash: h32(&v.delta_curr_rem_block_hash),
                block_blue_score: v.delta_curr_rem_blue_score,
            },
        ),
        (
            "delta_curr_add",
            dca_k,
            &dca_p,
            VerifiedDeltaEvent {
                epoch_slot: DeltaEpochSlot::DeltaCurr,
                outcome: DeltaEventOutcome::Added(dca_e),
                block_hash: h32(&v.delta_curr_add_block_hash),
                block_blue_score: v.delta_curr_add_blue_score,
            },
        ),
        (
            "delta_prev_rem",
            dpr_k,
            &dpr_p,
            VerifiedDeltaEvent {
                epoch_slot: DeltaEpochSlot::DeltaPrev,
                outcome: DeltaEventOutcome::Removed,
                block_hash: h32(&v.delta_prev_rem_block_hash),
                block_blue_score: v.delta_prev_rem_blue_score,
            },
        ),
        (
            "delta_prev_add",
            dpa_k,
            &dpa_p,
            VerifiedDeltaEvent {
                epoch_slot: DeltaEpochSlot::DeltaPrev,
                outcome: DeltaEventOutcome::Added(dpa_e),
                block_hash: h32(&v.delta_prev_add_block_hash),
                block_blue_score: v.delta_prev_add_blue_score,
            },
        ),
    ];

    for (name, k, proof, want) in &delta_cases {
        assert_eq!(
            &verify_delta_event_proof(&hdr, v.proof_header_blue_score, v.epoch_width, k, proof)
                .unwrap(),
            want,
            "{name} baseline"
        );
        for i in 0..proof.len() {
            for bit in 0..8 {
                let mut p = proof.to_vec();
                p[i] ^= 1 << bit;
                checked += 1;
                if let Ok(out) = verify_delta_event_proof(
                    &hdr,
                    v.proof_header_blue_score,
                    v.epoch_width,
                    k,
                    &p,
                ) {
                    accepted_mutants.push(format!("{name}: byte {i} bit {bit} -> {out:?}"));
                }
            }
        }
        for n in 0..proof.len() {
            checked += 1;
            assert!(
                verify_delta_event_proof(
                    &hdr,
                    v.proof_header_blue_score,
                    v.epoch_width,
                    k,
                    &proof[..n]
                )
                .is_err()
            );
        }
        let mut with_tail = proof.to_vec();
        with_tail.push(0x00);
        checked += 1;
        assert!(
            verify_delta_event_proof(
                &hdr,
                v.proof_header_blue_score,
                v.epoch_width,
                k,
                &with_tail
            )
            .is_err()
        );
        // Cross-epoch replay & key substitution must fail
        assert!(
            verify_delta_event_proof(
                &hdr,
                v.proof_header_blue_score + v.epoch_width,
                v.epoch_width,
                k,
                proof
            )
            .is_err()
        );
        assert!(
            verify_delta_event_proof(&hdr, v.proof_header_blue_score, v.epoch_width, &aik, proof)
                .is_err()
        );
    }

    eprintln!(
        "v2.4 adversarial verifiers checked {checked} mutants (base + batch + Merkleized MMR delta), accepted {}",
        accepted_mutants.len()
    );
    assert!(
        accepted_mutants.is_empty(),
        "accepted mutants:\n{}",
        accepted_mutants.join("\n")
    );
}

#[derive(Deserialize)]
struct SchedProofV {
    key: String,
    proof: String,
}

#[derive(Deserialize)]
struct SchedHeaderV {
    header_blue_score: u64,
    header_commitment: String,
    base_proofs: Vec<SchedProofV>,
    batch_keys: Vec<String>,
    batch_proof: String,
    delta_proofs: Vec<SchedProofV>,
}

#[derive(Deserialize)]
struct SchedV {
    schedule: Vec<[u64; 3]>,
    headers: Vec<SchedHeaderV>,
}

/// Schedule-aware verifiers on the two-segment vectors: every single-bit flip, truncation and
/// trailing byte is rejected, and so is the header blue score shifted by one epoch either way
/// (the shift uses the width in force at the header, so 26 - 8 = 18 lands back in the width-5
/// segment and 19 + 5 = 24 lands in the width-8 segment).
#[test]
fn schedule_verifiers_reject_tampering_and_header_score_shifted_by_one_epoch() {
    let v: SchedV =
        serde_json::from_str(include_str!("../../../vectors/epmt_schedule_vectors.json")).unwrap();
    let flat: Vec<u64> = v.schedule.iter().flatten().copied().collect();
    let sch = EpochSchedule::from_flat_triples(&flat).unwrap();

    let mut accepted_mutants = Vec::new();
    let mut checked = 0usize;
    for h in &v.headers {
        let hdr = h32(&h.header_commitment);
        let hbs = h.header_blue_score;
        let w = sch.epoch_width_at(hbs);
        let shifted = [hbs + w, hbs - w];
        for s in shifted {
            assert_eq!(sch.epoch_id(s).abs_diff(sch.epoch_id(hbs)), 1);
        }

        // (label, verify(header_bs, proof) -> accepted)
        type Check<'a> = Box<dyn Fn(u64, &[u8]) -> bool + 'a>;
        let mut cases: Vec<(String, Vec<u8>, Check)> = Vec::new();
        for (i, bp) in h.base_proofs.iter().enumerate() {
            let k = key(&bp.key);
            let sch = &sch;
            cases.push((
                format!("h{hbs} base {i}"),
                hex::decode(&bp.proof).unwrap(),
                Box::new(move |bs, p| verify_proof_with_schedule(&hdr, bs, sch, &k, p).is_ok()),
            ));
        }
        let keys: Vec<Key> = h.batch_keys.iter().map(|s| key(s)).collect();
        {
            let sch = &sch;
            let keys = keys.clone();
            cases.push((
                format!("h{hbs} batch"),
                hex::decode(&h.batch_proof).unwrap(),
                Box::new(move |bs, p| {
                    verify_batch_proof_with_schedule(&hdr, bs, sch, &keys, p).is_ok()
                }),
            ));
        }
        for (i, dp) in h.delta_proofs.iter().enumerate() {
            let k = key(&dp.key);
            let sch = &sch;
            cases.push((
                format!("h{hbs} delta {i}"),
                hex::decode(&dp.proof).unwrap(),
                Box::new(move |bs, p| {
                    verify_delta_event_proof_with_schedule(&hdr, bs, sch, &k, p).is_ok()
                }),
            ));
        }

        for (name, proof, ok) in &cases {
            assert!(ok(hbs, proof), "{name} baseline");
            for i in 0..proof.len() {
                for bit in 0..8 {
                    let mut p = proof.clone();
                    p[i] ^= 1 << bit;
                    checked += 1;
                    if ok(hbs, &p) {
                        accepted_mutants.push(format!("{name}: byte {i} bit {bit}"));
                    }
                }
            }
            for n in 0..proof.len() {
                checked += 1;
                assert!(!ok(hbs, &proof[..n]), "{name} truncated to {n}");
            }
            let mut with_tail = proof.clone();
            with_tail.push(0x00);
            checked += 1;
            assert!(!ok(hbs, &with_tail), "{name} trailing byte");
            for s in shifted {
                checked += 1;
                assert!(!ok(s, proof), "{name} header score {hbs} shifted to {s}");
            }
        }
    }
    eprintln!(
        "schedule verifiers checked {checked} mutants, accepted {}",
        accepted_mutants.len()
    );
    assert!(
        accepted_mutants.is_empty(),
        "accepted mutants:\n{}",
        accepted_mutants.join("\n")
    );
}
