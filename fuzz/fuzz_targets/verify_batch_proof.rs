#![no_main]
//! Batch proof verifier, in two modes chosen by the first byte.
//!
//! Raw (even): header fields, a key count up to one past `MAX_BATCH_KEYS`, keys taken from the
//! input and then generated from a seed, and the rest of the input as the proof.
//!
//! Honest (odd): a generated UTXO set (layouts include 288-level chains) and up to
//! `MAX_BATCH_KEYS` query keys, a real batch proof that must verify with the true outcomes, then
//! input-chosen byte edits to that proof. An edited proof may be rejected; if it is accepted it
//! must still give the true outcomes.
use kaspa_epmt::{
    generate_batch_proof, verify_batch_proof, verify_batch_proof_with_schedule, EpochSchedule, Key,
    ProofOutcome, DEFAULT_EPOCH_WIDTH, MAX_BATCH_KEYS,
};
use libfuzzer_sys::fuzz_target;

#[path = "common.rs"]
mod common;
use common::{flip_bit, gen_utxos, honest_state, Input, Rng};

fuzz_target!(|data: &[u8]| {
    let mut inp = Input::new(data);
    if inp.u8() % 2 == 0 {
        raw(&mut inp);
    } else {
        honest(&mut inp);
    }
});

fn raw(inp: &mut Input) {
    let hdr: [u8; 32] = inp.array();
    let bs = inp.u64();
    let ew = inp.u64();
    let n_keys = inp.u16() as usize % (MAX_BATCH_KEYS + 2);
    let n_from_input = (inp.u8() as usize).min(n_keys);
    let sort = inp.u8() % 4 != 0;
    let mut rng = Rng::new(inp.u64());
    let mut keys: Vec<Key> = Vec::with_capacity(n_keys);
    for _ in 0..n_from_input {
        keys.push(inp.array());
    }
    while keys.len() < n_keys {
        // Generated keys cluster around the input keys so proofs can share paths.
        let k = match keys.last() {
            Some(prev) if rng.below(2) == 0 => flip_bit(prev, rng.below(288) as usize),
            _ => rng.key(),
        };
        keys.push(k);
    }
    if sort {
        keys.sort_unstable();
        keys.dedup();
    }
    let proof = inp.rest();
    let a = verify_batch_proof(&hdr, bs, ew, &keys, proof);
    if let Ok(sch) = EpochSchedule::single(ew) {
        let b = verify_batch_proof_with_schedule(&hdr, bs, &sch, &keys, proof);
        assert_eq!(a.is_ok(), b.is_ok(), "single-width and schedule verifiers disagree");
    }
}

fn honest(inp: &mut Input) {
    // Sizes are scaled down by an input-chosen shift so most runs are small and fast, while
    // shift 0 reaches 2,048 coins and `MAX_BATCH_KEYS` keys.
    let shift = inp.u8() % 12;
    let n_utxos = (inp.u16() as usize % 2049) >> shift;
    let n_query = 1 + ((inp.u16() as usize % MAX_BATCH_KEYS) >> shift);
    let layout = inp.u8();
    let member_share = inp.u8();
    let mut rng = Rng::new(inp.u64());
    let block_hash: [u8; 32] = inp.array();
    let blue_score = inp.u64() % (1 << 40);

    let utxos = gen_utxos(&mut rng, n_utxos, layout);
    let members: Vec<&Key> = utxos.keys().collect();
    let mut keys: Vec<Key> = Vec::with_capacity(n_query);
    for _ in 0..n_query {
        let k = if !members.is_empty() && (rng.below(256) as u8) < member_share {
            *members[rng.below(members.len() as u64) as usize]
        } else if !members.is_empty() && rng.below(2) == 0 {
            // Absent, but sharing a long prefix with a member.
            let m = members[rng.below(members.len() as u64) as usize];
            flip_bit(m, 160 + rng.below(128) as usize)
        } else {
            rng.key()
        };
        keys.push(k);
    }
    keys.sort_unstable();
    keys.dedup();

    let state = honest_state(&utxos, block_hash, blue_score);
    let hdr = state.utxo_commitment;
    let proof = generate_batch_proof(&state, &keys, &utxos).expect("honest batch proof");
    let want: Vec<ProofOutcome> = keys
        .iter()
        .map(|k| match utxos.get(k) {
            Some(e) => ProofOutcome::Member(e.clone()),
            None => ProofOutcome::Absent,
        })
        .collect();
    let got = verify_batch_proof(&hdr, blue_score, DEFAULT_EPOCH_WIDTH, &keys, &proof)
        .expect("honest batch proof must verify");
    assert!(got.outcomes == want, "honest batch proof gave wrong outcomes");

    // Edits: (op, position, value) triples.
    let mut edited = proof.clone();
    let mut n_edits = 0;
    while inp.remaining() >= 4 && n_edits < 16 {
        let op = inp.u8();
        let pos = inp.u16() as usize;
        let val = inp.u8();
        if edited.is_empty() {
            break;
        }
        let at = pos % edited.len();
        match op % 5 {
            0 => edited[at] ^= val | 1,
            1 => edited[at] = val,
            2 => {
                edited.remove(at);
            }
            3 => edited.insert(at, val),
            _ => edited.truncate(at),
        }
        n_edits += 1;
    }
    if n_edits == 0 {
        return;
    }
    if let Ok(v) = verify_batch_proof(&hdr, blue_score, DEFAULT_EPOCH_WIDTH, &keys, &edited) {
        assert!(v.outcomes == want, "edited batch proof accepted with wrong outcomes");
        assert_eq!(v.base_block_hash, block_hash);
    }
}
