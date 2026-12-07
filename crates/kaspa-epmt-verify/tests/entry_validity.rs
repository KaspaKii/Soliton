//! Section 4.2 entry validity on the proof paths: a proof whose returned entry is not a valid
//! entry (wrong version, reserved flag bits, truncated header or covenant_id) is rejected even
//! when it is consistent with the header commitment.

use kaspa_epmt_verify::{
    compute_base_id_from_triple, compute_epoch_anchor, compute_header_commitment,
    compute_leaf_hash, decode_entry, encode_entry, h48, hash_mmr_leaf, hash_mmr_root, make_key,
    validate_entry, verify_batch_proof, verify_delta_event_proof, verify_proof, DeltaEventOutcome,
    Hash32, Hash48, Key, ProofOutcome, VerifyError, TAG_DPAGE, TAG_DROOT,
};

const E: u64 = 10;
const PBS: u64 = 25;

fn valid_entry() -> Vec<u8> {
    encode_entry(5, 1, false, 0, None, &[0x51; 34])
}

fn invalid_entries() -> Vec<(&'static str, Vec<u8>)> {
    let mut bad_version = valid_entry();
    bad_version[0] = 0x02;
    let mut reserved = valid_entry();
    reserved[1] |= 0x80;
    let mut short_cov = encode_entry(5, 1, false, 0, None, &[0x51; 31]);
    short_cov[1] |= 0x02;
    vec![
        ("empty", vec![]),
        ("19-byte header", valid_entry()[..19].to_vec()),
        ("version 0x02", bad_version),
        ("reserved flag 0x80", reserved),
        ("covenant flag with 31 bytes after the header", short_cov),
        ("2 bytes", vec![0xff, 0xff]),
    ]
}

fn key() -> Key {
    make_key(&[0x11; 32], 3)
}

/// The 148-byte proof header and the commitment for a base tree with root triple `(h, c, b)`.
fn base_header(h: &Hash48, c: u64, b: u64) -> (Vec<u8>, Hash32) {
    let (bbh, bbs, prev_tail, curr_tail) = ([0x22u8; 32], 20u64, [0x33u8; 48], [0x44u8; 48]);
    let mut p = Vec::new();
    p.extend_from_slice(&c.to_le_bytes()[..6]);
    p.extend_from_slice(&b.to_le_bytes()[..6]);
    p.extend_from_slice(&bbh);
    p.extend_from_slice(&bbs.to_le_bytes());
    p.extend_from_slice(&prev_tail);
    p.extend_from_slice(&curr_tail);
    let base_id = compute_base_id_from_triple(h, c, b).unwrap();
    let anchor = compute_epoch_anchor(PBS / E, &bbh, bbs, &base_id, &prev_tail);
    (p, compute_header_commitment(&anchor, &curr_tail))
}

/// Single-key member proof for a base tree holding only `(key, entry)`.
fn single_member_proof(entry: &[u8]) -> (Vec<u8>, Hash32) {
    let lh = compute_leaf_hash(&key(), entry).unwrap();
    let (mut p, commit) = base_header(&lh, 1, entry.len() as u64);
    p.push(0x01);
    p.extend_from_slice(&(entry.len() as u32).to_le_bytes());
    p.extend_from_slice(entry);
    p.extend_from_slice(&0u16.to_le_bytes());
    (p, commit)
}

/// Batch proof for one key in a base tree holding only `(key, entry)`.
fn batch_member_proof(entry: &[u8]) -> (Vec<u8>, Hash32) {
    let lh = compute_leaf_hash(&key(), entry).unwrap();
    let (mut p, commit) = base_header(&lh, 1, entry.len() as u64);
    p.push(0x01);
    p.push(0x01);
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend_from_slice(&(entry.len() as u32).to_le_bytes());
    p.extend_from_slice(entry);
    (p, commit)
}

/// DeltaCurr addition proof: one block in the epoch whose diff adds only `(key, entry)`.
fn delta_added_proof(entry: &[u8]) -> (Vec<u8>, Hash32) {
    let anchor = [0x55u8; 48];
    let (bh, bbs) = ([0x66u8; 32], PBS - 1);
    let lh = compute_leaf_hash(&key(), entry).unwrap();
    let mut page = vec![0x01, 0x01, 0x01];
    page.extend_from_slice(&key());
    page.extend_from_slice(&(entry.len() as u32).to_le_bytes());
    page.extend_from_slice(&lh);
    let mut droot_pre = [0u8; 56];
    droot_pre[4..8].copy_from_slice(&1u32.to_le_bytes());
    droot_pre[8..].copy_from_slice(&h48(TAG_DPAGE, &page));
    let droot = h48(TAG_DROOT, &droot_pre);
    let mmr_root = hash_mmr_root(1, &[hash_mmr_leaf(0, &bh, bbs, &droot)]).unwrap();

    let mut p = vec![0x01];
    p.extend_from_slice(&anchor);
    p.extend_from_slice(&1u64.to_le_bytes());
    p.extend_from_slice(&0u64.to_le_bytes());
    p.extend_from_slice(&bh);
    p.extend_from_slice(&bbs.to_le_bytes());
    p.push(0x01);
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend_from_slice(&1u32.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    p.push(0);
    p.extend_from_slice(&(page.len() as u32).to_le_bytes());
    p.extend_from_slice(&page);
    p.extend_from_slice(entry);
    (p, compute_header_commitment(&anchor, &mmr_root))
}

#[test]
fn validate_entry_agrees_with_decode_entry() {
    assert_eq!(validate_entry(&valid_entry()), Ok(()));
    assert!(decode_entry(&valid_entry()).is_ok());
    let cov = encode_entry(5, 1, true, 0, Some(&[0x77; 32]), &[]);
    assert_eq!(validate_entry(&cov), Ok(()));
    for (name, e) in invalid_entries() {
        let err = validate_entry(&e).unwrap_err();
        assert!(matches!(err, VerifyError::InvalidEntry(_)), "{name}: {err:?}");
        assert_eq!(decode_entry(&e).unwrap_err(), err, "{name}");
    }
}

#[test]
fn verifiers_return_only_valid_entries() {
    let k = key();
    let good = valid_entry();

    let (p, c) = single_member_proof(&good);
    assert_eq!(verify_proof(&c, PBS, E, &k, &p).unwrap().outcome, ProofOutcome::Member(good.clone()));
    let (p, c) = batch_member_proof(&good);
    assert_eq!(
        verify_batch_proof(&c, PBS, E, &[k], &p).unwrap().outcomes,
        vec![ProofOutcome::Member(good.clone())]
    );
    let (p, c) = delta_added_proof(&good);
    assert_eq!(
        verify_delta_event_proof(&c, PBS, E, &k, &p).unwrap().outcome,
        DeltaEventOutcome::Added(good.clone())
    );

    for (name, e) in invalid_entries() {
        let expected = validate_entry(&e).unwrap_err();
        let (p, c) = single_member_proof(&e);
        assert_eq!(verify_proof(&c, PBS, E, &k, &p).unwrap_err(), expected, "single {name}");
        let (p, c) = batch_member_proof(&e);
        assert_eq!(verify_batch_proof(&c, PBS, E, &[k], &p).unwrap_err(), expected, "batch {name}");
        let (p, c) = delta_added_proof(&e);
        assert_eq!(
            verify_delta_event_proof(&c, PBS, E, &k, &p).unwrap_err(),
            expected,
            "delta {name}"
        );
    }
}
