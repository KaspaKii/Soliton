//! Snapshot sync: server response caps, the final canonical-root check and per-peer budgets.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use kaspa_epmt::snapshot::{MAX_RECORDS_PER_RESPONSE, MAX_RECORD_BYTES_PER_RESPONSE};
use kaspa_epmt::*;
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};

fn random_set(n: usize, script_len: usize, seed: u64) -> BTreeMap<Key, Vec<u8>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut utxos = BTreeMap::new();
    while utxos.len() < n {
        let txid: [u8; 32] = rng.gen();
        let mut script = vec![0u8; script_len];
        rng.fill_bytes(&mut script);
        utxos.insert(
            make_key(&txid, rng.gen_range(0..3)),
            encode_entry(rng.gen_range(1..1_000_000), 10, false, 0, None, &script),
        );
    }
    utxos
}

const BH: [u8; 32] = [0x5au8; 32];

fn state_of(utxos: &BTreeMap<Key, Vec<u8>>) -> EpmtState {
    EpmtState::from_genesis(utxos, BH, 1_000, 1_000, 124, 432_000, None).unwrap()
}

#[test]
fn honest_peer_refuses_records_above_the_response_caps() {
    // Count cap: the root of 5,000 small coins is refused, a leaf is served.
    let utxos = random_set(5_000, 34, 1);
    let state = state_of(&utxos);
    let peer = HonestSnapshotPeer::new(&state, utxos.clone()).unwrap();
    let (root, count, _) = state.base_triple();
    assert!(count > MAX_RECORDS_PER_RESPONSE);
    assert!(matches!(
        peer.get_records(&root),
        Err(EpmtError::Snapshot(_))
    ));
    let (k, e) = utxos.iter().next().unwrap();
    let leaf = make_leaf(*k, e, None, Phase::Unmetered).unwrap();
    assert_eq!(
        peer.get_records(&leaf.hash()).unwrap(),
        vec![(*k, e.clone())]
    );

    // Byte cap: 20 coins of 60 KB exceed 1 MiB together; each single coin is still served.
    let big = random_set(20, 60_000, 2);
    let state = state_of(&big);
    let peer = HonestSnapshotPeer::new(&state, big.clone()).unwrap();
    let (root, count, bytes) = state.base_triple();
    assert!(count <= MAX_RECORDS_PER_RESPONSE && bytes > MAX_RECORD_BYTES_PER_RESPONSE);
    assert!(peer.get_records(&root).is_err());
    let (k, e) = big.iter().next().unwrap();
    let leaf = make_leaf(*k, e, None, Phase::Unmetered).unwrap();
    assert_eq!(peer.get_records(&leaf.hash()).unwrap().len(), 1);

    // The driver clamps its caps to what servers serve, so honest sync still completes with any
    // requested cap, and with oversized single coins.
    for (set, cc, bc) in [
        (&utxos, u64::MAX, u64::MAX),
        (&utxos, 64, 65_536),
        (&big, 64, u64::MAX),
    ] {
        let state = state_of(set);
        let peer = HonestSnapshotPeer::new(&state, set.clone()).unwrap();
        let stats = snapshot_sync(
            &state.utxo_commitment,
            1_000,
            1_000,
            &[&peer],
            cc,
            bc,
            4,
            &BH,
        )
        .unwrap();
        assert_eq!(&stats.recovered, set);
    }
}

/// Serves a fixed two-leaf tree whose root splits at bit 0 although both keys have bit 0 = 0.
struct ForgedPeer {
    opening: [u8; 196],
    root: std::sync::Arc<TreeNode>,
    leaves: Vec<(std::sync::Arc<TreeNode>, Key, Vec<u8>)>,
}

impl SnapshotPeer for ForgedPeer {
    fn get_opening(&self) -> Result<[u8; 196]> {
        Ok(self.opening)
    }
    fn expand(&self, h: &Hash48, _: usize, _: u64, _: u64) -> Result<Vec<ExpansionEdge>> {
        if *h != self.root.hash() {
            return Err(EpmtError::Snapshot("no node"));
        }
        let (l, r) = (&self.leaves[0].0, &self.leaves[1].0);
        Ok(vec![ExpansionEdge {
            parent_hash: *h,
            d: 0,
            c_left: 1,
            b_left: l.nbytes(),
            h_left: l.hash(),
            c_right: 1,
            b_right: r.nbytes(),
            h_right: r.hash(),
        }])
    }
    fn get_records(&self, h: &Hash48) -> Result<Vec<(Key, Vec<u8>)>> {
        self.leaves
            .iter()
            .find(|(n, _, _)| n.hash() == *h)
            .map(|(_, k, e)| vec![(*k, e.clone())])
            .ok_or(EpmtError::Snapshot("no node"))
    }
}

fn forged_noncanonical_peer() -> (ForgedPeer, Hash32) {
    let mut leaves = Vec::new();
    for first in [0x10u8, 0x20] {
        let mut txid = [0u8; 32];
        txid[0] = first;
        let k = make_key(&txid, 0);
        let e = encode_entry(5, 1, false, 0, None, &[0x51]);
        leaves.push((make_leaf(k, &e, None, Phase::Unmetered).unwrap(), k, e));
    }
    let root = make_node(
        0,
        leaves[0].0.clone(),
        leaves[1].0.clone(),
        None,
        Phase::Unmetered,
    )
    .unwrap();
    let (h, c, b) = (root.hash(), root.count(), root.nbytes());
    let base_bs = 1_000u64;
    let (dprev, dcurr) = (d_empty(), d_empty());
    let base_id = compute_base_id_from_triple(&h, c, b, None, Phase::Unmetered).unwrap();
    let anchor = compute_epoch_anchor(1, &BH, base_bs, &base_id, &dprev, None, Phase::Unmetered);
    let commit = compute_header_commitment(&anchor, &dcurr, None, Phase::Unmetered);
    let mut opening = [0u8; 196];
    opening[0..48].copy_from_slice(&h);
    opening[48..54].copy_from_slice(&c.to_le_bytes()[..6]);
    opening[54..60].copy_from_slice(&b.to_le_bytes()[..6]);
    opening[60..92].copy_from_slice(&BH);
    opening[92..100].copy_from_slice(&base_bs.to_le_bytes());
    opening[100..148].copy_from_slice(&dprev);
    opening[148..196].copy_from_slice(&dcurr);
    (
        ForgedPeer {
            opening,
            root,
            leaves,
        },
        commit,
    )
}

#[test]
fn snapshot_sync_rejects_a_noncanonical_tree_under_a_forged_commitment() {
    let (peer, commit) = forged_noncanonical_peer();
    let bounded = snapshot_sync_bounded(
        &commit,
        1_000,
        1_000,
        &[&peer],
        1,
        1 << 20,
        4,
        Some(&BH),
        SnapshotBudget::default(),
    );
    assert!(bounded.is_err(), "non-canonical tree accepted");
    assert!(snapshot_sync(&commit, 1_000, 1_000, &[&peer], 1, 1 << 20, 4, &BH).is_err());
    let hybrid = snapshot_sync_to_hybrid(
        &commit,
        1_000,
        1_000,
        &[&peer],
        1,
        1 << 20,
        4,
        Some(&BH),
        SnapshotBudget::default(),
        4,
        MemSubtreeStore::new(),
        |_, _| Ok(()),
    );
    assert!(hybrid.is_err());
}

#[test]
fn snapshot_sync_requires_the_expected_base_block() {
    let utxos = random_set(300, 34, 3);
    let state = state_of(&utxos);
    let peer = HonestSnapshotPeer::new(&state, utxos.clone()).unwrap();
    let wrong = [0xeeu8; 32];
    assert!(snapshot_sync(
        &state.utxo_commitment,
        1_000,
        1_000,
        &[&peer],
        64,
        65_536,
        4,
        &wrong
    )
    .is_err());
    let ok = snapshot_sync(
        &state.utxo_commitment,
        1_000,
        1_000,
        &[&peer],
        64,
        65_536,
        4,
        &BH,
    )
    .unwrap();
    assert_eq!(ok.recovered, utxos);
}

/// An honest peer that reveals one level per expansion: valid, but it needs more requests.
struct OneLevelPeer<'a>(&'a HonestSnapshotPeer, AtomicUsize);

impl SnapshotPeer for OneLevelPeer<'_> {
    fn get_opening(&self) -> Result<[u8; 196]> {
        self.0.get_opening()
    }
    fn expand(&self, h: &Hash48, _: usize, cc: u64, bc: u64) -> Result<Vec<ExpansionEdge>> {
        self.1.fetch_add(1, Ordering::Relaxed);
        self.0.expand(h, 1, cc, bc)
    }
    fn get_records(&self, h: &Hash48) -> Result<Vec<(Key, Vec<u8>)>> {
        self.1.fetch_add(1, Ordering::Relaxed);
        self.0.get_records(h)
    }
}

#[test]
fn request_budget_is_per_peer_and_cuts_off_the_exhausted_peer() {
    let utxos = random_set(4_000, 34, 4);
    let state = state_of(&utxos);
    let honest = HonestSnapshotPeer::new(&state, utxos.clone()).unwrap();
    let run = |peers: &[&dyn SnapshotPeer], max_rpcs: usize| {
        snapshot_sync_bounded(
            &state.utxo_commitment,
            1_000,
            1_000,
            peers,
            16,
            65_536,
            6,
            Some(&BH),
            SnapshotBudget {
                max_rpcs,
                ..SnapshotBudget::default()
            },
        )
    };
    let need = {
        let s = run(&[&honest], usize::MAX).unwrap();
        s.expansion_rpcs + s.record_rpcs
    };
    // The slow peer alone cannot finish within the honest peer's request count: it is cut off
    // at exactly its budget and, with no other peer left, the sync fails.
    let slow = OneLevelPeer(&honest, AtomicUsize::new(0));
    assert!(run(&[&slow], need).is_err());
    assert_eq!(slow.1.load(Ordering::Relaxed), need);
    // The budget is per peer: alongside an honest peer, two thirds of the honest count each is
    // enough, although the two peers together make more requests than that.
    let budget = 2 * need / 3;
    let slow = OneLevelPeer(&honest, AtomicUsize::new(0));
    let stats = run(&[&slow, &honest], budget).unwrap();
    assert_eq!(stats.recovered, utxos);
    assert!(stats.expansion_rpcs + stats.record_rpcs > budget);
    assert!(slow.1.load(Ordering::Relaxed) <= budget);
}
