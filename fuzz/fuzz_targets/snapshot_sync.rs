#![no_main]
//! Snapshot sync driver (opening check, expansion verification, records verification) against
//! byzantine peers. A generated UTXO set is served by zero to two peers that apply input-chosen
//! edits to their responses, followed by one honest peer. Sync must then succeed and recover
//! exactly the honest set, through both the in-memory and the streaming driver.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use kaspa_epmt::{
    snapshot_sync_bounded, snapshot_sync_to_hybrid, ExpansionEdge, Hash48, HonestSnapshotPeer, Key,
    MemSubtreeStore, Result, SnapshotBudget, SnapshotPeer, DEFAULT_EPOCH_WIDTH,
};
use libfuzzer_sys::fuzz_target;

#[path = "common.rs"]
mod common;
use common::{flip_bit, gen_utxos, honest_state, Input, Rng};

#[derive(Clone, Copy)]
struct Edit {
    op: u8,
    idx: u16,
    val: u8,
}

/// Wraps an honest peer and edits its answers; call `k` uses `edits[k % len]`.
struct Byzantine<'a> {
    honest: &'a HonestSnapshotPeer,
    edits: Vec<Edit>,
    calls: AtomicUsize,
}

impl Byzantine<'_> {
    fn next_edit(&self) -> Option<Edit> {
        if self.edits.is_empty() {
            return None;
        }
        let k = self.calls.fetch_add(1, Ordering::Relaxed);
        Some(self.edits[k % self.edits.len()])
    }
}

fn poke_hash(h: &mut Hash48, e: Edit) {
    h[e.idx as usize % 48] ^= e.val | 1;
}

impl SnapshotPeer for Byzantine<'_> {
    fn get_opening(&self) -> Result<[u8; 196]> {
        let mut o = self.honest.get_opening()?;
        if let Some(e) = self.next_edit() {
            if e.op % 4 == 0 {
                o[e.idx as usize % 196] ^= e.val | 1;
            }
        }
        Ok(o)
    }

    fn expand(&self, node: &Hash48, levels: usize, count_cap: u64, byte_cap: u64) -> Result<Vec<ExpansionEdge>> {
        let mut edges = self.honest.expand(node, levels, count_cap, byte_cap)?;
        let Some(e) = self.next_edit() else { return Ok(edges) };
        if edges.is_empty() {
            return Ok(edges);
        }
        let i = e.idx as usize % edges.len();
        let v = e.val as u64;
        match e.op % 16 {
            0 => {}
            1 => {
                edges.remove(i);
            }
            2 => {
                let d = edges[i].clone();
                edges.push(d);
            }
            3 => {
                let j = (i + 1) % edges.len();
                edges.swap(i, j);
            }
            4 => edges[i].d = edges[i].d.wrapping_add(e.val as u16).wrapping_sub(128),
            5 => edges[i].c_left = edges[i].c_left.wrapping_add(v).wrapping_sub(128),
            6 => {
                // Move count between the children, keeping the sum.
                edges[i].c_left = edges[i].c_left.wrapping_add(1);
                edges[i].c_right = edges[i].c_right.wrapping_sub(1);
            }
            7 => edges[i].b_right = edges[i].b_right.wrapping_add(v),
            8 => poke_hash(&mut edges[i].h_left, e),
            9 => poke_hash(&mut edges[i].parent_hash, e),
            10 => {
                let (l, r) = (edges[i].h_left, edges[i].h_right);
                edges[i].h_left = r;
                edges[i].h_right = l;
            }
            11 => edges.truncate(i),
            12 => {
                let extra = edges[i].clone();
                edges.insert(0, extra);
            }
            13 => edges[i].h_right = edges[i].h_left,
            14 => edges.reverse(),
            _ => return Err(kaspa_epmt::EpmtError::Snapshot("peer refused")),
        }
        Ok(edges)
    }

    fn get_records(&self, node: &Hash48) -> Result<Vec<(Key, Vec<u8>)>> {
        let mut recs = self.honest.get_records(node)?;
        let Some(e) = self.next_edit() else { return Ok(recs) };
        if recs.is_empty() {
            return Ok(recs);
        }
        let i = e.idx as usize % recs.len();
        match e.op % 12 {
            0 => {}
            1 => {
                recs.remove(i);
            }
            2 => {
                let d = recs[i].clone();
                recs.insert(i, d);
            }
            3 => {
                let j = (i + 1) % recs.len();
                recs.swap(i, j);
            }
            4 => {
                recs[i].0 = flip_bit(&recs[i].0, e.val as usize % 288);
            }
            5 => {
                let at = e.val as usize % recs[i].1.len().max(1);
                if let Some(b) = recs[i].1.get_mut(at) {
                    *b ^= 1;
                }
            }
            6 => recs[i].1.push(e.val),
            7 => {
                recs[i].1.pop();
            }
            8 => recs.truncate(i),
            9 => recs.reverse(),
            10 => {
                let extra = (flip_bit(&recs[i].0, 287), recs[i].1.clone());
                recs.push(extra);
            }
            _ => return Err(kaspa_epmt::EpmtError::Snapshot("peer refused")),
        }
        Ok(recs)
    }
}

fuzz_target!(|data: &[u8]| {
    let mut inp = Input::new(data);
    let n_utxos = (inp.u16() as usize % 513) >> (inp.u8() % 8);
    let layout = inp.u8();
    let mut rng = Rng::new(inp.u64());
    let count_cap = 1 + inp.u8() as u64 % 64;
    let byte_cap = 1 + inp.u16() as u64 * 8;
    let expand_levels = 1 + inp.u8() as usize % 6;
    let n_byz = inp.u8() as usize % 3;
    let streaming = inp.u8() % 2 == 1;
    let pin_depth = 1 + inp.u8() as u16 % 8;
    let blue_score = inp.u64() % (1 << 40);
    let mut edits = [Vec::new(), Vec::new()];
    let mut which = 0usize;
    while inp.remaining() >= 4 {
        let e = Edit { op: inp.u8(), idx: inp.u16(), val: inp.u8() };
        edits[which % 2].push(e);
        which += 1;
    }

    let utxos: BTreeMap<Key, Vec<u8>> = gen_utxos(&mut rng, n_utxos, layout);
    let state = honest_state(&utxos, [7u8; 32], blue_score);
    let hdr = state.utxo_commitment;
    let honest = HonestSnapshotPeer::new(&state, utxos.clone()).expect("honest peer");
    let byz: Vec<Byzantine> = edits
        .iter()
        .take(n_byz)
        .map(|e| Byzantine { honest: &honest, edits: e.clone(), calls: AtomicUsize::new(0) })
        .collect();
    let mut peers: Vec<&dyn SnapshotPeer> = byz.iter().map(|b| b as &dyn SnapshotPeer).collect();
    peers.push(&honest);

    if streaming {
        let mut got: BTreeMap<Key, Vec<u8>> = BTreeMap::new();
        let res = snapshot_sync_to_hybrid(
            &hdr,
            blue_score,
            DEFAULT_EPOCH_WIDTH,
            &peers,
            count_cap,
            byte_cap,
            expand_levels,
            None,
            SnapshotBudget::default(),
            pin_depth,
            MemSubtreeStore::new(),
            |k, e| {
                got.insert(k, e);
                Ok(())
            },
        );
        let stats = res.expect("streaming sync must succeed with an honest peer present");
        assert_eq!(stats.recovered_coins, utxos.len() as u64);
        assert!(got == utxos, "streaming sync recovered a different set");
    } else {
        let stats = snapshot_sync_bounded(
            &hdr,
            blue_score,
            DEFAULT_EPOCH_WIDTH,
            &peers,
            count_cap,
            byte_cap,
            expand_levels,
            None,
            SnapshotBudget::default(),
        )
        .expect("sync must succeed with an honest peer present");
        assert!(stats.recovered == utxos, "sync recovered a different set");
    }
});
