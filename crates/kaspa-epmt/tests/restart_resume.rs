//! Restart, resume and rebuild of a persisted engine, driven the way the kaspad shadow hook
//! drives it: reopen the store at its anchor, step it back with `HybridEpmtEngine::resume` to an
//! opening block below the sink's epoch and replay, or (when the store is refused) build afresh
//! at such an opening block from the sink's set stepped back with `UtxoStepBack`. Every
//! commitment served afterwards must equal that of an engine running since activation.
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

use kaspa_epmt::{
    encode_entry, engine_params_digest, make_key, resume_epoch, CommitExtras, EpmtError,
    EpochSchedule, EpochUndoEntry, Hash32, HybridEpmtEngine, HybridPmt, Key, MemSubtreeStore,
    PageWrite, PersistedAnchor, Phase, Result, SegmentParams, SubtreeStore, UtxoStepBack,
    RESUME_EPOCHS_BELOW_SINK,
};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};

const FIN: u64 = 432_000;
const PIN: u16 = 6;
const ANCHOR: &[u8] = b"shadow_anchor";

#[derive(Clone, Copy, Debug)]
struct Params {
    e: u64,
    k: u64,
}

impl Params {
    fn segment(&self) -> SegmentParams {
        SegmentParams {
            start_blue_score: 0,
            epoch_width: self.e,
            ghostdag_k: self.k,
            finality_depth: FIN,
        }
    }
    fn epoch(&self, bs: u64) -> u64 {
        bs / self.e
    }
}

#[derive(Clone, Debug)]
struct Block {
    hash: Hash32,
    bs: u64,
    rems: Vec<(Key, Vec<u8>)>,
    adds: Vec<(Key, Vec<u8>)>,
}

fn block_hash(branch: u32, bs: u64) -> Hash32 {
    let mut h = [0u8; 32];
    h[0..4].copy_from_slice(&branch.to_le_bytes());
    h[4..12].copy_from_slice(&bs.to_le_bytes());
    h[31] = 0x5e;
    h
}

fn rand_utxo(rng: &mut StdRng, daa: u64) -> (Key, Vec<u8>) {
    let txid: [u8; 32] = rng.gen();
    let mut script = vec![0u8; if rng.gen_ratio(1, 5) { 96 } else { 34 }];
    rng.fill_bytes(&mut script);
    let entry = encode_entry(
        rng.gen_range(1..1_000_000_000),
        daa,
        false,
        0,
        None,
        &script,
    );
    (make_key(&txid, rng.gen_range(0..4u32)), entry)
}

/// An activation state: the genesis block and its UTXO set.
struct Genesis {
    hash: Hash32,
    bs: u64,
    set: BTreeMap<Key, Vec<u8>>,
}

fn genesis(rng: &mut StdRng, bs: u64, n: usize) -> Genesis {
    Genesis {
        hash: block_hash(0, bs),
        bs,
        set: (0..n).map(|_| rand_utxo(rng, 0)).collect(),
    }
}

/// Extends `live` (the set after the last block) by blocks on `branch` from blue score `from`
/// (exclusive) to `to`, with blue-score steps of 1 to `max_step`.
fn extend(
    rng: &mut StdRng,
    live: &mut BTreeMap<Key, Vec<u8>>,
    branch: u32,
    from: u64,
    to: u64,
    max_step: u64,
) -> Vec<Block> {
    let mut out = Vec::new();
    let mut bs = from;
    loop {
        bs += rng.gen_range(1..=max_step);
        if bs > to {
            break;
        }
        let keys: Vec<Key> = live.keys().copied().collect();
        let mut used = HashSet::new();
        let mut rems = Vec::new();
        for _ in 0..rng.gen_range(0..=keys.len().min(5)) {
            let k = keys[rng.gen_range(0..keys.len())];
            if used.insert(k) {
                rems.push((k, live[&k].clone()));
            }
        }
        let mut adds = Vec::new();
        while adds.len() < rng.gen_range(1..=6) {
            let (k, e) = rand_utxo(rng, bs);
            if !live.contains_key(&k) && used.insert(k) {
                adds.push((k, e));
            }
        }
        for (k, _) in &rems {
            live.remove(k);
        }
        for (k, e) in &adds {
            live.insert(*k, e.clone());
        }
        out.push(Block {
            hash: block_hash(branch, bs),
            bs,
            rems,
            adds,
        });
    }
    out
}

fn live_after(g: &Genesis, chain: &[Block], bs: u64) -> BTreeMap<Key, Vec<u8>> {
    let mut live = g.set.clone();
    for b in chain.iter().filter(|b| b.bs <= bs) {
        for (k, _) in &b.rems {
            live.remove(k);
        }
        for (k, e) in &b.adds {
            live.insert(*k, e.clone());
        }
    }
    live
}

fn advance<S: SubtreeStore + 'static>(eng: &mut HybridEpmtEngine<S>, b: &Block) -> Result<()> {
    let rems: Vec<Key> = b.rems.iter().map(|(k, _)| *k).collect();
    eng.advance_block(b.hash, b.bs, &rems, &b.adds, None)
}

/// Commitments of an engine running since activation over `chain`, by blue score.
fn reference(g: &Genesis, chain: &[Block], p: Params) -> BTreeMap<u64, Hash32> {
    let mut eng = HybridEpmtEngine::from_genesis(
        &g.set,
        PIN,
        MemSubtreeStore::new(),
        g.hash,
        g.bs,
        p.e,
        p.k,
        FIN,
        None,
    )
    .unwrap()
    .with_async_pipeline(false);
    chain
        .iter()
        .map(|b| {
            advance(&mut eng, b).unwrap();
            (b.bs, eng.utxo_commitment)
        })
        .collect()
}

/// The opening block of epoch `t` on `chain`: its first block in epoch `t` (the genesis block
/// for the activation epoch).
fn opening(g: &Genesis, chain: &[Block], p: Params, t: u64) -> Option<(Hash32, u64)> {
    if t == p.epoch(g.bs) {
        return Some((g.hash, g.bs));
    }
    chain
        .iter()
        .find(|b| p.epoch(b.bs) == t)
        .map(|b| (b.hash, b.bs))
}

/// Fault injected into the next fold commit of a `SharedStore`.
#[derive(Default)]
struct Ctl {
    calls: AtomicUsize,
    fail_at: AtomicUsize,
    crash_at: AtomicUsize,
}

/// `MemSubtreeStore` behind a shared handle, so the store outlives the engine (a process stop)
/// and a fold commit can be made to fail before writing or to stop halfway (a kill).
#[derive(Clone, Default)]
struct SharedStore {
    inner: Arc<Mutex<MemSubtreeStore>>,
    ctl: Arc<Ctl>,
}

impl SharedStore {
    fn next_call(&self) -> usize {
        self.ctl.calls.load(SeqCst) + 1
    }
}

impl SubtreeStore for SharedStore {
    type Page<'a> = Vec<u8>;

    fn get_page(&self, bucket_id: u32) -> Result<Option<Vec<u8>>> {
        self.inner.lock().unwrap().get_page(bucket_id)
    }
    fn multi_get_pages<'a>(&'a self, bucket_ids: &[u32]) -> Result<Vec<Option<Vec<u8>>>> {
        let g = self.inner.lock().unwrap();
        bucket_ids.iter().map(|&b| g.get_page(b)).collect()
    }
    fn commit_epoch_batch(
        &mut self,
        writes: &[PageWrite],
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
    ) -> Result<()> {
        self.inner
            .lock()
            .unwrap()
            .commit_epoch_batch(writes, undo, prune_undo_before)
    }
    fn commit_epoch_batch_with_extras(
        &mut self,
        writes: Vec<PageWrite>,
        undo: Option<&EpochUndoEntry>,
        prune_undo_before: Option<u64>,
        extras: &CommitExtras,
    ) -> Result<()> {
        let n = self.ctl.calls.fetch_add(1, SeqCst) + 1;
        if self.ctl.fail_at.load(SeqCst) == n {
            return Err(EpmtError::Storage("injected fold commit failure".into()));
        }
        let mut g = self.inner.lock().unwrap();
        if self.ctl.crash_at.load(SeqCst) == n {
            g.commit_epoch_batch(&writes[..writes.len().div_ceil(2)], None, None)?;
            g.set_fold_in_progress_for_test(undo.map_or(0, |u| u.epoch_id));
            return Err(EpmtError::Storage(
                "simulated crash between commit chunks".into(),
            ));
        }
        g.commit_epoch_batch_with_extras(writes, undo, prune_undo_before, extras)
    }
    fn get_undo(&self, epoch_id: u64) -> Result<Option<EpochUndoEntry>> {
        self.inner.lock().unwrap().get_undo(epoch_id)
    }
    fn delete_undo(&mut self, epoch_id: u64) -> Result<()> {
        self.inner.lock().unwrap().delete_undo(epoch_id)
    }
    fn undo_epoch_ids(&self) -> Result<Vec<u64>> {
        self.inner.lock().unwrap().undo_epoch_ids()
    }
    fn for_each_page_chunk(
        &self,
        chunk_size: usize,
        f: &mut dyn FnMut(&[(u32, Vec<u8>)]) -> Result<()>,
    ) -> Result<()> {
        self.inner
            .lock()
            .unwrap()
            .for_each_page_chunk(chunk_size, f)
    }
    fn page_count(&self) -> usize {
        self.inner.lock().unwrap().page_count()
    }
    fn stored_bytes(&self) -> usize {
        self.inner.lock().unwrap().stored_bytes()
    }
    fn undo_bytes(&self) -> usize {
        self.inner.lock().unwrap().undo_bytes()
    }
    fn get_meta(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.inner.lock().unwrap().get_meta(key)
    }
    fn put_meta(&mut self, key: &[u8], val: &[u8]) -> Result<()> {
        self.inner.lock().unwrap().put_meta(key, val)
    }
    fn delete_meta(&mut self, key: &[u8]) -> Result<()> {
        self.inner.lock().unwrap().delete_meta(key)
    }
}

/// How a node came up at its sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Start {
    /// Reopened its store and resumed at the opening block of this epoch.
    Resumed(u64),
    /// Store refused: built afresh at the opening block of this epoch.
    Rebuilt(u64),
}

/// A node coming up at `sink_bs` on `chain`, as the shadow hook does. `store` is the persisted
/// store, if any. `anchor_chains` are the chains the store may have been written on (a reopen
/// needs the anchor block's chain to find the opening block it steps back to, and that block
/// must also lie on `chain`). Returns the engine at the sink, its store and how it came up; the
/// first blue score from which its commitments are exact is the opening block after the start.
fn start_node(
    g: &Genesis,
    chain: &[Block],
    anchor_chains: &[&[Block]],
    sink_bs: u64,
    store: Option<SharedStore>,
    p: Params,
    async_pipeline: bool,
) -> (HybridEpmtEngine<SharedStore>, SharedStore, Start) {
    let sink_epoch = p.epoch(sink_bs);
    let resumed = store.and_then(|store| {
        let anchor = PersistedAnchor::decode(&store.get_meta(ANCHOR).ok()??)?;
        let hyb = HybridPmt::reopen_from_store(
            anchor.pin_depth,
            store.clone(),
            false,
            Some(&anchor.base_id),
        )
        .ok()?;
        let a = p.epoch(anchor.blue_score);
        let t = resume_epoch(sink_epoch, a, hyb.resume_floor(a).ok()?)?;
        let anchor_chain = anchor_chains.iter().find(|c| {
            anchor.block_hash == g.hash || c.iter().any(|b| b.hash == anchor.block_hash)
        })?;
        let (oh, obs) = opening(g, anchor_chain, p, t)?;
        if opening(g, chain, p, t) != Some((oh, obs)) {
            return None;
        }
        let eng = HybridEpmtEngine::resume(hyb, &anchor, oh, obs, &[p.segment()], ANCHOR).ok()?;
        Some((
            eng.with_async_pipeline(async_pipeline),
            store,
            Start::Resumed(t),
            obs,
        ))
    });
    let (mut eng, store, start, from_bs) = resumed.unwrap_or_else(|| {
        let t = sink_epoch
            .saturating_sub(RESUME_EPOCHS_BELOW_SINK)
            .max(p.epoch(g.bs));
        let (oh, obs) = opening(g, chain, p, t).unwrap();
        let mut back = UtxoStepBack::new();
        for b in chain.iter().rev().filter(|b| b.bs > obs && b.bs <= sink_bs) {
            back.undo_block(b.adds.iter().map(|(k, _)| *k), b.rems.iter().cloned());
        }
        let items: Vec<(Key, Vec<u8>)> = back.apply(live_after(g, chain, sink_bs)).collect();
        assert_eq!(
            items.iter().cloned().collect::<BTreeMap<_, _>>(),
            live_after(g, chain, obs)
        );
        let store = SharedStore::default();
        let hyb = HybridPmt::from_unsorted_iter(items, PIN, store.clone(), None, Phase::Unmetered)
            .unwrap();
        let eng = HybridEpmtEngine::from_hybrid(hyb, oh, obs, p.e, p.k, FIN, None)
            .unwrap()
            .as_resume_point()
            .with_async_pipeline(async_pipeline)
            .with_persisted_anchor_meta(ANCHOR)
            .unwrap();
        (eng, store, Start::Rebuilt(t), obs)
    });
    for b in chain.iter().filter(|b| b.bs > from_bs && b.bs <= sink_bs) {
        advance(&mut eng, b).unwrap();
    }
    (eng, store, start)
}

fn start_epoch(s: Start) -> u64 {
    match s {
        Start::Resumed(t) | Start::Rebuilt(t) => t,
    }
}

#[derive(Debug, Clone, Copy)]
enum Stop {
    /// Orderly stop: drop joins the background fold, whose final write lands.
    Clean,
    /// Killed before the last fold's commit wrote anything.
    BeforeCommit,
    /// Killed halfway through the last fold's commit (pages written, marker in progress).
    MidCommit,
}

#[test]
fn restart_at_every_block_matches_continuous_node() {
    let mut runs = 0;
    for p in [Params { e: 10, k: 2 }, Params { e: 10, k: 8 }] {
        let mut rng = StdRng::seed_from_u64(0x5e5_0001 + p.k);
        let g = genesis(&mut rng, 0, 150);
        let mut live = g.set.clone();
        let chain = extend(&mut rng, &mut live, 1, 0, 89, (p.k + 1).min(3));
        let refc = reference(&g, &chain, p);
        let stops: Vec<u64> = chain
            .iter()
            .map(|b| b.bs)
            .filter(|&bs| (20..=55).contains(&bs))
            .collect();
        for async_pipeline in [true, false] {
            for stop in [Stop::Clean, Stop::BeforeCommit, Stop::MidCommit] {
                for &sink in &stops {
                    let store = SharedStore::default();
                    let mut eng = HybridEpmtEngine::from_genesis(
                        &g.set,
                        PIN,
                        store.clone(),
                        g.hash,
                        g.bs,
                        p.e,
                        p.k,
                        FIN,
                        None,
                    )
                    .unwrap()
                    .with_async_pipeline(async_pipeline)
                    .with_persisted_anchor_meta(ANCHOR)
                    .unwrap();
                    let last_opening = opening(&g, &chain, p, p.epoch(sink)).unwrap().1;
                    for b in chain.iter().filter(|b| b.bs <= sink) {
                        if b.bs == last_opening {
                            match stop {
                                Stop::Clean => {}
                                Stop::BeforeCommit => {
                                    store.ctl.fail_at.store(store.next_call(), SeqCst)
                                }
                                Stop::MidCommit => {
                                    store.ctl.crash_at.store(store.next_call(), SeqCst)
                                }
                            }
                        }
                        if advance(&mut eng, b).is_err() {
                            // The injected fold failure surfaced (the sync fold of this boundary,
                            // or a background fold joined here): the node dies here.
                            assert!(!matches!(stop, Stop::Clean));
                            break;
                        }
                        assert_eq!(eng.utxo_commitment, refc[&b.bs]);
                    }
                    drop(eng);
                    store.ctl.fail_at.store(0, SeqCst);
                    store.ctl.crash_at.store(0, SeqCst);

                    let (mut eng, _store, start) =
                        start_node(&g, &chain, &[&chain], sink, Some(store), p, async_pipeline);
                    if matches!(stop, Stop::Clean) && p.epoch(sink) >= 1 {
                        assert!(
                            matches!(start, Start::Resumed(_)),
                            "{p:?} {async_pipeline} {sink}: {start:?}"
                        );
                    }
                    let exact_from = opening(&g, &chain, p, start_epoch(start) + 1).unwrap().1;
                    assert!(
                        exact_from <= sink || start_epoch(start) == 0,
                        "{start:?} sink {sink}"
                    );
                    if sink >= exact_from {
                        assert_eq!(
                            eng.utxo_commitment, refc[&sink],
                            "{p:?} {stop:?} async={async_pipeline} sink {sink} {start:?}"
                        );
                    }
                    for b in chain.iter().filter(|b| b.bs > sink) {
                        advance(&mut eng, b).unwrap();
                        assert_eq!(
                            eng.utxo_commitment, refc[&b.bs],
                            "{p:?} {stop:?} async={async_pipeline} sink {sink} {start:?}: bs {}",
                            b.bs
                        );
                    }
                    runs += 1;
                }
            }
        }
    }
    assert!(runs > 150, "{runs} restarts");
}

/// Builds or reopens a node at sink `x`, reorgs at `depth` below `x` and follows the new chain,
/// rebuilding on `UndoWindowUncovered` as the hook does. Returns how many rebuilds it took.
fn reorg_case(
    p: Params,
    g: &Genesis,
    main: &[Block],
    x: u64,
    depth: u64,
    reopen: bool,
    seed: u64,
) -> usize {
    let split_bs = main
        .iter()
        .map(|b| b.bs)
        .filter(|&bs| bs <= x - depth)
        .max()
        .unwrap_or(g.bs);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut live = live_after(g, main, split_bs);
    let mut new_chain: Vec<Block> = main.iter().filter(|b| b.bs <= split_bs).cloned().collect();
    new_chain.extend(extend(&mut rng, &mut live, 7, split_bs, x + 2 * p.e, 2));
    let refc = reference(g, &new_chain, p);
    let main_up_to_x: Vec<Block> = main.iter().filter(|b| b.bs <= x).cloned().collect();

    let (mut eng, store, start) = if reopen {
        let store = SharedStore::default();
        let mut eng = HybridEpmtEngine::from_genesis(
            &g.set,
            PIN,
            store.clone(),
            g.hash,
            g.bs,
            p.e,
            p.k,
            FIN,
            None,
        )
        .unwrap()
        .with_persisted_anchor_meta(ANCHOR)
        .unwrap();
        for b in &main_up_to_x {
            advance(&mut eng, b).unwrap();
        }
        drop(eng);
        start_node(g, &main_up_to_x, &[&main_up_to_x], x, Some(store), p, true)
    } else {
        start_node(g, &main_up_to_x, &[], x, None, p, true)
    };
    if reopen {
        assert!(matches!(start, Start::Resumed(_)));
    }
    let mut store = store;
    let mut rebuilds = 0;
    // The reorg: rewind to the split, rebuilding at the new sink if the window does not cover it.
    let new_sink = new_chain.last().unwrap().bs;
    match eng.rewind_to_blue_score(split_bs) {
        Ok(()) => {
            assert!(eng.last_blue_score <= split_bs);
            let landed = eng.last_blue_score;
            for b in new_chain.iter().filter(|b| b.bs > landed) {
                advance(&mut eng, b).unwrap();
                if b.bs > split_bs {
                    assert_eq!(
                        eng.utxo_commitment, refc[&b.bs],
                        "{p:?} depth {depth} reopen={reopen}: bs {}",
                        b.bs
                    );
                }
            }
        }
        Err(EpmtError::UndoWindowUncovered { .. }) => {
            rebuilds += 1;
            eng.shutdown().unwrap();
            let (e2, s2, start2) = start_node(
                g,
                &new_chain,
                &[&main_up_to_x],
                new_sink,
                Some(store),
                p,
                true,
            );
            let exact_from = opening(g, &new_chain, p, start_epoch(start2) + 1)
                .unwrap()
                .1;
            assert!(exact_from <= new_sink);
            assert_eq!(e2.utxo_commitment, refc[&new_sink]);
            eng = e2;
            store = s2;
        }
        Err(e) => panic!("unexpected {e:?}"),
    }
    // Keep following the chain past the reorg.
    let mut live = live_after(g, &new_chain, new_sink);
    let more = extend(&mut rng, &mut live, 8, new_sink, new_sink + p.e, 2);
    let mut full = new_chain.clone();
    full.extend(more.iter().cloned());
    let refc = reference(g, &full, p);
    for b in &more {
        advance(&mut eng, b).unwrap();
        assert_eq!(eng.utxo_commitment, refc[&b.bs]);
    }
    drop(eng);
    drop(store);
    rebuilds
}

#[test]
fn reorg_below_construction_or_reopen_block_is_followed_exactly() {
    for p in [Params { e: 10, k: 2 }, Params { e: 10, k: 8 }] {
        let mut rng = StdRng::seed_from_u64(0x5e5_0002 + p.k);
        let g = genesis(&mut rng, 0, 120);
        let mut live = g.set.clone();
        let main = extend(&mut rng, &mut live, 1, 0, 150, 2);
        for x in [63u64, 70, 79] {
            let x = main
                .iter()
                .map(|b| b.bs)
                .filter(|&bs| bs <= x)
                .max()
                .unwrap();
            for depth in [1, 2, p.k, p.e - 1, p.e + 1] {
                for reopen in [false, true] {
                    let rebuilds = reorg_case(p, &g, &main, x, depth, reopen, x * 100 + depth);
                    assert_eq!(rebuilds, 0, "{p:?} x {x} depth {depth} reopen={reopen}");
                }
            }
            // Deeper than the engine's exact checkpoints: rebuilt, and exact afterwards.
            for reopen in [false, true] {
                let rebuilds = reorg_case(p, &g, &main, x, 5 * p.e, reopen, x * 100 + 99);
                assert_eq!(rebuilds, 1, "{p:?} x {x} reopen={reopen}");
            }
        }
    }
}

/// The kaspad parameters at 10 BPS (E = 1,000, k = 124), built at sink 5,000,123 and reorged one,
/// three and 125 blue scores below it: each rewinds and follows the new chain exactly.
#[test]
fn reorg_of_the_block_a_node_was_built_at_rewinds() {
    let p = Params { e: 1000, k: 124 };
    let mut rng = StdRng::seed_from_u64(0x5e5_0003);
    let g = genesis(&mut rng, 4_996_000, 80);
    let mut live = g.set.clone();
    let main = extend(&mut rng, &mut live, 1, g.bs, 5_000_123, 1);
    let x = main.last().unwrap().bs;
    assert_eq!(x, 5_000_123);
    for (depth, seed) in [(1u64, 1u64), (3, 2), (125, 3)] {
        assert_eq!(reorg_case(p, &g, &main, x, depth, false, seed), 0);
    }
}

#[test]
fn rewind_window_is_fixed_from_the_tip_after_a_rewind() {
    let p = Params { e: 10, k: 2 };
    for async_pipeline in [true, false] {
        let mut rng = StdRng::seed_from_u64(0x5e5_0004);
        let g = genesis(&mut rng, 0, 100);
        let mut live = g.set.clone();
        let main = extend(&mut rng, &mut live, 1, 0, 255, 1);
        let mut eng = HybridEpmtEngine::from_genesis(
            &g.set,
            PIN,
            MemSubtreeStore::new(),
            g.hash,
            0,
            p.e,
            p.k,
            FIN,
            None,
        )
        .unwrap()
        .with_async_pipeline(async_pipeline);
        for b in &main {
            advance(&mut eng, b).unwrap();
        }
        assert_eq!(eng.epoch_id, 25);
        // First reorg: six epochs back, then a new branch to the middle of epoch 20.
        eng.rewind_to_blue_score(193).unwrap();
        let landed = eng.last_blue_score;
        let mut chain: Vec<Block> = main.iter().filter(|b| b.bs <= 193).cloned().collect();
        let mut live = live_after(&g, &main, 193);
        chain.extend(extend(&mut rng, &mut live, 2, 193, 205, 1));
        for b in chain.iter().filter(|b| b.bs > landed) {
            advance(&mut eng, b).unwrap();
        }
        assert_eq!(eng.epoch_id, 20);
        // Second reorg: a split in epoch 12 is inside the window of eight epochs from the tip
        // (before, the journal behind the old high-water epoch no longer reached it); epoch 11 is not.
        let before = (eng.epoch_id, eng.last_blue_score, eng.utxo_commitment);
        assert!(matches!(
            eng.rewind_to_blue_score(119),
            Err(EpmtError::UndoWindowUncovered { .. })
        ));
        assert_eq!(
            (eng.epoch_id, eng.last_blue_score, eng.utxo_commitment),
            before
        );
        eng.rewind_to_blue_score(125).unwrap();
        let landed = eng.last_blue_score;
        let mut chain2: Vec<Block> = chain.iter().filter(|b| b.bs <= 125).cloned().collect();
        let mut live = live_after(&g, &chain, 125);
        chain2.extend(extend(&mut rng, &mut live, 3, 125, 160, 1));
        let refc = reference(&g, &chain2, p);
        for b in chain2.iter().filter(|b| b.bs > landed) {
            advance(&mut eng, b).unwrap();
            assert_eq!(eng.utxo_commitment, refc[&b.bs], "bs {}", b.bs);
        }
    }
}

#[test]
fn rewind_that_does_not_reproduce_the_checkpoint_writes_no_anchor() {
    let p = Params { e: 10, k: 2 };
    let mut rng = StdRng::seed_from_u64(0x5e5_0005);
    let g = genesis(&mut rng, 0, 100);
    let mut live = g.set.clone();
    let main = extend(&mut rng, &mut live, 1, 0, 45, 1);
    let store = SharedStore::default();
    let mut eng =
        HybridEpmtEngine::from_genesis(&g.set, PIN, store.clone(), g.hash, 0, p.e, p.k, FIN, None)
            .unwrap()
            .with_async_pipeline(false)
            .with_persisted_anchor_meta(ANCHOR)
            .unwrap();
    for b in &main {
        advance(&mut eng, b).unwrap();
    }
    // Drop one inverse op from the newest undo record: the rewind no longer reproduces the base.
    let ep = *store.undo_epoch_ids().unwrap().iter().max().unwrap();
    let mut undo = store.get_undo(ep).unwrap().unwrap();
    assert!(undo.inverse_ops.pop().is_some());
    store
        .inner
        .lock()
        .unwrap()
        .commit_epoch_batch(&[], Some(&undo), None)
        .unwrap();
    let before = (
        eng.epoch_id,
        eng.last_blue_score,
        eng.utxo_commitment,
        eng.base_id,
    );
    let err = eng.rewind_to_blue_score(25).unwrap_err();
    assert!(matches!(err, EpmtError::BaseIdMismatch { .. }), "{err:?}");
    assert_eq!(
        (
            eng.epoch_id,
            eng.last_blue_score,
            eng.utxo_commitment,
            eng.base_id
        ),
        before
    );
    // No anchor describes the mismatched store, so a reopen refuses it, and the engine keeps
    // returning the error.
    assert_eq!(store.get_meta(ANCHOR).unwrap(), None);
    assert_eq!(eng.rewind_to_blue_score(25), Err(err.clone()));
    assert_eq!(
        advance(
            &mut eng,
            &Block {
                hash: block_hash(9, 46),
                bs: 46,
                rems: vec![],
                adds: vec![]
            }
        ),
        Err(err)
    );
}

#[test]
fn store_written_under_other_epoch_parameters_is_refused() {
    let p = Params { e: 10, k: 2 };
    let mut rng = StdRng::seed_from_u64(0x5e5_0006);
    let g = genesis(&mut rng, 0, 100);
    let mut live = g.set.clone();
    let main = extend(&mut rng, &mut live, 1, 0, 45, 1);
    let store = SharedStore::default();
    let mut eng =
        HybridEpmtEngine::from_genesis(&g.set, PIN, store.clone(), g.hash, 0, p.e, p.k, FIN, None)
            .unwrap()
            .with_persisted_anchor_meta(ANCHOR)
            .unwrap();
    for b in &main {
        advance(&mut eng, b).unwrap();
    }
    drop(eng);
    let raw = store.get_meta(ANCHOR).unwrap().unwrap();
    let anchor = PersistedAnchor::decode(&raw).unwrap();
    assert_eq!(anchor.params_digest, engine_params_digest(&[p.segment()]));
    // A record of the earlier 90-byte layout is never decoded.
    assert_eq!(PersistedAnchor::decode(&raw[1..91]), None);
    let (oh, obs) = opening(&g, &main, p, 3).unwrap();
    for other in [
        SegmentParams {
            epoch_width: 20,
            ..p.segment()
        },
        SegmentParams {
            ghostdag_k: 3,
            ..p.segment()
        },
        SegmentParams {
            finality_depth: 864_000,
            ..p.segment()
        },
    ] {
        let hyb =
            HybridPmt::reopen_from_store(PIN, store.clone(), false, Some(&anchor.base_id)).unwrap();
        let r = HybridEpmtEngine::resume(hyb, &anchor, oh, obs, &[other], ANCHOR);
        assert!(matches!(r, Err(EpmtError::Storage(_))));
    }
    // The schedule is part of the digest too.
    let two = [
        p.segment(),
        SegmentParams {
            start_blue_score: 1000,
            epoch_width: 20,
            ghostdag_k: 2,
            finality_depth: FIN,
        },
    ];
    assert!(EpochSchedule::new(&two).is_ok());
    assert_ne!(engine_params_digest(&two), anchor.params_digest);
    let hyb =
        HybridPmt::reopen_from_store(PIN, store.clone(), false, Some(&anchor.base_id)).unwrap();
    assert!(HybridEpmtEngine::resume(hyb, &anchor, oh, obs, &[p.segment()], ANCHOR).is_ok());
}

#[test]
fn altered_or_truncated_spill_file_is_never_folded() {
    let p = Params { e: 10, k: 2 };
    for (name, damage) in [
        ("flip", 0usize),
        ("truncate_record", 1),
        ("truncate_tail", 2),
    ] {
        for async_pipeline in [false, true] {
            let mut rng = StdRng::seed_from_u64(0x5e5_0007);
            let g = genesis(&mut rng, 0, 100);
            let mut live = g.set.clone();
            let main = extend(&mut rng, &mut live, 1, 0, 65, 1);
            let dir = std::env::temp_dir().join(format!(
                "epmt_resume_spill_{name}_{async_pipeline}_{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let mut eng = HybridEpmtEngine::from_genesis(
                &g.set,
                PIN,
                MemSubtreeStore::new(),
                g.hash,
                0,
                p.e,
                p.k,
                FIN,
                None,
            )
            .unwrap()
            .with_async_pipeline(async_pipeline)
            .with_delta_spill_dir(&dir, 0)
            .unwrap();
            for b in main.iter().filter(|b| b.bs <= 39) {
                advance(&mut eng, b).unwrap();
            }
            // The epoch-4 boundary folds the window (20, 30] (sync) or spawns the fold of (30, 40].
            let path = dir.join(if async_pipeline {
                "delta_ep_3.bin"
            } else {
                "delta_ep_2.bin"
            });
            let mut bytes = std::fs::read(&path).unwrap();
            match damage {
                0 => bytes[60] ^= 1,
                1 => {
                    let n = bytes.len();
                    let trailer = bytes[n - 48..].to_vec();
                    bytes.truncate(n - 48 - 88);
                    bytes.extend_from_slice(&trailer);
                }
                // The trailer and the last byte of the last record.
                _ => bytes.truncate(bytes.len() - 49),
            }
            std::fs::write(&path, &bytes).unwrap();
            let mut failed = None;
            for b in main.iter().filter(|b| b.bs > 39) {
                if let Err(e) = advance(&mut eng, b) {
                    failed = Some(e);
                    break;
                }
            }
            assert!(
                matches!(failed, Some(EpmtError::Storage(ref m)) if m.contains("integrity")),
                "{name} async={async_pipeline}: {failed:?}"
            );
            drop(eng);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
