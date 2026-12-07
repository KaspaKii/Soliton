//! Recovery and cleanup tests: the persisted anchor follows every fold commit,
//! spilled delta logs fold in bounded groups with exact parity, spill writes are all-or-nothing,
//! rewinds never stop above their target, background folds are joined on drop and contained on
//! panic, and leftover spill and bulk-load files are cleaned up.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kaspa_epmt::{
    compute_base_id_from_triple, encode_entry, make_key, resume_epoch, CommitExtras, EpmtError,
    EpochUndoEntry, Hash32, HybridEpmtEngine, HybridPmt, Key, MemSubtreeStore, Meter, PageWrite,
    PersistedAnchor, Phase, Result, SegmentParams, SubtreeStore,
};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};

const E: u64 = 10;
const K: u64 = 2;
const FINALITY: u64 = 432_000;
const PIN: u16 = 6;
const ANCHOR_KEY: &[u8] = b"shadow_anchor";

#[derive(Clone)]
struct Block {
    hash: Hash32,
    bs: u64,
    rems: Vec<Key>,
    adds: Vec<(Key, Vec<u8>)>,
}

fn block_hash(branch: u8, bs: u64) -> Hash32 {
    let mut h = [0u8; 32];
    h[0] = branch;
    h[1..9].copy_from_slice(&bs.to_le_bytes());
    h[31] = 0xb1;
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

fn genesis(rng: &mut StdRng, n: usize) -> BTreeMap<Key, Vec<u8>> {
    (0..n).map(|_| rand_utxo(rng, 0)).collect()
}

/// One block spending up to `max_rem` live coins and creating `1..=max_add` new ones. Coins
/// created and spent inside one epoch window cancel when that window is folded.
fn gen_block(
    rng: &mut StdRng,
    live: &mut BTreeMap<Key, Vec<u8>>,
    branch: u8,
    bs: u64,
    max_rem: usize,
    max_add: usize,
) -> Block {
    let keys: Vec<Key> = live.keys().copied().collect();
    let n_rem = rng.gen_range(0..=keys.len().min(max_rem));
    let mut rems = Vec::with_capacity(n_rem);
    let mut used = std::collections::HashSet::new();
    while rems.len() < n_rem {
        let k = keys[rng.gen_range(0..keys.len())];
        if used.insert(k) {
            rems.push(k);
        }
    }
    let n_add = rng.gen_range(1..=max_add);
    let mut adds = Vec::with_capacity(n_add);
    while adds.len() < n_add {
        let (k, e) = rand_utxo(rng, bs);
        if !live.contains_key(&k) && used.insert(k) {
            adds.push((k, e));
        }
    }
    for k in &rems {
        live.remove(k);
    }
    for (k, e) in &adds {
        live.insert(*k, e.clone());
    }
    Block {
        hash: block_hash(branch, bs),
        bs,
        rems,
        adds,
    }
}

fn gen_chain(
    rng: &mut StdRng,
    live: &mut BTreeMap<Key, Vec<u8>>,
    branch: u8,
    blue_scores: impl IntoIterator<Item = u64>,
) -> Vec<Block> {
    blue_scores
        .into_iter()
        .map(|bs| gen_block(rng, live, branch, bs, 6, 8))
        .collect()
}

fn engine<S: SubtreeStore + 'static>(
    g: &BTreeMap<Key, Vec<u8>>,
    pin: u16,
    store: S,
    async_pipeline: bool,
) -> HybridEpmtEngine<S> {
    HybridEpmtEngine::from_genesis(g, pin, store, block_hash(0, 0), 0, E, K, FINALITY, None)
        .unwrap()
        .with_async_pipeline(async_pipeline)
}

fn advance<S: SubtreeStore + 'static>(
    eng: &mut HybridEpmtEngine<S>,
    b: &Block,
    meter: Option<&Arc<Meter>>,
) -> Result<()> {
    eng.advance_block(b.hash, b.bs, &b.rems, &b.adds, meter.cloned())
}

fn decode_anchor(raw: &[u8]) -> (Hash32, u64, [u8; 48], u16) {
    let a = PersistedAnchor::decode(raw).expect("current anchor format");
    (a.block_hash, a.blue_score, a.base_id, a.pin_depth)
}

fn base_id_of<S: SubtreeStore>(hyb: &HybridPmt<S>) -> [u8; 48] {
    let t = hyb.root_triple();
    compute_base_id_from_triple(&t.0, t.1, t.2, None, Phase::Unmetered).unwrap()
}

fn tmp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("epmt_v099_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn names_in(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

/// Controls for `SharedStore`. Commit counters and injected faults apply to fold commits
/// (`commit_epoch_batch_with_extras`).
#[derive(Default)]
struct Ctl {
    calls: AtomicUsize,
    done: AtomicUsize,
    fail_at: AtomicUsize,
    crash_at: AtomicUsize,
    panic_in_fold_thread: AtomicBool,
    delay_ms: AtomicU64,
}

/// `MemSubtreeStore` behind a shared handle, so a test can inspect the store after the engine
/// is gone and inject faults into fold commits.
#[derive(Clone, Default)]
struct SharedStore {
    inner: Arc<Mutex<MemSubtreeStore>>,
    ctl: Arc<Ctl>,
}

impl SharedStore {
    fn snapshot(&self) -> MemSubtreeStore {
        self.inner.lock().unwrap().clone()
    }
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
        let delay = self.ctl.delay_ms.load(SeqCst);
        if delay > 0 {
            std::thread::sleep(Duration::from_millis(delay));
        }
        let in_fold_thread = std::thread::current()
            .name()
            .is_some_and(|t| t.starts_with("epmt-fold"));
        if in_fold_thread && self.ctl.panic_in_fold_thread.load(SeqCst) {
            panic!("injected panic in background fold commit");
        }
        if self.ctl.fail_at.load(SeqCst) == n {
            return Err(EpmtError::Storage("injected fold commit failure".into()));
        }
        let mut g = self.inner.lock().unwrap();
        if self.ctl.crash_at.load(SeqCst) == n {
            // What a crash between chunks leaves: some pages written, the marker in progress.
            g.commit_epoch_batch(&writes[..writes.len().div_ceil(2)], None, None)?;
            g.set_fold_in_progress_for_test(undo.map_or(0, |u| u.epoch_id));
            return Err(EpmtError::Storage(
                "simulated crash between commit chunks".into(),
            ));
        }
        g.commit_epoch_batch_with_extras(writes, undo, prune_undo_before, extras)?;
        drop(g);
        self.ctl.done.fetch_add(1, SeqCst);
        Ok(())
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

/// Runs `chain` up to blue score 47 on an async engine whose anchor is persisted, drops it, and
/// checks the anchor describes what the store holds: a fast reopen against it succeeds, and an
/// engine resumed from it below the sink's epoch matches an uninterrupted run at every block from
/// the next opening block on, the sink and every later block included.
fn check_anchor_after_drop<S, R>(g: &BTreeMap<Key, Vec<u8>>, chain: &[Block], store: S, reopen: R)
where
    S: SubtreeStore + 'static,
    R: Fn() -> S,
{
    let mut eng = engine(g, PIN, store, true)
        .with_persisted_anchor_meta(ANCHOR_KEY)
        .unwrap();
    for b in chain.iter().filter(|b| b.bs <= 47) {
        advance(&mut eng, b, None).unwrap();
    }
    assert_eq!(eng.epoch_id, 4);
    assert_eq!(eng.base_blue_score, 30);
    // Dropping joins the background fold for epoch 5, which commits the post-state of the
    // epoch-4 opening block (blue score 40) together with its anchor.
    drop(eng);

    let raw = reopen()
        .get_meta(ANCHOR_KEY)
        .unwrap()
        .expect("anchor persisted");
    let (h, bs, bid, pin) = decode_anchor(&raw);
    assert_eq!((h, bs, pin), (block_hash(1, 40), 40, PIN));
    let scrubbed = HybridPmt::reopen_from_store(PIN, reopen(), true, Some(&bid)).unwrap();
    assert_eq!(base_id_of(&scrubbed), bid);
    drop(scrubbed);
    let fast = HybridPmt::reopen_from_store(PIN, reopen(), false, Some(&bid)).unwrap();
    assert_eq!(base_id_of(&fast), bid);

    // Resume as a restarting node at sink 47 does: at the opening block of the epoch
    // `resume_epoch` picks, then replay the chain after it.
    let t = resume_epoch(4, 4, fast.resume_floor(4).unwrap()).unwrap();
    assert_eq!(t, 1);
    let opening = chain.iter().find(|b| b.bs / E == t).unwrap();
    let anchor = PersistedAnchor::decode(&raw).unwrap();
    let segment = SegmentParams {
        start_blue_score: 0,
        epoch_width: E,
        ghostdag_k: K,
        finality_depth: FINALITY,
    };
    let mut resumed = HybridEpmtEngine::resume(
        fast,
        &anchor,
        opening.hash,
        opening.bs,
        &[segment],
        ANCHOR_KEY,
    )
    .unwrap()
    .with_async_pipeline(true);
    let mut reference = engine(g, PIN, MemSubtreeStore::new(), false);
    let mut checked = 0;
    for b in chain {
        advance(&mut reference, b, None).unwrap();
        if b.bs > opening.bs {
            advance(&mut resumed, b, None).unwrap();
        }
        if b.bs >= (t + 1) * E {
            assert_eq!(
                resumed.utxo_commitment, reference.utxo_commitment,
                "bs {}",
                b.bs
            );
            assert_eq!(
                resumed.base_triple(),
                reference.base_triple(),
                "bs {}",
                b.bs
            );
            checked += 1;
        }
    }
    assert!(checked > 40, "{checked} blocks checked");
}

#[test]
fn persisted_anchor_follows_background_folds_and_reopens_fast() {
    let mut rng = StdRng::seed_from_u64(0x0999_0001);
    let g = genesis(&mut rng, 150);
    let mut live = g.clone();
    let chain = gen_chain(&mut rng, &mut live, 1, 1..=67);
    let store = SharedStore::default();
    let handle = store.clone();
    check_anchor_after_drop(&g, &chain, store, || handle.clone());
}

#[test]
fn torn_fold_commit_keeps_old_anchor_and_is_rejected_on_reopen() {
    let mut rng = StdRng::seed_from_u64(0x0999_0002);
    let g = genesis(&mut rng, 150);
    let mut live = g.clone();
    let chain = gen_chain(&mut rng, &mut live, 1, 1..=30);
    let store = SharedStore::default();
    let mut eng = engine(&g, PIN, store.clone(), false)
        .with_persisted_anchor_meta(ANCHOR_KEY)
        .unwrap();
    for b in chain.iter().filter(|b| b.bs < 30) {
        advance(&mut eng, b, None).unwrap();
    }
    let before = store.snapshot().get_meta(ANCHOR_KEY).unwrap().unwrap();
    let (h, bs, bid, _) = decode_anchor(&before);
    assert_eq!((h, bs), (block_hash(1, 10), 10));
    assert_eq!(bid, eng.base_id);

    store.ctl.crash_at.store(store.next_call(), SeqCst);
    assert!(matches!(
        advance(&mut eng, &chain[29], None),
        Err(EpmtError::Storage(_))
    ));
    drop(eng);
    let snap = store.snapshot();
    assert_eq!(snap.get_meta(ANCHOR_KEY).unwrap().unwrap(), before);
    assert!(matches!(
        HybridPmt::reopen_from_store(PIN, snap, false, Some(&bid)),
        Err(EpmtError::IncompleteEpochCommit { epoch_id: 3 })
    ));
}

#[test]
fn rewind_below_an_epoch_opening_errors_or_lands_at_or_below_the_target() {
    let mut rng = StdRng::seed_from_u64(0x0999_0003);
    let g = genesis(&mut rng, 60);

    // Constructed at blue score 105: nothing retained lies at or below 102.
    let mut eng = HybridEpmtEngine::from_genesis(
        &g,
        PIN,
        MemSubtreeStore::new(),
        block_hash(2, 105),
        105,
        E,
        K,
        FINALITY,
        None,
    )
    .unwrap()
    .with_async_pipeline(false);
    let mut live = g.clone();
    for b in gen_chain(&mut rng, &mut live, 2, 106..=108) {
        advance(&mut eng, &b, None).unwrap();
    }
    let before = (eng.epoch_id, eng.last_blue_score, eng.utxo_commitment);
    assert!(matches!(
        eng.rewind_to_blue_score(102),
        Err(EpmtError::UndoWindowUncovered { .. })
    ));
    assert_eq!(
        (eng.epoch_id, eng.last_blue_score, eng.utxo_commitment),
        before
    );
    eng.rewind_to_blue_score(106).unwrap();
    assert_eq!(eng.last_blue_score, 106);

    // Epoch 1 opens at blue score 13, so a target of 11 lies in epoch 1 before its first block.
    let mut eng = engine(&g, PIN, MemSubtreeStore::new(), true);
    let at_genesis = eng.utxo_commitment;
    let mut live = g.clone();
    let chain = gen_chain(&mut rng, &mut live, 3, (1..=9).chain(13..=16));
    for b in &chain {
        advance(&mut eng, b, None).unwrap();
    }
    assert_eq!((eng.epoch_id, eng.opening_blue_score), (1, 13));
    eng.rewind_to_blue_score(11).unwrap();
    assert!(eng.last_blue_score <= 11);
    assert_eq!((eng.epoch_id, eng.last_blue_score), (0, 0));
    assert_eq!(eng.utxo_commitment, at_genesis);

    // Replaying forward from there matches an uninterrupted run.
    let mut fresh = engine(&g, PIN, MemSubtreeStore::new(), false);
    for b in &chain {
        advance(&mut eng, b, None).unwrap();
        advance(&mut fresh, b, None).unwrap();
        assert_eq!(eng.utxo_commitment, fresh.utxo_commitment, "bs {}", b.bs);
    }
}

#[cfg(unix)]
#[test]
fn spill_writes_are_all_or_nothing() {
    use std::os::unix::fs::PermissionsExt;

    let mut rng = StdRng::seed_from_u64(0x0999_0004);
    let g = genesis(&mut rng, 120);
    let mut live = g.clone();
    let chain = gen_chain(&mut rng, &mut live, 4, 1..=35);
    let dir = tmp_dir("spill_all_or_nothing");
    let store = SharedStore::default();
    let mut eng = engine(&g, PIN, store.clone(), false)
        .with_delta_spill_dir(&dir, 0)
        .unwrap();
    let mut reference = engine(&g, PIN, MemSubtreeStore::new(), false);
    let state =
        |e: &HybridEpmtEngine<SharedStore>| (e.epoch_id, e.last_blue_score, e.utxo_commitment);

    for b in chain.iter().filter(|b| b.bs <= 14) {
        advance(&mut eng, b, None).unwrap();
        advance(&mut reference, b, None).unwrap();
    }
    // Torn bytes past the logical end of the spill file, as an interrupted append leaves them:
    // the next record is written at its offset and the file is cut there, so the fold of this
    // window at blue score 30 (checked below) reads clean records.
    let spill = dir.join("delta_ep_1.bin");
    std::fs::OpenOptions::new()
        .append(true)
        .open(&spill)
        .and_then(|mut f| std::io::Write::write_all(&mut f, b"torn record bytes"))
        .unwrap();
    advance(&mut eng, &chain[14], None).unwrap();
    advance(&mut reference, &chain[14], None).unwrap();
    for b in chain.iter().filter(|b| (16..=19).contains(&b.bs)) {
        advance(&mut eng, b, None).unwrap();
        advance(&mut reference, b, None).unwrap();
        assert_eq!(eng.utxo_commitment, reference.utxo_commitment);
    }

    // Boundary block whose spill append fails: nothing changes, and the spill path survives.
    let boundary = &chain[19];
    assert_eq!(boundary.bs, 20);
    let before = state(&eng);
    let len = std::fs::metadata(&spill).unwrap().len();
    std::fs::set_permissions(&spill, std::fs::Permissions::from_mode(0o444)).unwrap();
    assert!(advance(&mut eng, boundary, None).is_err());
    std::fs::set_permissions(&spill, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert_eq!(state(&eng), before);
    assert_eq!(std::fs::metadata(&spill).unwrap().len(), len);

    // Boundary block whose fold commit fails: the staged append is undone.
    store.ctl.fail_at.store(store.next_call(), SeqCst);
    assert!(advance(&mut eng, boundary, None).is_err());
    assert_eq!(state(&eng), before);
    assert_eq!(std::fs::metadata(&spill).unwrap().len(), len);

    // The retry succeeds and stays in step with the reference.
    for b in chain.iter().filter(|b| b.bs >= 20) {
        advance(&mut eng, b, None).unwrap();
        advance(&mut reference, b, None).unwrap();
        assert_eq!(
            eng.utxo_commitment, reference.utxo_commitment,
            "bs {}",
            b.bs
        );
        assert_eq!(eng.base_triple(), reference.base_triple(), "bs {}", b.bs);
    }
    drop(eng);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn drop_and_shutdown_join_the_background_fold() {
    let mut rng = StdRng::seed_from_u64(0x0999_0005);
    let g = genesis(&mut rng, 80);
    let mut live = g.clone();
    let chain = gen_chain(&mut rng, &mut live, 5, 1..=10);
    for use_shutdown in [false, true] {
        let store = SharedStore::default();
        let mut eng = engine(&g, PIN, store.clone(), true);
        for b in &chain[..9] {
            advance(&mut eng, b, None).unwrap();
        }
        // The boundary spawns a fold whose commit takes 300 ms.
        store.ctl.delay_ms.store(300, SeqCst);
        advance(&mut eng, &chain[9], None).unwrap();
        assert!(!eng.is_fold_ready());
        let done = store.ctl.done.load(SeqCst);
        if use_shutdown {
            eng.shutdown().unwrap();
        } else {
            drop(eng);
        }
        assert_eq!(
            store.ctl.done.load(SeqCst),
            done + 1,
            "shutdown={use_shutdown}"
        );
    }
}

#[test]
fn a_panicking_background_fold_is_returned_as_an_error() {
    let mut rng = StdRng::seed_from_u64(0x0999_0006);
    let g = genesis(&mut rng, 80);
    let mut live = g.clone();
    let chain = gen_chain(&mut rng, &mut live, 6, 1..=20);
    let store = SharedStore::default();
    store.ctl.panic_in_fold_thread.store(true, SeqCst);
    let mut eng = engine(&g, PIN, store, true);
    for b in &chain[..19] {
        advance(&mut eng, b, None).unwrap();
    }
    match advance(&mut eng, &chain[19], None) {
        Err(EpmtError::FoldPanicked(msg)) => assert!(msg.contains("injected panic"), "{msg}"),
        other => panic!("expected FoldPanicked, got {other:?}"),
    }
}

#[test]
fn stale_spill_files_are_removed_when_the_spill_dir_is_attached() {
    let mut rng = StdRng::seed_from_u64(0x0999_0007);
    let g = genesis(&mut rng, 40);
    let dir = tmp_dir("stale_spill");
    std::fs::write(dir.join("delta_ep_7.bin"), b"left by an earlier run").unwrap();
    std::fs::create_dir_all(dir.join("delta_ep_3.bin.part")).unwrap();
    std::fs::write(dir.join("delta_ep_3.bin.part").join("00"), b"x").unwrap();
    std::fs::write(dir.join("unrelated.txt"), b"keep").unwrap();
    let eng = engine(&g, PIN, MemSubtreeStore::new(), false)
        .with_delta_spill_dir(&dir, 0)
        .unwrap();
    assert_eq!(names_in(&dir), vec!["unrelated.txt".to_string()]);
    drop(eng);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Churn block: spends every coin `prev` created and creates `n` new ones, so whole blocks
/// cancel inside an epoch window.
fn churn_block(
    rng: &mut StdRng,
    live: &mut BTreeMap<Key, Vec<u8>>,
    prev: &[(Key, Vec<u8>)],
    bs: u64,
    n: usize,
) -> Block {
    let rems: Vec<Key> = prev.iter().map(|(k, _)| *k).collect();
    for k in &rems {
        live.remove(k);
    }
    let mut adds = Vec::with_capacity(n);
    while adds.len() < n {
        let (k, e) = rand_utxo(rng, bs);
        if !live.contains_key(&k) && !rems.contains(&k) {
            live.insert(k, e.clone());
            adds.push((k, e));
        }
    }
    Block {
        hash: block_hash(9, bs),
        bs,
        rems,
        adds,
    }
}

#[test]
fn spilled_and_streamed_fold_matches_in_memory_fold() {
    // Pin depths 4, 6 and 9 fold 16, 4 and 1 `key[0]` buckets per group.
    for (seed, pin) in [(0x0999_0010u64, 4u16), (0x0999_0011, 6), (0x0999_0012, 9)] {
        for async_pipeline in [false, true] {
            let mut rng = StdRng::seed_from_u64(seed);
            let g = genesis(&mut rng, 300);
            let mut live = g.clone();
            let mut chain = gen_chain(&mut rng, &mut live, 9, 1..=19);
            // Epochs 2 and 3: heavy churn, over 4,096 events per window, mostly cancelling.
            let mut prev: Vec<(Key, Vec<u8>)> = Vec::new();
            for bs in 20..=39 {
                let b = churn_block(&mut rng, &mut live, &prev, bs, 300);
                prev = b.adds.clone();
                chain.push(b);
            }
            chain.extend(gen_chain(&mut rng, &mut live, 9, 40..=59));

            let dir = tmp_dir(&format!("spill_parity_{pin}_{async_pipeline}"));
            let (m_mem, m_spill) = (Arc::new(Meter::new()), Arc::new(Meter::new()));
            let mut mem = engine(&g, pin, MemSubtreeStore::new(), async_pipeline);
            let mut spill = engine(&g, pin, MemSubtreeStore::new(), async_pipeline)
                .with_delta_spill_dir(&dir, 0)
                .unwrap();
            for b in &chain {
                advance(&mut mem, b, Some(&m_mem)).unwrap();
                advance(&mut spill, b, Some(&m_spill)).unwrap();
                assert_eq!(
                    spill.utxo_commitment, mem.utxo_commitment,
                    "pin {pin} bs {}",
                    b.bs
                );
                assert_eq!(
                    spill.base_triple(),
                    mem.base_triple(),
                    "pin {pin} bs {}",
                    b.bs
                );
                assert_eq!(
                    spill.cancelled_total, mem.cancelled_total,
                    "pin {pin} bs {}",
                    b.bs
                );
            }
            assert!(mem.cancelled_total > 4_000, "{}", mem.cancelled_total);
            mem.shutdown().unwrap();
            spill.shutdown().unwrap();
            let (a, b) = (m_mem.snapshot(), m_spill.snapshot());
            assert_eq!(
                (a.crit_comp, a.bg_comp, a.crit_hashes, a.bg_hashes),
                (b.crit_comp, b.bg_comp, b.crit_hashes, b.bg_hashes),
                "pin {pin} async {async_pipeline}"
            );
            assert!(names_in(&dir).iter().all(|n| !n.ends_with(".part")));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[test]
fn spilled_fold_rejects_remove_then_add_like_in_memory_fold() {
    for async_pipeline in [false, true] {
        let mut rng = StdRng::seed_from_u64(0x0999_0013);
        let g = genesis(&mut rng, 100);
        let mut live = g.clone();
        let mut chain = gen_chain(&mut rng, &mut live, 10, 1..=11);
        // Spend a coin at blue score 12 and create the same outpoint again at 15: both lie in
        // the window folded at the epoch-3 boundary.
        let victim = *live.keys().next().unwrap();
        live.remove(&victim);
        chain.push(Block {
            hash: block_hash(10, 12),
            bs: 12,
            rems: vec![victim],
            adds: Vec::new(),
        });
        chain.extend(gen_chain(&mut rng, &mut live, 10, 13..=14));
        let (_, e) = rand_utxo(&mut rng, 15);
        chain.push(Block {
            hash: block_hash(10, 15),
            bs: 15,
            rems: Vec::new(),
            adds: vec![(victim, e)],
        });
        chain.extend(gen_chain(&mut rng, &mut live, 10, 16..=30));

        let dir = tmp_dir(&format!("spill_recreate_{async_pipeline}"));
        let mut mem = engine(&g, PIN, MemSubtreeStore::new(), async_pipeline);
        let mut spill = engine(&g, PIN, MemSubtreeStore::new(), async_pipeline)
            .with_delta_spill_dir(&dir, 0)
            .unwrap();
        for b in chain.iter().filter(|b| b.bs < 30) {
            advance(&mut mem, b, None).unwrap();
            advance(&mut spill, b, None).unwrap();
        }
        let spill_file = dir.join("delta_ep_2.bin");
        let len = std::fs::metadata(&spill_file).unwrap().len();
        let before = (spill.epoch_id, spill.last_blue_score, spill.utxo_commitment);
        let last = chain.last().unwrap();
        // Both name the block that re-created the spent outpoint, not the boundary block.
        let named = EpmtError::InvalidBlockDiff {
            block_hash: block_hash(10, 15),
            blue_score: 15,
            reason: Box::new(EpmtError::RecreatedSpentKey),
        };
        assert_eq!(advance(&mut mem, last, None), Err(named.clone()));
        assert_eq!(advance(&mut spill, last, None), Err(named));
        assert_eq!(
            (spill.epoch_id, spill.last_blue_score, spill.utxo_commitment),
            before
        );
        assert_eq!(std::fs::metadata(&spill_file).unwrap().len(), len);
        drop(spill);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(feature = "rocksdb")]
mod rocks {
    use super::*;
    use kaspa_epmt::RocksSubtreeStore;

    fn sst_leftovers(dir: &Path) -> Vec<String> {
        names_in(dir)
            .into_iter()
            .filter(|n| n.starts_with("bulk_load_"))
            .collect()
    }

    #[test]
    fn bulk_load_leaves_no_sst_behind_and_stale_ones_are_removed_on_open() {
        let mut rng = StdRng::seed_from_u64(0x0999_0020);
        let dir = tmp_dir("rocks_bulk_sst");
        let db = dir.join("db");
        drop(RocksSubtreeStore::open(&db, 8).unwrap());
        std::fs::write(db.join("bulk_load_4242.sst"), b"left by a crashed load").unwrap();

        let store = RocksSubtreeStore::open(&db, 8).unwrap();
        assert!(sst_leftovers(&db).is_empty());
        assert!(store.is_empty().unwrap());
        let coins: Vec<(Key, Vec<u8>)> = (0..12_000).map(|_| rand_utxo(&mut rng, 0)).collect();
        let hyb = HybridPmt::from_unsorted_iter(coins, 11, store, None, Phase::Unmetered).unwrap();
        assert!(
            hyb.store.page_count() >= 1024,
            "SST bulk-load path not taken"
        );
        assert!(sst_leftovers(&db).is_empty());
        let bid = base_id_of(&hyb);
        drop(hyb);
        let reopened = HybridPmt::reopen_from_store(
            11,
            RocksSubtreeStore::open(&db, 8).unwrap(),
            true,
            Some(&bid),
        )
        .unwrap();
        assert!(!reopened.store.is_empty().unwrap());
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rocks_anchor_follows_background_folds_and_reopens_fast() {
        let mut rng = StdRng::seed_from_u64(0x0999_0021);
        let g = genesis(&mut rng, 150);
        let mut live = g.clone();
        let chain = gen_chain(&mut rng, &mut live, 1, 1..=67);
        let dir = tmp_dir("rocks_anchor");
        let db = dir.join("db");
        let store = RocksSubtreeStore::open(&db, 8).unwrap();
        check_anchor_after_drop(&g, &chain, store, || {
            RocksSubtreeStore::open(&db, 8).unwrap()
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rocks_crash_between_chunks_keeps_old_anchor_and_is_rejected_on_reopen() {
        let mut rng = StdRng::seed_from_u64(0x0999_0022);
        let g = genesis(&mut rng, 150);
        let mut live = g.clone();
        let chain = gen_chain(&mut rng, &mut live, 1, 1..=30);
        let dir = tmp_dir("rocks_crash");
        let db = dir.join("db");
        let mut eng = engine(&g, PIN, RocksSubtreeStore::open(&db, 8).unwrap(), false)
            .with_persisted_anchor_meta(ANCHOR_KEY)
            .unwrap();
        for b in chain.iter().filter(|b| b.bs < 30) {
            advance(&mut eng, b, None).unwrap();
        }
        let hyb = eng.hybrid_mut_if_idle().unwrap();
        let before = hyb.store.get_meta(ANCHOR_KEY).unwrap().unwrap();
        let (_, bs, bid, _) = decode_anchor(&before);
        assert_eq!(bs, 10);
        // One-byte chunks: the fold stops right after its first chunk is written.
        hyb.store.simulate_crash_after_chunks_for_test(1, 1);
        assert!(matches!(
            advance(&mut eng, &chain[29], None),
            Err(EpmtError::Storage(_))
        ));
        drop(eng);
        let store = RocksSubtreeStore::open(&db, 8).unwrap();
        assert_eq!(store.get_meta(ANCHOR_KEY).unwrap().unwrap(), before);
        assert!(matches!(
            HybridPmt::reopen_from_store(PIN, store, false, Some(&bid)),
            Err(EpmtError::IncompleteEpochCommit { epoch_id: 3 })
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
