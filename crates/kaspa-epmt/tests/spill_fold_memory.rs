//! Peak heap of a spilled epoch fold, measured with a counting global allocator. The fold
//! streams the spill file into `key[0]` partitions and nets one page-aligned group at a time,
//! so its peak is a small fraction of the spill file rather than a multiple of it. This binary
//! holds a single test so no other test's allocations are counted.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use kaspa_epmt::{encode_entry, make_key, HybridEpmtEngine, Key, MemSubtreeStore};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};

struct Counting;

static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(n: usize) {
    let c = CUR.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(c, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l);
        if !p.is_null() {
            grow(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            grow(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
        CUR.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        let q = System.realloc(p, l, new_size);
        if !q.is_null() {
            if new_size >= l.size() {
                grow(new_size - l.size());
            } else {
                CUR.fetch_sub(l.size() - new_size, Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

const E: u64 = 40;
const PIN: u16 = 10;

fn rand_utxo(rng: &mut StdRng, daa: u64) -> (Key, Vec<u8>) {
    let txid: [u8; 32] = rng.gen();
    let mut script = [0u8; 34];
    rng.fill_bytes(&mut script);
    let entry = encode_entry(
        rng.gen_range(1..1_000_000_000),
        daa,
        false,
        0,
        None,
        &script,
    );
    (make_key(&txid, 0), entry)
}

#[test]
fn spilled_fold_peak_heap_is_a_fraction_of_the_spill_file() {
    let mut rng = StdRng::seed_from_u64(0x0999_0030);
    let genesis: BTreeMap<Key, Vec<u8>> = (0..2_000).map(|_| rand_utxo(&mut rng, 0)).collect();
    let dir = std::env::temp_dir().join(format!("epmt_v099_spill_memory_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut eng = HybridEpmtEngine::from_genesis(
        &genesis,
        PIN,
        MemSubtreeStore::new(),
        [0u8; 32],
        0,
        E,
        2,
        432_000,
        None,
    )
    .unwrap()
    .with_async_pipeline(false)
    .with_delta_spill_dir(&dir, 0)
    .unwrap();

    // Window (0, 40]: every block spends all coins the previous block created and creates its
    // own, so nearly the whole spill file cancels. Blocks 40 to 80 are small, so the boundary
    // block at 80 (which folds that window) does little work of its own.
    let mut prev: Vec<Key> = Vec::new();
    for bs in 1..=80u64 {
        let n = if bs < 40 { 6_500 } else { 2 };
        let adds: Vec<(Key, Vec<u8>)> = (0..n).map(|_| rand_utxo(&mut rng, bs)).collect();
        let mut hash = [0u8; 32];
        hash[0..8].copy_from_slice(&bs.to_le_bytes());
        if bs == 80 {
            let spill = std::fs::metadata(dir.join("delta_ep_0.bin")).unwrap().len() as usize;
            let cancelled_before = eng.cancelled_total;
            let base = CUR.load(Relaxed);
            PEAK.store(base, Relaxed);
            eng.advance_block(hash, bs, &prev, &adds, None).unwrap();
            let peak = PEAK.load(Relaxed) - base;
            println!(
                "spill file {:.1} MiB, fold peak heap {:.2} MiB ({:.1}% of the file), {} cancelled",
                spill as f64 / 1_048_576.0,
                peak as f64 / 1_048_576.0,
                100.0 * peak as f64 / spill as f64,
                eng.cancelled_total - cancelled_before
            );
            assert!(spill > 24 * 1_048_576, "spill file only {spill} bytes");
            assert!(eng.cancelled_total - cancelled_before > 200_000);
            assert!(
                peak < spill / 4,
                "peak {peak} bytes for a {spill}-byte spill file"
            );
        } else {
            eng.advance_block(hash, bs, &prev, &adds, None).unwrap();
        }
        prev = adds.into_iter().map(|(k, _)| k).collect();
    }
    drop(eng);
    let _ = std::fs::remove_dir_all(&dir);
}
