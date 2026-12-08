//! The recommended pin depth keeps pages within a bounded leaf range, and the pin depth is local
//! storage layout only: every commitment and hash count is the same at any depth.

use std::collections::{BTreeMap, BTreeSet};

use kaspa_epmt::{
    batch_fold, build_pmt_from_map, compute_leaf_hash, encode_entry, make_key,
    recommended_pin_depth, root_triple, top_bits, FoldOp, HybridPmt, Key, MemSubtreeStore, Meter,
    Phase, SubtreeStore, MAX_LEAVES_PER_PAGE, MAX_PIN_DEPTH, MIN_RECOMMENDED_PIN_DEPTH,
};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};

#[test]
fn recommended_pin_depth_known_sizes() {
    assert_eq!(MIN_RECOMMENDED_PIN_DEPTH, 16);
    assert_eq!(MAX_PIN_DEPTH, 24);
    assert_eq!(MAX_LEAVES_PER_PAGE, 32);
    assert_eq!(recommended_pin_depth(0), 16);
    assert_eq!(recommended_pin_depth(1), 16);
    assert_eq!(recommended_pin_depth(1_000_000), 16);
    assert_eq!(recommended_pin_depth(1 << 21), 16);
    assert_eq!(recommended_pin_depth((1 << 21) + 1), 17);
    assert_eq!(recommended_pin_depth(3_000_000), 17);
    assert_eq!(recommended_pin_depth(5_000_000), 18);
    assert_eq!(recommended_pin_depth(10_000_000), 19);
    assert_eq!(recommended_pin_depth(50_000_000), 21);
    assert_eq!(recommended_pin_depth(100_000_000), 22);
    assert_eq!(recommended_pin_depth(1 << 29), 24);
    assert_eq!(recommended_pin_depth((1 << 29) + 1), 24);
    assert_eq!(recommended_pin_depth(u64::MAX), 24);
}

/// Coin counts around every power of two from 1 to 2^63, plus random ones.
fn sample_counts() -> Vec<u64> {
    let mut v = vec![0u64, u64::MAX];
    for b in 0..64u32 {
        let p = 1u64 << b;
        v.extend([p - 1, p, p.saturating_add(1)]);
        v.push(p.saturating_add(p / 2));
    }
    let mut rng = StdRng::seed_from_u64(0x7069_6e64);
    for _ in 0..10_000 {
        v.push(rng.gen_range(0..1u64 << 34));
    }
    v.sort_unstable();
    v.dedup();
    v
}

#[test]
fn recommended_pin_depth_is_monotone_and_bounded() {
    let counts = sample_counts();
    let mut prev = 0u16;
    for &n in &counts {
        let l = recommended_pin_depth(n);
        assert!((MIN_RECOMMENDED_PIN_DEPTH..=MAX_PIN_DEPTH).contains(&l), "n={n} L={l}");
        assert!(l >= prev, "not monotone at n={n}: {l} after {prev}");
        prev = l;
    }
}

#[test]
fn recommended_pin_depth_keeps_pages_within_leaf_range() {
    let lo = MAX_LEAVES_PER_PAGE / 2;
    for n in sample_counts() {
        let l = recommended_pin_depth(n);
        let pages = 1u128 << l;
        let n = n as u128;
        let max = MAX_LEAVES_PER_PAGE as u128;
        if n <= max << MIN_RECOMMENDED_PIN_DEPTH {
            assert_eq!(l, MIN_RECOMMENDED_PIN_DEPTH, "n={n}");
        } else if n <= max << MAX_PIN_DEPTH {
            // Average leaves per page n / 2^L lies in (16, 32].
            assert!(n <= max * pages, "n={n} L={l}: more than {max} leaves per page");
            assert!(n > lo as u128 * pages, "n={n} L={l}: {lo} leaves per page or fewer");
        } else {
            assert_eq!(l, MAX_PIN_DEPTH, "n={n}");
        }
        // The smallest depth that keeps the average at or under the maximum, within the bounds.
        if l > MIN_RECOMMENDED_PIN_DEPTH && l < MAX_PIN_DEPTH {
            assert!(n > max * (pages / 2), "n={n} L={l} is not the smallest depth");
        }
    }
}

fn random_entry(rng: &mut StdRng, daa: u64) -> Vec<u8> {
    let mut script = vec![0u8; if rng.gen::<bool>() { 34 } else { 96 }];
    rng.fill_bytes(&mut script);
    let cov: Option<[u8; 32]> = if rng.gen::<bool>() { Some(rng.gen()) } else { None };
    encode_entry(rng.gen_range(1..1_000_000), daa, false, 0, cov.as_ref(), &script)
}

fn random_set(rng: &mut StdRng, n: usize) -> BTreeMap<Key, Vec<u8>> {
    let mut m = BTreeMap::new();
    while m.len() < n {
        let txid: [u8; 32] = rng.gen();
        let e = random_entry(rng, 0);
        m.insert(make_key(&txid, rng.gen_range(0..4)), e);
    }
    m
}

/// One epoch of changes: removes every `stride`th live coin and adds `adds` new ones.
fn epoch_ops(
    rng: &mut StdRng,
    live: &mut BTreeMap<Key, Vec<u8>>,
    ep: u64,
    stride: usize,
    adds: usize,
) -> Vec<FoldOp> {
    let mut ops = Vec::new();
    let gone: Vec<Key> = live.keys().copied().step_by(stride).collect();
    for k in gone {
        live.remove(&k);
        ops.push(FoldOp::remove(k));
    }
    let mut added = 0;
    while added < adds {
        let txid: [u8; 32] = rng.gen();
        let k = make_key(&txid, 0);
        if live.contains_key(&k) {
            continue;
        }
        let e = random_entry(rng, ep);
        let lh = compute_leaf_hash(&k, &e, None, Phase::Unmetered).unwrap();
        ops.push(FoldOp::add(k, e.len() as u32, lh));
        live.insert(k, e);
        added += 1;
    }
    ops.sort_unstable_by(|a, b| a.key.cmp(&b.key));
    ops
}

#[test]
fn commitments_and_hash_counts_do_not_depend_on_pin_depth() {
    let mut rng = StdRng::seed_from_u64(0x2026_1207);
    let init = random_set(&mut rng, 3_000);
    let m_full = Meter::new();
    let mut full = build_pmt_from_map(&init, Some(&m_full), Phase::Background).unwrap();
    let depths = [1u16, 8, 16, recommended_pin_depth(init.len() as u64), 20, 24];
    let meters: Vec<Meter> = depths.iter().map(|_| Meter::new()).collect();
    let mut hybs: Vec<HybridPmt<MemSubtreeStore>> = depths
        .iter()
        .zip(&meters)
        .map(|(&l, m)| {
            HybridPmt::from_map(&init, l, MemSubtreeStore::new(), Some(m), Phase::Background)
                .unwrap()
        })
        .collect();
    for (h, m) in hybs.iter().zip(&meters) {
        assert_eq!(h.root_triple(), root_triple(full.as_ref()));
        assert_eq!(m.snapshot().bg_comp, m_full.snapshot().bg_comp);
    }
    let mut live = init;
    for ep in 1..=4u64 {
        let ops = epoch_ops(&mut rng, &mut live, ep, 7, 300);
        m_full.reset();
        full = batch_fold(full.as_ref(), &ops, Some(&m_full), Phase::Background).unwrap();
        for (h, m) in hybs.iter_mut().zip(&meters) {
            m.reset();
            let t = h
                .batch_fold_epoch(ep, &ops, Some(m), Phase::Background, true)
                .unwrap();
            assert_eq!(t, root_triple(full.as_ref()), "L={}", h.top.pin_depth);
            assert_eq!(m.snapshot().bg_comp, m_full.snapshot().bg_comp, "L={}", h.top.pin_depth);
            assert_eq!(m.snapshot().crit_comp, m_full.snapshot().crit_comp);
        }
    }
}

#[test]
fn fold_io_counts_the_pages_a_fold_reads_and_writes() {
    let mut rng = StdRng::seed_from_u64(0x666f_6c64);
    let init = random_set(&mut rng, 4_000);
    for l in [4u16, 8, 12] {
        let mut hyb =
            HybridPmt::from_map(&init, l, MemSubtreeStore::new(), None, Phase::Unmetered).unwrap();
        let mut live = init.clone();
        let mut r2 = StdRng::seed_from_u64(u64::from(l));
        let ops = epoch_ops(&mut r2, &mut live, 1, 11, 200);
        let before: BTreeMap<u32, usize> = hyb
            .store
            .scan_pages()
            .unwrap()
            .into_iter()
            .map(|(b, p)| (b, p.len()))
            .collect();
        hyb.batch_fold_epoch(1, &ops, None, Phase::Unmetered, true).unwrap();
        let io = hyb.last_fold_io;
        let after: BTreeMap<u32, usize> = hyb
            .store
            .scan_pages()
            .unwrap()
            .into_iter()
            .map(|(b, p)| (b, p.len()))
            .collect();
        let touched: BTreeSet<u32> = ops.iter().map(|o| top_bits(&o.key, l)).collect();
        let read: Vec<u32> = touched.iter().copied().filter(|b| before.contains_key(b)).collect();
        let written: Vec<u32> = touched.iter().copied().filter(|b| after.contains_key(b)).collect();
        let deleted = read.iter().filter(|b| !after.contains_key(b)).count();
        assert_eq!(io.pages_read, read.len() as u64, "L={l}");
        assert_eq!(io.bytes_read, read.iter().map(|b| before[b] as u64).sum::<u64>());
        assert_eq!(io.pages_written, written.len() as u64, "L={l}");
        assert_eq!(io.bytes_written, written.iter().map(|b| after[b] as u64).sum::<u64>());
        assert_eq!(io.pages_deleted, deleted as u64);
        assert_eq!(io.pages_after, hyb.store.page_count() as u64);
        assert!(io.undo_bytes > 0);
        // An empty fold writes no page.
        hyb.batch_fold_epoch(2, &[], None, Phase::Unmetered, true).unwrap();
        assert_eq!(hyb.last_fold_io.pages_written, 0);
        assert_eq!(hyb.last_fold_io.bytes_written, 0);
        assert_eq!(hyb.last_fold_io.pages_after, hyb.store.page_count() as u64);
    }
}
