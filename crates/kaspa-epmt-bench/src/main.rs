#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use kaspa_epmt::{
    batch_fold, build_pmt_from_map, compute_base_id, compute_base_id_from_triple, compute_leaf_hash, encode_entry,
    flush_background_reaper, make_key, recommended_pin_depth, snapshot_sync_to_hybrid,
    validate_epoch_width, EpmtState,
    FoldOp, Hash32, HonestSnapshotPeer, HybridEpmtEngine, HybridPmt, Key, MemSubtreeStore, Meter,
    Phase, SnapshotBudget, SnapshotPeer, SubtreeStore, TreeNode, KASPA_FINALITY_DEPTH_10BPS,
};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};

#[derive(Parser, Debug)]
#[command(name = "kaspa-epmt-bench")]
#[command(about = "Standalone E-PMT v0.9.10 (spec v2.4, Async HybridEpmtEngine + Streaming IBD + Cold Reopen) benchmark")]
struct Args {
    #[arg(long, default_value_t = 100_000)]
    coins: usize,
    #[arg(long, default_value_t = 250)]
    blocks: usize,
    /// Integer epoch width E (`epoch_id = blue_score / E`, e.g. 1000 divides 432,000 finality depth)
    #[arg(long, default_value_t = 50)]
    epoch_width: u64,
    #[arg(long, default_value_t = 0)]
    ghostdag_k: u64,
    #[arg(long, default_value_t = KASPA_FINALITY_DEPTH_10BPS)]
    finality_depth: u64,
    #[arg(long, default_value_t = 500)]
    muts: usize,
    #[arg(long, default_value_t = 0.70)]
    recent_prob: f64,
    #[arg(long, default_value_t = 0)]
    grind_bits: u16,
    #[arg(long, default_value_t = 32)]
    grind_keys: usize,
    /// Pinned-subtree depth `L` (`1..=24`); 0 picks `recommended_pin_depth(coins)`
    #[arg(long, default_value_t = 0)]
    hybrid_pin_depth: u16,
    /// Optional simulated inter-block pacing in ms (e.g. 100 = 10 BPS; 10 = 100 BPS (projection, above the 1 to 32 BPS defined in rusty-kaspa); 0 = tight loop)
    #[arg(long, default_value_t = 0)]
    block_interval_ms: u64,
    #[arg(long, default_value_t = 20261206)]
    seed: u64,
    #[arg(long, default_value_t = false)]
    skip_per_block_pmt: bool,
    /// Optional RocksDB directory for Incremental Hybrid SubtreeStore (requires `--features rocksdb`)
    #[arg(long)]
    rocksdb_path: Option<PathBuf>,
    /// RocksDB LRU block cache size in MB
    #[arg(long, default_value_t = 128)]
    rocksdb_cache_mb: usize,
    /// Timing mode: run only the Async Hybrid engine, so its epoch-boundary latency is not mixed with
    /// the in-RAM engine's fold on the shared fold pool. Skips the in-RAM engine, the hash-count
    /// parity check, streaming IBD and cold reopen, and prints a TIMING line.
    #[arg(long, default_value_t = false)]
    hybrid_only: bool,
    /// Timing mode: run the timed block loop with no hash meter (hash counts are then not reported)
    /// and print a TIMING line.
    #[arg(long, default_value_t = false)]
    no_meter: bool,
}

struct PerBlockPmt {
    tree: Option<Arc<TreeNode>>,
}

impl PerBlockPmt {
    fn new(utxos: &BTreeMap<Key, Vec<u8>>, meter: &Meter) -> Self {
        let tree = build_pmt_from_map(utxos, Some(meter), Phase::Background).unwrap();
        Self { tree }
    }

    fn apply_block(&mut self, removals: &[Key], additions: &[(Key, Vec<u8>)], meter: &Meter) {
        let mut ops = Vec::with_capacity(removals.len() + additions.len());
        for &k in removals {
            ops.push(FoldOp::remove(k));
        }
        for (k, e) in additions {
            let lh = compute_leaf_hash(k, e, Some(meter), Phase::Critical).unwrap();
            ops.push(FoldOp::add(*k, e.len() as u32, lh));
        }
        ops.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        self.tree = batch_fold(self.tree.as_ref(), &ops, Some(meter), Phase::Critical).unwrap();
        let _ = compute_base_id(self.tree.as_ref(), Some(meter), Phase::Critical).unwrap();
    }
}

fn rand_utxo(rng: &mut StdRng, daa: u64, txid: Option<[u8; 32]>, idx: u32) -> (Key, Vec<u8>) {
    let t = txid.unwrap_or_else(|| rng.gen());
    let mut script = [0u8; 34];
    rng.fill_bytes(&mut script);
    let cov: Option<[u8; 32]> = if idx == 0 && rng.gen::<f64>() < 0.2 {
        Some(rng.gen())
    } else {
        None
    };
    let entry = encode_entry(
        rng.gen_range(1..100_000_000_000),
        daa,
        false,
        0,
        cov.as_ref(),
        &script,
    );
    (make_key(&t, idx), entry)
}

fn make_ground_txid(rng: &mut StdRng, prefix: &[u8; 32], bits: u16) -> [u8; 32] {
    let mut buf: [u8; 32] = rng.gen();
    let full = (bits / 8) as usize;
    let rem = (bits % 8) as u8;
    buf[..full].copy_from_slice(&prefix[..full]);
    if rem > 0 {
        let mask = 0xFFu8 << (8 - rem);
        buf[full] = (prefix[full] & mask) | (buf[full] & !mask);
    }
    buf
}

fn block_hash_for(seq: u64) -> Hash32 {
    let d = blake2b_simd::Params::new()
        .hash_length(32)
        .hash(&seq.to_le_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_bytes());
    out
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx]
}

fn fmt_bytes(b: usize) -> String {
    if b < 1024 * 1024 {
        format!("{:.1} KB", b as f64 / 1024.0)
    } else {
        format!("{:.2} MB", b as f64 / (1024.0 * 1024.0))
    }
}

fn run_with_store<S, FReopen>(
    args: &Args,
    mut rng: StdRng,
    init_utxos: BTreeMap<Key, Vec<u8>>,
    grind_prefixes: Vec<[u8; 32]>,
    mut grind_live: Vec<Key>,
    hyb_store: S,
    backend_label: &str,
    reopen_fn: FReopen,
) where
    S: SubtreeStore + 'static,
    FReopen: FnOnce(HybridPmt<S>) -> (f64, f64),
{
    let trace = std::env::var("EPMT_TRACE").is_ok();
    let gen_bh = block_hash_for(0);
    let t_init = Instant::now();

    let m_pmt = Meter::new();
    let m_epmt = Arc::new(Meter::new());
    let m_hyb = Arc::new(Meter::new());

    let mut pmt_blk = if args.skip_per_block_pmt {
        None
    } else {
        Some(PerBlockPmt::new(&init_utxos, &m_pmt))
    };
    let mut epmt = if args.hybrid_only {
        None
    } else {
        Some(
            EpmtState::from_genesis(
                &init_utxos,
                gen_bh,
                0,
                args.epoch_width,
                args.ghostdag_k,
                args.finality_depth,
                Some(&m_epmt),
            )
            .unwrap(),
        )
    };
    let mut hyb_engine = HybridEpmtEngine::from_genesis(
        &init_utxos,
        args.hybrid_pin_depth,
        hyb_store,
        gen_bh,
        0,
        args.epoch_width,
        args.ghostdag_k,
        args.finality_depth,
        Some(&m_hyb),
    )
    .unwrap();
    if let Some(ref e) = epmt {
        assert_eq!(e.utxo_commitment, hyb_engine.utxo_commitment);
    }
    let blk_meter = |m: &Arc<Meter>| if args.no_meter { None } else { Some(Arc::clone(m)) };

    println!(
        "Initialized ({backend_label}) in {:.2}s | Hybrid TopArena RAM: {}",
        t_init.elapsed().as_secs_f64(),
        fmt_bytes(hyb_engine.hybrid_if_idle().unwrap().top.ram_bytes())
    );

    m_pmt.reset();
    m_epmt.reset();
    m_hyb.reset();

    let mut live = init_utxos;
    let mut live_vec: Vec<Key> = live.keys().copied().collect();
    let mut key_pos: HashMap<Key, usize> = live_vec
        .iter()
        .enumerate()
        .map(|(i, k)| (*k, i))
        .collect();
    let ring_cap = (args.muts * args.epoch_width as usize).max(4096);
    let mut recent_ring: VecDeque<Key> = VecDeque::with_capacity(ring_cap);

    let mut lat_pmt_us = Vec::with_capacity(args.blocks);
    let mut lat_epmt_us = Vec::with_capacity(args.blocks);
    let mut lat_hyb_us = Vec::with_capacity(args.blocks);

    let mut total_spends = 0u64;
    let mut total_creates = 0u64;
    let t_loop = Instant::now();

    for b in 1..=(args.blocks as u64) {
        let block_start = Instant::now();
        let bh = block_hash_for(b);
        let n_spends = args.muts / 2;
        let n_creates = args.muts - n_spends;
        let mut rem_keys = Vec::with_capacity(n_spends);
        let mut chosen: HashSet<Key> = HashSet::with_capacity(n_spends);

        if args.grind_bits > 0 && !grind_live.is_empty() {
            for gk in grind_live.drain(..).take(n_spends) {
                if live.contains_key(&gk) && chosen.insert(gk) {
                    rem_keys.push(gk);
                }
            }
        }

        while rem_keys.len() < n_spends && chosen.len() < live_vec.len() {
            let mut pick = None;
            if !recent_ring.is_empty() && rng.gen::<f64>() < args.recent_prob {
                let cand = recent_ring[rng.gen_range(0..recent_ring.len())];
                if live.contains_key(&cand) && !chosen.contains(&cand) {
                    pick = Some(cand);
                }
            }
            if pick.is_none() {
                let cand = live_vec[rng.gen_range(0..live_vec.len())];
                if !chosen.contains(&cand) {
                    pick = Some(cand);
                }
            }
            if let Some(k) = pick {
                chosen.insert(k);
                rem_keys.push(k);
            }
        }

        let mut add_pairs = Vec::with_capacity(n_creates);
        let n_g_adds = if args.grind_bits > 0 {
            grind_prefixes.len().min(n_creates)
        } else {
            0
        };
        for pref in grind_prefixes.iter().take(n_g_adds) {
            let gtx = make_ground_txid(&mut rng, pref, args.grind_bits);
            let (gk, ge) = rand_utxo(&mut rng, b, Some(gtx), 0);
            add_pairs.push((gk, ge));
            grind_live.push(gk);
        }

        let budget = n_creates - n_g_adds;
        let mut created = 0;
        while created < budget {
            let txid: [u8; 32] = rng.gen();
            let outputs = (budget - created).min(2);
            for out_idx in 0..outputs {
                add_pairs.push(rand_utxo(&mut rng, b, Some(txid), out_idx as u32));
                created += 1;
            }
        }

        for k in &rem_keys {
            live.remove(k);
            let pos = key_pos.remove(k).unwrap();
            let last = live_vec.pop().unwrap();
            if pos < live_vec.len() {
                live_vec[pos] = last;
                key_pos.insert(last, pos);
            }
        }
        for (k, e) in &add_pairs {
            live.insert(*k, e.clone());
            key_pos.insert(*k, live_vec.len());
            live_vec.push(*k);
            if recent_ring.len() == ring_cap {
                recent_ring.pop_front();
            }
            recent_ring.push_back(*k);
        }

        total_spends += rem_keys.len() as u64;
        total_creates += add_pairs.len() as u64;

        if let Some(ref mut p) = pmt_blk {
            let t = Instant::now();
            p.apply_block(&rem_keys, &add_pairs, &m_pmt);
            lat_pmt_us.push(t.elapsed().as_secs_f64() * 1e6);
        }

        if let Some(e) = epmt.take() {
            let t = Instant::now();
            let e = e
                .advance_block(bh, b, &rem_keys, &add_pairs, blk_meter(&m_epmt))
                .unwrap();
            let epmt_us = t.elapsed().as_secs_f64() * 1e6;
            lat_epmt_us.push(epmt_us);
            if trace && epmt_us >= 5_000.0 {
                eprintln!(
                    "slow block {} (pos {} in epoch): {:.1} ms",
                    b,
                    b % args.epoch_width,
                    epmt_us / 1000.0
                );
            }
            epmt = Some(e);
        }

        let th = Instant::now();
        hyb_engine
            .advance_block(bh, b, &rem_keys, &add_pairs, blk_meter(&m_hyb))
            .unwrap();
        lat_hyb_us.push(th.elapsed().as_secs_f64() * 1e6);

        if let Some(ref e) = epmt {
            assert_eq!(e.utxo_commitment, hyb_engine.utxo_commitment);
        }

        if args.block_interval_ms > 0 {
            let target = Duration::from_millis(args.block_interval_ms);
            if let Some(rem) = target.checked_sub(block_start.elapsed()) {
                std::thread::sleep(rem);
            }
        }
    }

    // Flush trailing pending epochs cleanly via TWO sequential de == 1 empty opening blocks.
    let cur_ep = (args.blocks as u64) / args.epoch_width;
    for step in 1..=2u64 {
        let fbs = (cur_ep + step) * args.epoch_width;
        let fbh = block_hash_for(1_000_000_000 + fbs);
        if let Some(e) = epmt.take() {
            epmt = Some(e.advance_block(fbh, fbs, &[], &[], blk_meter(&m_epmt)).unwrap());
        }
        hyb_engine
            .advance_block(fbh, fbs, &[], &[], blk_meter(&m_hyb))
            .unwrap();
        if let Some(ref e) = epmt {
            assert_eq!(e.utxo_commitment, hyb_engine.utxo_commitment);
        }
    }
    let loop_s = t_loop.elapsed().as_secs_f64();
    let final_bs = (cur_ep + 2) * args.epoch_width;
    flush_background_reaper();

    let total_muts = (total_spends + total_creates) as f64;
    let avg_hyb_fold = if hyb_engine.fold_ms.is_empty() {
        0.0
    } else {
        hyb_engine.fold_ms.iter().sum::<f64>() / hyb_engine.fold_ms.len() as f64
    };
    let mean_hyb_us = lat_hyb_us.iter().sum::<f64>() / lat_hyb_us.len().max(1) as f64;
    let timing_line = |lats: &[f64]| {
        println!(
            "TIMING hybrid: blocks={} loop_s={:.3} mean_blk_us={:.1} p50_blk_us={:.1} p99_blk_us={:.1} max_blk_us={:.1} folds={} mean_fold_ms={:.2} meter={}",
            lats.len(),
            loop_s,
            mean_hyb_us,
            pct(lats, 0.50),
            pct(lats, 0.99),
            lats.last().copied().unwrap_or(0.0),
            hyb_engine.fold_ms.len(),
            avg_hyb_fold,
            if args.no_meter { "off" } else { "on" }
        );
    };

    // Page store I/O per timed fold, counted at the page writer (see `FoldIo`).
    {
        let io = &hyb_engine.fold_io;
        let n = io.len().max(1) as f64;
        let mean = |f: &dyn Fn(&kaspa_epmt::FoldIo) -> f64| io.iter().map(f).sum::<f64>() / n;
        let max_written = io.iter().map(|x| x.bytes_written).max().unwrap_or(0);
        println!(
            "FOLD-IO hybrid: folds={} pin_depth={} mean_pages_after={:.0} mean_pages_read={:.0} mean_pages_written={:.0} mean_pages_deleted={:.1} mean_share_touched={:.4} mean_bytes_read={:.0} mean_bytes_written={:.0} max_bytes_written={} mean_undo_bytes={:.0}",
            io.len(),
            args.hybrid_pin_depth,
            mean(&|x| x.pages_after as f64),
            mean(&|x| x.pages_read as f64),
            mean(&|x| x.pages_written as f64),
            mean(&|x| x.pages_deleted as f64),
            mean(&|x| (x.pages_written + x.pages_deleted) as f64 / x.pages_after.max(1) as f64),
            mean(&|x| x.bytes_read as f64),
            mean(&|x| x.bytes_written as f64),
            max_written,
            mean(&|x| x.undo_bytes as f64),
        );
    }

    let Some(epmt) = epmt else {
        lat_hyb_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "\nCompleted {} mutations ({} spends, {} creates) | Hybrid cancelled: {} ({:.1}% of spends) | in-RAM engine, parity check, IBD and reopen skipped (--hybrid-only)\n",
            total_spends + total_creates,
            total_spends,
            total_creates,
            hyb_engine.cancelled_total,
            (hyb_engine.cancelled_total as f64 / total_spends.max(1) as f64) * 100.0
        );
        if !args.no_meter {
            let s = m_hyb.snapshot();
            let crit = s.crit_comp as f64 / total_muts;
            let bg = s.bg_comp as f64 / total_muts;
            println!(
                "E-PMT (Async Hybrid) counts: Crit/mut={:.2} Bg/mut={:.2} Tot/mut={:.2} bg_comp={}",
                crit,
                bg,
                crit + bg,
                s.bg_comp
            );
        }
        timing_line(&lat_hyb_us);
        return;
    };

    let s_epmt = m_epmt.snapshot();
    let s_hyb = m_hyb.snapshot();
    assert_eq!(s_epmt.crit_comp, s_hyb.crit_comp, "critical compression mismatch");
    assert_eq!(s_epmt.bg_comp, s_hyb.bg_comp, "background compression mismatch");

    // Measure zero-BTreeMap streaming snapshot sync directly into a fresh HybridPmt
    let t_ibd = Instant::now();
    let honest = HonestSnapshotPeer::new(&epmt, live.clone()).unwrap();
    let peers: Vec<&dyn SnapshotPeer> = vec![&honest];
    let snap = snapshot_sync_to_hybrid(
        &epmt.utxo_commitment,
        final_bs,
        args.epoch_width,
        &peers,
        64,
        65_536,
        4,
        Some(&epmt.base_block_hash),
        SnapshotBudget::default(),
        args.hybrid_pin_depth,
        MemSubtreeStore::new(),
        |_k, _e| Ok(()),
    )
    .unwrap();
    let ibd_ms = t_ibd.elapsed().as_secs_f64() * 1e3;
    assert_eq!(snap.recovered_coins, live.len() as u64);
    assert_eq!(snap.hybrid.root_triple(), epmt.base_triple());

    lat_pmt_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    lat_epmt_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    lat_hyb_us.sort_by(|a, b| a.partial_cmp(b).unwrap());

    println!(
        "\nCompleted {} mutations ({} spends, {} creates) | E-PMT cancelled: {} ({:.1}% of spends)\n",
        total_spends + total_creates,
        total_spends,
        total_creates,
        epmt.cancelled_total,
        (epmt.cancelled_total as f64 / total_spends.max(1) as f64) * 100.0
    );

    println!(
        "{:<28} | {:>8} | {:>7} | {:>8} | {:>10} | {:>10} | {:>11}",
        "Commitment", "Crit/mut", "Bg/mut", "Tot/mut", "p50 blk us", "p99 blk us", "IBD RAM"
    );
    println!("{}", "-".repeat(100));

    let mut rows: Vec<(&str, &Meter, &[f64])> = Vec::new();
    if pmt_blk.is_some() {
        rows.push(("PMT (Per-Block)", &m_pmt, &lat_pmt_us));
    }
    rows.push(("E-PMT (Async In-RAM)", &m_epmt, &lat_epmt_us));
    rows.push(("E-PMT (Async Hybrid)", &m_hyb, &lat_hyb_us));

    for (name, m, lats) in rows {
        let s = m.snapshot();
        let crit = s.crit_comp as f64 / total_muts;
        let bg = s.bg_comp as f64 / total_muts;
        println!(
            "{:<28} | {:>8.2} | {:>7.2} | {:>8.2} | {:>10.1} | {:>10.1} | {:>11}",
            name,
            crit,
            bg,
            crit + bg,
            pct(lats, 0.50),
            pct(lats, 0.99),
            fmt_bytes(snap.peak_ram_bytes_est)
        );
    }

    if args.no_meter {
        timing_line(&lat_hyb_us);
    }
    let hyb_final = hyb_engine.into_hybrid_at_base().unwrap();
    let top_ram = hyb_final.top.ram_bytes();
    let page_cnt = hyb_final.store.page_count();
    let stored_b = hyb_final.store.stored_bytes();
    let undo_b = hyb_final.store.undo_bytes();

    let (reopen_fast_ms, reopen_scrub_ms) = reopen_fn(hyb_final);

    if args.no_meter {
        println!("\nHash meter off (--no-meter): counts above are not measured and parity is not checked");
    } else {
        println!(
            "\nEXACT hash-count parity verified: In-RAM bg_comp == Async Hybrid bg_comp == {}",
            s_hyb.bg_comp
        );
    }
    println!(
        "E-PMT Async Hybrid (pin_depth={}): TopArena RAM={} | SubtreeStore pages={} ({}) | Undo journal={} | avg bg fold={:.2} ms",
        args.hybrid_pin_depth,
        fmt_bytes(top_ram),
        page_cnt,
        fmt_bytes(stored_b),
        fmt_bytes(undo_b),
        avg_hyb_fold
    );
    println!(
        "Streaming IBD (zero-BTreeMap): {:.1} ms (frontier peak={} entries, RAM={}) | Cold reopen: fast={:.1} ms, full-scrub={:.1} ms",
        ibd_ms,
        snap.peak_frontier_entries,
        fmt_bytes(snap.peak_ram_bytes_est),
        reopen_fast_ms,
        reopen_scrub_ms
    );
}

fn main() {
    let mut args = Args::parse();
    if args.hybrid_pin_depth == 0 {
        args.hybrid_pin_depth = recommended_pin_depth(args.coins as u64);
    }
    validate_epoch_width(args.epoch_width, args.ghostdag_k, args.finality_depth)
        .expect("epoch_width must satisfy E > k + 1 and divide finality_depth");
    let mut rng = StdRng::seed_from_u64(args.seed);

    println!(
        "Config: coins={} | blocks={} | E={} (k={}) | {} mut/blk | recent={:.0}% | grind={}x{}b | pin_depth={} | interval={}ms",
        args.coins,
        args.blocks,
        args.epoch_width,
        args.ghostdag_k,
        args.muts,
        args.recent_prob * 100.0,
        if args.grind_bits > 0 { args.grind_keys } else { 0 },
        args.grind_bits,
        args.hybrid_pin_depth,
        args.block_interval_ms
    );

    let mut init_utxos: BTreeMap<Key, Vec<u8>> = BTreeMap::new();
    while init_utxos.len() < args.coins {
        let (k, e) = rand_utxo(&mut rng, 0, None, 0);
        init_utxos.insert(k, e);
    }

    let mut grind_prefixes = Vec::new();
    let mut grind_live = Vec::new();
    if args.grind_bits > 0 && args.grind_keys > 0 {
        for _ in 0..args.grind_keys {
            let pref: [u8; 32] = rng.gen();
            grind_prefixes.push(pref);
            for depth in 1..=args.grind_bits.min(96) {
                let mut tx = make_ground_txid(&mut rng, &pref, depth);
                let b_idx = ((depth - 1) / 8) as usize;
                let b_bit = 7 - ((depth - 1) % 8);
                tx[b_idx] ^= 1u8 << b_bit;
                let (kp, ep) = rand_utxo(&mut rng, 0, Some(tx), 0);
                init_utxos.insert(kp, ep);
            }
            let tip_tx = make_ground_txid(&mut rng, &pref, args.grind_bits);
            let (kt, et) = rand_utxo(&mut rng, 0, Some(tip_tx), 0);
            init_utxos.insert(kt, et);
            grind_live.push(kt);
        }
    }

    let pin_depth = args.hybrid_pin_depth;
    if let Some(ref base_path) = args.rocksdb_path {
        #[cfg(feature = "rocksdb")]
        {
            use kaspa_epmt::RocksSubtreeStore;

            let p_hyb = base_path.join("epmt_subtrees");
            let _ = std::fs::remove_dir_all(&p_hyb);
            let hyb_store = RocksSubtreeStore::open(&p_hyb, args.rocksdb_cache_mb).unwrap();
            let reopen_path = p_hyb.clone();
            let cache_mb = args.rocksdb_cache_mb;
            run_with_store(
                &args,
                rng,
                init_utxos,
                grind_prefixes,
                grind_live,
                hyb_store,
                &format!("RocksDB cache={}MB", args.rocksdb_cache_mb),
                move |hyb_final| {
                    let expected = hyb_final.root_triple();
                    let expected_bid = compute_base_id_from_triple(
                        &expected.0,
                        expected.1,
                        expected.2,
                        None,
                        Phase::Unmetered,
                    )
                    .unwrap();
                    drop(hyb_final); // Close RocksDB lock before cold reopen
                    let t0 = Instant::now();
                    let s1 = RocksSubtreeStore::open(&reopen_path, cache_mb).unwrap();
                    let r1 =
                        HybridPmt::reopen_from_store(pin_depth, s1, false, Some(&expected_bid))
                            .unwrap();
                    let fast_ms = t0.elapsed().as_secs_f64() * 1e3;
                    assert_eq!(r1.root_triple(), expected);
                    drop(r1);

                    let t1 = Instant::now();
                    let s2 = RocksSubtreeStore::open(&reopen_path, cache_mb).unwrap();
                    let r2 =
                        HybridPmt::reopen_from_store(pin_depth, s2, true, Some(&expected_bid))
                            .unwrap();
                    let scrub_ms = t1.elapsed().as_secs_f64() * 1e3;
                    assert_eq!(r2.root_triple(), expected);
                    (fast_ms, scrub_ms)
                },
            );
            return;
        }
        #[cfg(not(feature = "rocksdb"))]
        {
            let _ = base_path;
            eprintln!("Error: --rocksdb-path requires compiling with `--features rocksdb`");
            std::process::exit(1);
        }
    }

    run_with_store(
        &args,
        rng,
        init_utxos,
        grind_prefixes,
        grind_live,
        MemSubtreeStore::new(),
        "In-Memory",
        move |hyb_final| {
            let expected = hyb_final.root_triple();
            let expected_bid = compute_base_id_from_triple(
                &expected.0,
                expected.1,
                expected.2,
                None,
                Phase::Unmetered,
            )
            .unwrap();
            let store_clone = hyb_final.store.clone();
            let t0 = Instant::now();
            let r1 = HybridPmt::reopen_from_store(
                pin_depth,
                store_clone.clone(),
                false,
                Some(&expected_bid),
            )
            .unwrap();
            let fast_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(r1.root_triple(), expected);

            let t1 = Instant::now();
            let r2 =
                HybridPmt::reopen_from_store(pin_depth, store_clone, true, Some(&expected_bid))
                    .unwrap();
            let scrub_ms = t1.elapsed().as_secs_f64() * 1e3;
            assert_eq!(r2.root_triple(), expected);
            (fast_ms, scrub_ms)
        },
    );
}
