//! Shadow-mode `rusty-kaspa` Virtual Processor integration hook for E-PMT Spec v2.4.
//!
//! Computes the E-PMT commitment directly inside `VirtualStateProcessor` from the exact
//! `TransactionOutpoint` and `UtxoEntry` diffs produced by `calculate_utxo_state`, gated behind
//! `--epmt-shadow` and NEVER modifying `header.utxo_commitment` (MuHash3072 stays authoritative).
//!
//! Features:
//! - Exhaustive `UtxoEntry` destructuring (no `..` wildcard) for compile-time consensus conformance.
//! - Zero-heap-allocation `InlineEntryBuf` encoding for standard UTXO entries (`<= 128 B`).
//! - Zero-`BTreeMap` streaming initial trie build (`HybridPmt::from_unsorted_iter`) + RocksDB SST bulk load.
//! - Persistent verified 90-byte `shadow_anchor`, written atomically with every epoch fold commit
//!   (background folds and rewinds included), for fast verified cold restarts.
//! - O(1) intra-epoch reorg rollback (`rewind_to_blue_score`) + optional disk-spilled delta logs.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::Instant;

use kaspa_consensus_core::tx::{TransactionOutpoint, UtxoEntry};
use kaspa_epmt::{
    encode_entry_inline, make_key, EpmtError, Hash32, HybridEpmtEngine,
    HybridPmt, InlineEntryBuf, Key, MemSubtreeStore, Phase, Result, SubtreeStore,
    DEFAULT_EPOCH_WIDTH, DEFAULT_GHOSTDAG_K, KASPA_FINALITY_DEPTH_10BPS,
};
#[cfg(feature = "rocksdb")]
use kaspa_epmt::{recommended_pin_depth, RocksSubtreeStore};
use kaspa_hashes::Hash;

#[cfg(feature = "rocksdb")]
const META_SHADOW_ANCHOR_KEY: &[u8] = b"shadow_anchor";

/// Decodes a persisted 90-byte shadow anchor (`base_hash[32] || blue_score[8] || base_id[48] || pin_depth[2]`).
#[cfg(feature = "rocksdb")]
fn decode_shadow_anchor(raw: &[u8]) -> Option<([u8; 32], u64, [u8; 48], u16)> {
    if raw.len() != 90 {
        return None;
    }
    let mut h = [0u8; 32];
    h.copy_from_slice(&raw[0..32]);
    let bs = u64::from_le_bytes(raw[32..40].try_into().unwrap());
    let mut bid = [0u8; 48];
    bid.copy_from_slice(&raw[40..88]);
    let pin_depth = u16::from_le_bytes([raw[88], raw[89]]);
    Some((h, bs, bid, pin_depth))
}

/// Opens the shadow store for a fresh build, refusing one that already holds keys: building
/// over a stale store would mix its pages, undo records and metadata into the new one.
#[cfg(feature = "rocksdb")]
fn open_empty_rocksdb(cfg: &ShadowConfig) -> Result<RocksSubtreeStore> {
    let store = RocksSubtreeStore::open(&cfg.db_path, cfg.rocksdb_cache_mb)?;
    if !store.is_empty()? {
        return Err(EpmtError::Storage(format!(
            "shadow store at {} is not empty; clear it before rebuilding",
            cfg.db_path.display()
        )));
    }
    Ok(store)
}

/// Runtime configuration for shadow-mode E-PMT inside `kaspad` (`--epmt-shadow`).
#[derive(Debug, Clone)]
pub struct ShadowConfig {
    pub enabled: bool,
    pub db_path: PathBuf,
    /// Pinned-subtree depth `L` (`1..=24`), or `0` to auto-select via `recommended_pin_depth`.
    pub pin_depth: u16,
    pub epoch_width: u64,
    pub ghostdag_k: u64,
    pub finality_depth: u64,
    pub rocksdb_cache_mb: usize,
    /// Optional directory for disk-spilling heavy epoch delta logs (bounds RAM without a cap).
    pub delta_spill_dir: Option<PathBuf>,
    /// In-RAM byte threshold before spilling `delta_curr` to disk (default 64 MiB).
    pub delta_spill_threshold_bytes: usize,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            db_path: PathBuf::from("epmt-shadow"),
            pin_depth: 0,
            epoch_width: DEFAULT_EPOCH_WIDTH,
            ghostdag_k: DEFAULT_GHOSTDAG_K,
            finality_depth: KASPA_FINALITY_DEPTH_10BPS,
            rocksdb_cache_mb: 128,
            delta_spill_dir: None,
            delta_spill_threshold_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Telemetry snapshot emitted by the virtual-processor shadow hook for operator/core benchmarks.
#[derive(Debug, Clone, Copy)]
pub struct ShadowMetrics {
    pub blocks_applied: u64,
    pub reorgs_handled: u64,
    pub epoch_id: u64,
    pub last_blue_score: u64,
    pub utxo_commitment: Hash32,
    pub base_count: u64,
    pub last_block_us: f64,
    pub p50_block_us: f64,
    pub p99_block_us: f64,
    pub max_epoch_gross_mutations: u64,
}

/// Zero-heap-allocation conversion of `rusty-kaspa`'s `(TransactionOutpoint, UtxoEntry)` to E-PMT
/// `(Key, InlineEntryBuf)` for standard entries (`<= 128 B`).
#[inline]
pub fn encode_rusty_kaspa_entry_inline(
    outpoint: &TransactionOutpoint,
    entry: &UtxoEntry,
) -> (Key, InlineEntryBuf) {
    // Exhaustive destructuring (NO `..`): fails compilation if upstream changes `UtxoEntry`.
    let UtxoEntry {
        amount,
        script_public_key,
        block_daa_score,
        is_coinbase,
        covenant_id,
    } = entry;

    let txid_bytes: [u8; 32] = outpoint.transaction_id.as_bytes();
    let key = make_key(&txid_bytes, outpoint.index);
    let cov_bytes: Option<[u8; 32]> = covenant_id.map(|h| h.as_bytes());
    let encoded = encode_entry_inline(
        *amount,
        *block_daa_score,
        *is_coinbase,
        script_public_key.version(),
        cov_bytes.as_ref(),
        script_public_key.script(),
    );
    (key, encoded)
}

/// Owned `Vec<u8>` conversion helper kept for callers expecting `(Key, Vec<u8>)`.
#[inline]
pub fn encode_rusty_kaspa_entry(
    outpoint: &TransactionOutpoint,
    entry: &UtxoEntry,
) -> (Key, Vec<u8>) {
    let (key, buf) = encode_rusty_kaspa_entry_inline(outpoint, entry);
    (key, buf.as_ref().to_vec())
}

#[inline]
pub fn encode_rusty_kaspa_outpoint(outpoint: &TransactionOutpoint) -> Key {
    let txid_bytes: [u8; 32] = outpoint.transaction_id.as_bytes();
    make_key(&txid_bytes, outpoint.index)
}

/// Shadow-mode E-PMT tracker hosted inside `VirtualStateProcessor`.
pub struct VirtualShadowCommitment<S: SubtreeStore + 'static> {
    engine: HybridEpmtEngine<S>,
    blocks_applied: u64,
    reorgs_handled: u64,
    max_epoch_gross_mutations: u64,
    last_block_us: f64,
    recent_us: VecDeque<f64>,
}

impl VirtualShadowCommitment<MemSubtreeStore> {
    /// Initializes an in-memory shadow commitment tracker using zero-`BTreeMap` bucket building.
    pub fn from_initial_utxos_in_memory<'a, I>(
        cfg: &ShadowConfig,
        genesis_hash: Hash,
        genesis_blue_score: u64,
        initial_utxos: I,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (&'a TransactionOutpoint, &'a UtxoEntry)>,
    {
        let pin = if cfg.pin_depth == 0 { 16 } else { cfg.pin_depth };
        let hyb = HybridPmt::from_unsorted_iter(
            initial_utxos
                .into_iter()
                .map(|(op, entry)| encode_rusty_kaspa_entry_inline(op, entry)),
            pin,
            MemSubtreeStore::new(),
            None,
            Phase::Background,
        )?;
        let mut engine = HybridEpmtEngine::from_hybrid(
            hyb,
            genesis_hash.as_bytes(),
            genesis_blue_score,
            cfg.epoch_width,
            cfg.ghostdag_k,
            cfg.finality_depth,
            None,
        )?;
        if let Some(ref dir) = cfg.delta_spill_dir {
            engine = engine.with_delta_spill_dir(dir, cfg.delta_spill_threshold_bytes)?;
        }
        Ok(Self::wrap(engine))
    }
}

#[cfg(feature = "rocksdb")]
impl VirtualShadowCommitment<RocksSubtreeStore> {
    /// Attempts a fast verified cold-reopen of an existing RocksDB shadow store.
    ///
    /// Returns `Ok(Some((tracker, saved_base_hash, saved_base_blue_score)))` when the persisted
    /// store has a clean `fold_state`, a valid 90-byte `shadow_anchor`, and passes
    /// `HybridPmt::reopen_from_store(..., Some(&saved_base_id))`. Callers then replay only chain
    /// blocks between `saved_base_hash` and the current virtual sink. Returns `Ok(None)` only if
    /// the store is absent or holds no keys at all, so a fresh build can use it. Any non-empty
    /// store that cannot be reopened (torn commit, missing or malformed anchor, pin depth
    /// mismatch, corruption) returns `Err`; the caller must clear it before rebuilding, because
    /// building over it would mix stale pages, undo records and metadata into the new store.
    pub fn try_reopen_rocksdb(
        cfg: &ShadowConfig,
        scrub_on_reopen: bool,
    ) -> Result<Option<(Self, Hash, u64)>> {
        if !cfg.db_path.exists() {
            return Ok(None);
        }
        let store = RocksSubtreeStore::open(&cfg.db_path, cfg.rocksdb_cache_mb)?;
        if store.is_empty()? {
            return Ok(None);
        }
        if let Some(epoch_id) = store.fold_commit_in_progress()? {
            return Err(EpmtError::IncompleteEpochCommit { epoch_id });
        }
        let Some(raw_anchor) = store.get_meta(META_SHADOW_ANCHOR_KEY)? else {
            return Err(EpmtError::Storage(
                "shadow store is not empty but has no shadow_anchor; clear it before rebuilding"
                    .into(),
            ));
        };
        let Some((saved_h, saved_bs, saved_bid, saved_pin)) = decode_shadow_anchor(&raw_anchor)
        else {
            return Err(EpmtError::Storage("malformed shadow_anchor metadata".into()));
        };
        if cfg.pin_depth != 0 && cfg.pin_depth != saved_pin {
            return Err(EpmtError::Storage(format!(
                "shadow store pin depth {saved_pin} does not match configured {}; clear it before rebuilding",
                cfg.pin_depth
            )));
        }
        let hyb = HybridPmt::reopen_from_store(
            saved_pin,
            store,
            scrub_on_reopen,
            Some(&saved_bid),
        )?;
        let mut engine = HybridEpmtEngine::from_hybrid(
            hyb,
            saved_h,
            saved_bs,
            cfg.epoch_width,
            cfg.ghostdag_k,
            cfg.finality_depth,
            None,
        )?
        .with_persisted_anchor_meta(META_SHADOW_ANCHOR_KEY)?;
        if let Some(ref dir) = cfg.delta_spill_dir {
            engine = engine.with_delta_spill_dir(dir, cfg.delta_spill_threshold_bytes)?;
        }
        Ok(Some((Self::wrap(engine), Hash::from_bytes(saved_h), saved_bs)))
    }

    /// Streaming zero-`BTreeMap` fresh initialization from owned `(TransactionOutpoint, UtxoEntry)`
    /// items (e.g. streamed directly from `virtual_read.utxo_set.iterator()`), using RocksDB SST
    /// bulk load and persisting the 90-byte `shadow_anchor` for future fast restarts.
    pub fn init_fresh_rocksdb_owned<I>(
        cfg: &ShadowConfig,
        anchor_block_hash: Hash,
        anchor_blue_score: u64,
        estimated_coins: u64,
        initial_utxos: I,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (TransactionOutpoint, UtxoEntry)>,
    {
        let pin = if cfg.pin_depth == 0 {
            recommended_pin_depth(estimated_coins)
        } else {
            cfg.pin_depth
        };
        let store = open_empty_rocksdb(cfg)?;
        let hyb = HybridPmt::from_unsorted_iter(
            initial_utxos
                .into_iter()
                .map(|(op, entry)| encode_rusty_kaspa_entry_inline(&op, &entry)),
            pin,
            store,
            None,
            Phase::Background,
        )?;
        let mut engine = HybridEpmtEngine::from_hybrid(
            hyb,
            anchor_block_hash.as_bytes(),
            anchor_blue_score,
            cfg.epoch_width,
            cfg.ghostdag_k,
            cfg.finality_depth,
            None,
        )?
        .with_persisted_anchor_meta(META_SHADOW_ANCHOR_KEY)?;
        if let Some(ref dir) = cfg.delta_spill_dir {
            engine = engine.with_delta_spill_dir(dir, cfg.delta_spill_threshold_bytes)?;
        }
        Ok(Self::wrap(engine))
    }

    /// Backwards-compatible helper: tries `try_reopen_rocksdb` matching `(anchor_block_hash,
    /// anchor_blue_score)` and otherwise initializes from borrowed `initial_utxos`.
    pub fn open_or_init_rocksdb<'a, I>(
        cfg: &ShadowConfig,
        anchor_block_hash: Hash,
        anchor_blue_score: u64,
        initial_utxos: Option<I>,
        scrub_on_reopen: bool,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (&'a TransactionOutpoint, &'a UtxoEntry)>,
    {
        if let Some((tracker, saved_h, saved_bs)) = Self::try_reopen_rocksdb(cfg, scrub_on_reopen)? {
            if saved_h == anchor_block_hash && saved_bs == anchor_blue_score {
                return Ok(tracker);
            }
            return Err(EpmtError::Storage(
                "persisted shadow store anchor does not match requested sink; clear store before rebuild".into(),
            ));
        }
        let pin = if cfg.pin_depth == 0 { 16 } else { cfg.pin_depth };
        let store = open_empty_rocksdb(cfg)?;
        let hyb = if let Some(iter) = initial_utxos {
            HybridPmt::from_unsorted_iter(
                iter.into_iter()
                    .map(|(op, entry)| encode_rusty_kaspa_entry_inline(op, entry)),
                pin,
                store,
                None,
                Phase::Background,
            )?
        } else {
            HybridPmt::new(pin, store)?
        };
        let mut engine = HybridEpmtEngine::from_hybrid(
            hyb,
            anchor_block_hash.as_bytes(),
            anchor_blue_score,
            cfg.epoch_width,
            cfg.ghostdag_k,
            cfg.finality_depth,
            None,
        )?
        .with_persisted_anchor_meta(META_SHADOW_ANCHOR_KEY)?;
        if let Some(ref dir) = cfg.delta_spill_dir {
            engine = engine.with_delta_spill_dir(dir, cfg.delta_spill_threshold_bytes)?;
        }
        Ok(Self::wrap(engine))
    }
}

impl<S: SubtreeStore + 'static> VirtualShadowCommitment<S> {
    fn wrap(engine: HybridEpmtEngine<S>) -> Self {
        Self {
            engine,
            blocks_applied: 0,
            reorgs_handled: 0,
            max_epoch_gross_mutations: 0,
            last_block_us: 0.0,
            recent_us: VecDeque::with_capacity(2048),
        }
    }

    /// Applies one selected-chain virtual UTXO diff right after `VirtualStateProcessor`
    /// computes `utxo_diff` (`utxo_diff.remove.keys()`, `utxo_diff.add.iter()`).
    /// Encodes standard UTXO entries (`<= 128 B`) on the stack with zero per-UTXO heap allocation.
    pub fn apply_virtual_diff<'a, R, A>(
        &mut self,
        selected_tip_hash: Hash,
        selected_tip_blue_score: u64,
        removals: R,
        additions: A,
    ) -> Result<Hash32>
    where
        R: IntoIterator<Item = &'a TransactionOutpoint>,
        A: IntoIterator<Item = (&'a TransactionOutpoint, &'a UtxoEntry)>,
    {
        let t0 = Instant::now();
        let rem_keys: Vec<Key> = removals.into_iter().map(encode_rusty_kaspa_outpoint).collect();
        let add_pairs: Vec<(Key, InlineEntryBuf)> = additions
            .into_iter()
            .map(|(op, e)| encode_rusty_kaspa_entry_inline(op, e))
            .collect();

        let prev_gross =
            self.engine.delta_curr_gross_mutations + (rem_keys.len() + add_pairs.len()) as u64;
        self.engine.advance_block_slices(
            selected_tip_hash.as_bytes(),
            selected_tip_blue_score,
            &rem_keys,
            &add_pairs,
            None,
        )?;
        let dt_us = t0.elapsed().as_secs_f64() * 1e6;
        self.last_block_us = dt_us;
        if self.recent_us.len() >= 2048 {
            self.recent_us.pop_front();
        }
        self.recent_us.push_back(dt_us);
        self.blocks_applied += 1;
        self.max_epoch_gross_mutations = self
            .max_epoch_gross_mutations
            .max(prev_gross.max(self.engine.delta_curr_gross_mutations));
        Ok(self.engine.utxo_commitment)
    }

    /// Handles a selected-chain virtual reorg back to `fork_blue_score`.
    /// Intra-epoch reorgs roll back in O(1) microseconds via `HybridEpmtEngine::rewind_to_blue_score`
    /// with zero RocksDB I/O and without disturbing an in-flight background fold; cross-epoch reorgs
    /// rewind the persisted hybrid store to the opening of `fork_epoch`.
    pub fn rewind_for_reorg(&mut self, fork_blue_score: u64) -> Result<()> {
        let prev_bs = self.engine.last_blue_score;
        self.engine.rewind_to_blue_score(fork_blue_score)?;
        if self.engine.last_blue_score < prev_bs {
            self.reorgs_handled += 1;
        }
        Ok(())
    }

    /// Joins any in-flight background fold and releases the store (and with it any RocksDB
    /// lock), returning the fold's error if it failed. Call this before wiping or reopening the
    /// store directory; dropping the tracker also joins the fold but discards its result.
    pub fn shutdown(self) -> Result<()> {
        self.engine.shutdown()
    }

    pub fn metrics(&self) -> ShadowMetrics {
        let mut sorted: Vec<f64> = self.recent_us.iter().copied().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pct = |p: f64| -> f64 {
            if sorted.is_empty() {
                0.0
            } else {
                sorted[((sorted.len() - 1) as f64 * p).round() as usize]
            }
        };
        ShadowMetrics {
            blocks_applied: self.blocks_applied,
            reorgs_handled: self.reorgs_handled,
            epoch_id: self.engine.epoch_id,
            last_blue_score: self.engine.last_blue_score,
            utxo_commitment: self.engine.utxo_commitment,
            base_count: self.engine.base_triple().1,
            last_block_us: self.last_block_us,
            p50_block_us: pct(0.50),
            p99_block_us: pct(0.99),
            max_epoch_gross_mutations: self.max_epoch_gross_mutations,
        }
    }

    pub fn verify_epoch_width_invariants(cfg: &ShadowConfig) -> Result<()> {
        kaspa_epmt::validate_epoch_width(cfg.epoch_width, cfg.ghostdag_k, cfg.finality_depth)?;
        if cfg.pin_depth > 24 {
            return Err(EpmtError::InvalidPinDepth(cfg.pin_depth));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaspa_consensus_core::tx::ScriptPublicKey;

    #[test]
    fn shadow_virtual_hook_applies_diffs_and_tracks_metrics() {
        let mut cfg = ShadowConfig::default();
        cfg.enabled = true;
        cfg.pin_depth = 6;
        cfg.epoch_width = 10;
        cfg.ghostdag_k = 2;
        cfg.finality_depth = 432_000;
        VirtualShadowCommitment::<MemSubtreeStore>::verify_epoch_width_invariants(&cfg).unwrap();

        let op0 = TransactionOutpoint::new(Hash::from_bytes([0x11; 32]), 0);
        let e0 = UtxoEntry::new(
            1_000_000,
            ScriptPublicKey::from_vec(0, vec![0xaa; 34]),
            0,
            true,
            Some(Hash::from_bytes([0x44; 32])),
        );
        let init = vec![(&op0, &e0)];
        let mut shadow = VirtualShadowCommitment::from_initial_utxos_in_memory(
            &cfg,
            Hash::from_bytes([0x01; 32]),
            0,
            init,
        )
        .unwrap();

        let op1 = TransactionOutpoint::new(Hash::from_bytes([0x22; 32]), 1);
        let e1 = UtxoEntry::new(
            900_000,
            ScriptPublicKey::from_vec(0, vec![0xbb; 34]),
            1,
            false,
            None,
        );
        let c1 = shadow
            .apply_virtual_diff(Hash::from_bytes([0x02; 32]), 1, [&op0], [(&op1, &e1)])
            .unwrap();
        assert_ne!(c1, [0u8; 32]);

        let op2 = TransactionOutpoint::new(Hash::from_bytes([0x33; 32]), 0);
        let e2 = UtxoEntry::new(
            800_000,
            ScriptPublicKey::from_vec(0, vec![0xcc; 34]),
            10,
            false,
            None,
        );
        let _c10 = shadow
            .apply_virtual_diff(Hash::from_bytes([0x03; 32]), 10, [&op1], [(&op2, &e2)])
            .unwrap();
        let m = shadow.metrics();
        assert_eq!(m.blocks_applied, 2);
        assert_eq!(m.epoch_id, 1);
        assert_eq!(m.base_count, 1);

        // Intra-epoch tip reorg inside epoch 1: O(1) rollback without leaving epoch 1
        let op3 = TransactionOutpoint::new(Hash::from_bytes([0x44; 32]), 0);
        let e3 = UtxoEntry::new(
            700_000,
            ScriptPublicKey::from_vec(0, vec![0xdd; 34]),
            11,
            false,
            None,
        );
        let _c11 = shadow
            .apply_virtual_diff(Hash::from_bytes([0x04; 32]), 11, [&op2], [(&op3, &e3)])
            .unwrap();
        shadow.rewind_for_reorg(10).unwrap();
        let m2 = shadow.metrics();
        assert_eq!(m2.epoch_id, 1);
        assert_eq!(m2.last_blue_score, 10);
        assert_eq!(m2.reorgs_handled, 1);
    }

    #[cfg(feature = "rocksdb")]
    #[test]
    fn rocksdb_store_that_cannot_be_reopened_is_never_built_over() {
        let dir = std::env::temp_dir().join(format!("epmt_hook_reopen_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = ShadowConfig::default();
        cfg.enabled = true;
        cfg.pin_depth = 6;
        cfg.epoch_width = 10;
        cfg.ghostdag_k = 2;
        cfg.finality_depth = 432_000;
        cfg.db_path = dir.clone();
        cfg.rocksdb_cache_mb = 8;
        let sink = Hash::from_bytes([0x01; 32]);
        let op = TransactionOutpoint::new(Hash::from_bytes([0x11; 32]), 0);
        let e = UtxoEntry::new(1_000, ScriptPublicKey::from_vec(0, vec![0xaa; 34]), 0, false, None);

        // Absent store: nothing to reopen, a fresh build may proceed.
        assert!(VirtualShadowCommitment::try_reopen_rocksdb(&cfg, false).unwrap().is_none());

        // Pages but no anchor, as a run stopped before its first anchor leaves the store.
        let store = RocksSubtreeStore::open(&dir, 8).unwrap();
        let items = [encode_rusty_kaspa_entry_inline(&op, &e)];
        drop(HybridPmt::from_unsorted_iter(items, 6, store, None, Phase::Unmetered).unwrap());
        assert!(VirtualShadowCommitment::try_reopen_rocksdb(&cfg, false).is_err());
        let none: Option<Vec<(&TransactionOutpoint, &UtxoEntry)>> = None;
        assert!(VirtualShadowCommitment::open_or_init_rocksdb(&cfg, sink, 0, none, false).is_err());
        let fresh = VirtualShadowCommitment::init_fresh_rocksdb_owned(&cfg, sink, 0, 1, Vec::new());
        assert!(fresh.is_err());

        // A cleared store builds, reopens against its anchor, and rejects another pin depth.
        std::fs::remove_dir_all(&dir).unwrap();
        let tracker =
            VirtualShadowCommitment::init_fresh_rocksdb_owned(&cfg, sink, 0, 1, vec![(op, e)]).unwrap();
        tracker.shutdown().unwrap();
        let (reopened, h, bs) = VirtualShadowCommitment::try_reopen_rocksdb(&cfg, true).unwrap().unwrap();
        assert_eq!((h, bs), (sink, 0));
        drop(reopened);
        let mut other = cfg.clone();
        other.pin_depth = 7;
        assert!(VirtualShadowCommitment::try_reopen_rocksdb(&other, false).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
