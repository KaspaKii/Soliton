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
//! - Persistent verified `shadow_anchor` (`PersistedAnchor`, which carries a digest of the epoch
//!   parameters), written atomically with every epoch fold commit (background folds and rewinds
//!   included), for verified cold restarts that resume a few epochs below the sink.
//! - O(1) intra-epoch reorg rollback (`rewind_to_blue_score`) + optional disk-spilled delta logs.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use kaspa_consensus_core::tx::{TransactionOutpoint, UtxoEntry};
use kaspa_epmt::{
    encode_entry_inline, make_key, EpmtError, Hash32, HybridEpmtEngine, HybridPmt, InlineEntryBuf,
    Key, MemSubtreeStore, Phase, Result, SegmentParams, SubtreeStore, UtxoStepBack,
    recommended_pin_depth, DEFAULT_EPOCH_WIDTH, DEFAULT_GHOSTDAG_K, KASPA_FINALITY_DEPTH_10BPS, RESUME_EPOCHS_BELOW_SINK,
};
#[cfg(feature = "rocksdb")]
use kaspa_epmt::{resume_epoch, PersistedAnchor, RocksSubtreeStore};
use kaspa_hashes::Hash;

#[cfg(feature = "rocksdb")]
const META_SHADOW_ANCHOR_KEY: &[u8] = b"shadow_anchor";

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
        let items: Vec<(Key, InlineEntryBuf)> = initial_utxos
            .into_iter()
            .map(|(op, entry)| encode_rusty_kaspa_entry_inline(op, entry))
            .collect();
        let pin = if cfg.pin_depth == 0 {
            recommended_pin_depth(items.len() as u64)
        } else {
            cfg.pin_depth
        };
        let hyb = HybridPmt::from_unsorted_iter(
            items,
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

impl ShadowConfig {
    /// The single epoch schedule segment `(0, E, k, finality depth)` the shadow engine runs
    /// under; its digest is stored in the anchor, so a store written under other parameters is
    /// refused on reopen.
    pub fn segment(&self) -> SegmentParams {
        SegmentParams {
            start_blue_score: 0,
            epoch_width: self.epoch_width,
            ghostdag_k: self.ghostdag_k,
            finality_depth: self.finality_depth,
        }
    }

    /// The epoch of a block with blue score `blue_score`.
    pub fn epoch_of(&self, blue_score: u64) -> u64 {
        blue_score / self.epoch_width
    }

    /// The epoch whose opening block a fresh build starts at for a sink with blue score
    /// `sink_blue_score`: `RESUME_EPOCHS_BELOW_SINK` epochs below the sink's (epoch 0 at most).
    /// Built there and replayed to the sink, the engine's commitments are exact from the next
    /// opening block on, and a reorg up to `E + 1` blue scores below the sink rewinds in place.
    pub fn fresh_build_epoch(&self, sink_blue_score: u64) -> u64 {
        self.epoch_of(sink_blue_score)
            .saturating_sub(RESUME_EPOCHS_BELOW_SINK)
    }
}

/// Steps the shadow's UTXO set back along the selected chain, from the sink's set to the set
/// after an earlier chain block (the opening block a fresh build starts at). Feed it the diffs
/// above the target, newest first, then `apply` it to the sink's set.
#[derive(Debug, Default, Clone)]
pub struct ShadowStepBack(UtxoStepBack);

impl ShadowStepBack {
    pub fn new() -> Self {
        Self::default()
    }

    /// Undoes one diff: `removed` is what the diff removed (with the entries it removed, as in
    /// `UtxoDiff::remove`), `added` the outpoints it added (`UtxoDiff::add` keys).
    pub fn undo_diff<'a, R, A>(&mut self, removed: R, added: A)
    where
        R: IntoIterator<Item = (&'a TransactionOutpoint, &'a UtxoEntry)>,
        A: IntoIterator<Item = &'a TransactionOutpoint>,
    {
        let removed: Vec<(Key, InlineEntryBuf)> = removed
            .into_iter()
            .map(|(op, e)| encode_rusty_kaspa_entry_inline(op, e))
            .collect();
        self.0
            .undo_block(added.into_iter().map(encode_rusty_kaspa_outpoint), removed);
    }

    /// The encoded set after the target block, from the sink's set; pass it to
    /// `init_fresh_rocksdb_encoded`.
    pub fn apply<I>(self, sink_set: I) -> impl Iterator<Item = (Key, Vec<u8>)>
    where
        I: IntoIterator<Item = (TransactionOutpoint, UtxoEntry)>,
    {
        self.0.apply(
            sink_set
                .into_iter()
                .map(|(op, e)| encode_rusty_kaspa_entry_inline(&op, &e)),
        )
    }
}

/// True when `err` means the reorg went below what the engine can rewind, so the caller should
/// clear the store and rebuild at the new sink (`RebuildBackoff` bounds how often).
pub fn needs_rebuild(err: &EpmtError) -> bool {
    matches!(err, EpmtError::UndoWindowUncovered { .. })
}

/// What the caller does after a reorg the engine cannot rewind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebuildDecision {
    /// Clear the store and build afresh at the new sink now.
    RebuildNow,
    /// Stay disabled; ask again after this long.
    Wait(Duration),
    /// The attempt limit is spent: stay disabled until restart.
    GiveUp,
}

/// Bounded retries with exponential back-off for rebuilding the shadow after a deep reorg:
/// attempt `n` (from 1) is allowed `base * 2^(n-1)` after attempt `n - 1`, and at most
/// `max_attempts` attempts are made before `reset`.
#[derive(Debug, Clone)]
pub struct RebuildBackoff {
    pub max_attempts: u32,
    pub base: Duration,
    attempts: u32,
    not_before: Option<Instant>,
}

impl Default for RebuildBackoff {
    fn default() -> Self {
        Self::new(5, Duration::from_secs(30))
    }
}

impl RebuildBackoff {
    pub fn new(max_attempts: u32, base: Duration) -> Self {
        Self {
            max_attempts,
            base,
            attempts: 0,
            not_before: None,
        }
    }

    /// Attempts made since the last `reset`.
    pub fn attempts(&self) -> u32 {
        self.attempts
    }

    /// Decides at time `now` whether to rebuild; a `RebuildNow` counts as an attempt.
    pub fn next(&mut self, now: Instant) -> RebuildDecision {
        if let Some(t) = self.not_before {
            if now < t {
                return RebuildDecision::Wait(t - now);
            }
        }
        if self.attempts >= self.max_attempts {
            return RebuildDecision::GiveUp;
        }
        let delay = self.base.saturating_mul(1u32 << self.attempts.min(20));
        self.attempts += 1;
        self.not_before = Some(now + delay);
        RebuildDecision::RebuildNow
    }

    /// Forgets earlier attempts; call once a rebuilt shadow has followed the chain across an
    /// epoch boundary.
    pub fn reset(&mut self) {
        self.attempts = 0;
        self.not_before = None;
    }
}

/// A shadow store reopened at its persisted anchor, not yet resumed. The caller picks the epoch
/// to resume at (`resume_epoch`), finds that epoch's opening block on the anchor block's
/// selected chain, and calls `VirtualShadowCommitment::resume`.
#[cfg(feature = "rocksdb")]
pub struct ReopenedShadowStore {
    hyb: HybridPmt<RocksSubtreeStore>,
    anchor: PersistedAnchor,
}

#[cfg(feature = "rocksdb")]
impl ReopenedShadowStore {
    /// The block whose post-state the store's pages hold.
    pub fn anchor_hash(&self) -> Hash {
        Hash::from_bytes(self.anchor.block_hash)
    }

    pub fn anchor_blue_score(&self) -> u64 {
        self.anchor.blue_score
    }

    /// The epoch to resume at for a sink with blue score `sink_blue_score`: as close to
    /// `RESUME_EPOCHS_BELOW_SINK` epochs below the sink's epoch as the store's journal allows and
    /// never above the anchor's epoch. `None` when the store cannot give exact commitments at
    /// the sink (the sink's epoch is not above any reachable epoch): clear it and rebuild.
    pub fn resume_epoch(&self, cfg: &ShadowConfig, sink_blue_score: u64) -> Result<Option<u64>> {
        let a = cfg.epoch_of(self.anchor.blue_score);
        let floor = self.hyb.resume_floor(a)?;
        Ok(resume_epoch(cfg.epoch_of(sink_blue_score), a, floor))
    }
}

#[cfg(feature = "rocksdb")]
impl VirtualShadowCommitment<RocksSubtreeStore> {
    /// Reopens an existing RocksDB shadow store at its persisted anchor.
    ///
    /// Returns `Ok(Some(store))` when the store has a clean `fold_state`, a current
    /// `shadow_anchor` written under `cfg`'s epoch parameters and pin depth, and passes
    /// `HybridPmt::reopen_from_store(..., Some(&anchor.base_id))`; the caller then resumes it
    /// (`resume`) and replays the chain after the resume block. Returns `Ok(None)` only if the
    /// store is absent or holds no keys at all, so a fresh build can use it. Any non-empty store
    /// that cannot be reopened (torn commit, missing, malformed or earlier-format anchor, other
    /// epoch parameters or pin depth, corruption) returns `Err`; the caller must clear it
    /// before rebuilding, because building over it would mix stale pages, undo records and
    /// metadata into the new store.
    pub fn try_reopen_rocksdb(
        cfg: &ShadowConfig,
        scrub_on_reopen: bool,
    ) -> Result<Option<ReopenedShadowStore>> {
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
        let Some(anchor) = PersistedAnchor::decode(&raw_anchor) else {
            return Err(EpmtError::Storage(
                "shadow_anchor is malformed or of an earlier format; clear the store before rebuilding"
                    .into(),
            ));
        };
        if anchor.params_digest != kaspa_epmt::engine_params_digest(&[cfg.segment()]) {
            return Err(EpmtError::Storage(
                "shadow store was written under other epoch parameters; clear it before rebuilding"
                    .into(),
            ));
        }
        if cfg.pin_depth != 0 && cfg.pin_depth != anchor.pin_depth {
            return Err(EpmtError::Storage(format!(
                "shadow store pin depth {} does not match configured {}; clear it before rebuilding",
                anchor.pin_depth, cfg.pin_depth
            )));
        }
        let hyb = HybridPmt::reopen_from_store(
            anchor.pin_depth,
            store,
            scrub_on_reopen,
            Some(&anchor.base_id),
        )?;
        Ok(Some(ReopenedShadowStore { hyb, anchor }))
    }

    /// Resumes a reopened store at `(opening_hash, opening_blue_score)`, the opening block of the
    /// epoch `ReopenedShadowStore::resume_epoch` picked, on the anchor block's selected chain
    /// (the anchor block itself when that epoch is the anchor's). The store is stepped back to
    /// that block's state with its journal. The caller then replays every selected-chain block
    /// after it up to the sink; commitments are exact from the next opening block on.
    pub fn resume(
        cfg: &ShadowConfig,
        reopened: ReopenedShadowStore,
        opening_hash: Hash,
        opening_blue_score: u64,
    ) -> Result<Self> {
        let mut engine = HybridEpmtEngine::resume(
            reopened.hyb,
            &reopened.anchor,
            opening_hash.as_bytes(),
            opening_blue_score,
            &[cfg.segment()],
            META_SHADOW_ANCHOR_KEY,
        )?;
        if let Some(ref dir) = cfg.delta_spill_dir {
            engine = engine.with_delta_spill_dir(dir, cfg.delta_spill_threshold_bytes)?;
        }
        Ok(Self::wrap(engine))
    }

    /// Clears the shadow store directory (and the spill directory, if any) so a fresh build can
    /// use it. Call after `shutdown` of any tracker on the store.
    pub fn clear_rocksdb(cfg: &ShadowConfig) -> Result<()> {
        for dir in std::iter::once(&cfg.db_path).chain(cfg.delta_spill_dir.as_ref()) {
            match std::fs::remove_dir_all(dir) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(EpmtError::Storage(format!("clear {}: {e}", dir.display()))),
            }
        }
        Ok(())
    }

    /// Streaming zero-`BTreeMap` fresh initialization from owned `(TransactionOutpoint, UtxoEntry)`
    /// items: the UTXO set after `(opening_block_hash, opening_blue_score)`, the opening block of
    /// epoch `cfg.fresh_build_epoch(sink)` (or the sink's set itself at activation), using
    /// RocksDB SST bulk load and persisting the `shadow_anchor` for later restarts. The engine
    /// starts there as a resume point; the caller replays the chain after it to the sink, and
    /// commitments are exact from the next opening block on.
    pub fn init_fresh_rocksdb_owned<I>(
        cfg: &ShadowConfig,
        opening_block_hash: Hash,
        opening_blue_score: u64,
        estimated_coins: u64,
        initial_utxos: I,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (TransactionOutpoint, UtxoEntry)>,
    {
        Self::init_fresh_rocksdb_encoded(
            cfg,
            opening_block_hash,
            opening_blue_score,
            estimated_coins,
            initial_utxos
                .into_iter()
                .map(|(op, entry)| encode_rusty_kaspa_entry_inline(&op, &entry)),
        )
    }

    /// `init_fresh_rocksdb_owned` from already encoded items, such as `ShadowStepBack::apply`'s.
    pub fn init_fresh_rocksdb_encoded<I, E>(
        cfg: &ShadowConfig,
        opening_block_hash: Hash,
        opening_blue_score: u64,
        estimated_coins: u64,
        items: I,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (Key, E)>,
        E: AsRef<[u8]> + Sync,
    {
        let pin = if cfg.pin_depth == 0 {
            recommended_pin_depth(estimated_coins)
        } else {
            cfg.pin_depth
        };
        let store = open_empty_rocksdb(cfg)?;
        let hyb = HybridPmt::from_unsorted_iter(items, pin, store, None, Phase::Background)?;
        let mut engine = HybridEpmtEngine::from_hybrid(
            hyb,
            opening_block_hash.as_bytes(),
            opening_blue_score,
            cfg.epoch_width,
            cfg.ghostdag_k,
            cfg.finality_depth,
            None,
        )?
        .as_resume_point()
        .with_persisted_anchor_meta(META_SHADOW_ANCHOR_KEY)?;
        if let Some(ref dir) = cfg.delta_spill_dir {
            engine = engine.with_delta_spill_dir(dir, cfg.delta_spill_threshold_bytes)?;
        }
        Ok(Self::wrap(engine))
    }

    /// Backwards-compatible helper: reopens a store anchored exactly at `(anchor_block_hash,
    /// anchor_blue_score)` and resumes it there, or otherwise initializes from borrowed
    /// `initial_utxos` (the set after that block). Either way the engine starts at that block as
    /// a resume point: commitments are exact from the next opening block on.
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
        if let Some(reopened) = Self::try_reopen_rocksdb(cfg, scrub_on_reopen)? {
            if reopened.anchor_hash() == anchor_block_hash
                && reopened.anchor_blue_score() == anchor_blue_score
            {
                return Self::resume(cfg, reopened, anchor_block_hash, anchor_blue_score);
            }
            return Err(EpmtError::Storage(
                "persisted shadow store anchor does not match requested sink; clear store before rebuild".into(),
            ));
        }
        let items: Vec<(Key, InlineEntryBuf)> = initial_utxos
            .into_iter()
            .flatten()
            .map(|(op, entry)| encode_rusty_kaspa_entry_inline(op, entry))
            .collect();
        let estimated_coins = items.len() as u64;
        Self::init_fresh_rocksdb_encoded(cfg, anchor_block_hash, anchor_blue_score, estimated_coins, items)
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

        // A cleared store builds, reopens at its anchor, and rejects another pin depth or other
        // epoch parameters.
        std::fs::remove_dir_all(&dir).unwrap();
        let tracker =
            VirtualShadowCommitment::init_fresh_rocksdb_owned(&cfg, sink, 0, 1, vec![(op, e)])
                .unwrap();
        tracker.shutdown().unwrap();
        let reopened = VirtualShadowCommitment::try_reopen_rocksdb(&cfg, true)
            .unwrap()
            .unwrap();
        assert_eq!(
            (reopened.anchor_hash(), reopened.anchor_blue_score()),
            (sink, 0)
        );
        drop(reopened);
        let mut other = cfg.clone();
        other.pin_depth = 7;
        assert!(VirtualShadowCommitment::try_reopen_rocksdb(&other, false).is_err());
        let mut other = cfg.clone();
        other.epoch_width = 20;
        assert!(VirtualShadowCommitment::try_reopen_rocksdb(&other, false).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(feature = "rocksdb")]
    /// A selected chain of virtual diffs on contiguous blue scores `1..=n`, from a genesis set.
    struct TestChain {
        genesis: Vec<(TransactionOutpoint, UtxoEntry)>,
        /// Per block: (hash, blue score, removed with entries, added).
        blocks: Vec<(
            Hash,
            u64,
            Vec<(TransactionOutpoint, UtxoEntry)>,
            Vec<(TransactionOutpoint, UtxoEntry)>,
        )>,
    }

    #[cfg(feature = "rocksdb")]
    fn test_entry(seed: u64, daa: u64) -> UtxoEntry {
        let mut script = vec![0u8; 34];
        script[..8].copy_from_slice(&seed.to_le_bytes());
        UtxoEntry::new(
            1_000 + seed,
            ScriptPublicKey::from_vec(0, script),
            daa,
            false,
            None,
        )
    }

    #[cfg(feature = "rocksdb")]
    fn test_outpoint(n: u64) -> TransactionOutpoint {
        let mut h = [0u8; 32];
        h[..8].copy_from_slice(&n.to_le_bytes());
        h[31] = 0x7d;
        TransactionOutpoint::new(Hash::from_bytes(h), (n % 3) as u32)
    }

    #[cfg(feature = "rocksdb")]
    fn test_chain(branch: u8, from: &TestChain, split_bs: u64, n: u64) -> TestChain {
        let mut live: Vec<(TransactionOutpoint, UtxoEntry)> = from.genesis.clone();
        let mut blocks = Vec::new();
        for b in from.blocks.iter().filter(|b| b.1 <= split_bs) {
            live.retain(|(op, _)| !b.2.iter().any(|(r, _)| r == op));
            live.extend(b.3.iter().cloned());
            blocks.push(b.clone());
        }
        let mut next = 1_000_000 * branch as u64;
        for bs in split_bs + 1..=n {
            let mut removed = Vec::new();
            for i in 0..2u64 {
                if live.len() > 4 {
                    let idx = ((bs * 7 + i * 13 + branch as u64) as usize) % live.len();
                    removed.push(live.remove(idx));
                }
            }
            let mut added = Vec::new();
            for _ in 0..2 {
                next += 1;
                added.push((test_outpoint(next), test_entry(next, bs)));
            }
            live.extend(added.iter().cloned());
            let mut h = [branch; 32];
            h[..8].copy_from_slice(&bs.to_le_bytes());
            blocks.push((Hash::from_bytes(h), bs, removed, added));
        }
        TestChain {
            genesis: from.genesis.clone(),
            blocks,
        }
    }

    #[cfg(feature = "rocksdb")]
    fn base_chain(n: u64) -> TestChain {
        let genesis = (0..40u64)
            .map(|i| (test_outpoint(i), test_entry(i, 0)))
            .collect();
        test_chain(
            1,
            &TestChain {
                genesis,
                blocks: Vec::new(),
            },
            0,
            n,
        )
    }

    #[cfg(feature = "rocksdb")]
    fn set_after(c: &TestChain, bs: u64) -> Vec<(TransactionOutpoint, UtxoEntry)> {
        let mut live = c.genesis.clone();
        for b in c.blocks.iter().filter(|b| b.1 <= bs) {
            live.retain(|(op, _)| !b.2.iter().any(|(r, _)| r == op));
            live.extend(b.3.iter().cloned());
        }
        live
    }

    #[cfg(feature = "rocksdb")]
    fn apply<S: SubtreeStore + 'static>(
        t: &mut VirtualShadowCommitment<S>,
        b: &(
            Hash,
            u64,
            Vec<(TransactionOutpoint, UtxoEntry)>,
            Vec<(TransactionOutpoint, UtxoEntry)>,
        ),
    ) -> Hash32 {
        t.apply_virtual_diff(
            b.0,
            b.1,
            b.2.iter().map(|(op, _)| op),
            b.3.iter().map(|(op, e)| (op, e)),
        )
        .unwrap()
    }

    #[cfg(feature = "rocksdb")]
    fn reference(cfg: &ShadowConfig, c: &TestChain) -> Vec<Hash32> {
        let g: Vec<(&TransactionOutpoint, &UtxoEntry)> =
            c.genesis.iter().map(|(o, e)| (o, e)).collect();
        let mut t = VirtualShadowCommitment::from_initial_utxos_in_memory(
            cfg,
            Hash::from_bytes([0; 32]),
            0,
            g,
        )
        .unwrap();
        c.blocks.iter().map(|b| apply(&mut t, b)).collect()
    }

    #[cfg(feature = "rocksdb")]
    fn opening(cfg: &ShadowConfig, c: &TestChain, epoch: u64) -> (Hash, u64) {
        if epoch == 0 {
            return (Hash::from_bytes([0; 32]), 0);
        }
        let b = c
            .blocks
            .iter()
            .find(|b| cfg.epoch_of(b.1) == epoch)
            .unwrap();
        (b.0, b.1)
    }

    #[cfg(feature = "rocksdb")]
    fn rocks_cfg(name: &str) -> ShadowConfig {
        let dir = std::env::temp_dir().join(format!("epmt_hook_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        ShadowConfig {
            enabled: true,
            db_path: dir,
            pin_depth: 6,
            epoch_width: 10,
            ghostdag_k: 2,
            finality_depth: 432_000,
            rocksdb_cache_mb: 8,
            ..ShadowConfig::default()
        }
    }

    /// Builds a tracker the way a node starting at `sink` does with no usable store: at the
    /// opening block `cfg.fresh_build_epoch(sink)` from the sink's set stepped back, then replays.
    #[cfg(feature = "rocksdb")]
    fn fresh_at(
        cfg: &ShadowConfig,
        c: &TestChain,
        sink: u64,
    ) -> VirtualShadowCommitment<RocksSubtreeStore> {
        let (oh, obs) = opening(cfg, c, cfg.fresh_build_epoch(sink));
        let mut back = ShadowStepBack::new();
        for b in c.blocks.iter().rev().filter(|b| b.1 > obs && b.1 <= sink) {
            back.undo_diff(b.2.iter().map(|(o, e)| (o, e)), b.3.iter().map(|(o, _)| o));
        }
        let items: Vec<(Key, Vec<u8>)> = back.apply(set_after(c, sink)).collect();
        let mut t =
            VirtualShadowCommitment::init_fresh_rocksdb_encoded(cfg, oh, obs, 0, items).unwrap();
        for b in c.blocks.iter().filter(|b| b.1 > obs && b.1 <= sink) {
            apply(&mut t, b);
        }
        t
    }

    #[cfg(feature = "rocksdb")]
    #[test]
    fn restarted_shadow_resumes_below_its_sink_and_matches_a_continuous_one() {
        let cfg = rocks_cfg("resume");
        let c = base_chain(80);
        let refc = reference(&cfg, &c);
        for sink in [31u64, 40, 45, 49] {
            VirtualShadowCommitment::clear_rocksdb(&cfg).unwrap();
            let t = fresh_at(&cfg, &c, 3);
            let mut t = t;
            for b in c.blocks.iter().filter(|b| b.1 > 3 && b.1 <= sink) {
                apply(&mut t, b);
            }
            t.shutdown().unwrap();
            let reopened = VirtualShadowCommitment::try_reopen_rocksdb(&cfg, false)
                .unwrap()
                .unwrap();
            let epoch = reopened.resume_epoch(&cfg, sink).unwrap().unwrap();
            assert!(epoch < cfg.epoch_of(sink));
            let (oh, obs) = opening(&cfg, &c, epoch);
            let mut t = VirtualShadowCommitment::resume(&cfg, reopened, oh, obs).unwrap();
            for b in c.blocks.iter().filter(|b| b.1 > obs) {
                let got = apply(&mut t, b);
                if b.1 >= sink {
                    assert_eq!(got, refc[b.1 as usize - 1], "sink {sink}: bs {}", b.1);
                }
            }
            t.shutdown().unwrap();
        }
        VirtualShadowCommitment::clear_rocksdb(&cfg).unwrap();
    }

    #[cfg(feature = "rocksdb")]
    #[test]
    fn shadow_built_below_its_sink_follows_reorgs_and_asks_for_a_rebuild_when_too_deep() {
        let cfg = rocks_cfg("reorg");
        let c = base_chain(57);
        let sink = 57;
        for depth in [1u64, 2, 10, 11] {
            VirtualShadowCommitment::clear_rocksdb(&cfg).unwrap();
            let mut t = fresh_at(&cfg, &c, sink);
            assert_eq!(
                t.metrics().utxo_commitment,
                reference(&cfg, &c)[sink as usize - 1]
            );
            let split = sink - depth;
            let new = test_chain(2, &c, split, sink + 15);
            let refc = reference(&cfg, &new);
            t.rewind_for_reorg(split).unwrap();
            let landed = t.metrics().last_blue_score;
            for b in new.blocks.iter().filter(|b| b.1 > landed) {
                let got = apply(&mut t, b);
                if b.1 > split {
                    assert_eq!(got, refc[b.1 as usize - 1], "depth {depth}: bs {}", b.1);
                }
            }
            t.shutdown().unwrap();
        }
        // Deeper than the engine reaches: the caller is told to rebuild, and a rebuild at the new
        // sink is exact there.
        VirtualShadowCommitment::clear_rocksdb(&cfg).unwrap();
        let mut t = fresh_at(&cfg, &c, sink);
        let new = test_chain(3, &c, 20, sink + 5);
        let err = t.rewind_for_reorg(20).unwrap_err();
        assert!(needs_rebuild(&err), "{err:?}");
        let mut backoff = RebuildBackoff::default();
        assert_eq!(backoff.next(Instant::now()), RebuildDecision::RebuildNow);
        t.shutdown().unwrap();
        VirtualShadowCommitment::clear_rocksdb(&cfg).unwrap();
        let t = fresh_at(&cfg, &new, sink + 5);
        assert_eq!(
            t.metrics().utxo_commitment,
            reference(&cfg, &new)[sink as usize + 4]
        );
        t.shutdown().unwrap();
        VirtualShadowCommitment::clear_rocksdb(&cfg).unwrap();
    }

    #[test]
    fn rebuild_backoff_waits_longer_each_time_and_gives_up() {
        let mut b = RebuildBackoff::new(3, Duration::from_secs(10));
        let t0 = Instant::now();
        assert_eq!(b.next(t0), RebuildDecision::RebuildNow);
        assert_eq!(
            b.next(t0 + Duration::from_secs(4)),
            RebuildDecision::Wait(Duration::from_secs(6))
        );
        assert_eq!(
            b.next(t0 + Duration::from_secs(10)),
            RebuildDecision::RebuildNow
        );
        assert_eq!(
            b.next(t0 + Duration::from_secs(20)),
            RebuildDecision::Wait(Duration::from_secs(10))
        );
        assert_eq!(
            b.next(t0 + Duration::from_secs(30)),
            RebuildDecision::RebuildNow
        );
        assert_eq!(b.attempts(), 3);
        assert_eq!(
            b.next(t0 + Duration::from_secs(1000)),
            RebuildDecision::GiveUp
        );
        b.reset();
        assert_eq!(
            b.next(t0 + Duration::from_secs(1000)),
            RebuildDecision::RebuildNow
        );
        assert!(needs_rebuild(&EpmtError::UndoWindowUncovered {
            target_epoch_id: 1,
            earliest_available: None
        }));
        assert!(!needs_rebuild(&EpmtError::Storage("x".into())));
    }
}
