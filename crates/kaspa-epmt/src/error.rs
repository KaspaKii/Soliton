use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum EpmtError {
    #[error("u48 value out of range: {0}")]
    U48Overflow(u64),
    #[error("UTXO entry length exceeds u32 consensus bound: {0}")]
    EntryTooLarge(usize),
    #[error("invalid block rate (BPS must be > 0): {0}")]
    InvalidBps(u64),
    #[error("invalid split depth: {0}")]
    InvalidSplitDepth(u16),
    #[error("invalid hybrid pin_depth (must be 1..=24): {0}")]
    InvalidPinDepth(u16),
    #[error("invalid epoch_width ({epoch_width}): must satisfy E > ghostdag_k + 1 ({ghostdag_k} + 1)")]
    InvalidEpochWidth { epoch_width: u64, ghostdag_k: u64 },
    #[error("epoch_width ({epoch_width}) does not divide finality_depth ({finality_depth})")]
    EpochDoesNotDivideFinality {
        epoch_width: u64,
        finality_depth: u64,
    },
    #[error("duplicate key in sorted set")]
    DuplicateKey,
    #[error("duplicate key in block removals")]
    DuplicateRemovalKey,
    #[error("duplicate key in block additions")]
    DuplicateAdditionKey,
    #[error("key present in both block removals and additions (unreduced diff)")]
    OverlappingDiffKey,
    #[error("recreating previously spent outpoint within epoch delta log")]
    RecreatedSpentKey,
    #[error("inserting already-live key")]
    KeyAlreadyLive,
    #[error("deleting absent key")]
    KeyAbsent,
    #[error("blue_score did not advance on selected chain (parent={parent}, child={child})")]
    BlueScoreRegression { parent: u64, child: u64 },
    #[error("blue_score epoch regressed on selected chain (parent={parent}, child={child})")]
    EpochRegression { parent: u64, child: u64 },
    #[error("multi-epoch jump (parent={parent_epoch}, child={child_epoch}) forbidden under E > k + 1")]
    EpochJumpExceeded { parent_epoch: u64, child_epoch: u64 },
    #[error("malformed UTXO entry: {0}")]
    InvalidEntry(&'static str),
    #[error("block diff has {pages} pages, above MAX_DIFF_PAGES ({max})")]
    DiffTooManyPages { pages: usize, max: usize },
    #[error("malformed proof: {0}")]
    InvalidProof(&'static str),
    #[error("snapshot error: {0}")]
    Snapshot(&'static str),
    #[error("all snapshot peers failed")]
    AllPeersFailed,
    #[error("malformed subtree page: {0}")]
    InvalidPage(&'static str),
    #[error("subtree page root mismatch against TopArena for bucket {bucket_id}")]
    PageIntegrityMismatch { bucket_id: u32 },
    #[error("reopened store base_id does not match expected base_id")]
    BaseIdMismatch {
        expected: [u8; 48],
        actual: [u8; 48],
    },
    #[error("malformed undo record: {0}")]
    InvalidUndo(&'static str),
    #[error("undo journal does not cover target epoch {target_epoch_id} (earliest available: {earliest_available:?})")]
    UndoWindowUncovered {
        target_epoch_id: u64,
        earliest_available: Option<u64>,
    },
    #[error("persisted store has an incomplete epoch commit for epoch {epoch_id}; rebuild or resync from a verified snapshot")]
    IncompleteEpochCommit { epoch_id: u64 },
    #[error("storage backend error: {0}")]
    Storage(String),
    /// A background fold job panicked. The engine's in-memory tree may no longer match its
    /// store: drop the engine and reopen the store (which rejects a torn commit) or rebuild.
    #[error("background epoch fold panicked: {0}")]
    FoldPanicked(String),
    #[error("invalid epoch schedule: {0}")]
    Schedule(kaspa_epmt_verify::ScheduleError),
    /// A block's diff does not apply to the live set (it removes an absent key, adds a live
    /// key, or re-creates a key spent earlier in its epoch window). Found when that window is
    /// folded, which names the first such block.
    #[error(
        "block {} at blue score {blue_score} has an invalid diff: {reason}",
        hex32(block_hash)
    )]
    InvalidBlockDiff {
        block_hash: [u8; 32],
        blue_score: u64,
        reason: Box<EpmtError>,
    },
}

fn hex32(h: &[u8; 32]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}

pub type Result<T> = std::result::Result<T, EpmtError>;

impl From<kaspa_epmt_verify::VerifyError> for EpmtError {
    fn from(err: kaspa_epmt_verify::VerifyError) -> Self {
        match err {
            kaspa_epmt_verify::VerifyError::U48Overflow(v) => EpmtError::U48Overflow(v),
            kaspa_epmt_verify::VerifyError::EntryTooLarge(n) => EpmtError::EntryTooLarge(n),
            kaspa_epmt_verify::VerifyError::InvalidEntry(m) => EpmtError::InvalidEntry(m),
            kaspa_epmt_verify::VerifyError::InvalidProof(m) => EpmtError::InvalidProof(m),
            kaspa_epmt_verify::VerifyError::Snapshot(m) => EpmtError::Snapshot(m),
            kaspa_epmt_verify::VerifyError::Schedule(e) => EpmtError::Schedule(e),
        }
    }
}

impl From<kaspa_epmt_verify::ScheduleError> for EpmtError {
    fn from(err: kaspa_epmt_verify::ScheduleError) -> Self {
        EpmtError::Schedule(err)
    }
}
