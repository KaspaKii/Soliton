#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{Path, Request, State};
use axum::http::{header::CONTENT_TYPE, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::{Parser, ValueEnum};
use kaspa_epmt::snapshot::{
    records_response_allowed, MAX_RECORDS_PER_RESPONSE, MAX_RECORD_BYTES_PER_RESPONSE,
};
use kaspa_epmt::{
    encode_entry, generate_batch_proof, generate_proof, make_key,
    net_delta_log, verify_batch_proof, verify_delta_event_proof, verify_proof, DeltaEpochSlot,
    DeltaEventKind, DeltaEventOutcome, DeltaWindowIndex, EpmtState, EpochCoordinator, Hash32,
    HonestSnapshotPeer, Key, ProofOutcome, SnapshotPeer, VerifiedBatchProof, VerifiedDeltaEvent,
    VerifiedProof, DEFAULT_EPOCH_WIDTH, DEFAULT_GHOSTDAG_K, KASPA_FINALITY_DEPTH_10BPS,
};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, RwLock, Semaphore};
use tracing::{info, warn};

const COORDINATOR_WINDOW: usize = 2048;

/// Largest `/v1/verify-batch` request body accepted (computed, not measured). An honest request
/// for `MAX_BATCH_KEYS` (4,096) keys over a set of up to 2^40 coins: below the levels its keys
/// share, each key's own path has at most 40 levels of 64 bytes (a 3-byte node and a 61-byte
/// stub), a 9-byte terminal header and an entry of up to 1,024 bytes, plus 3 bytes for its share
/// of the shared nodes: 3,596 bytes per key, 14.73 MB of proof, 29.46 MB as hex. With 75 bytes
/// of JSON per key for the key list and the fixed fields, about 29.8 MB; rounded up to 32 MiB.
const VERIFY_BATCH_MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

/// Kaspa network selector. Default JSON-wRPC ports follow rusty-kaspa `kaspad/src/args.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Network {
    Mainnet,
    Testnet,
}

impl Network {
    fn as_str(self) -> &'static str {
        match self {
            Network::Mainnet => "mainnet",
            Network::Testnet => "testnet",
        }
    }
}

impl std::fmt::Display for Network {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

fn default_kaspad_wrpc_for_network(network: Network) -> &'static str {
    match network {
        Network::Testnet => "ws://127.0.0.1:18210",
        Network::Mainnet => "ws://127.0.0.1:18110",
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[derive(Parser, Debug)]
#[command(name = "kaspa-epmt-sidecar")]
#[command(about = "Permissionless shadow-mode E-PMT v2.4 sidecar, proof & snapshot server")]
struct Args {
    /// HTTP listen address (default 127.0.0.1:18310; avoids kaspad's 18110 mainnet JSON-wRPC port)
    #[arg(long, default_value = "127.0.0.1:18310")]
    listen: SocketAddr,
    /// Kaspa network name used to choose the default kaspad JSON-wRPC port (mainnet=18110, testnet=18210)
    #[arg(long, value_enum, default_value_t = Network::Mainnet)]
    network: Network,
    /// Integer epoch width E (`blue_score / E`, default 1,000 divides 432,000 finality depth)
    #[arg(long, default_value_t = DEFAULT_EPOCH_WIDTH)]
    epoch_width: u64,
    #[arg(long, default_value_t = DEFAULT_GHOSTDAG_K)]
    ghostdag_k: u64,
    #[arg(long, default_value_t = KASPA_FINALITY_DEPTH_10BPS)]
    finality_depth: u64,
    /// kaspad JSON-wRPC endpoint URL (defaults to ws://127.0.0.1:18110 for mainnet or 18210 for testnet)
    #[arg(long)]
    kaspad_wrpc: Option<String>,
    /// Run built-in block simulator (incompatible with --enable-ingest)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    simulate: bool,
    /// Explicitly enable POST /v1/ingest/block (off by default; refused when --simulate=true)
    #[arg(long, default_value_t = false)]
    enable_ingest: bool,
    /// Optional shared secret required in the `X-Epmt-Ingest-Secret` header for POST /v1/ingest/block
    /// (falls back to EPMT_INGEST_SECRET environment variable if set)
    #[arg(long)]
    ingest_secret: Option<String>,
    #[arg(long, default_value_t = 100)]
    sim_block_ms: u64,
    #[arg(long, default_value_t = 5_000)]
    sim_coins: usize,
    /// Most requests served at once on the public routes; further requests get HTTP 503
    #[arg(long, default_value_t = 64)]
    max_concurrent_requests: usize,
    /// Most CPU-bound handlers (proofs, verification, snapshot records) running at once
    /// (0 = the number of CPUs)
    #[arg(long, default_value_t = 0)]
    max_concurrent_work: usize,
    /// Wall-clock limit in seconds for one request on the public routes (HTTP 503 when exceeded)
    #[arg(long, default_value_t = 30)]
    request_timeout_secs: u64,
}

#[derive(Clone)]
struct RawBlockDiff {
    removals: Vec<Key>,
    additions: Vec<(Key, Vec<u8>)>,
}

/// Persistent `Arc`-linked list of raw block diffs (newest at the tail, `parent` points to the
/// previous block of the same epoch window). A child branch shares its parent's nodes, so each
/// ingested block stores only its own diff.
struct RawDiffNode {
    parent: Option<Arc<RawDiffNode>>,
    diff: RawBlockDiff,
}

impl Drop for RawDiffNode {
    // Iterative unlink so a long uniquely-owned chain does not recurse on drop.
    fn drop(&mut self) {
        let mut cur = self.parent.take();
        while let Some(node) = cur {
            match Arc::try_unwrap(node) {
                Ok(mut n) => cur = n.parent.take(),
                Err(_) => break,
            }
        }
    }
}

/// Raw diffs of a chain in application order (oldest first).
fn collect_raw_diffs(tail: Option<&Arc<RawDiffNode>>) -> Vec<&RawBlockDiff> {
    let mut chain: Vec<&RawBlockDiff> = Vec::new();
    let mut cur = tail;
    while let Some(node) = cur {
        chain.push(&node.diff);
        cur = node.parent.as_ref();
    }
    chain.reverse();
    chain
}

/// Latest addition of each key over one raw-diff window, kept across requests. Moving to a tail
/// that extends the current one indexes only the new blocks; any other tail rebuilds.
#[derive(Default)]
struct RawWindowIndex {
    tail: Option<Arc<RawDiffNode>>,
    nodes: Vec<Arc<RawDiffNode>>,
    additions: HashMap<Key, (u32, u32)>,
}

impl RawWindowIndex {
    fn is_at(&self, tail: Option<&Arc<RawDiffNode>>) -> bool {
        match (&self.tail, tail) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    fn sync(&mut self, tail: Option<&Arc<RawDiffNode>>) {
        if self.is_at(tail) {
            return;
        }
        let mut fresh: Vec<Arc<RawDiffNode>> = Vec::new();
        let mut cur = tail.cloned();
        let mut found = self.tail.is_none();
        while let Some(n) = cur {
            if matches!(&self.tail, Some(t) if Arc::ptr_eq(t, &n)) {
                found = true;
                break;
            }
            cur = n.parent.clone();
            fresh.push(n);
        }
        if !found {
            *self = Self::default();
        }
        for n in fresh.into_iter().rev() {
            let idx = self.nodes.len() as u32;
            // Later blocks win; within a block the last listed addition wins.
            for (j, (k, _)) in n.diff.additions.iter().enumerate() {
                self.additions.insert(*k, (idx, j as u32));
            }
            self.nodes.push(n);
        }
        self.tail = tail.cloned();
    }

    fn latest(&self, key: &Key) -> Option<&Vec<u8>> {
        let &(n, j) = self.additions.get(key)?;
        Some(&self.nodes[n as usize].diff.additions[j as usize].1)
    }
}

/// Per-process cache behind `/v1/delta-proof`: one proof index and one raw-diff index for each
/// delta window of the branch last served. Requests at the same or a later tip of that branch
/// reuse it, so a request costs O(log window) plus the new blocks since the previous request.
#[derive(Default)]
struct DeltaCache {
    curr: DeltaWindowIndex,
    prev: DeltaWindowIndex,
    raw_curr: RawWindowIndex,
    raw_prev: RawWindowIndex,
}

impl DeltaCache {
    fn sync(&mut self, state: &EpmtState, branch: &BranchData) {
        // At an epoch boundary the closed window becomes DeltaPrev: hand its index over.
        if !self.prev.is_at(state.delta_prev_log.as_ref())
            && self.curr.is_at(state.delta_prev_log.as_ref())
        {
            std::mem::swap(&mut self.prev, &mut self.curr);
        }
        if !self.raw_prev.is_at(branch.delta_prev_raw.as_ref())
            && self.raw_curr.is_at(branch.delta_prev_raw.as_ref())
        {
            std::mem::swap(&mut self.raw_prev, &mut self.raw_curr);
        }
        self.prev.sync(state.delta_prev_log.as_ref());
        self.curr.sync(state.delta_curr_log.as_ref());
        self.raw_prev.sync(branch.delta_prev_raw.as_ref());
        self.raw_curr.sync(branch.delta_curr_raw.as_ref());
    }
}

/// Per-branch snapshot and raw-diff state so reorgs never desync `HonestSnapshotPeer` or Addition proofs.
#[derive(Clone)]
struct BranchData {
    base_utxos: Arc<BTreeMap<Key, Vec<u8>>>,
    delta_prev_raw: Option<Arc<RawDiffNode>>,
    delta_curr_raw: Option<Arc<RawDiffNode>>,
}

struct BranchStore {
    entries: HashMap<Hash32, Arc<BranchData>>,
    /// Digest of the ingest request that produced each ingested block, so a re-post of the
    /// same block can be recognised as a replay. Evicted together with `entries`.
    ingest_digests: HashMap<Hash32, Hash32>,
    order: VecDeque<Hash32>,
    max_retained: usize,
}

impl BranchStore {
    fn new(max_retained: usize) -> Self {
        let cap = max_retained.max(16);
        Self {
            entries: HashMap::with_capacity(cap),
            ingest_digests: HashMap::with_capacity(cap),
            order: VecDeque::with_capacity(cap),
            max_retained: cap,
        }
    }

    fn insert(&mut self, block_hash: Hash32, data: Arc<BranchData>) {
        if self.entries.contains_key(&block_hash) {
            self.entries.insert(block_hash, data);
            return;
        }
        while self.entries.len() >= self.max_retained {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
                self.ingest_digests.remove(&oldest);
            } else {
                break;
            }
        }
        self.entries.insert(block_hash, data);
        self.order.push_back(block_hash);
    }

    fn get(&self, block_hash: &Hash32) -> Option<Arc<BranchData>> {
        self.entries.get(block_hash).cloned()
    }

    fn insert_ingested(&mut self, block_hash: Hash32, data: Arc<BranchData>, digest: Hash32) {
        self.insert(block_hash, data);
        self.ingest_digests.insert(block_hash, digest);
    }

    fn ingest_digest(&self, block_hash: &Hash32) -> Option<Hash32> {
        self.ingest_digests.get(block_hash).copied()
    }
}

/// Digest of everything in an ingest request that determines the resulting state: the parent
/// as sent, the blue score and the parsed diff. Local bookkeeping only, not a consensus hash.
fn ingest_request_digest(
    parent: Option<&Hash32>,
    blue_score: u64,
    rems: &[Key],
    adds: &[(Key, Vec<u8>)],
) -> Hash32 {
    let mut st = blake2b_simd::Params::new().hash_length(32).to_state();
    match parent {
        Some(p) => {
            st.update(&[1]);
            st.update(p);
        }
        None => {
            st.update(&[0]);
        }
    }
    st.update(&blue_score.to_le_bytes());
    st.update(&(rems.len() as u64).to_le_bytes());
    for k in rems {
        st.update(k);
    }
    st.update(&(adds.len() as u64).to_le_bytes());
    for (k, e) in adds {
        st.update(k);
        st.update(&(e.len() as u64).to_le_bytes());
        st.update(e);
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(st.finalize().as_bytes());
    out
}

struct SidecarInner {
    state: Arc<EpmtState>,
    coordinator: EpochCoordinator,
    branches: BranchStore,
    active_branch: Arc<BranchData>,
    tip_block_hash: Hash32,
    snapshot_peer: Arc<HonestSnapshotPeer>,
    snapshot_base_block_hash: Hash32,
    blue_score: u64,
    live_keys: Vec<Key>,
    last_crit_us: f64,
    last_boundary_us: f64,
    blocks_processed: u64,
    epochs_completed: u64,
    max_epoch_gross_mutations: u64,
    max_epoch_net_mutations: u64,
    total_gross_mutations: u64,
    total_net_mutations: u64,
    recent_crit_us: VecDeque<f64>,
    mode_label: &'static str,
}

type SharedState = Arc<RwLock<SidecarInner>>;

#[derive(Clone)]
struct AppState {
    shared: SharedState,
    ingest_lock: Arc<Mutex<()>>,
    ingest_enabled: bool,
    ingest_secret: Option<Arc<str>>,
    /// Permits for CPU-bound work. A permit moves into the blocking task, so work abandoned by a
    /// timed-out request still counts until it finishes.
    work_limit: Arc<Semaphore>,
    delta_cache: Arc<std::sync::Mutex<DeltaCache>>,
}

type HandlerError = (StatusCode, String);

/// Runs `f` on the blocking pool once a work permit is free.
async fn run_blocking<T, F>(app: &AppState, f: F) -> Result<T, HandlerError>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let permit = Arc::clone(&app.work_limit)
        .acquire_owned()
        .await
        .map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "server shutting down".to_string(),
            )
        })?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        f()
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("worker failed: {e}"),
        )
    })
}

/// Concurrency and time limits for the public routes.
#[derive(Clone)]
struct RequestLimits {
    in_flight: Arc<Semaphore>,
    timeout: Duration,
}

async fn limit_requests(State(lim): State<RequestLimits>, req: Request, next: Next) -> Response {
    let Ok(_permit) = Arc::clone(&lim.in_flight).try_acquire_owned() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "too many concurrent requests",
        )
            .into_response();
    };
    match tokio::time::timeout(lim.timeout, next.run(req)).await {
        Ok(resp) => resp,
        Err(_) => (StatusCode::SERVICE_UNAVAILABLE, "request timed out").into_response(),
    }
}

#[derive(Serialize)]
struct StatusResponse {
    version: &'static str,
    spec_version: &'static str,
    mode: &'static str,
    epoch_width: u64,
    ghostdag_k: u64,
    epoch_id: u64,
    blue_score: u64,
    base_block_hash: String,
    base_blue_score: u64,
    blocks_processed: u64,
    utxo_commitment: String,
    base_root: String,
    base_count: u64,
    base_bytes: u64,
    cancelled_total: u64,
    last_crit_us: f64,
    last_boundary_us: f64,
}

#[derive(Serialize)]
struct OpeningResponse {
    epoch_id: u64,
    epoch_width: u64,
    blue_score: u64,
    base_block_hash: String,
    base_blue_score: u64,
    utxo_commitment: String,
    opening_hex: String,
    opening_bytes: usize,
}

#[derive(Serialize)]
struct AttestationPayload {
    domain: &'static str,
    epoch_id: u64,
    epoch_width: u64,
    blue_score: u64,
    base_block_hash: String,
    base_blue_score: u64,
    base_root: String,
    base_count: u64,
    base_bytes: u64,
    utxo_commitment: String,
    signing_message_hex: String,
}

#[derive(Serialize)]
struct ProofResponse {
    txid: String,
    index: u32,
    header_blue_score: u64,
    epoch_width: u64,
    header_commitment: String,
    base_block_hash: String,
    base_blue_score: u64,
    is_member: bool,
    proof_bytes: usize,
    proof_hex: String,
}

#[derive(Serialize)]
struct EdgeDto {
    parent_hash: String,
    d: u16,
    c_left: u64,
    b_left: u64,
    h_left: String,
    c_right: u64,
    b_right: u64,
    h_right: String,
}

#[derive(Serialize)]
struct RecordsResponse {
    node_hash: String,
    count: usize,
    records: Vec<(String, String)>,
}

#[derive(Deserialize)]
struct VerifyRequest {
    header_commitment: String,
    header_blue_score: u64,
    epoch_width: u64,
    txid: String,
    index: u32,
    proof_hex: String,
}

#[derive(Serialize)]
struct VerifyResponse {
    valid: bool,
    is_member: bool,
    base_block_hash: Option<String>,
    base_blue_score: Option<u64>,
    entry_hex: Option<String>,
    error: Option<String>,
}

fn sim_block_hash(bs: u64) -> Hash32 {
    let d = blake2b_simd::Params::new()
        .hash_length(32)
        .hash(&bs.to_le_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_bytes());
    out
}

async fn get_status(State(app): State<AppState>) -> Json<StatusResponse> {
    let g = app.shared.read().await;
    let (base_root, base_count, base_bytes) = g.state.base_triple();
    Json(StatusResponse {
        version: "0.9.10",
        spec_version: "2.4",
        mode: g.mode_label,
        epoch_width: g.state.epoch_width,
        ghostdag_k: g.state.ghostdag_k,
        epoch_id: g.state.epoch_id,
        blue_score: g.blue_score,
        base_block_hash: hex::encode(g.state.base_block_hash),
        base_blue_score: g.state.base_blue_score,
        blocks_processed: g.blocks_processed,
        utxo_commitment: hex::encode(g.state.utxo_commitment),
        base_root: hex::encode(base_root),
        base_count,
        base_bytes,
        cancelled_total: g.state.cancelled_total,
        last_crit_us: g.last_crit_us,
        last_boundary_us: g.last_boundary_us,
    })
}

async fn get_opening(
    State(app): State<AppState>,
) -> Result<Json<OpeningResponse>, StatusCode> {
    let g = app.shared.read().await;
    let opening = g
        .state
        .epoch_opening()
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    Ok(Json(OpeningResponse {
        epoch_id: g.state.epoch_id,
        epoch_width: g.state.epoch_width,
        blue_score: g.blue_score,
        base_block_hash: hex::encode(g.state.base_block_hash),
        base_blue_score: g.state.base_blue_score,
        utxo_commitment: hex::encode(g.state.utxo_commitment),
        opening_hex: hex::encode(opening),
        opening_bytes: opening.len(),
    }))
}

async fn get_attestation(State(app): State<AppState>) -> Json<AttestationPayload> {
    let g = app.shared.read().await;
    let (base_root, base_count, base_bytes) = g.state.base_triple();
    let mut msg = Vec::with_capacity(168);
    msg.extend_from_slice(b"KUTXO/pq-attest\0");
    msg.extend_from_slice(&g.state.epoch_width.to_le_bytes());
    msg.extend_from_slice(&g.state.epoch_id.to_le_bytes());
    msg.extend_from_slice(&g.blue_score.to_le_bytes());
    msg.extend_from_slice(&g.state.base_block_hash);
    msg.extend_from_slice(&g.state.base_blue_score.to_le_bytes());
    msg.extend_from_slice(&base_root);
    msg.extend_from_slice(&base_count.to_le_bytes());
    msg.extend_from_slice(&base_bytes.to_le_bytes());
    msg.extend_from_slice(&g.state.utxo_commitment);
    Json(AttestationPayload {
        domain: "KUTXO/pq-attest",
        epoch_id: g.state.epoch_id,
        epoch_width: g.state.epoch_width,
        blue_score: g.blue_score,
        base_block_hash: hex::encode(g.state.base_block_hash),
        base_blue_score: g.state.base_blue_score,
        base_root: hex::encode(base_root),
        base_count,
        base_bytes,
        utxo_commitment: hex::encode(g.state.utxo_commitment),
        signing_message_hex: hex::encode(msg),
    })
}

async fn get_proof(
    State(app): State<AppState>,
    Path((txid_hex, index)): Path<(String, u32)>,
) -> Result<Json<ProofResponse>, (StatusCode, String)> {
    let tx_bytes = hex::decode(&txid_hex)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("bad txid hex: {e}")))?;
    if tx_bytes.len() != 32 {
        return Err((StatusCode::BAD_REQUEST, "txid must be 32 bytes".into()));
    }
    let mut txid = [0u8; 32];
    txid.copy_from_slice(&tx_bytes);
    let key = make_key(&txid, index);

    let (state, branch, blue_score) = {
        let g = app.shared.read().await;
        (
            Arc::clone(&g.state),
            Arc::clone(&g.active_branch),
            g.blue_score,
        )
    };
    run_blocking(&app, move || {
        let proof = generate_proof(&state, &key, &branch.base_utxos)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let verified = verify_proof(
            &state.utxo_commitment,
            blue_score,
            state.epoch_width,
            &key,
            &proof,
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

        Ok(Json(ProofResponse {
            txid: txid_hex,
            index,
            header_blue_score: blue_score,
            epoch_width: state.epoch_width,
            header_commitment: hex::encode(state.utxo_commitment),
            base_block_hash: hex::encode(verified.base_block_hash),
            base_blue_score: verified.base_blue_score,
            is_member: matches!(verified.outcome, ProofOutcome::Member(_)),
            proof_bytes: proof.len(),
            proof_hex: hex::encode(&proof),
        }))
    })
    .await?
}

async fn get_snapshot_expand(
    State(app): State<AppState>,
    Path(hash_hex): Path<String>,
) -> Result<Json<Vec<EdgeDto>>, (StatusCode, String)> {
    let hb = hex::decode(&hash_hex).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    if hb.len() != 48 {
        return Err((StatusCode::BAD_REQUEST, "node hash must be 48 bytes".into()));
    }
    let mut h = [0u8; 48];
    h.copy_from_slice(&hb);

    let peer = Arc::clone(&app.shared.read().await.snapshot_peer);
    let edges = peer
        .expand(&h, 4, 64, 65_536)
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))?;
    Ok(Json(
        edges
            .into_iter()
            .map(|e| EdgeDto {
                parent_hash: hex::encode(e.parent_hash),
                d: e.d,
                c_left: e.c_left,
                b_left: e.b_left,
                h_left: hex::encode(e.h_left),
                c_right: e.c_right,
                b_right: e.b_right,
                h_right: hex::encode(e.h_right),
            })
            .collect(),
    ))
}

async fn get_snapshot_records(
    State(app): State<AppState>,
    Path(hash_hex): Path<String>,
) -> Result<Json<RecordsResponse>, (StatusCode, String)> {
    let hb = hex::decode(&hash_hex).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    if hb.len() != 48 {
        return Err((StatusCode::BAD_REQUEST, "node hash must be 48 bytes".into()));
    }
    let mut h = [0u8; 48];
    h.copy_from_slice(&hb);

    let peer = Arc::clone(&app.shared.read().await.snapshot_peer);
    let (count, nbytes) = peer
        .subtree_size(&h)
        .ok_or((StatusCode::NOT_FOUND, "missing subtree".to_string()))?;
    if !records_response_allowed(count, nbytes) {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "subtree of {count} records and {nbytes} bytes exceeds the records response cap \
                 ({MAX_RECORDS_PER_RESPONSE} records, {MAX_RECORD_BYTES_PER_RESPONSE} bytes when \
                 more than one record); expand it first"
            ),
        ));
    }
    run_blocking(&app, move || {
        let recs = peer
            .get_records(&h)
            .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))?;
        let encoded: Vec<(String, String)> = recs
            .into_iter()
            .map(|(k, e)| (hex::encode(k), hex::encode(e)))
            .collect();
        Ok(Json(RecordsResponse {
            node_hash: hash_hex,
            count: encoded.len(),
            records: encoded,
        }))
    })
    .await?
}

#[derive(Serialize)]
struct DeltaProofResponse {
    txid: String,
    index: u32,
    header_blue_score: u64,
    epoch_width: u64,
    header_commitment: String,
    epoch_slot: &'static str,
    event_kind: &'static str,
    block_hash: String,
    block_blue_score: u64,
    proof_bytes: usize,
    proof_hex: String,
}

#[derive(Deserialize)]
struct VerifyDeltaRequest {
    header_commitment: String,
    header_blue_score: u64,
    epoch_width: u64,
    txid: String,
    index: u32,
    proof_hex: String,
}

#[derive(Serialize)]
struct VerifyDeltaResponse {
    valid: bool,
    epoch_slot: Option<&'static str>,
    event_kind: Option<&'static str>,
    block_hash: Option<String>,
    block_blue_score: Option<u64>,
    entry_hex: Option<String>,
    error: Option<String>,
}

async fn get_delta_proof(
    State(app): State<AppState>,
    Path((txid_hex, index)): Path<(String, u32)>,
) -> Result<Json<DeltaProofResponse>, (StatusCode, String)> {
    let tx_bytes = hex::decode(&txid_hex)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("bad txid hex: {e}")))?;
    if tx_bytes.len() != 32 {
        return Err((StatusCode::BAD_REQUEST, "txid must be 32 bytes".into()));
    }
    let mut txid = [0u8; 32];
    txid.copy_from_slice(&tx_bytes);
    let key = make_key(&txid, index);

    // Clone only the Arcs the proof needs, then release the lock before any work.
    let (state, branch, blue_score) = {
        let g = app.shared.read().await;
        (
            Arc::clone(&g.state),
            Arc::clone(&g.active_branch),
            g.blue_score,
        )
    };
    let cache = Arc::clone(&app.delta_cache);
    run_blocking(&app, move || {
        delta_proof_response(&cache, &state, &branch, blue_score, txid_hex, index, key)
    })
    .await?
}

/// Builds `/v1/delta-proof` for `key`. Only the entry of `key` is copied out of the raw diffs.
fn delta_proof_response(
    cache: &std::sync::Mutex<DeltaCache>,
    state: &EpmtState,
    branch: &BranchData,
    blue_score: u64,
    txid_hex: String,
    index: u32,
    key: Key,
) -> Result<Json<DeltaProofResponse>, HandlerError> {
    let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    cache.sync(state, branch);
    // The latest addition of `key` across both windows (a later block wins).
    let latest = cache
        .raw_curr
        .latest(&key)
        .or_else(|| cache.raw_prev.latest(&key));
    let entry: Option<BTreeMap<Key, Vec<u8>>> = latest.map(|e| BTreeMap::from([(key, e.clone())]));

    let search_order = [
        (DeltaEpochSlot::DeltaCurr, DeltaEventKind::Removal),
        (DeltaEpochSlot::DeltaCurr, DeltaEventKind::Addition),
        (DeltaEpochSlot::DeltaPrev, DeltaEventKind::Removal),
        (DeltaEpochSlot::DeltaPrev, DeltaEventKind::Addition),
    ];

    for (slot, kind) in search_order {
        let lookup = if kind == DeltaEventKind::Addition {
            // An addition proof carries the entry; without one it cannot be built.
            match entry.as_ref() {
                Some(m) => Some(m),
                None => continue,
            }
        } else {
            None
        };
        let window = match slot {
            DeltaEpochSlot::DeltaCurr => &cache.curr,
            DeltaEpochSlot::DeltaPrev => &cache.prev,
        };
        if let Ok(proof) = window.generate_proof(state, slot, &key, kind, lookup) {
            let v = verify_delta_event_proof(
                &state.utxo_commitment,
                blue_score,
                state.epoch_width,
                &key,
                &proof,
            )
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            return Ok(Json(DeltaProofResponse {
                txid: txid_hex,
                index,
                header_blue_score: blue_score,
                epoch_width: state.epoch_width,
                header_commitment: hex::encode(state.utxo_commitment),
                epoch_slot: match v.epoch_slot {
                    DeltaEpochSlot::DeltaCurr => "delta_curr",
                    DeltaEpochSlot::DeltaPrev => "delta_prev",
                },
                event_kind: match v.outcome {
                    DeltaEventOutcome::Removed => "removal",
                    DeltaEventOutcome::Added(_) => "addition",
                },
                block_hash: hex::encode(v.block_hash),
                block_blue_score: v.block_blue_score,
                proof_bytes: proof.len(),
                proof_hex: hex::encode(&proof),
            }));
        }
    }

    Err((
        StatusCode::NOT_FOUND,
        "key not found in delta_curr or delta_prev".into(),
    ))
}

async fn post_verify_delta(
    State(app): State<AppState>,
    Json(req): Json<VerifyDeltaRequest>,
) -> Result<Json<VerifyDeltaResponse>, HandlerError> {
    run_blocking(&app, move || verify_delta_response(req)).await
}

fn verify_delta_response(req: VerifyDeltaRequest) -> Json<VerifyDeltaResponse> {
    let run = || -> Result<VerifiedDeltaEvent, String> {
        let hdr_b = hex::decode(&req.header_commitment).map_err(|e| e.to_string())?;
        if hdr_b.len() != 32 {
            return Err("header_commitment must be 32 bytes".into());
        }
        let mut hdr = [0u8; 32];
        hdr.copy_from_slice(&hdr_b);
        let tx_b = hex::decode(&req.txid).map_err(|e| e.to_string())?;
        if tx_b.len() != 32 {
            return Err("txid must be 32 bytes".into());
        }
        let mut txid = [0u8; 32];
        txid.copy_from_slice(&tx_b);
        let proof_b = hex::decode(&req.proof_hex).map_err(|e| e.to_string())?;
        let key = make_key(&txid, req.index);
        verify_delta_event_proof(&hdr, req.header_blue_score, req.epoch_width, &key, &proof_b)
            .map_err(|e| e.to_string())
    };

    match run() {
        Ok(v) => {
            let slot_str = match v.epoch_slot {
                DeltaEpochSlot::DeltaCurr => "delta_curr",
                DeltaEpochSlot::DeltaPrev => "delta_prev",
            };
            let (kind_str, entry_hex) = match v.outcome {
                DeltaEventOutcome::Removed => ("removal", None),
                DeltaEventOutcome::Added(e) => ("addition", Some(hex::encode(e))),
            };
            Json(VerifyDeltaResponse {
                valid: true,
                epoch_slot: Some(slot_str),
                event_kind: Some(kind_str),
                block_hash: Some(hex::encode(v.block_hash)),
                block_blue_score: Some(v.block_blue_score),
                entry_hex,
                error: None,
            })
        }
        Err(msg) => Json(VerifyDeltaResponse {
            valid: false,
            epoch_slot: None,
            event_kind: None,
            block_hash: None,
            block_blue_score: None,
            entry_hex: None,
            error: Some(msg),
        }),
    }
}

#[derive(Deserialize)]
struct OutpointDto {
    txid: String,
    index: u32,
}

#[derive(Deserialize)]
struct BatchProofRequest {
    outpoints: Vec<OutpointDto>,
}

#[derive(Serialize)]
struct BatchProofResponse {
    header_blue_score: u64,
    epoch_width: u64,
    header_commitment: String,
    base_block_hash: String,
    base_blue_score: u64,
    keys_sorted_hex: Vec<String>,
    proof_bytes: usize,
    proof_hex: String,
}

#[derive(Deserialize)]
struct VerifyBatchRequest {
    header_commitment: String,
    header_blue_score: u64,
    epoch_width: u64,
    keys_sorted_hex: Vec<String>,
    proof_hex: String,
}

#[derive(Serialize)]
struct VerifyBatchResponse {
    valid: bool,
    base_block_hash: Option<String>,
    base_blue_score: Option<u64>,
    entries_hex: Option<Vec<Option<String>>>,
    error: Option<String>,
}

async fn post_batch_proof(
    State(app): State<AppState>,
    Json(req): Json<BatchProofRequest>,
) -> Result<Json<BatchProofResponse>, (StatusCode, String)> {
    let mut keys: Vec<Key> = Vec::with_capacity(req.outpoints.len());
    for op in &req.outpoints {
        let tb = hex::decode(&op.txid)
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("bad txid hex: {e}")))?;
        if tb.len() != 32 {
            return Err((StatusCode::BAD_REQUEST, "txid must be 32 bytes".into()));
        }
        let mut txid = [0u8; 32];
        txid.copy_from_slice(&tb);
        keys.push(make_key(&txid, op.index));
    }
    keys.sort_unstable();
    keys.dedup();
    if keys.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "outpoints must be non-empty".into()));
    }

    let (state, branch, blue_score) = {
        let g = app.shared.read().await;
        (
            Arc::clone(&g.state),
            Arc::clone(&g.active_branch),
            g.blue_score,
        )
    };
    run_blocking(&app, move || {
        let proof = generate_batch_proof(&state, &keys, &branch.base_utxos)
            .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        let verified = verify_batch_proof(
            &state.utxo_commitment,
            blue_score,
            state.epoch_width,
            &keys,
            &proof,
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

        Ok(Json(BatchProofResponse {
            header_blue_score: blue_score,
            epoch_width: state.epoch_width,
            header_commitment: hex::encode(state.utxo_commitment),
            base_block_hash: hex::encode(verified.base_block_hash),
            base_blue_score: verified.base_blue_score,
            keys_sorted_hex: keys.iter().map(hex::encode).collect(),
            proof_bytes: proof.len(),
            proof_hex: hex::encode(&proof),
        }))
    })
    .await?
}

/// Reads the body only once a work permit is held, so at most `max_concurrent_work` large
/// bodies (up to `VERIFY_BATCH_MAX_BODY_BYTES` each) are in memory at once.
async fn post_verify_batch(
    State(app): State<AppState>,
    req: Request,
) -> Result<Json<VerifyBatchResponse>, HandlerError> {
    let permit = Arc::clone(&app.work_limit)
        .acquire_owned()
        .await
        .map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "server shutting down".to_string(),
            )
        })?;
    let body = axum::body::to_bytes(req.into_body(), VERIFY_BATCH_MAX_BODY_BYTES)
        .await
        .map_err(|e| {
            (
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("request body over {VERIFY_BATCH_MAX_BODY_BYTES} bytes or unreadable: {e}"),
            )
        })?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let req: VerifyBatchRequest = serde_json::from_slice(&body)
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("bad JSON: {e}")))?;
        Ok(verify_batch_response(req))
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("worker failed: {e}"),
        )
    })?
}

fn verify_batch_response(req: VerifyBatchRequest) -> Json<VerifyBatchResponse> {
    let run = || -> Result<VerifiedBatchProof, String> {
        let hdr_b = hex::decode(&req.header_commitment).map_err(|e| e.to_string())?;
        if hdr_b.len() != 32 {
            return Err("header_commitment must be 32 bytes".into());
        }
        let mut hdr = [0u8; 32];
        hdr.copy_from_slice(&hdr_b);
        let mut keys = Vec::with_capacity(req.keys_sorted_hex.len());
        for kh in &req.keys_sorted_hex {
            let kb = hex::decode(kh).map_err(|e| e.to_string())?;
            if kb.len() != 36 {
                return Err("key must be 36 bytes".into());
            }
            let mut k = [0u8; 36];
            k.copy_from_slice(&kb);
            keys.push(k);
        }
        let proof_b = hex::decode(&req.proof_hex).map_err(|e| e.to_string())?;
        verify_batch_proof(&hdr, req.header_blue_score, req.epoch_width, &keys, &proof_b)
            .map_err(|e| e.to_string())
    };

    match run() {
        Ok(v) => {
            let entries = v
                .outcomes
                .into_iter()
                .map(|o| match o {
                    ProofOutcome::Member(e) => Some(hex::encode(e)),
                    ProofOutcome::Absent => None,
                })
                .collect();
            Json(VerifyBatchResponse {
                valid: true,
                base_block_hash: Some(hex::encode(v.base_block_hash)),
                base_blue_score: Some(v.base_blue_score),
                entries_hex: Some(entries),
                error: None,
            })
        }
        Err(msg) => Json(VerifyBatchResponse {
            valid: false,
            base_block_hash: None,
            base_blue_score: None,
            entries_hex: None,
            error: Some(msg),
        }),
    }
}

#[derive(Serialize)]
struct MetricsResponse {
    blocks_processed: u64,
    epochs_completed: u64,
    current_epoch_gross_mutations: u64,
    max_epoch_gross_mutations: u64,
    max_epoch_net_mutations: u64,
    total_gross_mutations: u64,
    total_net_mutations: u64,
    cancellation_ratio: f64,
    p50_crit_us: f64,
    p99_crit_us: f64,
}

fn percentile(samples: &VecDeque<f64>, p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut v: Vec<f64> = samples.iter().copied().collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((v.len() - 1) as f64 * p).round() as usize;
    v[idx]
}

async fn get_prometheus_metrics(State(app): State<AppState>) -> impl IntoResponse {
    let g = app.shared.read().await;
    let (_, base_count, base_bytes) = g.state.base_triple();
    let max_gross = g
        .max_epoch_gross_mutations
        .max(g.state.delta_curr_gross_mutations);
    let cancel_ratio = if g.total_gross_mutations == 0 {
        0.0
    } else {
        (1.0 - (g.total_net_mutations as f64 / g.total_gross_mutations as f64)).clamp(0.0, 1.0)
    };
    let p50 = percentile(&g.recent_crit_us, 0.50);
    let p99 = percentile(&g.recent_crit_us, 0.99);
    let body = format!(
        concat!(
            "# HELP epmt_blocks_processed_total Total selected-chain blocks processed by the sidecar.\n",
            "# TYPE epmt_blocks_processed_total counter\n",
            "epmt_blocks_processed_total {}\n",
            "# HELP epmt_epochs_completed_total Total completed epoch folds.\n",
            "# TYPE epmt_epochs_completed_total counter\n",
            "epmt_epochs_completed_total {}\n",
            "# HELP epmt_blue_score Current selected-chain tip blue score.\n",
            "# TYPE epmt_blue_score gauge\n",
            "epmt_blue_score {}\n",
            "# HELP epmt_epoch_id Current E-PMT epoch index.\n",
            "# TYPE epmt_epoch_id gauge\n",
            "epmt_epoch_id {}\n",
            "# HELP epmt_base_utxo_count Live UTXO count in the canonical base trie.\n",
            "# TYPE epmt_base_utxo_count gauge\n",
            "epmt_base_utxo_count {}\n",
            "# HELP epmt_base_utxo_bytes Total canonical UTXO entry bytes in the base trie.\n",
            "# TYPE epmt_base_utxo_bytes gauge\n",
            "epmt_base_utxo_bytes {}\n",
            "# HELP epmt_delta_curr_gross_mutations Gross UTXO mutations accumulated in the current epoch.\n",
            "# TYPE epmt_delta_curr_gross_mutations gauge\n",
            "epmt_delta_curr_gross_mutations {}\n",
            "# HELP epmt_max_epoch_gross_mutations Peak gross UTXO mutations observed in any epoch.\n",
            "# TYPE epmt_max_epoch_gross_mutations gauge\n",
            "epmt_max_epoch_gross_mutations {}\n",
            "# HELP epmt_cancellation_ratio Fraction of intra-epoch gross mutations netted out before fold.\n",
            "# TYPE epmt_cancellation_ratio gauge\n",
            "epmt_cancellation_ratio {:.6}\n",
            "# HELP epmt_crit_p50_microseconds Median critical-path block diff time (microseconds).\n",
            "# TYPE epmt_crit_p50_microseconds gauge\n",
            "epmt_crit_p50_microseconds {:.2}\n",
            "# HELP epmt_crit_p99_microseconds 99th percentile critical-path block diff time (microseconds).\n",
            "# TYPE epmt_crit_p99_microseconds gauge\n",
            "epmt_crit_p99_microseconds {:.2}\n",
            "# HELP epmt_last_crit_microseconds Last intra-epoch block critical-path time (microseconds).\n",
            "# TYPE epmt_last_crit_microseconds gauge\n",
            "epmt_last_crit_microseconds {:.2}\n",
            "# HELP epmt_last_boundary_microseconds Last epoch-boundary step time (microseconds).\n",
            "# TYPE epmt_last_boundary_microseconds gauge\n",
            "epmt_last_boundary_microseconds {:.2}\n",
        ),
        g.blocks_processed,
        g.epochs_completed,
        g.blue_score,
        g.state.epoch_id,
        base_count,
        base_bytes,
        g.state.delta_curr_gross_mutations,
        max_gross,
        cancel_ratio,
        p50,
        p99,
        g.last_crit_us,
        g.last_boundary_us,
    );
    (
        [(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
}

async fn get_metrics(State(app): State<AppState>) -> Json<MetricsResponse> {
    let g = app.shared.read().await;
    let max_gross = g
        .max_epoch_gross_mutations
        .max(g.state.delta_curr_gross_mutations);
    let cancel_ratio = if g.total_gross_mutations == 0 {
        0.0
    } else {
        1.0 - (g.total_net_mutations as f64 / g.total_gross_mutations as f64)
    };
    Json(MetricsResponse {
        blocks_processed: g.blocks_processed,
        epochs_completed: g.epochs_completed,
        current_epoch_gross_mutations: g.state.delta_curr_gross_mutations,
        max_epoch_gross_mutations: max_gross,
        max_epoch_net_mutations: g.max_epoch_net_mutations,
        total_gross_mutations: g.total_gross_mutations,
        total_net_mutations: g.total_net_mutations,
        cancellation_ratio: cancel_ratio.clamp(0.0, 1.0),
        p50_crit_us: percentile(&g.recent_crit_us, 0.50),
        p99_crit_us: percentile(&g.recent_crit_us, 0.99),
    })
}

#[derive(Deserialize)]
struct IngestAdditionDto {
    txid: String,
    index: u32,
    amount: u64,
    block_daa_score: u64,
    is_coinbase: bool,
    spk_version: u16,
    covenant_id_hex: Option<String>,
    script_hex: String,
}

#[derive(Deserialize)]
struct IngestBlockRequest {
    parent_block_hash: Option<String>,
    block_hash: String,
    blue_score: u64,
    removals: Vec<OutpointDto>,
    additions: Vec<IngestAdditionDto>,
}

#[derive(Serialize)]
struct IngestBlockResponse {
    accepted: bool,
    epoch_id: u64,
    blue_score: u64,
    utxo_commitment: String,
    elapsed_us: f64,
}

fn parse_h32_hex(s: &str, field: &str) -> Result<Hash32, (StatusCode, String)> {
    let b = hex::decode(s).map_err(|e| (StatusCode::BAD_REQUEST, format!("bad {field}: {e}")))?;
    if b.len() != 32 {
        return Err((StatusCode::BAD_REQUEST, format!("{field} must be 32 bytes")));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&b);
    Ok(out)
}

fn derive_next_branch(
    parent_branch: &BranchData,
    diff: RawBlockDiff,
    crossed_epoch: bool,
) -> BranchData {
    let next_curr = Some(Arc::new(RawDiffNode {
        parent: parent_branch.delta_curr_raw.clone(),
        diff,
    }));
    if crossed_epoch {
        let mut next_base = (*parent_branch.base_utxos).clone();
        apply_raw_diffs(&mut next_base, parent_branch.delta_prev_raw.as_ref());
        BranchData {
            base_utxos: Arc::new(next_base),
            delta_prev_raw: next_curr,
            delta_curr_raw: None,
        }
    } else {
        BranchData {
            base_utxos: Arc::clone(&parent_branch.base_utxos),
            delta_prev_raw: parent_branch.delta_prev_raw.clone(),
            delta_curr_raw: next_curr,
        }
    }
}

async fn post_ingest_block(
    State(app): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<IngestBlockRequest>,
) -> Result<Json<IngestBlockResponse>, (StatusCode, String)> {
    if !app.ingest_enabled {
        return Err((StatusCode::FORBIDDEN, "block ingestion is disabled".into()));
    }
    if let Some(ref expected) = app.ingest_secret {
        let provided = headers
            .get("x-epmt-ingest-secret")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !constant_time_eq(provided.as_bytes(), expected.as_bytes()) {
            return Err((
                StatusCode::UNAUTHORIZED,
                "missing or invalid X-Epmt-Ingest-Secret header".into(),
            ));
        }
    }

    let bh = parse_h32_hex(&req.block_hash, "block_hash")?;
    let parent_bh_opt = match &req.parent_block_hash {
        Some(s) => Some(parse_h32_hex(s, "parent_block_hash")?),
        None => None,
    };

    let mut rems = Vec::with_capacity(req.removals.len());
    for r in &req.removals {
        let txid = parse_h32_hex(&r.txid, "removal.txid")?;
        rems.push(make_key(&txid, r.index));
    }

    let mut adds = Vec::with_capacity(req.additions.len());
    for a in &req.additions {
        let txid = parse_h32_hex(&a.txid, "addition.txid")?;
        let cov = match &a.covenant_id_hex {
            Some(c) => Some(parse_h32_hex(c, "covenant_id_hex")?),
            None => None,
        };
        let script = hex::decode(&a.script_hex)
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("bad script_hex: {e}")))?;
        adds.push((
            make_key(&txid, a.index),
            encode_entry(
                a.amount,
                a.block_daa_score,
                a.is_coinbase,
                a.spk_version,
                cov.as_ref(),
                &script,
            ),
        ));
    }

    let req_digest = ingest_request_digest(parent_bh_opt.as_ref(), req.blue_score, &rems, &adds);

    // Serialize all ingest POSTs end-to-end so concurrent requests cannot race or interleave branches.
    let _ingest_guard = app.ingest_lock.lock().await;

    // A re-post of a block that was already applied (for example a retry after a lost response)
    // is a replay: return the stored result and leave the tip and the metrics unchanged.
    {
        let g = app.shared.read().await;
        if let Some(prev) = g.branches.ingest_digest(&bh) {
            if prev != req_digest {
                return Err((
                    StatusCode::CONFLICT,
                    "block_hash was already ingested with a different parent, blue score or diff"
                        .into(),
                ));
            }
            let stored = g.coordinator.get(&bh).ok_or((
                StatusCode::CONFLICT,
                "block_hash was already ingested but its state has left the coordinator window"
                    .into(),
            ))?;
            return Ok(Json(IngestBlockResponse {
                accepted: true,
                epoch_id: stored.epoch_id,
                blue_score: req.blue_score,
                utxo_commitment: hex::encode(stored.utxo_commitment),
                elapsed_us: 0.0,
            }));
        }
    }

    let (parent_state, parent_branch, current_snapshot_base) = {
        let g = app.shared.read().await;
        // Without a parent the block would be applied on whatever the tip is. That is only
        // unambiguous before the first block; afterwards the caller must name the parent.
        let pbh = match parent_bh_opt {
            Some(p) => p,
            None if g.blocks_processed == 0 => g.tip_block_hash,
            None => {
                return Err((
                    StatusCode::CONFLICT,
                    format!(
                        "parent_block_hash is required once a block has been ingested; \
                         sidecar tip is {} at blue score {}",
                        hex::encode(g.tip_block_hash),
                        g.blue_score
                    ),
                ))
            }
        };
        let pstate = if pbh == g.tip_block_hash {
            Arc::clone(&g.state)
        } else {
            g.coordinator.get(&pbh).ok_or((
                StatusCode::CONFLICT,
                "parent_block_hash not found in coordinator window".into(),
            ))?
        };
        let pbranch = if pbh == g.tip_block_hash {
            Arc::clone(&g.active_branch)
        } else {
            g.branches.get(&pbh).ok_or((
                StatusCode::CONFLICT,
                "parent_block_hash branch raw-diff state not found in coordinator window".into(),
            ))?
        };
        (pstate, pbranch, g.snapshot_base_block_hash)
    };

    let old_epoch = parent_state.epoch_id;
    let block_gross = (rems.len() + adds.len()) as u64;
    // In Spec v2.4, an opening block (de == 1) closes the delta window (O_k, O_{k+1}] that
    // becomes `delta_prev_log`, and resets `delta_curr_gross_mutations` to 0 for the new window.
    let closed_window_gross = parent_state.delta_curr_gross_mutations + block_gross;
    let blue_score = req.blue_score;
    // The block's state transition and any snapshot rebuild run off the async workers.
    let (next_state, next_branch, rebuilt_peer, dt_us, crossed_epoch) =
        tokio::task::spawn_blocking(move || -> Result<_, HandlerError> {
            let t0 = Instant::now();
            let next_state = Arc::new(
                parent_state
                    .advance_block(bh, blue_score, &rems, &adds, None)
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?,
            );
            let dt_us = t0.elapsed().as_secs_f64() * 1e6;

            let crossed_epoch = next_state.epoch_id == old_epoch + 1;
            let next_branch = Arc::new(derive_next_branch(
                &parent_branch,
                RawBlockDiff {
                    removals: rems,
                    additions: adds,
                },
                crossed_epoch,
            ));

            // Rebuild snapshot peer whenever the base snapshot changes (epoch boundary or reorg
            // onto a branch with a different base block). Fail the request instead of silently
            // ignoring errors.
            let rebuilt_peer = if crossed_epoch
                || next_state.base_block_hash != current_snapshot_base
            {
                let peer = HonestSnapshotPeer::new(&next_state, (*next_branch.base_utxos).clone())
                    .map_err(|e| {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("failed to rebuild snapshot peer: {e}"),
                        )
                    })?;
                Some(Arc::new(peer))
            } else {
                None
            };
            Ok((next_state, next_branch, rebuilt_peer, dt_us, crossed_epoch))
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("worker failed: {e}"),
            )
        })??;

    let mut g = app.shared.write().await;
    g.coordinator.insert(bh, Arc::clone(&next_state));
    g.branches.insert_ingested(bh, Arc::clone(&next_branch), req_digest);

    if let Some(peer) = rebuilt_peer {
        g.snapshot_peer = peer;
        g.snapshot_base_block_hash = next_state.base_block_hash;
    }

    if crossed_epoch {
        g.epochs_completed += 1;
        g.max_epoch_gross_mutations = g.max_epoch_gross_mutations.max(closed_window_gross);
        g.total_gross_mutations += closed_window_gross;
        if let Ok((ops, _)) = net_delta_log(next_state.delta_prev_log.as_ref()) {
            let net_n = ops.len() as u64;
            g.max_epoch_net_mutations = g.max_epoch_net_mutations.max(net_n);
            g.total_net_mutations += net_n;
        }
        g.last_boundary_us = dt_us;
    } else {
        g.last_crit_us = dt_us;
        if g.recent_crit_us.len() >= 2048 {
            g.recent_crit_us.pop_front();
        }
        g.recent_crit_us.push_back(dt_us);
    }

    let out = IngestBlockResponse {
        accepted: true,
        epoch_id: next_state.epoch_id,
        blue_score: req.blue_score,
        utxo_commitment: hex::encode(next_state.utxo_commitment),
        elapsed_us: dt_us,
    };
    g.state = next_state;
    g.active_branch = next_branch;
    g.tip_block_hash = bh;
    g.blue_score = req.blue_score;
    g.blocks_processed += 1;
    Ok(Json(out))
}

async fn post_verify(
    State(app): State<AppState>,
    Json(req): Json<VerifyRequest>,
) -> Result<Json<VerifyResponse>, HandlerError> {
    run_blocking(&app, move || verify_response(req)).await
}

fn verify_response(req: VerifyRequest) -> Json<VerifyResponse> {
    let parse_and_verify = || -> Result<VerifiedProof, String> {
        let hdr_b = hex::decode(&req.header_commitment).map_err(|e| e.to_string())?;
        if hdr_b.len() != 32 {
            return Err("header_commitment must be 32 bytes".into());
        }
        let mut hdr = [0u8; 32];
        hdr.copy_from_slice(&hdr_b);

        let tx_b = hex::decode(&req.txid).map_err(|e| e.to_string())?;
        if tx_b.len() != 32 {
            return Err("txid must be 32 bytes".into());
        }
        let mut txid = [0u8; 32];
        txid.copy_from_slice(&tx_b);

        let proof_b = hex::decode(&req.proof_hex).map_err(|e| e.to_string())?;
        let key = make_key(&txid, req.index);
        verify_proof(&hdr, req.header_blue_score, req.epoch_width, &key, &proof_b)
            .map_err(|e| e.to_string())
    };

    match parse_and_verify() {
        Ok(VerifiedProof {
            outcome: ProofOutcome::Member(entry),
            base_block_hash,
            base_blue_score,
        }) => Json(VerifyResponse {
            valid: true,
            is_member: true,
            base_block_hash: Some(hex::encode(base_block_hash)),
            base_blue_score: Some(base_blue_score),
            entry_hex: Some(hex::encode(entry)),
            error: None,
        }),
        Ok(VerifiedProof {
            outcome: ProofOutcome::Absent,
            base_block_hash,
            base_blue_score,
        }) => Json(VerifyResponse {
            valid: true,
            is_member: false,
            base_block_hash: Some(hex::encode(base_block_hash)),
            base_blue_score: Some(base_blue_score),
            entry_hex: None,
            error: None,
        }),
        Err(msg) => Json(VerifyResponse {
            valid: false,
            is_member: false,
            base_block_hash: None,
            base_blue_score: None,
            entry_hex: None,
            error: Some(msg),
        }),
    }
}

fn apply_raw_diffs(map: &mut BTreeMap<Key, Vec<u8>>, tail: Option<&Arc<RawDiffNode>>) {
    for d in collect_raw_diffs(tail) {
        for k in &d.removals {
            map.remove(k);
        }
        for (k, e) in &d.additions {
            map.insert(*k, e.clone());
        }
    }
}

async fn run_simulator(shared: SharedState, block_ms: u64) {
    let mut rng = StdRng::seed_from_u64(20261206);
    let mut ticker = tokio::time::interval(Duration::from_millis(block_ms.max(1)));
    loop {
        ticker.tick().await;

        let (parent_state, parent_branch, next_bs, rem_keys) = {
            let g = shared.read().await;
            let next_bs = g.blue_score + 1;
            let take_n = g.live_keys.len().min(10);
            let rems = g.live_keys[..take_n].to_vec();
            (
                Arc::clone(&g.state),
                Arc::clone(&g.active_branch),
                next_bs,
                rems,
            )
        };

        let mut adds = Vec::with_capacity(12);
        for _ in 0..6 {
            let txid: [u8; 32] = rng.gen();
            for idx in 0..2u32 {
                let mut script = [0u8; 34];
                rng.fill_bytes(&mut script);
                let cov: Option<[u8; 32]> = if idx == 0 { Some(rng.gen()) } else { None };
                adds.push((
                    make_key(&txid, idx),
                    encode_entry(
                        rng.gen_range(1000..10_000_000),
                        next_bs,
                        false,
                        0,
                        cov.as_ref(),
                        &script,
                    ),
                ));
            }
        }

        let next_bh = sim_block_hash(next_bs);
        let old_epoch = parent_state.epoch_id;
        let new_epoch = parent_state.schedule.epoch_id(next_bs);
        let t0 = Instant::now();
        let next_state =
            match parent_state.advance_block(next_bh, next_bs, &rem_keys, &adds, None) {
                Ok(s) => Arc::new(s),
                Err(e) => {
                    warn!("advance_block error: {e}");
                    continue;
                }
            };
        let dt_us = t0.elapsed().as_secs_f64() * 1e6;

        let crossed_epoch = new_epoch == old_epoch + 1;
        let block_gross = (rem_keys.len() + adds.len()) as u64;
        let closed_window_gross = parent_state.delta_curr_gross_mutations + block_gross;
        let rem_len = rem_keys.len();
        let added_keys: Vec<Key> = adds.iter().map(|(k, _)| *k).collect();
        let next_branch = Arc::new(derive_next_branch(
            &parent_branch,
            RawBlockDiff {
                removals: rem_keys,
                additions: adds,
            },
            crossed_epoch,
        ));
        let rebuilt_peer = if crossed_epoch {
            match HonestSnapshotPeer::new(&next_state, (*next_branch.base_utxos).clone()) {
                Ok(peer) => Some(Arc::new(peer)),
                Err(e) => {
                    warn!("failed to rebuild simulator snapshot peer: {e}");
                    continue;
                }
            }
        } else {
            None
        };

        let mut g = shared.write().await;
        let drain_n = rem_len.min(g.live_keys.len());
        g.live_keys.drain(..drain_n);
        g.live_keys.extend(added_keys);
        g.coordinator.insert(next_bh, Arc::clone(&next_state));
        g.branches.insert(next_bh, Arc::clone(&next_branch));

        if let Some(peer) = rebuilt_peer {
            g.snapshot_peer = peer;
            g.snapshot_base_block_hash = next_state.base_block_hash;
        }

        if crossed_epoch {
            g.epochs_completed += 1;
            g.max_epoch_gross_mutations = g.max_epoch_gross_mutations.max(closed_window_gross);
            g.total_gross_mutations += closed_window_gross;
            if let Ok((ops, _)) = net_delta_log(next_state.delta_prev_log.as_ref()) {
                let net_n = ops.len() as u64;
                g.max_epoch_net_mutations = g.max_epoch_net_mutations.max(net_n);
                g.total_net_mutations += net_n;
            }
            g.last_boundary_us = dt_us;
            info!(
                epoch = new_epoch,
                blue_score = next_bs,
                base_blue_score = next_state.base_blue_score,
                boundary_us = format!("{:.1}", dt_us),
                commitment = %hex::encode(next_state.utxo_commitment),
                "Epoch opening swapped (v2.4 Merkleized-diff MMR async pipeline)"
            );
        } else {
            g.last_crit_us = dt_us;
            if g.recent_crit_us.len() >= 2048 {
                g.recent_crit_us.pop_front();
            }
            g.recent_crit_us.push_back(dt_us);
        }

        g.state = next_state;
        g.active_branch = next_branch;
        g.tip_block_hash = next_bh;
        g.blue_score = next_bs;
        g.blocks_processed += 1;
    }
}

/// Public routes run under `limits`; the authenticated, serialised ingest route does not, so a
/// slow epoch boundary is never cut off half way.
fn build_router(app_state: AppState, limits: RequestLimits) -> Router {
    let mut app = Router::new()
        .route("/v1/status", get(get_status))
        .route("/metrics", get(get_prometheus_metrics))
        .route("/v1/metrics", get(get_metrics))
        .route("/v1/epoch/opening", get(get_opening))
        .route("/v1/attestation", get(get_attestation))
        .route("/v1/proof/{txid}/{index}", get(get_proof))
        .route("/v1/snapshot/expand/{hash}", get(get_snapshot_expand))
        .route("/v1/snapshot/records/{hash}", get(get_snapshot_records))
        .route("/v1/delta-proof/{txid}/{index}", get(get_delta_proof))
        .route("/v1/verify", post(post_verify))
        .route("/v1/batch-proof", post(post_batch_proof))
        .route("/v1/verify-batch", post(post_verify_batch))
        .route("/v1/verify-delta", post(post_verify_delta))
        .route_layer(middleware::from_fn_with_state(limits, limit_requests));

    if app_state.ingest_enabled {
        app = app.route("/v1/ingest/block", post(post_ingest_block));
    }
    app.with_state(app_state)
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    if args.enable_ingest && args.simulate {
        eprintln!(
            "Error: --enable-ingest is refused in simulate mode; pass --simulate=false --enable-ingest"
        );
        std::process::exit(2);
    }

    let kaspad_wrpc = args
        .kaspad_wrpc
        .clone()
        .unwrap_or_else(|| default_kaspad_wrpc_for_network(args.network).to_string());
    let ingest_secret: Option<Arc<str>> = args
        .ingest_secret
        .clone()
        .or_else(|| std::env::var("EPMT_INGEST_SECRET").ok())
        .filter(|s| !s.is_empty())
        .map(Arc::<str>::from);

    let mut init_utxos = BTreeMap::new();
    if args.simulate {
        let mut rng = StdRng::seed_from_u64(42);
        for i in 0..args.sim_coins {
            let txid: [u8; 32] = rng.gen();
            let mut script = [0u8; 34];
            rng.fill_bytes(&mut script);
            let cov: Option<[u8; 32]> = if i % 4 == 0 { Some(rng.gen()) } else { None };
            init_utxos.insert(
                make_key(&txid, 0),
                encode_entry(100_000, 0, false, 0, cov.as_ref(), &script),
            );
        }
    } else if args.enable_ingest {
        info!(
            "Live ingestion enabled (POST /v1/ingest/block, auth={}); connect python/kaspad_bridge.py --network {} --kaspad-wrpc {} --sidecar-url http://{}",
            if ingest_secret.is_some() {
                "shared-secret"
            } else {
                "none"
            },
            args.network,
            kaspad_wrpc,
            args.listen
        );
    } else {
        info!(
            "Read-only mode active (POST /v1/ingest/block disabled; pass --simulate=false --enable-ingest to allow block ingestion)"
        );
    }

    let gen_bh = sim_block_hash(0);
    let state = Arc::new(
        EpmtState::from_genesis(
            &init_utxos,
            gen_bh,
            0,
            args.epoch_width,
            args.ghostdag_k,
            args.finality_depth,
            None,
        )
        .expect("genesis E-PMT (check epoch_width > ghostdag_k + 1)"),
    );
    let live_keys: Vec<Key> = init_utxos.keys().copied().collect();
    let snapshot_peer = Arc::new(
        HonestSnapshotPeer::new(&state, init_utxos.clone()).expect("initial snapshot peer"),
    );
    let coordinator = EpochCoordinator::new(COORDINATOR_WINDOW);
    coordinator.insert(gen_bh, Arc::clone(&state));
    let genesis_branch = Arc::new(BranchData {
        base_utxos: Arc::new(init_utxos),
        delta_prev_raw: None,
        delta_curr_raw: None,
    });
    let mut branches = BranchStore::new(COORDINATOR_WINDOW);
    branches.insert(gen_bh, Arc::clone(&genesis_branch));

    let mode_label = if args.simulate {
        "shadow-sidecar-sim"
    } else if args.enable_ingest {
        "shadow-sidecar-live-ingest"
    } else {
        "shadow-sidecar-readonly"
    };

    let shared: SharedState = Arc::new(RwLock::new(SidecarInner {
        state,
        coordinator,
        branches,
        active_branch: genesis_branch,
        tip_block_hash: gen_bh,
        snapshot_peer,
        snapshot_base_block_hash: gen_bh,
        blue_score: 0,
        live_keys,
        last_crit_us: 0.0,
        last_boundary_us: 0.0,
        blocks_processed: 0,
        epochs_completed: 0,
        max_epoch_gross_mutations: 0,
        max_epoch_net_mutations: 0,
        total_gross_mutations: 0,
        total_net_mutations: 0,
        recent_crit_us: VecDeque::with_capacity(2048),
        mode_label,
    }));

    if args.simulate {
        let bg = Arc::clone(&shared);
        tokio::spawn(run_simulator(bg, args.sim_block_ms));
    }

    let work = if args.max_concurrent_work == 0 {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    } else {
        args.max_concurrent_work
    };
    let app_state = AppState {
        shared,
        ingest_lock: Arc::new(Mutex::new(())),
        ingest_enabled: args.enable_ingest && !args.simulate,
        ingest_secret,
        work_limit: Arc::new(Semaphore::new(work)),
        delta_cache: Arc::default(),
    };
    let limits = RequestLimits {
        in_flight: Arc::new(Semaphore::new(args.max_concurrent_requests.max(1))),
        timeout: Duration::from_secs(args.request_timeout_secs.max(1)),
    };
    let app = build_router(app_state, limits);

    info!(
        "kaspa-epmt-sidecar v0.9.10 (E-PMT v2.4, E={}, network={}, mode={}) listening on http://{}",
        args.epoch_width, args.network, mode_label, args.listen
    );
    let listener = tokio::net::TcpListener::bind(args.listen)
        .await
        .expect("bind listen addr");
    axum::serve(listener, app).await.expect("serve http");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u8) -> Key {
        make_key(&[n; 32], 0)
    }

    fn diff(removals: &[u8], additions: &[u8]) -> RawBlockDiff {
        RawBlockDiff {
            removals: removals.iter().map(|n| key(*n)).collect(),
            additions: additions.iter().map(|n| (key(*n), vec![*n; 4])).collect(),
        }
    }

    /// Reference semantics of the pre-0.9.2 owned `VecDeque<RawBlockDiff>` storage.
    fn apply_owned(map: &mut BTreeMap<Key, Vec<u8>>, diffs: &[RawBlockDiff]) {
        for d in diffs {
            for k in &d.removals {
                map.remove(k);
            }
            for (k, e) in &d.additions {
                map.insert(*k, e.clone());
            }
        }
    }

    #[test]
    fn child_branch_shares_parent_diff_storage() {
        let mut base = BTreeMap::new();
        base.insert(key(1), vec![1u8; 4]);
        base.insert(key(2), vec![2u8; 4]);
        let genesis = BranchData {
            base_utxos: Arc::new(base.clone()),
            delta_prev_raw: None,
            delta_curr_raw: None,
        };

        // Epoch window A: two blocks, then a fork of two siblings on top of `a2`.
        let a1 = derive_next_branch(&genesis, diff(&[1], &[3]), false);
        let a2 = derive_next_branch(&a1, diff(&[], &[4]), false);
        let left = derive_next_branch(&a2, diff(&[3], &[5]), false);
        let right = derive_next_branch(&a2, diff(&[2], &[6]), false);

        let a2_tail = a2.delta_curr_raw.as_ref().unwrap();
        for child in [&left, &right] {
            let tail = child.delta_curr_raw.as_ref().unwrap();
            assert!(Arc::ptr_eq(tail.parent.as_ref().unwrap(), a2_tail));
            assert!(Arc::ptr_eq(&child.base_utxos, &genesis.base_utxos));
        }
        assert!(Arc::ptr_eq(
            a2_tail.parent.as_ref().unwrap(),
            a1.delta_curr_raw.as_ref().unwrap()
        ));
        // Sibling diffs stay per-branch and are read oldest first.
        let left_adds: Vec<Key> = collect_raw_diffs(left.delta_curr_raw.as_ref())
            .iter()
            .flat_map(|d| d.additions.iter().map(|(k, _)| *k))
            .collect();
        assert_eq!(left_adds, vec![key(3), key(4), key(5)]);
        assert_eq!(collect_raw_diffs(right.delta_curr_raw.as_ref()).len(), 3);

        // First boundary on `left`: window A becomes delta_prev, shared with the parent chain.
        let b1 = derive_next_branch(&left, diff(&[], &[7]), true);
        assert!(b1.delta_curr_raw.is_none());
        assert!(Arc::ptr_eq(
            b1.delta_prev_raw.as_ref().unwrap().parent.as_ref().unwrap(),
            left.delta_curr_raw.as_ref().unwrap()
        ));
        assert_eq!(*b1.base_utxos, base);
        let b2 = derive_next_branch(&b1, diff(&[4], &[8]), false);
        assert!(Arc::ptr_eq(
            b2.delta_prev_raw.as_ref().unwrap(),
            b1.delta_prev_raw.as_ref().unwrap()
        ));

        // Second boundary folds window A (plus the boundary block) into the base map.
        let c1 = derive_next_branch(&b2, diff(&[], &[9]), true);
        let window_a = [
            diff(&[1], &[3]),
            diff(&[], &[4]),
            diff(&[3], &[5]),
            diff(&[], &[7]),
        ];
        let mut expected = base.clone();
        apply_owned(&mut expected, &window_a);
        assert_eq!(*c1.base_utxos, expected);
        assert_eq!(collect_raw_diffs(c1.delta_prev_raw.as_ref()).len(), 2);

        // `apply_raw_diffs` over a shared chain matches the owned reference.
        let mut got = base.clone();
        apply_raw_diffs(&mut got, b1.delta_prev_raw.as_ref());
        assert_eq!(got, expected);
        // The sibling branch is unaffected by `left`'s descendants.
        let mut right_map = base.clone();
        apply_raw_diffs(&mut right_map, right.delta_curr_raw.as_ref());
        let mut right_expected = base;
        apply_owned(
            &mut right_expected,
            &[diff(&[1], &[3]), diff(&[], &[4]), diff(&[2], &[6])],
        );
        assert_eq!(right_map, right_expected);
    }

    #[test]
    fn long_unshared_diff_chain_drops_without_recursion() {
        let mut branch = BranchData {
            base_utxos: Arc::new(BTreeMap::new()),
            delta_prev_raw: None,
            delta_curr_raw: None,
        };
        for _ in 0..200_000 {
            branch = derive_next_branch(&branch, diff(&[], &[]), false);
        }
        drop(branch);
    }

    #[test]
    fn ingest_digest_separates_requests_and_is_evicted_with_its_branch() {
        let k1 = make_key(&[1u8; 32], 0);
        let k2 = make_key(&[2u8; 32], 0);
        let parent = [9u8; 32];
        let base = ingest_request_digest(Some(&parent), 10, &[k1], &[(k2, vec![1, 2, 3])]);
        assert_eq!(
            base,
            ingest_request_digest(Some(&parent), 10, &[k1], &[(k2, vec![1, 2, 3])])
        );
        assert_ne!(base, ingest_request_digest(None, 10, &[k1], &[(k2, vec![1, 2, 3])]));
        assert_ne!(base, ingest_request_digest(Some(&parent), 11, &[k1], &[(k2, vec![1, 2, 3])]));
        assert_ne!(base, ingest_request_digest(Some(&parent), 10, &[k2], &[(k1, vec![1, 2, 3])]));
        assert_ne!(base, ingest_request_digest(Some(&parent), 10, &[k1], &[(k2, vec![1, 2])]));

        let empty = Arc::new(BranchData {
            base_utxos: Arc::new(BTreeMap::new()),
            delta_prev_raw: None,
            delta_curr_raw: None,
        });
        let mut store = BranchStore::new(16);
        for i in 0..17u8 {
            store.insert_ingested([i; 32], Arc::clone(&empty), [i; 32]);
        }
        assert_eq!(store.ingest_digest(&[0u8; 32]), None);
        assert_eq!(store.ingest_digest(&[16u8; 32]), Some([16u8; 32]));
        assert_eq!(store.ingest_digests.len(), store.entries.len());
    }

    #[test]
    fn network_flag_is_a_closed_enum() {
        let args = Args::try_parse_from(["sidecar", "--network", "testnet"]).unwrap();
        assert_eq!(args.network, Network::Testnet);
        assert_eq!(
            default_kaspad_wrpc_for_network(args.network),
            "ws://127.0.0.1:18210"
        );
        let args = Args::try_parse_from(["sidecar"]).unwrap();
        assert_eq!(
            default_kaspad_wrpc_for_network(args.network),
            "ws://127.0.0.1:18110"
        );
        assert!(Args::try_parse_from(["sidecar", "--network", "devnet"]).is_err());
    }

    // ---- HTTP surface ----------------------------------------------------------------------

    use axum::body::Body;
    use tower::ServiceExt;

    fn test_app(n_coins: usize, ingest: bool) -> (AppState, BTreeMap<Key, Vec<u8>>) {
        let mut utxos = BTreeMap::new();
        for i in 0..n_coins as u32 {
            let txid = sim_block_hash(1_000_000 + i as u64);
            utxos.insert(
                make_key(&txid, i % 3),
                encode_entry(1 + i as u64, 0, false, 0, None, &[0x51; 34]),
            );
        }
        let gen_bh = sim_block_hash(0);
        let state = Arc::new(
            EpmtState::from_genesis(&utxos, gen_bh, 0, 50, 4, KASPA_FINALITY_DEPTH_10BPS, None)
                .unwrap(),
        );
        let coordinator = EpochCoordinator::new(COORDINATOR_WINDOW);
        coordinator.insert(gen_bh, Arc::clone(&state));
        let branch = Arc::new(BranchData {
            base_utxos: Arc::new(utxos.clone()),
            delta_prev_raw: None,
            delta_curr_raw: None,
        });
        let mut branches = BranchStore::new(COORDINATOR_WINDOW);
        branches.insert(gen_bh, Arc::clone(&branch));
        let shared = Arc::new(RwLock::new(SidecarInner {
            snapshot_peer: Arc::new(HonestSnapshotPeer::new(&state, utxos.clone()).unwrap()),
            state,
            coordinator,
            branches,
            active_branch: branch,
            tip_block_hash: gen_bh,
            snapshot_base_block_hash: gen_bh,
            blue_score: 0,
            live_keys: Vec::new(),
            last_crit_us: 0.0,
            last_boundary_us: 0.0,
            blocks_processed: 0,
            epochs_completed: 0,
            max_epoch_gross_mutations: 0,
            max_epoch_net_mutations: 0,
            total_gross_mutations: 0,
            total_net_mutations: 0,
            recent_crit_us: VecDeque::new(),
            mode_label: "test",
        }));
        let app = AppState {
            shared,
            ingest_lock: Arc::new(Mutex::new(())),
            ingest_enabled: ingest,
            ingest_secret: None,
            work_limit: Arc::new(Semaphore::new(2)),
            delta_cache: Arc::default(),
        };
        (app, utxos)
    }

    fn limits(in_flight: usize, timeout: Duration) -> RequestLimits {
        RequestLimits {
            in_flight: Arc::new(Semaphore::new(in_flight)),
            timeout,
        }
    }

    async fn call(router: Router, method: &str, uri: &str, body: Vec<u8>) -> (StatusCode, Vec<u8>) {
        let req = axum::http::Request::builder()
            .method(method)
            .uri(uri)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = router.oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, bytes.to_vec())
    }

    #[tokio::test]
    async fn records_route_refuses_a_subtree_over_the_response_cap() {
        let (app, utxos) = test_app(5_000, false);
        let (root, count, _) = app.shared.read().await.state.base_triple();
        assert!(count > MAX_RECORDS_PER_RESPONSE);
        let router = build_router(app, limits(8, Duration::from_secs(30)));
        let (st, body) = call(
            router.clone(),
            "GET",
            &format!("/v1/snapshot/records/{}", hex::encode(root)),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(body.len() < 512, "refusal is a short message");

        // A small subtree (one leaf) is still served.
        let (k, e) = utxos.iter().next().unwrap();
        let leaf = kaspa_epmt::make_leaf(*k, e, None, kaspa_epmt::Phase::Unmetered).unwrap();
        let (st, body) = call(
            router,
            "GET",
            &format!("/v1/snapshot/records/{}", hex::encode(leaf.hash())),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["count"], 1);
    }

    #[tokio::test]
    async fn verify_batch_reads_bodies_over_two_mib_and_refuses_over_the_cap() {
        let (app, _) = test_app(10, false);
        let router = build_router(app, limits(8, Duration::from_secs(60)));
        let req = |proof_len: usize| {
            serde_json::to_vec(&serde_json::json!({
                "header_commitment": "00".repeat(32),
                "header_blue_score": 1,
                "epoch_width": 50,
                "keys_sorted_hex": ["00".repeat(36)],
                "proof_hex": "00".repeat(proof_len),
            }))
            .unwrap()
        };
        // 3 MiB of proof (6 MiB of hex): read and answered, here with a verification failure.
        let (st, body) = call(router.clone(), "POST", "/v1/verify-batch", req(3 << 20)).await;
        assert_eq!(st, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["valid"], false);
        // Over the computed cap: refused.
        let (st, _) = call(
            router,
            "POST",
            "/v1/verify-batch",
            req(VERIFY_BATCH_MAX_BODY_BYTES / 2 + 1),
        )
        .await;
        assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn public_routes_enforce_the_concurrency_limit_and_the_timeout() {
        let (app, _) = test_app(10, false);
        let proof = format!("/v1/proof/{}/0", "ab".repeat(32));
        // No free slot: refused at once.
        let (st, _) = call(
            build_router(app.clone(), limits(0, Duration::from_secs(30))),
            "GET",
            &proof,
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        // Every work permit taken and a short timeout: the request gives up.
        let held = Arc::clone(&app.work_limit)
            .acquire_many_owned(2)
            .await
            .unwrap();
        let (st, body) = call(
            build_router(app.clone(), limits(8, Duration::from_millis(50))),
            "GET",
            &proof,
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body, b"request timed out");
        drop(held);
        let (st, _) = call(
            build_router(app, limits(8, Duration::from_secs(30))),
            "GET",
            &proof,
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::OK);
    }

    fn ingest_req(
        parent: Option<Hash32>,
        bh: Hash32,
        bs: u64,
        rem: Option<Key>,
        add_tx: Hash32,
    ) -> IngestBlockRequest {
        IngestBlockRequest {
            parent_block_hash: parent.map(hex::encode),
            block_hash: hex::encode(bh),
            blue_score: bs,
            removals: rem
                .map(|k| OutpointDto {
                    txid: hex::encode(&k[..32]),
                    index: u32::from_be_bytes(k[32..36].try_into().unwrap()),
                })
                .into_iter()
                .collect(),
            additions: vec![IngestAdditionDto {
                txid: hex::encode(add_tx),
                index: 0,
                amount: 7,
                block_daa_score: bs,
                is_coinbase: false,
                spk_version: 0,
                covenant_id_hex: None,
                script_hex: "51".into(),
            }],
        }
    }

    #[tokio::test]
    async fn ingest_without_a_parent_is_refused_once_a_block_is_applied() {
        let (app, _) = test_app(10, true);
        let gen_bh = sim_block_hash(0);
        let (b1, b2, b3) = ([1u8; 32], [2u8; 32], [3u8; 32]);
        let post = |req| post_ingest_block(State(app.clone()), HeaderMap::new(), Json(req));
        // The first block may omit its parent: it goes on genesis.
        assert!(post(ingest_req(None, b1, 1, None, [0xa1; 32]))
            .await
            .is_ok());
        // After that a parent-less block is refused, naming the tip, and nothing changes.
        let err = post(ingest_req(None, b2, 2, None, [0xa2; 32]))
            .await
            .err()
            .unwrap();
        assert_eq!(err.0, StatusCode::CONFLICT);
        assert!(err.1.contains(&hex::encode(b1)), "{}", err.1);
        assert_eq!(app.shared.read().await.tip_block_hash, b1);
        // Naming the tip works; naming an earlier block in the window is a reorg and also works.
        assert!(post(ingest_req(Some(b1), b2, 2, None, [0xa2; 32]))
            .await
            .is_ok());
        assert!(post(ingest_req(Some(gen_bh), b3, 1, None, [0xa3; 32]))
            .await
            .is_ok());
        assert_eq!(app.shared.read().await.tip_block_hash, b3);
        // An unknown parent is refused.
        let err = post(ingest_req(Some([9u8; 32]), [4u8; 32], 2, None, [0xa4; 32]))
            .await
            .err()
            .unwrap();
        assert_eq!(err.0, StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn delta_proof_copies_only_the_requested_entry_and_matches_the_window() {
        let (app, _) = test_app(10, true);
        let mut parent = sim_block_hash(0);
        let mut added = Vec::new();
        for bs in 1..=120u64 {
            let bh = sim_block_hash(10_000 + bs);
            let tx = sim_block_hash(20_000 + bs);
            let req = ingest_req(Some(parent), bh, bs, None, tx);
            assert!(
                post_ingest_block(State(app.clone()), HeaderMap::new(), Json(req))
                    .await
                    .is_ok()
            );
            added.push(tx);
            parent = bh;
        }
        let cache = std::sync::Mutex::new(DeltaCache::default());
        let (state, branch, bs) = {
            let g = app.shared.read().await;
            (
                Arc::clone(&g.state),
                Arc::clone(&g.active_branch),
                g.blue_score,
            )
        };
        // Every addition still in DeltaPrev or DeltaCurr gets a proof that verifies; others 404.
        let mut found = 0;
        for tx in &added {
            let key = make_key(tx, 0);
            match delta_proof_response(&cache, &state, &branch, bs, hex::encode(tx), 0, key) {
                Ok(Json(r)) => {
                    assert_eq!(r.event_kind, "addition");
                    let proof = hex::decode(&r.proof_hex).unwrap();
                    let v = verify_delta_event_proof(&state.utxo_commitment, bs, 50, &key, &proof)
                        .unwrap();
                    assert!(matches!(v.outcome, DeltaEventOutcome::Added(_)));
                    found += 1;
                }
                Err((st, _)) => assert_eq!(st, StatusCode::NOT_FOUND),
            }
        }
        assert!(found > 50, "found {found}");
        let absent = make_key(&[0xcc; 32], 0);
        assert_eq!(
            delta_proof_response(
                &cache,
                &state,
                &branch,
                bs,
                hex::encode([0xcc; 32]),
                0,
                absent
            )
            .err()
            .unwrap()
            .0,
            StatusCode::NOT_FOUND
        );
    }

    /// One delta window of `blocks` blocks (4 additions each, a few removals) on a wide epoch.
    fn long_window(blocks: u64) -> (Arc<EpmtState>, BranchData) {
        let mut utxos = BTreeMap::new();
        for i in 0..2_000u32 {
            let txid = sim_block_hash(1_000_000 + i as u64);
            utxos.insert(
                make_key(&txid, 0),
                encode_entry(1 + i as u64, 0, false, 0, None, &[0x51; 34]),
            );
        }
        let removable: Vec<Key> = utxos.keys().copied().collect();
        let mut state = Arc::new(
            EpmtState::from_genesis(&utxos, sim_block_hash(0), 0, 100_000, 4, 10_000_000, None)
                .unwrap(),
        );
        let mut branch = BranchData {
            base_utxos: Arc::new(utxos),
            delta_prev_raw: None,
            delta_curr_raw: None,
        };
        for bs in 1..=blocks {
            let bh = sim_block_hash(50_000_000 + bs);
            let rems: Vec<Key> = removable
                .get(bs as usize - 1)
                .copied()
                .into_iter()
                .collect();
            let adds: Vec<(Key, Vec<u8>)> = (0..4u32)
                .map(|j| {
                    let tx = sim_block_hash(60_000_000 + bs * 8 + j as u64);
                    (
                        make_key(&tx, j),
                        encode_entry(7 + j as u64, 0, false, 0, None, &[0x52; 34]),
                    )
                })
                .collect();
            state = Arc::new(state.advance_block(bh, bs, &rems, &adds, None).unwrap());
            branch = derive_next_branch(
                &branch,
                RawBlockDiff {
                    removals: rems,
                    additions: adds,
                },
                false,
            );
        }
        (state, branch)
    }

    /// Best of several timings of one absent-key request, in nanoseconds.
    fn absent_key_cost(
        cache: &std::sync::Mutex<DeltaCache>,
        state: &EpmtState,
        branch: &BranchData,
        blocks: u64,
    ) -> u128 {
        let absent = make_key(&[0xcd; 32], 0);
        (0..12)
            .map(|_| {
                let t = Instant::now();
                let r = delta_proof_response(
                    cache,
                    state,
                    branch,
                    blocks,
                    hex::encode([0xcd; 32]),
                    0,
                    absent,
                );
                let dt = t.elapsed().as_nanos();
                assert_eq!(r.err().unwrap().0, StatusCode::NOT_FOUND);
                dt
            })
            .min()
            .unwrap()
    }

    #[test]
    fn delta_proof_cost_does_not_grow_with_the_window() {
        let (small_state, small_branch) = long_window(1_500);
        let (big_state, big_branch) = long_window(12_000);
        // Warm any per-tip cache, then compare a window 8x as long.
        let (small_cache, big_cache) = (Default::default(), Default::default());
        absent_key_cost(&small_cache, &small_state, &small_branch, 1_500);
        absent_key_cost(&big_cache, &big_state, &big_branch, 12_000);
        let small = absent_key_cost(&small_cache, &small_state, &small_branch, 1_500);
        let big = absent_key_cost(&big_cache, &big_state, &big_branch, 12_000);
        assert!(
            big < small * 3,
            "absent-key cost grew with the window: {small} ns at 1,500 blocks, {big} ns at 12,000"
        );
    }
}
