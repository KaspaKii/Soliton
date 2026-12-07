//! WASM `cdylib` entry point re-exporting `kaspa-epmt-verify`'s `wasm-bindgen` verifiers.
#![forbid(unsafe_code)]

pub use kaspa_epmt_verify::wasm::{
    carried_parent_blue_scores_sched_wasm, carried_parent_blue_scores_wasm,
    verify_batch_proof_sched_wasm, verify_batch_proof_wasm, verify_delta_event_proof_sched_wasm,
    verify_delta_event_proof_wasm, verify_opening_sched_wasm, verify_opening_wasm,
    verify_proof_sched_wasm, verify_proof_wasm,
};
