//! Measurement canister for on-chain tokenization (see experiments/tokenizer-onchain-benchmark.md).
//!
//! The tokenizer JSON is uploaded in chunks into the heap, parsed once, and persisted with
//! `stable_save` so an upgrade can repeat the load under the 300B install/upgrade budget. Every
//! measured operation reports its `performance_counter(0)` delta.

use std::cell::RefCell;

use candid::CandidType;
use ic_cdk::api::performance_counter;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

/// Deterministic getrandom backend for wasm32-unknown-unknown. The tokenizer's hash maps do not
/// need unpredictable entropy; see design/investigations/2026-11-12-getrandom-seed-choice.md.
#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(
    dest: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    // SAFETY: getrandom hands us a valid writable buffer of `len` bytes.
    unsafe { core::ptr::write_bytes(dest, 0, len) };
    Ok(())
}

#[derive(Clone, Debug, CandidType, Serialize, Deserialize)]
pub struct InstallChunk {
    pub offset: u64,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, Default, CandidType, Serialize, Deserialize)]
pub struct LoadReport {
    pub bytes: u64,
    pub instructions: u64,
}

#[derive(Clone, Debug, Default, CandidType, Serialize, Deserialize)]
pub struct EncodeReport {
    pub ids: Vec<u32>,
    pub instructions: u64,
}

#[derive(Default)]
struct ProbeState {
    bytes: Vec<u8>,
    tokenizer: Option<Tokenizer>,
    load: Option<LoadReport>,
}

thread_local! {
    static STATE: RefCell<ProbeState> = RefCell::new(ProbeState::default());
}

fn persist(state: &ProbeState) -> Result<(), String> {
    ic_cdk::storage::stable_save((state.bytes.clone(), state.load.clone().unwrap_or_default()))
        .map_err(|error| format!("stable_save: {error}"))
}

/// Append one tokenizer JSON chunk at `offset`.
#[ic_cdk::update]
fn admin_install_chunk(chunk: InstallChunk) -> Result<u64, String> {
    STATE.with_borrow_mut(|state| {
        let start = usize::try_from(chunk.offset).map_err(|_| "offset overflow".to_owned())?;
        let end = start
            .checked_add(chunk.bytes.len())
            .ok_or_else(|| "offset overflow".to_owned())?;
        if state.bytes.len() < end {
            state.bytes.resize(end, 0);
        }
        state.bytes[start..end].copy_from_slice(&chunk.bytes);
        Ok(state.bytes.len() as u64)
    })
}

/// Parse the uploaded tokenizer and persist it for the upgrade measurement.
#[ic_cdk::update]
fn admin_install_finish() -> Result<LoadReport, String> {
    let bytes = STATE.with_borrow(|state| state.bytes.clone());
    let start_counter = performance_counter(0);
    let tokenizer =
        Tokenizer::from_bytes(&bytes).map_err(|error| format!("from_bytes: {error}"))?;
    let instructions = performance_counter(0).saturating_sub(start_counter);
    let report = LoadReport {
        bytes: bytes.len() as u64,
        instructions,
    };
    STATE.with_borrow_mut(|state| {
        state.tokenizer = Some(tokenizer);
        state.load = Some(report.clone());
        persist(state)
    })?;
    Ok(report)
}

/// Tokenize one question and report the instruction delta.
#[ic_cdk::update]
fn tokenize(text: String) -> Result<EncodeReport, String> {
    let start_counter = performance_counter(0);
    let ids = STATE.with_borrow(|state| {
        let tokenizer = state
            .tokenizer
            .as_ref()
            .ok_or_else(|| "tokenizer is not loaded".to_owned())?;
        tokenizer
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| format!("encode: {error}"))
    })?;
    Ok(EncodeReport {
        ids,
        instructions: performance_counter(0).saturating_sub(start_counter),
    })
}

/// Load report from the install/upgrade measurement.
#[ic_cdk::query]
fn load_report() -> Option<LoadReport> {
    STATE.with_borrow(|state| state.load.clone())
}

#[ic_cdk::query]
fn loaded_bytes() -> u64 {
    STATE.with_borrow(|state| state.bytes.len() as u64)
}

#[ic_cdk::init]
fn init() {}

/// Re-load the persisted tokenizer under the install/upgrade budget and report the cost.
#[ic_cdk::post_upgrade]
fn post_upgrade() {
    let restored: Result<(Vec<u8>, LoadReport), String> = ic_cdk::storage::stable_restore();
    let (bytes, _old) = match restored {
        Ok(value) => value,
        Err(_) => return,
    };
    let start_counter = performance_counter(0);
    let tokenizer = Tokenizer::from_bytes(&bytes).ok();
    let instructions = performance_counter(0).saturating_sub(start_counter);
    let report = LoadReport {
        bytes: bytes.len() as u64,
        instructions,
    };
    STATE.with_borrow_mut(|state| {
        state.bytes = bytes;
        state.tokenizer = tokenizer;
        state.load = Some(report);
        let _ = persist(state);
    });
}
