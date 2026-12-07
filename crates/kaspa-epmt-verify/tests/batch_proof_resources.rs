//! Resource bounds of the batch proof verifier on crafted proofs: heap use must stay
//! proportional to the number of queried keys (not keys times trie depth), and the parser must
//! not need a deep call stack for a proof that is 288 levels deep.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use kaspa_epmt_verify::{encode_entry, make_key, verify_batch_proof, Key};

struct PeakAlloc;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static SERIAL: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for PeakAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(l.size(), Ordering::SeqCst) + l.size();
            PEAK.fetch_max(now, Ordering::SeqCst);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        CURRENT.fetch_sub(l.size(), Ordering::SeqCst);
    }
}

#[global_allocator]
static GLOBAL: PeakAlloc = PeakAlloc;

fn bit(k: &Key, d: u16) -> u8 {
    (k[(d >> 3) as usize] >> (7 - (d & 7))) & 1
}

fn stub(p: &mut Vec<u8>) {
    p.push(0x03);
    p.extend_from_slice(&[1, 0, 0, 0, 0, 0]);
    p.extend_from_slice(&[0; 6]);
    p.extend_from_slice(&[0x5a; 48]);
}

fn member(p: &mut Vec<u8>, match_idx: u32) {
    let entry = encode_entry(1, 0, false, 0, None, &[]);
    p.push(0x01);
    p.extend_from_slice(&match_idx.to_le_bytes());
    p.extend_from_slice(&(entry.len() as u32).to_le_bytes());
    p.extend_from_slice(&entry);
}

/// Balanced subtree over `keys` (sorted, all sharing bits below `from_d`), splitting at each
/// first differing bit, with a member terminal per key.
fn subtree(p: &mut Vec<u8>, keys: &[Key], from_d: u16) {
    if keys.len() == 1 {
        member(p, 0);
        return;
    }
    let d = (from_d..288).find(|&d| bit(&keys[0], d) != bit(&keys[keys.len() - 1], d)).unwrap();
    let split = keys.iter().position(|k| bit(k, d) == 1).unwrap();
    p.push(0x00);
    p.extend_from_slice(&d.to_le_bytes());
    subtree(p, &keys[..split], d + 1);
    subtree(p, &keys[split..], d + 1);
}

/// A proof that routes every key through one internal node per bit for bits `0..chain`, with a
/// stub on the other side, then a balanced subtree. Header fields and totals are arbitrary, so
/// the proof is rejected at the totals check, after the whole tree has been parsed.
fn chain_proof(keys: &[Key], chain: u16) -> Vec<u8> {
    let mut p = vec![0u8; 148];
    p.push(0x01);
    let mut stubs_after = 0usize;
    for d in 0..chain {
        p.push(0x00);
        p.extend_from_slice(&d.to_le_bytes());
        if bit(&keys[0], d) == 0 {
            stubs_after += 1;
        } else {
            stub(&mut p);
        }
    }
    subtree(&mut p, keys, chain);
    // Right-hand stubs close in reverse order, but all stubs are identical.
    for _ in 0..stubs_after {
        stub(&mut p);
    }
    p
}

fn same_tx_keys(n: u32) -> Vec<Key> {
    let txid = [0xa7u8; 32];
    (0..n).map(|i| make_key(&txid, i)).collect()
}

#[test]
fn crafted_long_prefix_batch_proof_uses_heap_linear_in_keys() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // 4,096 outputs of one transaction share their first 276 bits.
    let keys = same_tx_keys(4096);
    let proof = chain_proof(&keys, 276);
    let before = CURRENT.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let res = verify_batch_proof(&[0u8; 32], 1_000, 1_000, &keys, &proof);
    let peak = PEAK.load(Ordering::SeqCst) - before;
    assert_eq!(
        res.unwrap_err().to_string(),
        "malformed proof: accumulated totals mismatch proof totals"
    );
    // Copying the routed key subset at every level costs about keys x depth x 48 bytes (about
    // 55 MB here); routing by index ranges costs a few hundred bytes per key.
    assert!(peak < 1 << 20, "peak heap during verification: {peak} bytes");
}

#[test]
fn batch_proof_288_levels_deep_verifies_on_a_small_stack() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Outputs 0 and 1 of one transaction differ only at bit 287: a chain of 287 internal nodes
    // and a final split at d = 287.
    let keys = same_tx_keys(2);
    let proof = chain_proof(&keys, 287);
    let r = std::thread::Builder::new()
        .stack_size(128 * 1024)
        .spawn(move || verify_batch_proof(&[0u8; 32], 1_000, 1_000, &keys, &proof).is_err())
        .unwrap()
        .join()
        .unwrap();
    assert!(r);
}
