#![no_main]
use kaspa_epmt::{verify_batch_proof, Key};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 49 {
        return;
    }
    let mut hdr = [0u8; 32];
    hdr.copy_from_slice(&data[0..32]);
    let bs = u64::from_le_bytes(data[32..40].try_into().unwrap());
    let ew = u64::from_le_bytes(data[40..48].try_into().unwrap());
    let n_keys = ((data[48] as usize) % 8).max(1);
    let keys_end = 49 + n_keys * 36;
    if data.len() < keys_end {
        return;
    }
    let mut keys: Vec<Key> = Vec::with_capacity(n_keys);
    for i in 0..n_keys {
        let mut k = [0u8; 36];
        k.copy_from_slice(&data[49 + i * 36..49 + (i + 1) * 36]);
        keys.push(k);
    }
    keys.sort_unstable();
    keys.dedup();
    let _ = verify_batch_proof(&hdr, bs, ew, &keys, &data[keys_end..]);
});
