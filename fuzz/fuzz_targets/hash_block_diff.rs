#![no_main]
use kaspa_epmt::{hash_block_diff, Key};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 {
        return;
    }
    let n_rems = (data[0] as usize).min(16);
    let n_adds = (data[1] as usize).min(16);
    let mut pos = 2usize;

    let mut rems: Vec<Key> = Vec::with_capacity(n_rems);
    for _ in 0..n_rems {
        if pos + 36 > data.len() {
            break;
        }
        let mut k = [0u8; 36];
        k.copy_from_slice(&data[pos..pos + 36]);
        pos += 36;
        rems.push(k);
    }

    let mut adds: Vec<(Key, Vec<u8>)> = Vec::with_capacity(n_adds);
    for _ in 0..n_adds {
        if pos + 38 > data.len() {
            break;
        }
        let mut k = [0u8; 36];
        k.copy_from_slice(&data[pos..pos + 36]);
        pos += 36;
        let elen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        let take = elen.min(data.len().saturating_sub(pos));
        let entry = data[pos..pos + take].to_vec();
        pos += take;
        adds.push((k, entry));
    }

    let _ = hash_block_diff(&rems, &adds, None);
});
