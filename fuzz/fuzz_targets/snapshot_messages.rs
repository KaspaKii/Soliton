#![no_main]
use kaspa_epmt::{decode_expansion_batch, verify_opening_bytes};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = decode_expansion_batch(data);
    if data.len() >= 48 {
        let mut hdr = [0u8; 32];
        hdr.copy_from_slice(&data[0..32]);
        let bs = u64::from_le_bytes(data[32..40].try_into().unwrap());
        let ew = u64::from_le_bytes(data[40..48].try_into().unwrap());
        let _ = verify_opening_bytes(&data[48..], &hdr, bs, ew, None);
    }
});
