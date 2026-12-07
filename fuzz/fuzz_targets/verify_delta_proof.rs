#![no_main]
use kaspa_epmt::verify_delta_event_proof;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 84 {
        return;
    }
    let mut hdr = [0u8; 32];
    hdr.copy_from_slice(&data[0..32]);
    let bs = u64::from_le_bytes(data[32..40].try_into().unwrap());
    let ew = u64::from_le_bytes(data[40..48].try_into().unwrap());
    let mut key = [0u8; 36];
    key.copy_from_slice(&data[48..84]);
    let _ = verify_delta_event_proof(&hdr, bs, ew, &key, &data[84..]);
});
