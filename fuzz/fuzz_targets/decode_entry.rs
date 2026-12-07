#![no_main]
use kaspa_epmt::{decode_entry, encode_entry};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(dec) = decode_entry(data) {
        let re = encode_entry(
            dec.amount,
            dec.block_daa_score,
            dec.is_coinbase,
            dec.spk_version,
            dec.covenant_id.as_ref(),
            &dec.script,
        );
        assert_eq!(re, data);
    }
});
