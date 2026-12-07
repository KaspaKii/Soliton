#![no_main]
use kaspa_epmt::{deserialize_incremental_page, verify_page_integrity, EpochUndoEntry};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = deserialize_incremental_page(data);
    let _ = verify_page_integrity(data);
    if let Ok(undo) = EpochUndoEntry::decode(data) {
        let re = undo.encode();
        assert_eq!(re, data);
    }
});
