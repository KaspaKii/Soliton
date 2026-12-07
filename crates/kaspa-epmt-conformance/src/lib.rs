//! Exhaustive compile-time conformance check against upstream `kaspa-consensus-core::tx::UtxoEntry`.
//!
//! Run against a local or upstream `rusty-kaspa` checkout:
//!   `cd crates/kaspa-epmt-conformance && cargo test`
//!
//! Because `encode_rusty_kaspa_utxo` exhaustively destructures `UtxoEntry` with NO `..` wildcard,
//! adding ANY consensus field to `rusty-kaspa`'s `UtxoEntry` immediately fails compilation here.

#![forbid(unsafe_code)]

use kaspa_consensus_core::tx::{TransactionOutpoint, UtxoEntry};
use kaspa_epmt::{encode_entry, make_key, Key};

pub fn encode_rusty_kaspa_utxo(outpoint: &TransactionOutpoint, entry: &UtxoEntry) -> (Key, Vec<u8>) {
    // Exhaustive destructuring (NO `..`): breaks build if upstream adds a field to `UtxoEntry`.
    let UtxoEntry {
        amount,
        script_public_key,
        block_daa_score,
        is_coinbase,
        covenant_id,
    } = entry;

    let txid_bytes: [u8; 32] = outpoint.transaction_id.as_bytes();
    let key = make_key(&txid_bytes, outpoint.index);
    let cov_bytes: Option<[u8; 32]> = covenant_id.map(|h| h.as_bytes());
    let encoded = encode_entry(
        *amount,
        *block_daa_score,
        *is_coinbase,
        script_public_key.version(),
        cov_bytes.as_ref(),
        script_public_key.script(),
    );
    (key, encoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaspa_epmt::decode_entry;
    use kaspa_consensus_core::tx::ScriptPublicKey;
    use kaspa_hashes::Hash;

    #[test]
    fn exhaustive_utxo_entry_roundtrip() {
        let outpoint = TransactionOutpoint::new(Hash::from_bytes([0x11; 32]), 3);
        let spk = ScriptPublicKey::from_vec(2, vec![0xaa, 0xbb, 0xcc]);
        let cov = Hash::from_bytes([0x44; 32]);
        let entry = UtxoEntry::new(500_000_000, spk.clone(), 98_765_432, true, Some(cov));

        let (key, raw) = encode_rusty_kaspa_utxo(&outpoint, &entry);
        assert_eq!(&key[0..32], &[0x11; 32]);
        assert_eq!(&key[32..36], &3u32.to_be_bytes());

        let dec = decode_entry(&raw).unwrap();
        assert_eq!(dec.amount, entry.amount);
        assert_eq!(dec.block_daa_score, entry.block_daa_score);
        assert_eq!(dec.is_coinbase, entry.is_coinbase);
        assert_eq!(dec.spk_version, spk.version());
        assert_eq!(dec.script, spk.script());
        assert_eq!(dec.covenant_id, Some([0x44; 32]));
    }
}
