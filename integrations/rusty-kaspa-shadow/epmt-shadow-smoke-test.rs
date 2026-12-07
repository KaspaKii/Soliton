
// Ad hoc smoke test for the E-PMT shadow hook (not part of the patch). Appended to
// consensus/src/pipeline/virtual_processor/tests.rs only for a local run.
#[tokio::test]
async fn epmt_shadow_smoke_test() {
    kaspa_core::log::try_init_logger("info");
    let mut config = ConfigBuilder::new(MAINNET_PARAMS).skip_proof_of_work().build();
    config.epmt_shadow = true;
    let consensus = TestConsensus::new(&config);
    let wait_handles = consensus.init();

    // Main chain long enough to cross one epoch boundary (epoch width 1000 at 10 BPS)
    let mut tip = config.genesis.hash;
    let mut main_chain = vec![];
    for i in 1..=1100u64 {
        let hash = Hash::from_u64_word(i);
        consensus.add_utxo_valid_block_with_parents(hash, vec![tip], vec![]).await.unwrap();
        main_chain.push(hash);
        tip = hash;
    }
    assert_eq!(consensus.get_sink(), tip);

    // Side chain forking 10 blocks below the tip and overtaking it: a reorg inside the current epoch
    let mut side_tip = main_chain[1089];
    for i in 1..=15u64 {
        let hash = Hash::from_u64_word(1_000_000 + i);
        consensus.add_utxo_valid_block_with_parents(hash, vec![side_tip], vec![]).await.unwrap();
        side_tip = hash;
    }
    assert_eq!(consensus.get_sink(), side_tip);

    // Extend the side chain past the next log line
    for i in 16..=40u64 {
        let hash = Hash::from_u64_word(1_000_000 + i);
        consensus.add_utxo_valid_block_with_parents(hash, vec![side_tip], vec![]).await.unwrap();
        side_tip = hash;
    }
    consensus.shutdown(wait_handles);
}
