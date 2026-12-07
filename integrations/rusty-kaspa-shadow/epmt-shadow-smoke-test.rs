// Ad hoc smoke test for the E-PMT shadow hook (not part of the patch). Appended to
// consensus/src/pipeline/virtual_processor/tests.rs only for a local run.
//
// Three nodes receive the same blocks: `reference` runs with the shadow from the start and is never
// restarted; `restarted` is stopped mid-epoch and reopened on its store; `late` runs without the shadow
// and is then reopened with it, so it builds afresh from the chain. The shadow commitment of each must
// equal the reference's after every block, through a shallow reorg right after the restart and a
// reorg deeper than the restarted node's journal, which it must answer with a rebuild.
#[tokio::test]
async fn epmt_shadow_smoke_test() {
    use kaspa_consensus_core::config::params::BlockrateParams;
    use kaspa_database::prelude::ConnBuilder;

    kaspa_core::log::try_init_logger("info");
    // 1 BPS gives an epoch width of 100 blocks, so a few hundred blocks cross several epochs
    let mut config = ConfigBuilder::new(MAINNET_PARAMS)
        .skip_proof_of_work()
        .edit_consensus_params(|p| p.blockrate = BlockrateParams::new::<1>())
        .build();
    config.epmt_shadow = true;
    let mut config_off = config.clone();
    config_off.epmt_shadow = false;
    // A reopened database already holds genesis
    let config_reopen = config.to_builder().skip_adding_genesis().build();

    let open = |dir: &std::path::Path, config: &kaspa_consensus_core::config::Config| {
        let db = ConnBuilder::default().with_files_limit(10).with_db_path(dir.to_owned()).build().unwrap();
        let tc = TestConsensus::with_db(db, config, async_channel::unbounded().0);
        let handles = tc.init();
        (tc, handles)
    };
    let status = |tc: &TestConsensus| tc.virtual_processor().epmt_shadow.as_ref().map(|s| s.status());

    let reference = TestConsensus::new(&config);
    let reference_handles = reference.init();
    let restarted_dir = kaspa_database::utils::get_kaspa_tempdir();
    let late_dir = kaspa_database::utils::get_kaspa_tempdir();
    let (mut restarted, mut restarted_handles) = open(restarted_dir.path(), &config);
    let (mut late, mut late_handles) = open(late_dir.path(), &config_off);

    // Adds a block to every node given and checks each shadow against the reference's
    async fn add_all(nodes: &[&TestConsensus], hash: Hash, parent: Hash) {
        for tc in nodes {
            tc.add_utxo_valid_block_with_parents(hash, vec![parent], vec![]).await.unwrap();
        }
    }
    let check = |nodes: &[&TestConsensus], what: &str| {
        let (ref_state, ref_commit) = status(&reference).unwrap();
        assert_eq!(ref_state, "active", "{what}: reference shadow not active");
        for tc in nodes {
            match status(tc) {
                None => {}
                Some((state, commit)) => {
                    assert!(state == "active" || state == "rebuilt", "{what}: shadow is {state}");
                    assert_eq!(commit, ref_commit, "{what}: commitment differs from the reference");
                }
            }
        }
    };

    // Main chain to blue score 450, the middle of epoch 4
    let mut main_chain = vec![config.genesis.hash];
    for i in 1..=450u64 {
        let hash = Hash::from_u64_word(i);
        add_all(&[&reference, &restarted, &late], hash, *main_chain.last().unwrap()).await;
        check(&[&restarted], &format!("main block {i}"));
        main_chain.push(hash);
    }

    // Clean restart of `restarted` mid-epoch; `late` reopens with the shadow on, which builds afresh
    restarted.shutdown(restarted_handles);
    drop(restarted);
    (restarted, restarted_handles) = open(restarted_dir.path(), &config_reopen);
    late.shutdown(late_handles);
    drop(late);
    (late, late_handles) = open(late_dir.path(), &config_reopen);
    let nodes = [&reference, &restarted, &late];

    let mut tip = *main_chain.last().unwrap();
    for i in 451..=452u64 {
        let hash = Hash::from_u64_word(i);
        add_all(&nodes, hash, tip).await;
        check(&nodes, &format!("block {i} after restart"));
        tip = hash;
    }

    // Shallow reorg right after the restart: a side chain from block 449 overtakes 450..452
    let mut side_tip = main_chain[449];
    for i in 1..=5u64 {
        let hash = Hash::from_u64_word(1_000_000 + i);
        add_all(&nodes, hash, side_tip).await;
        check(&nodes, &format!("shallow side block {i}"));
        side_tip = hash;
    }
    assert_eq!(reference.get_sink(), side_tip);

    // Deep reorg: a side chain from block 150 (epoch 1, the epoch both restarted shadows resumed or
    // built at, so no checkpoint covers it) overtakes the current chain
    let mut deep_tip = main_chain[150];
    let mut i = 0u64;
    while reference.get_sink() != deep_tip {
        i += 1;
        let hash = Hash::from_u64_word(2_000_000 + i);
        add_all(&nodes, hash, deep_tip).await;
        deep_tip = hash;
    }
    let (state, _) = status(&restarted).unwrap();
    assert_eq!(state, "rebuilt", "deep reorg: restarted shadow did not rebuild");
    check(&nodes, "deep reorg");

    // Carry on past the next epoch boundary
    for j in 1..=120u64 {
        let hash = Hash::from_u64_word(3_000_000 + j);
        add_all(&nodes, hash, deep_tip).await;
        check(&nodes, &format!("block {j} after deep reorg"));
        deep_tip = hash;
    }

    reference.shutdown(reference_handles);
    restarted.shutdown(restarted_handles);
    late.shutdown(late_handles);
}
