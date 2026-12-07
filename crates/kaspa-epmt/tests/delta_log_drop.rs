//! A delta log is an `Arc`-linked chain with one chunk per block. Dropping a long, uniquely
//! owned chain must not recurse, whatever thread drops it (the engine hands old logs to a
//! background reaper thread with a default-sized stack).

use std::sync::Arc;

use kaspa_epmt::state::DeltaChunk;

fn chain(len: usize) -> Option<Arc<DeltaChunk>> {
    let mut tail: Option<Arc<DeltaChunk>> = None;
    for i in 0..len {
        tail = Some(Arc::new(DeltaChunk {
            parent: tail,
            block_hash: [0u8; 32],
            blue_score: i as u64,
            diff_root: [0u8; 48],
            removals: Box::new([]),
            hashed_adds: Box::new([]),
        }));
    }
    tail
}

#[test]
fn long_delta_log_drops_on_a_small_stack() {
    let log = chain(1_000_000);
    std::thread::Builder::new()
        .stack_size(64 * 1024)
        .spawn(move || drop(log))
        .unwrap()
        .join()
        .expect("dropping a long delta log overflowed a 64 KiB stack");
}

#[test]
fn shared_prefix_survives_dropping_one_branch() {
    let base = chain(10_000).unwrap();
    let branch = Arc::new(DeltaChunk {
        parent: Some(base.clone()),
        block_hash: [1u8; 32],
        blue_score: 10_000,
        diff_root: [0u8; 48],
        removals: Box::new([]),
        hashed_adds: Box::new([]),
    });
    drop(branch);
    let mut n = 0;
    let mut cur = Some(&base);
    while let Some(c) = cur {
        n += 1;
        cur = c.parent.as_ref();
    }
    assert_eq!(n, 10_000);
}
