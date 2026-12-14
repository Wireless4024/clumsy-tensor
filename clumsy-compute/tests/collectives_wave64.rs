//! Run the block and row algorithms on the host with the other physical wave width.
#![cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu", clumsy_spirv)))]
#[cfg(feature = "alloc")]
extern crate alloc;
use clumsy_compute::{
    execution,
    launch,
};

// Substitute only the width and the corresponding real CPU lane storage. Compile
// the owners themselves so the tests exercise their active masks and fold trees.
mod subgroup {
    pub use clumsy_compute::subgroup::ShuffleValue;
    pub const DEFAULT_LANES: usize = 64;
    pub type SubgroupValue<T> = clumsy_compute::subgroup::SubgroupValue<T, DEFAULT_LANES>;
}
#[path = "../src/row.rs"]
pub mod row;
#[path = "../src/workgroup/state.rs"]
pub mod workgroup;

#[test]
fn full_wave_and_half_wave_read_only_their_active_peers() {
    for (active, distance) in [(64, 32u32), (32, 1)] {
        let mut workers = workgroup::Workgroup::<_, 64>::with_active(0u32, active);
        workers.phase_linear(|index, state| *state = index);
        unsafe { workers.down_pow2(distance, |state| *state, |state, peer| *state = peer) };
        workers.phase_linear(|index, state| {
            let peer = index + distance;
            assert_eq!(*state, if peer < active as u32 { peer } else { index });
        });
    }
}

#[test]
fn row_fold_wraps_at_64_and_broadcasts_the_upper_half() {
    let mut visited = 0;
    unsafe {
        row::each_row(1, 65, || {
            |_, row| {
                let mask = row.reduce(
                    row::Value::<u32>::lanes(),
                    0u64,
                    |col, lane| {
                        assert_eq!(lane as usize, col % 64);
                        1u64 << lane
                    },
                    |a, b| a | b,
                );
                mask.for_each(|_, bits| {
                    assert_eq!(bits, u64::MAX);
                    visited += 1;
                });
            }
        });
    }
    assert_eq!(visited, 64);
}

#[test]
fn bounded_rows_keep_full_wave_reductions_and_prefix_writes() {
    for (limit, expected) in [(0, 0), (1, 1), (31, 31), (63, 63), (64, 64), (65, 65), (usize::MAX, 65)] {
        let mut output = [u64::MAX; 67];
        let pointer = output.as_mut_ptr();
        let mut participants = 0;
        unsafe {
            row::each_row(1, 65, || {
                |_, row| {
                    let row = row.prefix(limit);
                    let sum = row.reduce(row::Value::splat(()), 0u64, |col, ()| col as u64 + 1, |a, b| a + b);
                    sum.for_each(|_, value| {
                        assert_eq!(value, (expected * (expected + 1) / 2) as u64);
                        participants += 1;
                    });
                    row.for_each(sum, |col, value| {
                        assert_eq!(*pointer.add(col + 1), u64::MAX);
                        *pointer.add(col + 1) = value;
                    });
                }
            });
        }
        assert_eq!(participants, 64);
        assert_eq!(output[0], u64::MAX);
        assert!(
            output[1..=expected]
                .iter()
                .all(|&value| value == (expected * (expected + 1) / 2) as u64)
        );
        assert!(output[expected + 1..].iter().all(|&value| value == u64::MAX));
    }
}
