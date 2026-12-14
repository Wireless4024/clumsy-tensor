//! Launch geometry and scratch for cooperative indexing updates.
use crate::IndexOp;

#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub(crate) fn shape(count: u64, source: u64, right: u64, operation: IndexOp, max_tiles: u64) -> Option<(u64, usize)> {
    if count == 0 || count > i32::MAX as u64 || source > i32::MAX as u64 {
        return None;
    }
    let tile = if operation == IndexOp::IndexAdd { 256 } else { 2048 };
    let tiles = if right == 1 {
        count.div_ceil(8192).min(max_tiles)
    } else {
        count.div_ceil(tile).min(max_tiles)
    };
    let words = count.div_ceil(tiles) as usize
        + if operation != IndexOp::Scatter {
            source as usize
        } else {
            0
        };
    Some((tiles, words))
}

/// Fit a single vector-update lane without more than doubling source scans.
/// The ordinary admitted shapes keep their wider producer workgroups. A lane
/// admitted only by subdividing uses one subgroup to bound contended list construction.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub(crate) fn single_lane_shape(
    count: u64,
    source: u64,
    right: u64,
    jobs: u64,
    operation: IndexOp,
    max_tiles: u64,
    bytes: usize,
) -> Option<(u64, usize)> {
    if operation != IndexOp::IndexAdd || right != 1 || jobs != 1 || max_tiles == 0 {
        return None;
    }
    let (tiles, words) = shape(count, source, right, operation, max_tiles)?;
    let capacity = bytes / size_of::<u32>();
    if words <= capacity {
        return None;
    }
    let heads = capacity.checked_sub(source as usize)?;
    if heads == 0 {
        return None;
    }
    let fitted_tiles = count.div_ceil(heads as u64);
    if fitted_tiles > tiles.saturating_mul(2).min(max_tiles) {
        return None;
    }
    Some((fitted_tiles, count.div_ceil(fitted_tiles) as usize + source as usize))
}
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub(crate) fn lanes(words: usize, operation: IndexOp, preferred: usize, limit: usize, bytes: usize) -> usize {
    let capacity = (bytes / 4) / words;
    let lanes = (if operation == IndexOp::IndexAdd && capacity != 0 {
        preferred
    } else {
        capacity
    })
    .min(preferred)
    .min(limit);
    if lanes == 0 { 0 } else { 1usize << lanes.ilog2() }
}

mod phased {
    use super::*;
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    use clumsy_compute::execution;

    pub(crate) struct WorkgroupLaunch {
        pub lanes: u32,
        pub workgroup_size: u32,
        pub tiles: u32,
        pub tile: u32,
        pub group: usize,
        pub step: usize,
    }
    /// A native cooperative launch or a CPU traversal of the same tiled workgroups.
    /// Native callers select a cooperative launch before entering. On CPU this
    /// returns false when the serial schedule is required.
    #[inline(always)]
    pub(crate) unsafe fn each_workgroup(
        count: u64,
        source: u64,
        right: u64,
        jobs: u64,
        operation: IndexOp,
        mut body: impl FnMut(WorkgroupLaunch),
    ) -> bool {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        {
            let lanes = execution::workgroup_size_y() / 2;
            let tiles = execution::num_workgroups_y();
            let _ = (count, source, right, jobs, operation);
            body(WorkgroupLaunch {
                lanes,
                workgroup_size: execution::workgroup_size_x() * execution::workgroup_size_y(),
                tiles,
                tile: execution::workgroup_id_y(),
                group: execution::workgroup_id_x() as usize * lanes as usize,
                step: execution::num_workgroups_x() as usize * lanes as usize,
            });
            true
        }
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        {
            let Some((mut tiles, words)) = shape(count, source, right, operation, u32::MAX as u64) else {
                return false;
            };
            let mut workgroup_size = if right == 1 { 256 } else { 512 };
            let preferred = if right == 1 { 8 } else { 32 };
            let mut lanes = lanes(
                words,
                operation,
                preferred,
                workgroup_size / 2,
                crate::operations::SCATTER_SHARED_BYTES,
            );
            if jobs == 0 {
                return false;
            }
            if lanes == 0 {
                let Some((fitted_tiles, _)) = single_lane_shape(
                    count,
                    source,
                    right,
                    jobs,
                    operation,
                    u32::MAX as u64,
                    crate::operations::SCATTER_SHARED_BYTES,
                ) else {
                    return false;
                };
                tiles = fitted_tiles;
                workgroup_size = clumsy_compute::subgroup::DEFAULT_LANES;
                lanes = 1;
            }
            for tile in 0..tiles {
                body(WorkgroupLaunch {
                    lanes: lanes as u32,
                    workgroup_size: workgroup_size as u32,
                    tiles: tiles as u32,
                    tile: tile as u32,
                    group: 0,
                    step: lanes,
                });
            }
            true
        }
    }
}
pub(crate) use phased::each_workgroup;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_lane_fit_bounds_scans_and_selects_one_cpu_subgroup() {
        let fit = |source, jobs, bytes| single_lane_shape(8192, source, 1, jobs, IndexOp::IndexAdd, 65535, bytes);
        assert_eq!(fit(8192, 1, 65536), None);
        assert_eq!(fit(8193, 1, 65536), Some((2, 12289)));
        assert_eq!(fit(12288, 1, 65536), Some((2, 16384)));
        for source in [12289, 16384, i32::MAX as u64 + 1, u64::MAX] {
            assert_eq!(fit(source, 1, 65536), None);
        }
        assert_eq!(fit(8193, 2, 65536), None);
        assert_eq!(fit(8193, 1, 49155), None);
        assert_eq!(fit(8193, 1, 49156), Some((2, 12289)));
        assert_eq!(single_lane_shape(8192, 8193, 1, 1, IndexOp::IndexAdd, 1, 65536), None);
        assert_eq!(
            single_lane_shape(8192, 8193, 1, 1, IndexOp::ScatterAdd, 65535, 65536),
            None
        );

        let mut visited = 0;
        assert!(unsafe {
            each_workgroup(8192, 8193, 1, 1, IndexOp::IndexAdd, |launch| {
                assert_eq!(launch.lanes, 1);
                assert_eq!(launch.workgroup_size as usize, clumsy_compute::subgroup::DEFAULT_LANES);
                assert_eq!(launch.tiles, 2);
                assert_eq!(launch.tile, visited);
                visited += 1;
            })
        });
        assert_eq!(visited, 2);
        assert!(!unsafe { each_workgroup(8192, 12289, 1, 1, IndexOp::IndexAdd, |_| panic!("serial fallback")) });
    }

    #[test]
    fn rejects_state_larger_than_shared_capacity_without_byte_overflow() {
        for words in [16_385, usize::MAX / 4 + 1, usize::MAX] {
            assert_eq!(lanes(words, IndexOp::IndexAdd, 32, 128, 65_536), 0);
        }
    }
}
