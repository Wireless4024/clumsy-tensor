//! Data's sort and scan entries on the native image, held against the standard
//! library.
use super::*;
use clumsy_compute::memory::Global;
use clumsy_compute::scan::{
    self,
    ScanArgs,
};
use clumsy_compute::sort::{
    self as radix,
    SortArgs,
};
use clumsy_kernels_data::sort::{
    clumsy_scan_apply,
    clumsy_scan_sums,
    clumsy_scan_tiles,
    clumsy_sort_count,
    clumsy_sort_scan,
    clumsy_sort_scatter,
};

fn words(len: usize, bits: u32, seed: u64) -> Vec<u32> {
    let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) as u32 & mask
        })
        .collect()
}
fn expected(keys: &[u32], values: &[u32], bits: u32) -> (Vec<u32>, Vec<u32>) {
    let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by_key(|&index| keys[index] & mask);
    (
        order.iter().map(|&index| keys[index]).collect(),
        order.iter().map(|&index| values[index]).collect(),
    )
}
/// One pass per digit: the three entries on one record over the same five
/// buffers, every dispatch handing its bytes to the next, then the pair swap.
fn sort_pairs(runner: &mut Runner, keys: &[u32], values: &[u32], bits: u32, label: &str) -> Result<()> {
    let len = keys.len();
    let (sorted_keys, sorted_values) = expected(keys, values, bits);
    let mut buffers = vec![
        (0u32, bytes(keys)),
        (1, bytes(values)),
        (2, vec![0; len * 4]),
        (3, vec![0; len * 4]),
        (4, vec![0; len.div_ceil(radix::TILE) * radix::DIGITS * 4]),
    ];
    for pass in 0..bits.div_ceil(radix::DIGIT_BITS) {
        let shift = pass * radix::DIGIT_BITS;
        for kernel in [
            clumsy_sort_count::TYPED,
            clumsy_sort_scan::TYPED,
            clumsy_sort_scatter::TYPED,
        ] {
            let output = runner.dispatch(
                &clumsy_kernels::DATA,
                kernel,
                &buffers,
                &[],
                &[Step { work: len as u64 }],
                |_, p, _| SortArgs {
                    keys: Global::new(p[0] as *const u32),
                    values: Global::new(p[1] as *const u32),
                    out_keys: Global::new_mut(p[2] as *mut u32),
                    out_values: Global::new_mut(p[3] as *mut u32),
                    counts: Global::new_mut(p[4] as *mut u32),
                    len: len as u64,
                    shift,
                    reserved: [0; _],
                },
            )?;
            for (slot, bytes) in buffers.iter_mut().zip(output) {
                slot.1 = bytes;
            }
        }
        buffers.swap(0, 2);
        buffers.swap(1, 3);
    }
    runner.bytes(&buffers[0].1, &bytes(&sorted_keys), &format!("{label}: keys"));
    runner.bytes(&buffers[1].1, &bytes(&sorted_values), &format!("{label}: values"));
    Ok(())
}
fn exclusive_scan(runner: &mut Runner, input: &[u32]) -> Result<()> {
    let len = input.len();
    let tiles = len.div_ceil(scan::TILE);
    let mut running = 0u32;
    let prefix: Vec<u32> = input
        .iter()
        .map(|&word| {
            let before = running;
            running += word;
            before
        })
        .collect();
    let mut buffers = vec![(0u32, bytes(input)), (1, vec![0; (tiles + 1) * 4])];
    for kernel in [
        clumsy_scan_sums::TYPED,
        clumsy_scan_tiles::TYPED,
        clumsy_scan_apply::TYPED,
    ] {
        let output = runner.dispatch(
            &clumsy_kernels::DATA,
            kernel,
            &buffers,
            &[],
            &[Step { work: len as u64 }],
            |_, p, _| ScanArgs {
                words: Global::new_mut(p[0] as *mut u32),
                sums: Global::new_mut(p[1] as *mut u32),
                len: len as u64,
            },
        )?;
        for (slot, bytes) in buffers.iter_mut().zip(output) {
            slot.1 = bytes;
        }
    }
    runner.bytes(&buffers[0].1, &bytes(&prefix), &format!("scan {len}: prefix sums"));
    runner.bytes(
        &buffers[1].1[tiles * 4..],
        &bytes(&[running]),
        &format!("scan {len}: total"),
    );
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    for &(len, bits) in &[
        (1usize, 32u32),
        (15, 32),
        (4095, 32),
        (4096, 32),
        (4097, 32),
        (70_000, 32),
        (70_000, 20),
        (70_000, 1),
    ] {
        let keys = words(len, bits, 7);
        let values: Vec<u32> = (0..len as u32).map(|index| index.wrapping_mul(2_654_435_761)).collect();
        sort_pairs(
            runner,
            &keys,
            &values,
            bits,
            &format!("sort {len} pairs at {bits} bits"),
        )?;
    }
    let values: Vec<u32> = (0..20_000).collect();
    sort_pairs(runner, &vec![5; 20_000], &values, 32, "equal keys keep input order")?;
    sort_pairs(
        runner,
        &(0..20_000u32).rev().collect::<Vec<_>>(),
        &values,
        32,
        "reversed input",
    )?;
    sort_pairs(
        runner,
        &words(20_000, 32, 11),
        &values,
        12,
        "bits above the sorted width are ignored",
    )?;
    for len in [1usize, 255, 4096, 4097, 70_000] {
        exclusive_scan(runner, &words(len, 10, 3))?;
    }
    eprintln!("sort fixture: {} dispatches so far", runner.dispatches);
    Ok(())
}
