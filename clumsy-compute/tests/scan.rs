use clumsy_compute::{
    memory::Global,
    scan::{
        self,
        ScanArgs,
        TILE,
        WORKGROUP_SIZE,
    },
};

fn check_scan(input: &[u32]) {
    const GUARD: usize = 8;
    const WORD_CANARY: u32 = 0xdead_beef;
    const SUM_CANARY: u32 = 0xa5a5_5a5a;
    let mut total = 0u64;
    let expected: Vec<_> = input
        .iter()
        .map(|&value| {
            let prefix = total;
            total += u64::from(value);
            u32::try_from(prefix).unwrap()
        })
        .collect();
    let total = u32::try_from(total).unwrap();
    let tiles = input.len().div_ceil(TILE);
    let mut offsets: Vec<_> = (0..tiles).map(|tile| expected[tile * TILE]).collect();
    offsets.push(total);
    let mut words = vec![WORD_CANARY; input.len() + 2 * GUARD];
    words[GUARD..GUARD + input.len()].copy_from_slice(input);
    let mut sums = vec![SUM_CANARY; tiles + 1 + 2 * GUARD];
    let args = ScanArgs {
        words: Global::new_mut(words[GUARD..].as_mut_ptr()),
        sums: Global::new_mut(sums[GUARD..].as_mut_ptr()),
        len: input.len() as u64,
    };
    // The guarded interiors are disjoint and sized for all words and tile sums.
    // CPU virtual work-item traversal executes every tile with one reusable scratch.
    unsafe { scan::sums(&args) };
    assert_eq!(&words[GUARD..GUARD + input.len()], input);
    for (tile, chunk) in input.chunks(TILE).enumerate() {
        let expected_sum: u64 = chunk.iter().map(|&value| u64::from(value)).sum();
        assert_eq!(sums[GUARD + tile], expected_sum as u32);
    }
    unsafe { scan::tiles(&args) };
    assert_eq!(&sums[GUARD..GUARD + offsets.len()], offsets);
    unsafe { scan::apply(&args) };
    assert_eq!(&words[GUARD..GUARD + input.len()], expected);
    assert_eq!(&sums[GUARD..GUARD + offsets.len()], offsets);
    assert!(words[..GUARD].iter().all(|&word| word == WORD_CANARY));
    assert!(words[GUARD + input.len()..].iter().all(|&word| word == WORD_CANARY));
    assert!(sums[..GUARD].iter().all(|&word| word == SUM_CANARY));
    assert!(sums[GUARD + offsets.len()..].iter().all(|&word| word == SUM_CANARY));
}

#[test]
fn exclusive_prefix_matches_serial_oracle_across_worker_tile_and_carry_boundaries() {
    for len in [
        0,
        1,
        15,
        16,
        17,
        TILE - 1,
        TILE,
        TILE + 1,
        3 * TILE + 17,
        WORKGROUP_SIZE * TILE + 1,
    ] {
        let input: Vec<_> = (0..len).map(|index| ((index * 7 + index / 13) % 5) as u32).collect();
        check_scan(&input);
    }
}

#[test]
fn exact_maximum_total_preserves_offsets_and_guards() {
    check_scan(&[u32::MAX]);
    let mut input = vec![0; TILE + 1];
    input[0] = u32::MAX - 31;
    input[15] = 7;
    input[16] = 11;
    input[TILE - 1] = 5;
    input[TILE] = 8;
    check_scan(&input);
}
