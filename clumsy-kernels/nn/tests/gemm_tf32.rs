#![cfg(feature = "alloc")]
//! CPU subgroup/workgroup oracle for the SM80 TF32 data layout; no external BLAS.
use clumsy_compute::mma::{
    MmaAtom,
    Tf32Rne,
};
use clumsy_compute::{
    DynLayout,
    nn::Gemm,
};
use clumsy_kernels_nn::{
    PreparedMatmul,
    matmul::mma::{
        MmaMatmulKernel,
        MmaTile,
    },
};

#[test]
fn native_tf32_fragment_cells_cover_one_exact_atom() {
    let mut a = [[false; 8]; 16];
    let mut b = [[false; 8]; 8];
    let mut c = [[false; 8]; 16];
    for lane in 0..32 {
        for i in 0..4 {
            let [r, k]: [u32; 2] = Tf32Rne::a_cell(lane, i);
            assert!(!a[r as usize][k as usize]);
            a[r as usize][k as usize] = true;
        }
        for i in 0..2 {
            let [k, n]: [u32; 2] = Tf32Rne::b_cell(lane, i);
            assert!(!b[k as usize][n as usize]);
            b[k as usize][n as usize] = true;
        }
        for i in 0..4 {
            let [r, n]: [u32; 2] = Tf32Rne::c_cell(lane, i);
            assert!(!c[r as usize][n as usize]);
            c[r as usize][n as usize] = true;
        }
    }
    assert!(a.into_iter().flatten().all(|v| v));
    assert!(b.into_iter().flatten().all(|v| v));
    assert!(c.into_iter().flatten().all(|v| v));
}
fn check(tile: MmaTile) {
    let [bm, bn, bk] = tile.shape::<f32>();
    let (m, n, k) = (bm * 2, bn * 2, bk * 2);
    let a = (0..m * k)
        .map(|i| ((i * 47 % 131) as f32 - 65.) / 83.)
        .collect::<Vec<_>>();
    let b = (0..k * n)
        .map(|i| ((i * 31 % 113) as f32 - 55.) / 113.)
        .collect::<Vec<_>>();
    let mut output = vec![f32::NAN; m * n];
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[m, k]).unwrap(),
        &DynLayout::contiguous(&[k, n]).unwrap(),
    )
    .unwrap();
    let kernel = f32::mma_kernel(
        Gemm {
            reduced_precision: true,
            reduced_accumulator_precision: false,
        },
        tile,
    )
    .unwrap();
    let convert = Tf32Rne::convert;
    unsafe {
        kernel.dispatch(prepared.bind(a.as_ptr(), b.as_ptr(), output.as_mut_ptr()));
    }
    let mut max_err = 0f32;
    for row in 0..m {
        for col in 0..n {
            let mut reference = 0f32;
            for t in 0..k {
                let aa = f32::from_bits(convert(a[row * k + t]));
                let bb = f32::from_bits(convert(b[t * n + col]));
                reference = aa.mul_add(bb, reference);
            }
            let got = output[row * n + col];
            max_err = max_err.max((got - reference).abs());
            assert!(
                (got - reference).abs() <= 1e-4f32.max(reference.abs() * 0.0001),
                "TF32 host tile mismatch at ({row},{col}), got {got}, reference {reference}"
            );
        }
    }
    println!("TF32 host tile {m}x{n}x{k} max_abs_err={max_err}");
}
#[test]
fn full_block_tiles_match_independent_tf32_reference() {
    for tile in [MmaTile::Compact, MmaTile::Wide, MmaTile::Large, MmaTile::Deep] {
        check(tile);
    }
}
