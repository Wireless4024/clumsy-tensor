use clumsy_compute::{
    BF16,
    matrix::{
        AluBf16,
        CudaBf16,
        MatrixEngine,
        Rdna3Bf16,
        Rdna4Bf16,
    },
    memory::{
        Global,
        Memory,
    },
    nn::quantized::{
        Matmul,
        matrix,
    },
};

#[test]
fn unit_and_strided_rhs_tiles_preserve_origins_tails_and_broadcasts() {
    check::<CudaBf16, 4>();
    check::<AluBf16, 2>();
    check::<Rdna3Bf16, 2>();
    check::<Rdna4Bf16, 2>();
}

fn check<E: MatrixEngine<Input = BF16>, const UNIT_NT: usize>() {
    for k in [64, 65, 127, 128, 129, 193] {
        check_reduction::<E, UNIT_NT>(k);
    }
}

fn check_reduction<E: MatrixEngine<Input = BF16>, const UNIT_NT: usize>(k: usize) {
    let (m, n) = (19, 17);
    let lhs_pitch = k + 7;
    let guard = BF16::from_f32(37.);
    for (k_stride, n_stride, strided) in [(1, 72, false), (37, 2, true), (0, 2, true)] {
        let mut lhs = vec![guard; m * lhs_pitch + 2];
        let mut rhs = vec![guard; (k - 1) * k_stride + (n - 1) * n_stride + 3];
        for (i, value) in lhs[1..].iter_mut().enumerate() {
            *value = BF16::from_f32((i as i32 % 13 - 6) as f32 / 8.);
        }
        for (i, value) in rhs[1..].iter_mut().enumerate() {
            *value = BF16::from_f32((i as i32 % 17 - 8) as f32 / 8.);
        }
        let mut output = vec![guard; m * n + 2];
        unsafe {
            let right = Global::new(rhs.as_ptr().add(1));
            let work = Matmul {
                lhs: Global::new(lhs.as_ptr().add(1)),
                rhs: right.cast::<u8>(),
                output: Global::new_mut(output.as_mut_ptr().add(1)),
                axes: Global::<u64>::new(core::ptr::null()),
                len: m * n,
                m,
                n,
                k,
                lhs_strides: [lhs_pitch, 1],
                rhs_strides: [k_stride, n_stride],
                batch_rank: 0,
                rhs_offset: 0,
            };
            const SHARED: clumsy_compute::memory::LaunchShared<BF16> = matrix::strided_shared::<16>();
            const { assert!(SHARED.len() >= matrix::SHARED.len()) };
            SHARED.with_scratch::<{ SHARED.len() }>(|scratch| {
                if strided {
                    matrix::run_strided::<E, 1, 16>(&work, scratch, |offset| right.get(offset));
                } else {
                    matrix::run::<E, UNIT_NT>(&work, scratch, |offset| right.get(offset));
                }
            });
        }
        assert_eq!(output[0], guard);
        assert_eq!(output[m * n + 1], guard);
        for row in 0..m {
            for col in 0..n {
                let expected = (0..k)
                    .map(|inner| {
                        lhs[1 + row * lhs_pitch + inner].to_f32() * rhs[1 + inner * k_stride + col * n_stride].to_f32()
                    })
                    .sum();
                assert_eq!(
                    output[1 + row * n + col],
                    BF16::from_f32(expected),
                    "k={k} k_stride={k_stride} row={row} col={col}"
                );
            }
        }
    }
}
