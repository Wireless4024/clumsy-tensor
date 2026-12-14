use clumsy_compute::{
    BF16,
    memory::Global,
    nn::fp8::Fp8ScaleLayout,
};
use clumsy_kernels_nn::{
    arguments::WideMatmulArgs,
    fp8::{
        Fp8MatmulArgs,
        clumsy_matmul_scaled_fp8_f32_e4m3fn,
    },
    matmul::bias::{
        MatmulBiasArgs,
        clumsy_matmul_bias_bf16,
    },
};

#[test]
fn biased_product_broadcasts_each_input_independently() {
    let left = [1., 2., 3., 4.].map(BF16::from_f32);
    let right = [1., 2., 1., 0., 3., 0., 1., 4.].map(BF16::from_f32);
    let bias = [1., 99., -1.].map(BF16::from_f32);
    let axes = [2, 2, 2, 0, 0, 4];
    let mut out = [BF16::from_f32(-99.); 10];
    let output = Global::new_mut(out.as_mut_ptr().wrapping_add(1));
    let packet = |lhs, rhs, axes, k, bias| MatmulBiasArgs {
        product: WideMatmulArgs {
            lhs: Global::new(lhs),
            rhs: Global::new(rhs),
            output,
            len: 8,
            m: 1,
            n: 2,
            k,
            lhs_strides: [2, 1],
            rhs_strides: [2, 1],
            axes: Global::new(axes),
            batch_rank: 2,
        },
        bias: Global::new(bias),
        bias_stride: 2,
    };
    unsafe { clumsy_matmul_bias_bf16(packet(left.as_ptr(), right.as_ptr(), axes.as_ptr(), 2, bias.as_ptr())) };
    assert_eq!(out.map(BF16::to_f32), [-99., 4., 1., 6., 7., 8., 5., 14., 15., -99.]);

    let bits = [0x8000, 0, 0x7fc3].map(BF16::from_bits);
    use core::ptr::null;
    unsafe { clumsy_matmul_bias_bf16(packet(null(), null(), null(), 0, bits.as_ptr())) };
    assert_eq!(
        out[1..9].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        [0x8000, 0x7fc3].repeat(4)
    );
}

#[test]
fn scaled_fp8_uses_original_physical_rows_after_batch_projection() {
    let axes = [2, 2, 64, 0, 0, 64];
    let scales_a = [99., 1., 2.];
    let scales_b = [99., 3., 4.];
    let (mut left, mut right) = ([0u8; 192], [0u8; 192]);
    for row in [64, 128] {
        left[row + 3..row + 36].fill(0x38); // E4M3FN 1
        right[row + 5..row + 38].fill(0x40); // E4M3FN 2
    }
    let layout = Fp8ScaleLayout {
        columns: 64,
        row_group: 1,
        column_group: 0,
    };
    let mut out = [-99.; 6];
    let args = Fp8MatmulArgs {
        lhs: Global::new(left.as_ptr()),
        rhs: Global::new(right.as_ptr()),
        lhs_scales: Global::new(scales_a.as_ptr()),
        rhs_scales: Global::new(scales_b.as_ptr()),
        lhs_scale_layout: layout,
        rhs_scale_layout: layout,
        output: Global::new_mut(out.as_mut_ptr().wrapping_add(1)),
        len: 4,
        m: 1,
        n: 1,
        k: 33,
        lhs_strides: [64, 1],
        rhs_strides: [1, 64],
        axes: Global::new(axes.as_ptr()),
        batch_rank: 2,
        lhs_offset: 67,
        rhs_offset: 69,
    };
    unsafe { clumsy_matmul_scaled_fp8_f32_e4m3fn(args) };
    assert_eq!(out, [-99., 198., 264., 396., 528., -99.]);
}
