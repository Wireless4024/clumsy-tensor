//! Native reference checks for the kernel arguments and entries this crate
//! links for the shader. GPU execution and shader-native math have separate
//! oracles.
#![cfg(not(any(clumsy_spirv, target_arch = "nvptx64", target_arch = "amdgpu")))]

use clumsy_compute::ops::Add;
use clumsy_kernels_binary::{
    BinaryArgs,
    exports::clumsy_add_f32_contiguous,
};
use clumsy_kernels_data::{
    arguments::{
        CopyArgs,
        FillArgs,
    },
    exports::{
        clumsy_copy_u8,
        clumsy_copy_u8_inline,
        clumsy_copy_u32_inline,
        clumsy_fill_u32,
    },
};

// Inline-stride kernels have a distinct singleton path in addition to empty work.
const LENGTHS: [usize; 5] = [0, 1, 17, 73, 257];

#[test]
fn private_constructors_preserve_stateful_callback_order() {
    for (seed, half, expected) in [
        (0, false, [522_841_040, 2_975_744_712, 16, 828_391_288]),
        (0, true, [2_721_325_096, 113_409_988, 8, 27_249_052]),
        (0x8000_0000, false, [522_841_040, 828_261_064, 16, 828_391_288]),
        (0x8000_0000, true, [2_721_325_096, 2_260_893_636, 8, 27_249_052]),
        (u32::MAX, false, [2_226_115_552, 973_880_967, 16, 828_391_288]),
        (u32::MAX, true, [4_234_873_520, 473_530_275, 8, 27_249_052]),
    ] {
        assert_eq!(spirv_kernel_example::private_arrays(seed, half), expected);
    }
}

#[test]
fn original_u32_inline_copy_preserves_entire_guarded_buffers() {
    for len in LENGTHS {
        for (input_origin, output_origin) in [(1, 3), (5, 2)] {
            let input: Vec<u32> = (0..input_origin + 2 * len + 7)
                .map(|at| (at as u32).wrapping_mul(0x1234_5679) ^ 0xa5a5_5a5a)
                .collect();
            let input_before = input.clone();
            let mut output = vec![0xdead_beefu32; output_origin + len + 9];
            let mut expected = output.clone();
            for at in 0..len {
                expected[output_origin + at] = input[input_origin + 2 * at];
            }
            // Separate live allocations provide the complete stride-two span;
            // both origins are naturally aligned and the dimensions fit U32.
            unsafe {
                let args = CopyArgs::new(
                    input.as_ptr().add(input_origin),
                    output.as_mut_ptr().add(output_origin),
                    len,
                )
                .with_inline(clumsy_compute::element::packet::Axes::<2, 4>::inline(
                    &[len as u32],
                    [&[2]],
                    clumsy_compute::element::packet::Dividers::None,
                ));
                clumsy_copy_u32_inline(args);
            }
            assert_eq!(
                output, expected,
                "len={len}, input={input_origin}, output={output_origin}"
            );
            assert_eq!(input, input_before, "copy changed input at len={len}");
        }
    }
}

#[test]
fn original_u8_inline_copy_accepts_every_byte_origin_residue() {
    for len in LENGTHS {
        for input_residue in 0..4 {
            for output_residue in 0..4 {
                let input_origin = 8 + input_residue;
                let output_origin = 8 + output_residue;
                let input: Vec<u8> = (0..input_origin + 2 * len + 8)
                    .map(|at| (at as u8).wrapping_mul(73).wrapping_add(19))
                    .collect();
                let input_before = input.clone();
                let mut output = vec![0xa5u8; output_origin + len + 8];
                let mut expected = output.clone();
                for at in 0..len {
                    expected[output_origin + at] = input[input_origin + 2 * at];
                }
                // U8 needs no stronger alignment. Prefixes/suffixes are live,
                // initialized guards; source and output allocations are disjoint.
                unsafe {
                    let args = CopyArgs::new(
                        input.as_ptr().add(input_origin),
                        output.as_mut_ptr().add(output_origin),
                        len,
                    )
                    .with_inline(clumsy_compute::element::packet::Axes::<2, 4>::inline(
                        &[len as u32],
                        [&[2]],
                        clumsy_compute::element::packet::Dividers::None,
                    ));
                    clumsy_copy_u8_inline(args);
                }
                assert_eq!(
                    output, expected,
                    "len={len}, input residue={input_residue}, output residue={output_residue}"
                );
                assert_eq!(input, input_before, "byte copy changed input at len={len}");
            }
        }
    }
}

#[test]
fn original_u8_contiguous_copy_accepts_every_byte_origin_residue() {
    for len in LENGTHS {
        for input_residue in 0..4 {
            for output_residue in 0..4 {
                let input_origin = 8 + input_residue;
                let output_origin = 8 + output_residue;
                let input: Vec<u8> = (0..input_origin + len + 8)
                    .map(|at| (at as u8).wrapping_mul(73).wrapping_add(19))
                    .collect();
                let input_before = input.clone();
                let mut output = vec![0xa5u8; output_origin + len + 8];
                let mut expected = output.clone();
                expected[output_origin..output_origin + len].copy_from_slice(&input[input_origin..input_origin + len]);
                // SAFETY: initialized disjoint byte allocations contain the
                // complete requested ranges and remain live through the call.
                unsafe {
                    clumsy_copy_u8(CopyArgs::new(
                        input.as_ptr().add(input_origin),
                        output.as_mut_ptr().add(output_origin),
                        len,
                    ));
                }
                assert_eq!(output, expected);
                assert_eq!(input, input_before);
            }
        }
    }
}

#[test]
fn unaligned_u32_memory_primitives_preserve_all_bytes_and_guards() {
    use clumsy_compute::memory::Global;

    for len in LENGTHS {
        for input_residue in 0..4 {
            for output_residue in 0..4 {
                let input_origin = 8 + input_residue;
                let output_origin = 12 + output_residue;
                let bytes = len * size_of::<u32>();
                let mut input: Vec<u8> = (0..input_origin + bytes + 8)
                    .map(|at| (at as u8).wrapping_mul(73).wrapping_add(19))
                    .collect();
                input.resize(input.len().div_ceil(4) * 4, 0xce);
                let input_before = input.clone();
                let mut output = vec![0xa5u8; output_origin + bytes + 8];
                output.resize(output.len().div_ceil(4) * 4, 0xa5);
                let mut expected = output.clone();
                expected[output_origin..output_origin + bytes]
                    .copy_from_slice(&input[input_origin..input_origin + bytes]);
                // Byte views authorize the explicitly unaligned accesses. The
                // complete source, destination and their padding remain live.
                unsafe {
                    spirv_kernel_example::copy_u32_unaligned(
                        Global::new(input.as_ptr().add(input_origin)),
                        Global::new_mut(output.as_mut_ptr().add(output_origin)),
                        len,
                    );
                }
                assert_eq!(
                    output, expected,
                    "len={len}, input residue={input_residue}, output residue={output_residue}"
                );
                assert_eq!(input, input_before, "unaligned U32 copy changed input at len={len}");
            }
        }
    }
}

#[test]
fn original_u32_fill_preserves_prefix_and_suffix() {
    for len in LENGTHS {
        for value in [0, 0x7fc1_2345, u32::MAX] {
            let origin = 3;
            let mut output = vec![0xa5a5_5a5au32; origin + len + 7];
            let mut expected = output.clone();
            expected[origin..origin + len].fill(value);
            // The aligned interior has len writable values and remains live
            // for the synchronous native entry call.
            unsafe {
                let args = FillArgs::new(output.as_mut_ptr().add(origin), len, value);
                clumsy_fill_u32(args);
            }
            assert_eq!(output, expected, "len={len}, value={value:#010x}");
        }
    }
}

#[test]
fn original_f32_binary_add_preserves_entire_guarded_buffers() {
    for len in LENGTHS {
        let lhs_origin = 1;
        let rhs_origin = 3;
        let output_origin = 5;
        let lhs: Vec<f32> = (0..lhs_origin + len + 7).map(|at| at as f32 * 0.5 - 64.0).collect();
        let rhs: Vec<f32> = (0..rhs_origin + len + 9).map(|at| 128.0 - at as f32 * 0.25).collect();
        let lhs_before: Vec<u32> = lhs.iter().map(|value| value.to_bits()).collect();
        let rhs_before: Vec<u32> = rhs.iter().map(|value| value.to_bits()).collect();
        let mut output = vec![-113.5f32; output_origin + len + 11];
        let mut expected = output.clone();
        for at in 0..len {
            expected[output_origin + at] = lhs[lhs_origin + at] + rhs[rhs_origin + at];
        }
        // Every slice is contiguous and naturally aligned; the writable output
        // allocation is disjoint from both immutable inputs.
        unsafe {
            let args = BinaryArgs::new(
                lhs.as_ptr().add(lhs_origin),
                rhs.as_ptr().add(rhs_origin),
                output.as_mut_ptr().add(output_origin),
                len,
            )
            .with_parameter(Add);
            clumsy_add_f32_contiguous(args);
        }
        let output_bits: Vec<u32> = output.iter().map(|value| value.to_bits()).collect();
        let expected_bits: Vec<u32> = expected.iter().map(|value| value.to_bits()).collect();
        assert_eq!(output_bits, expected_bits, "len={len}");
        assert_eq!(lhs.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), lhs_before);
        assert_eq!(rhs.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), rhs_before);
    }
}
