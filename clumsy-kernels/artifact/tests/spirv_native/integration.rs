//! Native witnesses for shared execution and binding adapters.
use super::{
    arithmetic_records,
    at,
    at_mut,
    integer_records,
    padded,
    passthrough,
    words,
};
use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels_data::row_sort::RowSortArgs;
use clumsy_kernels_nn::{
    arguments::WideMatmulArgs,
    spectral::TransformArgs,
};
use clumsy_kernels_reduce::arguments::LayerNormArgs;
use std::ops::Range;

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

fn check_floats(actual: &[u8], expected: &[f32], range: Range<usize>, tolerance: f32) {
    let bytes = floats(expected);
    assert_eq!(actual.len(), bytes.len());
    assert_eq!(&actual[..range.start * 4], &bytes[..range.start * 4]);
    assert_eq!(&actual[range.end * 4..], &bytes[range.end * 4..]);
    for index in range {
        let value = f32::from_le_bytes(actual[index * 4..index * 4 + 4].try_into().unwrap());
        assert!(
            (value - expected[index]).abs() <= tolerance * (1.0 + expected[index].abs()),
            "element {index}: {value} versus {}",
            expected[index]
        );
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and a prebuilt clamp shader"]
fn clamp_preserves_dense_and_prepared_inline_packets() {
    use clumsy_compute::element::packet::{
        Axes,
        Dividers,
    };
    use clumsy_kernels_ternary::clamp::{
        ClampArgs,
        clumsy_clamp_tensor_f32,
    };
    let (info, gpu) = passthrough();
    let shaders = arithmetic_records(&gpu, &info, "clumsy_clamp_tensor_f32");
    for prepared in [false, true] {
        let len = if prepared { 7 * 37 } else { 257 };
        let mut input = vec![12345.0f32; 4 + len + 4];
        let mut lower = input.clone();
        let mut upper = input.clone();
        for index in 0..len {
            input[4 + index] = (index % 47) as f32 * 0.25 - 5.125;
            lower[4 + index] = -2.0 + (index % 5) as f32 * 0.125;
            upper[4 + index] = 1.0 + (index % 7) as f32 * 0.125;
        }
        let initial = vec![12345.0f32; input.len()];
        let mut expected = initial.clone();
        for index in 0..len {
            let (lo, hi) = if prepared {
                (index % 37, index / 37)
            } else {
                (index, index)
            };
            let x = input[4 + index];
            let x = if x < lower[4 + lo] { lower[4 + lo] } else { x };
            expected[4 + index] = if x > upper[4 + hi] { upper[4 + hi] } else { x };
        }
        let axes = if prepared {
            Axes::<6>::inline(&[7, 37], [&[37, 1], &[0, 1], &[1, 0]], Dividers::CountAndSpans)
        } else {
            Axes::flat()
        };
        let mut cpu = initial.clone();
        // SAFETY: separate guarded allocations and flat or prepared inline
        // geometry cover every accessed element; no external handle is used.
        unsafe {
            clumsy_clamp_tensor_f32(ClampArgs {
                input: Global::new(input.as_ptr().add(4)),
                min: Global::new(lower.as_ptr().add(4)),
                max: Global::new(upper.as_ptr().add(4)),
                output: Global::new_mut(cpu.as_mut_ptr().add(4)),
                axes,
                len: len as u64,
            });
        }
        assert_eq!(cpu, expected);
        let packet = ClampArgs::<f32> {
            input: Global::new(at(16)),
            min: Global::new(at(16)),
            max: Global::new(at(16)),
            output: Global::new_mut(at_mut(16)),
            axes,
            len: len as u64,
        };
        let buffers = [floats(&input), floats(&lower), floats(&upper), floats(&initial)];
        let buffers = buffers.each_ref().map(Vec::as_slice);
        for shader in &shaders {
            for groups in [1, 3] {
                assert_eq!(
                    gpu.dispatch_packet(shader, &packet, &buffers, 3, groups),
                    floats(&expected)
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan adapter and prebuilt shader integration entries"]
fn heap_sort_keeps_row_ownership() {
    let (_, gpu) = passthrough();
    let (rows, cols) = (137usize, 7usize);
    macro_rules! argsort {
        ($ty:ty, $entry:literal, $origin:literal, $value:expr) => {{
            let values: Vec<$ty> = (0..rows * cols).map($value).collect();
            let mut input = vec![0x5c; $origin];
            input.extend(values.iter().flat_map(|value| value.to_le_bytes()));
            input.extend([0x5c; 16]);
            let input = padded(input, 0x5c);
            let initial = vec![0xa7; 12 + rows * cols * 4 + 16];
            for shader in integer_records(&gpu, $entry) {
                for flags in [2, 3] {
                    let mut expected = initial.clone();
                    for row in 0..rows {
                        let mut indices: Vec<u32> = (0..cols as u32).collect();
                        indices.sort_by(|&a, &b| {
                            let order = values[row * cols + a as usize].cmp(&values[row * cols + b as usize]);
                            (if flags & 1 == 0 { order } else { order.reverse() }).then(a.cmp(&b))
                        });
                        let start = 12 + row * cols * 4;
                        expected[start..start + cols * 4].copy_from_slice(&words(&indices));
                    }
                    let packet = RowSortArgs::<$ty, u32> {
                        source: Global::new(at($origin)),
                        output: Global::new_mut(at_mut(12)),
                        rows: rows as u64,
                        cols: cols as u64,
                        flags,
                        reserved: 0,
                    };
                    for groups in [1, 3] {
                        assert_eq!(
                            gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, groups),
                            expected
                        );
                    }
                }
            }
        }};
    }
    // Odd rows share source words, but only the U32 index output is writable.
    argsort!(u8, "clumsy_argsort_last_u8", 3, |i| ((i * 13 + i / cols) % 5) as u8);
    argsort!(i64, "clumsy_argsort_last_i64", 8, |i| {
        ((i as i64 % 5) - 2) * (1i64 << 40) + (i / cols % 3) as i64
    });
    let input: Vec<u32> = (0..rows * cols).map(|i| (i as u32).wrapping_mul(0x9e37_79b9)).collect();
    let mut source = vec![0x53; 4];
    source.extend(words(&input));
    source.extend([0x53; 16]);
    let initial = vec![0xa7; 12 + input.len() * 4 + 16];
    let packet = RowSortArgs::<u32, u32> {
        source: Global::new(at(4)),
        output: Global::new_mut(at_mut(12)),
        rows: rows as u64,
        cols: cols as u64,
        flags: 0,
        reserved: 0,
    };
    let mut expected = initial.clone();
    for (row, values) in input.chunks_exact(cols).enumerate() {
        let mut sorted = values.to_vec();
        sorted.sort_unstable();
        let begin = 12 + row * cols * 4;
        expected[begin..begin + cols * 4].copy_from_slice(&words(&sorted));
    }
    for shader in integer_records(&gpu, "clumsy_sort_keys_last_u32") {
        for groups in [1, 3] {
            assert_eq!(
                gpu.dispatch_packet(&shader, &packet, &[&source, &initial], 1, groups),
                expected
            );
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt shader integration entries"]
fn layernorm_reuses_shared_statistics_across_rows() {
    use clumsy_kernels_reduce::exports;
    let (info, gpu) = passthrough();
    let (rows, cols) = (7usize, 516usize);
    let mut source = vec![12345.0f32; 4 + rows * cols + 4];
    let mut weight = vec![12345.0f32; 4 + cols + 4];
    let mut bias = weight.clone();
    for row in 0..rows {
        for col in 0..cols {
            source[4 + row * cols + col] = row as f32 * 0.5 + ((col * 5 + row) % 31) as f32 * 0.125 - 2.0;
        }
    }
    for col in 0..cols {
        weight[4 + col] = 0.5 + (col % 5) as f32 * 0.125;
        bias[4 + col] = (col % 3) as f32 * 0.25 - 0.25;
    }
    for pointer in [source.as_ptr(), weight.as_ptr(), bias.as_ptr()] {
        assert_eq!(pointer.addr() % 16, 0);
    }
    for (entry, width) in [
        ("clumsy_layernorm_vector_f32", 128),
        ("clumsy_layernorm_moments_f32", 512),
        ("clumsy_layernorm_affine_f32", 256),
    ] {
        let initial_output = vec![12345.0; source.len()];
        let mut initial_mean = vec![12345.0; 1 + rows + 4];
        let mut initial_rstd = vec![12345.0; 3 + rows + 4];
        if entry == "clumsy_layernorm_affine_f32" {
            for row in 0..rows {
                let values = &source[4 + row * cols..4 + (row + 1) * cols];
                let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / cols as f64;
                let variance = values.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / cols as f64;
                initial_mean[1 + row] = mean as f32;
                initial_rstd[3 + row] = (variance + 1e-5).sqrt().recip() as f32;
            }
        }
        let mut expected_output = initial_output.clone();
        assert_eq!(expected_output.as_ptr().addr() % 16, 0);
        let mut expected_mean = initial_mean.clone();
        let mut expected_rstd = initial_rstd.clone();
        let cpu = LayerNormArgs {
            source: Global::new(source.as_ptr().wrapping_add(4)),
            weight: Global::new(weight.as_ptr().wrapping_add(4)),
            bias: Global::new(bias.as_ptr().wrapping_add(4)),
            output: Global::new_mut(expected_output.as_mut_ptr().wrapping_add(4)),
            mean: Global::new_mut(expected_mean.as_mut_ptr().wrapping_add(1)),
            rstd: Global::new_mut(expected_rstd.as_mut_ptr().wrapping_add(3)),
            rows: rows as u64,
            cols: cols as u64,
            eps: 1e-5,
        };
        // SAFETY: separate guarded arrays cover every field, and vector data
        // and row origins are 16-byte aligned with four complete elements.
        unsafe {
            match entry {
                "clumsy_layernorm_vector_f32" => exports::clumsy_layernorm_vector_f32(cpu),
                "clumsy_layernorm_moments_f32" => exports::clumsy_layernorm_moments_f32(cpu),
                _ => exports::clumsy_layernorm_affine_f32(cpu),
            }
        }
        let packet = LayerNormArgs::<f32> {
            source: Global::new(at(16)),
            weight: Global::new(at(16)),
            bias: Global::new(at(16)),
            output: Global::new_mut(at_mut(16)),
            mean: Global::new_mut(at_mut(4)),
            rstd: Global::new_mut(at_mut(12)),
            rows: rows as u64,
            cols: cols as u64,
            eps: 1e-5,
        };
        let buffers = [
            floats(&source),
            floats(&weight),
            floats(&bias),
            floats(&initial_output),
            floats(&initial_mean),
            floats(&initial_rstd),
        ];
        let buffers: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
        for shader in arithmetic_records(&gpu, &info, entry) {
            assert_eq!(shader.workgroup_x, width);
            assert!(shader.writable.iter().all(|binding| (3..=5).contains(binding)));
            let required: &[u32] = match entry {
                "clumsy_layernorm_moments_f32" => &[4, 5],
                "clumsy_layernorm_affine_f32" => &[3],
                _ => &[3, 4, 5],
            };
            assert!(required.iter().all(|binding| shader.writable.contains(binding)));
            for groups in [1, 3] {
                let actual = gpu.dispatch_packet_outputs(&shader, &packet, &buffers, &shader.writable, groups);
                for (&binding, value) in shader.writable.iter().zip(actual) {
                    match binding {
                        3 => check_floats(&value, &expected_output, 4..4 + rows * cols, 1e-5),
                        4 => check_floats(&value, &expected_mean, 1..1 + rows, 1e-5),
                        5 => check_floats(&value, &expected_rstd, 3..3 + rows, 1e-5),
                        _ => unreachable!(),
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt shader integration entries"]
fn fft_reuses_static_workgroup_scratch() {
    let (info, gpu) = passthrough();
    let shaders = arithmetic_records(&gpu, &info, "clumsy_rfft_stft_f32");
    for n in [20usize, 1024] {
        let (batches, frames) = (2usize, 3usize);
        let samples = n * frames;
        let mut source = vec![12345.0f32; 4 + batches * samples + 4];
        for (index, value) in source[4..4 + batches * samples].iter_mut().enumerate() {
            *value = ((index * 73 + 19) % 257) as f32 / 512.0 - 0.25;
        }
        let mut window = vec![12345.0f32; 4 + n + 4];
        for (index, value) in window[4..4 + n].iter_mut().enumerate() {
            *value = 0.5 + (index % 3) as f32 * 0.125;
        }
        let mut twiddles = vec![12345.0f32; 4];
        for index in 0..n {
            let angle = -std::f64::consts::TAU * index as f64 / n as f64;
            twiddles.extend([angle.cos() as f32, angle.sin() as f32]);
        }
        twiddles.extend([12345.0; 4]);
        let count = 2 * batches * (n / 2 + 1) * frames;
        let initial = vec![12345.0f32; 4 + count + 4];
        let mut expected = initial.clone();
        let (radices, stages) = clumsy_compute::spectral::factors(n).unwrap();
        let packet = |source, window, twiddles, output| TransformArgs {
            source: Global::new(source),
            window: Global::new(window),
            twiddles: Global::new(twiddles),
            output: Global::new_mut(output),
            n_fft: n as u64,
            batches: batches as u64,
            samples: samples as u64,
            frames: frames as u64,
            hop: n as u64,
            padding: 0,
            source_strides: [samples as u64, 1],
            window_stride: 1,
            radices,
            stages: stages as u32,
            reflect: 0,
            windowed: 1,
        };
        // SAFETY: valid factors, complete disjoint frames, initialized window
        // and twiddle tables, and guarded output covering both components.
        unsafe {
            clumsy_kernels_nn::spectral::clumsy_rfft_stft_f32(packet(
                source.as_ptr().add(4),
                window.as_ptr().add(4),
                twiddles.as_ptr().add(4),
                expected.as_mut_ptr().add(4),
            ));
        }
        let device_packet = packet(at(16), at(16), at(16), at_mut(16));
        let buffers = [floats(&source), floats(&window), floats(&twiddles), floats(&initial)];
        let buffers: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
        for shader in &shaders {
            assert_eq!(shader.workgroup_x, 128);
            for groups in [1, 3] {
                let actual = gpu.dispatch_packet(shader, &device_packet, &buffers, 3, groups);
                check_floats(&actual, &expected, 4..4 + count, 3e-5);
            }
        }
    }
}

fn matrix_packet<T>(m: usize, n: usize, k: usize, batches: usize, transposed: bool) -> WideMatmulArgs<T> {
    WideMatmulArgs {
        lhs: Global::new(at(16)),
        rhs: Global::new(at(16)),
        output: Global::new_mut(at_mut(16)),
        len: (batches * m * n) as u64,
        m: m as u64,
        n: n as u64,
        k: k as u64,
        lhs_strides: [k as u64, 1],
        rhs_strides: if transposed { [1, k as u64] } else { [n as u64, 1] },
        axes: Global::new(at(8)),
        batch_rank: u64::from(batches > 1),
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt shader integration entries"]
fn matmul_uses_declared_metadata_and_workgroup_staging() {
    let (info, gpu) = passthrough();
    for (entry, narrow, m, n, k, batches) in [
        ("clumsy_matmul_f32_f32", false, 65usize, 129usize, 20usize, 1usize),
        ("clumsy_matmul_f32_f32", false, 3, 5, 7, 2),
        ("clumsy_matmul_bf16_f32_bt_small", true, 9, 65, 20, 1),
    ] {
        let lhs: Vec<f32> = (0..batches * m * k)
            .map(|i| ((i * 3 + 5) % 11) as f32 * 0.25 - 1.0)
            .collect();
        let rhs: Vec<f32> = (0..batches * n * k)
            .map(|i| ((i * 7 + 3) % 13) as f32 * 0.25 - 1.5)
            .collect();
        let encode = |values: &[f32]| {
            let mut bytes = vec![0x5a; 16];
            for &value in values {
                if narrow {
                    bytes.extend(BF16::from_f32(value).to_bits().to_le_bytes());
                } else {
                    bytes.extend(value.to_le_bytes());
                }
            }
            bytes.extend([0x5a; 16]);
            padded(bytes, 0x5a)
        };
        let mut values = Vec::with_capacity(batches * m * n);
        for batch in 0..batches {
            for row in 0..m {
                for col in 0..n {
                    let mut sum = 0.0f32;
                    for p in 0..k {
                        let right = batch * n * k + if narrow { col * k + p } else { p * n + col };
                        sum = lhs[(batch * m + row) * k + p].mul_add(rhs[right], sum);
                    }
                    values.push(sum);
                }
            }
        }
        let expected = encode(&values);
        let initial = vec![0x5a; expected.len()];
        let mut axes = vec![0x63; 8];
        axes.extend(
            [batches as u64, (m * k) as u64, (n * k) as u64]
                .iter()
                .flat_map(|value| value.to_le_bytes()),
        );
        axes.extend([0x63; 8]);
        let lhs = encode(&lhs);
        let rhs = encode(&rhs);
        for shader in arithmetic_records(&gpu, &info, entry) {
            assert_eq!(shader.workgroup_x, if narrow { 32 } else { 256 });
            for groups in [1, 3] {
                let buffers = [&lhs[..], &rhs[..], &initial[..], &axes[..]];
                let actual = if narrow {
                    gpu.dispatch_packet(
                        &shader,
                        &matrix_packet::<BF16>(m, n, k, batches, true),
                        &buffers,
                        2,
                        groups,
                    )
                } else {
                    gpu.dispatch_packet(
                        &shader,
                        &matrix_packet::<f32>(m, n, k, batches, false),
                        &buffers,
                        2,
                        groups,
                    )
                };
                assert_eq!(actual, expected, "{entry}, batches={batches}, groups={groups}");
            }
        }
    }
}
