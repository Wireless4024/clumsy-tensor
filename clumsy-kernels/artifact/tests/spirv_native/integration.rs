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

#[test]
#[ignore = "requires prebuilt data shaders and a Vulkan adapter"]
fn data_external_copy_binds_both_planes_at_a_nonzero_origin() {
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_DATA {}", info.name);
    let packet = clumsy_kernels_data::arguments::CopyArgs::<u16>::new(at(0), at_mut(2), 180).with_strides(at(8), 5);
    let axes = [99u64, 3, 2, 2, 3, 5, 1, 0, 3, 6, 18].map(u64::to_le_bytes);
    let input = (0..90u16).map(u16::to_le_bytes).collect::<Vec<_>>();
    let initial = vec![0xab; 364];
    let mut expected = initial.clone();
    for i in 0..180 {
        let offset = i / 60 + i / 15 % 2 * 3 + i / 5 % 3 * 6 + i % 5 * 18;
        expected[2 + 2 * i..4 + 2 * i].copy_from_slice(&input[offset]);
    }
    for shader in integer_records(&gpu, "clumsy_copy_u16_strided64") {
        let buffers = [input.as_flattened(), &initial, axes.as_flattened()];
        assert_eq!(gpu.dispatch_packet(&shader, &packet, &buffers, 1, 1), expected);
    }
}

#[test]
#[ignore = "requires prebuilt data shaders and a Vulkan adapter with matching float controls"]
fn data_direct_fp8_encoders_keep_scale_status_and_neighbor_bytes() {
    use clumsy_compute::encoding::{
        ScaledF8E4M3FN,
        ScaledF8E5M2,
        codec::EncodeArgs,
    };
    let (info, gpu) = passthrough();
    let mut values = (0..131).map(|i| (i as f32 - 64.) * 512.).collect::<Vec<_>>();
    values[5] = -0.;
    values[65] = f32::NAN;
    let source = floats(&values);
    let initial = vec![0xa5; 136];
    let status = words(&[71, 8, 72]);
    macro_rules! check {
        ($entry:literal, $block:ty, $scalar:ty) => {{
            let packet = EncodeArgs::<f32, $block> {
                source: Global::new(at(0)),
                parameters: Global::new(at(16)),
                output: Global::new_mut(at_mut(3)),
                status: Global::new_mut(at_mut(4)),
                blocks: values.len() as u64,
            };
            for shader in arithmetic_records(&gpu, &info, $entry) {
                for scale in [2f32, 0.] {
                    let mut header = [0u8; 32];
                    header[16..20].copy_from_slice(&scale.to_le_bytes());
                    let mut expected = initial.clone();
                    if scale > 0. {
                        for (i, &x) in values.iter().enumerate() {
                            if x.is_finite() {
                                expected[i + 3] = <$scalar>::from_f32_saturating(x / scale).to_bits();
                            }
                        }
                    }
                    let actual = gpu.dispatch_packet_outputs(
                        &shader,
                        &packet,
                        &[&source, &header, &initial, &status],
                        &[2, 3],
                        1,
                    );
                    assert_eq!(actual, [expected, words(&[71, if scale > 0. { 9 } else { 10 }, 72])]);
                }
            }
        }};
    }
    check!(
        "clumsy_quantize_scaled_f8e4m3fn_f32",
        ScaledF8E4M3FN,
        clumsy_compute::F8E4M3FN
    );
    check!(
        "clumsy_quantize_scaled_f8e5m2_f32",
        ScaledF8E5M2,
        clumsy_compute::F8E5M2
    );
}

#[test]
#[ignore = "requires prebuilt GGML shaders and a Vulkan adapter with matching float controls"]
fn ggml_direct_q8_encoder_packs_adjacent_blocks_without_a_header() {
    use clumsy_compute::encoding::{
        Q8_0,
        codec::EncodeArgs,
    };
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_GGML {}", info.name);
    let packet = EncodeArgs::<f32, Q8_0> {
        source: Global::new(at(0)),
        parameters: Global::new(at(0)),
        output: Global::new_mut(at_mut(2)),
        status: Global::new_mut(at_mut(0)),
        blocks: 67,
    };
    let mut source = vec![0.; 67 * 32];
    let initial = vec![0xa5; 67 * 34 + 6];
    let mut expected = initial.clone();
    for block in 0..67 {
        let start = 2 + block * 34;
        if block == 64 {
            source[block * 32] = f32::INFINITY;
            continue;
        }
        let scale = (block % 3) as f32;
        expected[start..start + 2].copy_from_slice(&clumsy_compute::F16::from_f32(scale).to_bits().to_le_bytes());
        for j in 0..32 {
            let x = if j == 0 { 127. } else { j as f32 - 15.5 };
            source[block * 32 + j] = scale * x;
            expected[start + 2 + j] = if scale == 0. { 0 } else { x.round() as i8 as u8 };
        }
    }
    for shader in arithmetic_records(&gpu, &info, "clumsy_quantize_q8_0_f32") {
        // Binding 1 is reserved even when the format has no header.
        let buffers = [&floats(&source)[..], &[0; 4], &initial, &words(&[8])];
        let actual = gpu.dispatch_packet_outputs(&shader, &packet, &buffers, &[2, 3], 1);
        assert_eq!(actual[0], expected);
        assert_eq!(actual[1], words(&[9]));
    }
}

#[test]
#[ignore = "requires prebuilt GGML shaders and a Vulkan adapter with matching float controls and subgroups"]
fn ggml_packed_stages_keep_padding_broadcasts_and_partial_slots() {
    use clumsy_compute::F16;
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_GGML_PACKED {}", info.name);
    // ProductArgs: five byte origins, shape/strides/batch/extent, then the launch
    // and storage fields. Even the slots unused by a stage keep their indices.
    let run =
        |entry: &str, inputs: [&[u8]; 5], shape: [u64; 11], launch: [u32; 5], outputs: &[u32], expected: &[&[u8]]| {
            let mut packet = [0u64, 0, 4, 0, 16]
                .into_iter()
                .chain(shape)
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>();
            packet.extend(words(&launch));
            packet.resize(152, 0);
            for shader in arithmetic_records(&gpu, &info, entry) {
                let buffers = inputs
                    .into_iter()
                    .chain([packet.as_slice()])
                    .enumerate()
                    .map(|(i, bytes)| gpu.buffer(i as u32, bytes))
                    .collect();
                let result = gpu.submit_outputs(&shader, buffers, outputs, launch[0], entry);
                assert_eq!(result, expected, "{entry}");
            }
        };
    let half = |x| F16::from_f32(x).to_bits().to_le_bytes();
    // Two batches of five rows. 25 blocks touch all four subgroups and leave
    // seven padding blocks per row. Each weight column skips one prefix block.
    let shape = [50, 5, 5, 800, 803, 1, 1, 832, 1, 32, 1024];
    let axes = [2u64, 5 * 803, 0].map(u64::to_le_bytes);
    let mut x = vec![0.; 10 * 803];
    let blank = vec![0xa5; 16 + 10 * 32 * 36 + 4];
    let mut packed = blank.clone();
    packed[16..16 + 10 * 32 * 36].fill(0);
    let mut rhs = vec![0u8; 5 * 26 * 34];
    let initial = floats(&[99.; 52]);
    let mut expected = [99.; 52];
    for row in 0..10 {
        for block in 0..25 {
            let i = row * 803 + block * 32;
            x[i] = 127.;
            x[i + 1] = -(row as f32 + 1.);
            let start = 16 + (row * 32 + block) * 36;
            packed[start..start + 2].copy_from_slice(&half(1.));
            packed[start + 2..start + 4].copy_from_slice(&half(126. - row as f32));
            packed[start + 4] = 127;
            packed[start + 5] = x[i + 1] as i8 as u8;
        }
        for col in 0..5 {
            expected[1 + row * 5 + col] = -25. * (126. - row as f32) * (col + 1) as f32;
        }
    }
    for (i, block) in rhs.as_chunks_mut::<34>().0.iter_mut().enumerate() {
        if i % 26 != 0 {
            block[..2].copy_from_slice(&half(1.));
            block[2..].fill((-((i / 26 + 1) as i8)) as u8);
        }
    }
    let dense = x
        .as_chunks::<803>()
        .0
        .iter()
        .flat_map(|row| &row[..800])
        .copied()
        .collect::<Vec<_>>();
    let source = floats(&x);
    run(
        "clumsy_ggml_pack_vector",
        [&source, &rhs, &initial, axes.as_flattened(), &blank],
        shape,
        [3, 32, 0, 0, 1],
        &[4],
        &[&packed],
    );
    run(
        "clumsy_ggml_pack_vector_rows",
        [&floats(&dense), &rhs, &initial, axes.as_flattened(), &blank],
        [50, 10, 5, 800, 800, 1, 1, 832, 0, 32, 1024],
        [3, 32, 0, 0, 1],
        &[4],
        &[&packed],
    );
    for (entry, workers, shared) in [
        ("clumsy_ggml_mmvq_q8_0_1x4", 128, 3 * 4 * 32 * 4),
        ("clumsy_ggml_mmvq_q8_0_5x2", 64, 5 * 2 * 32 * 4),
    ] {
        run(
            entry,
            [&source, &rhs, &initial, axes.as_flattened(), &packed],
            shape,
            [1, workers, shared, 0, 1],
            &[2, 4],
            &[&floats(&expected), &packed],
        );
    }

    // Supply completed F32 planes and the two live slots of a single cut
    // tile independently of the matrix multiplier.
    let shape = [6, 2, 3, 512, 512, 1, 1, 512, 0, 0, 512];
    let mut slots = vec![f32::NAN; 4 * 32 * 64];
    let mut planes = [0.; 12];
    let mut output = [99.; 8];
    for i in 0..6 {
        let p = i / 3 * 64 + i % 3;
        slots[32 * 64 + p] = i as f32;
        slots[64 * 64 + p] = 0.5;
        planes[i] = i as f32;
        planes[i + 6] = 0.5;
        output[i + 1] = i as f32 + 0.5;
    }
    for (entry, input, workers) in [
        ("clumsy_ggml_mmq_sum_parts", floats(&planes), 64),
        ("clumsy_ggml_stream128_64_finish", floats(&slots), 256),
    ] {
        run(
            entry,
            [&input, &rhs, &floats(&[99.; 8]), axes.as_flattened(), &blank],
            shape,
            [1, workers, 0, 0, 2],
            &[2],
            &[&floats(&output)],
        );
    }
}

#[test]
#[ignore = "requires prebuilt GGML tiles and a Vulkan adapter with 48 KiB workgroup storage and matching float controls"]
fn ggml_tiled_q8_reuses_storage_and_writes_only_live_outputs() {
    let (info, gpu) = super::passthrough_with_limits(wgpu::Limits {
        max_compute_workgroup_storage_size: 48 * 1024,
        ..Default::default()
    });
    eprintln!("SPIRV_GGML_TILES {}", info.name);
    const M: usize = 17;
    const N: usize = 65;
    const K: usize = 512;
    // Four D4 panels. Unit scales, with distinct signed values per token,
    // column and half of K. Nonzero origins guard both writable views.
    let mut packed = vec![0xa5; 16];
    for panel in 0..4 {
        for token in 0..M {
            packed.extend(floats(&[1.; 4]));
            packed.extend([token as u8 + 1 + panel / 2; 128]);
        }
    }
    let mut rhs = Vec::new();
    for col in 0..N {
        for _ in 0..K / 32 {
            rhs.extend(clumsy_compute::F16::from_f32(1.).to_bits().to_le_bytes());
            rhs.extend([-((col + 1) as i8) as u8; 32]);
        }
    }
    for (entry, parts, split, stream) in [
        ("clumsy_ggml_mmq64_q8_0", 1, false, false),
        ("clumsy_ggml_mmq128_q8_0", 1, false, false),
        ("clumsy_ggml_mmq64x16_split_q8_0", 2, true, false),
        ("clumsy_ggml_stream256_64_q8_0", 3, false, true),
    ] {
        let mut packet = [0, 0, 4, 0, 16, M * N, M, N, K, K, 1, 1, K, 0, 0, K]
            .into_iter()
            .flat_map(|v| (v as u64).to_le_bytes())
            .collect::<Vec<_>>();
        packet.extend(words(&[1, 256, 0, 0, parts]));
        packet.resize(152, 0);
        let blank = vec![99.; 2 + M * N * if split { 2 } else { 1 }];
        let mut output = blank.clone();
        let mut slots = vec![99.; if stream { 6 * 32 * 64 } else { 0 }];
        let mut input = packed.clone();
        input.extend(floats(&slots));
        input.extend([0xa5; 4]);
        for row in 0..M {
            for col in 0..N {
                let offset = 1 + row * N + col;
                let half = |part: usize| -256. * (row + 1 + part) as f32 * (col + 1) as f32;
                if split {
                    output[offset] = half(0);
                    output[offset + M * N] = half(1);
                } else if stream && col < 64 {
                    // Workers 0 and 1 split tile zero. Worker 2 owns the final column.
                    for part in 0..2 {
                        slots[(part + 1) * 32 * 64 + row * 64 + col] = half(part);
                    }
                } else {
                    output[offset] = half(0) + half(1);
                }
            }
        }
        let mut expected = packed.clone();
        expected.extend(floats(&slots));
        expected.extend([0xa5; 4]);
        for shader in arithmetic_records(&gpu, &info, entry) {
            assert_eq!(shader.workgroup_x, 256);
            let buffers = [&[0u8; 4][..], &rhs, &floats(&blank), &[0; 8], &input, &packet]
                .into_iter()
                .enumerate()
                .map(|(slot, bytes)| gpu.buffer(slot as u32, bytes))
                .collect();
            let actual = gpu.submit_outputs(&shader, buffers, &[2, 4], 1, entry);
            assert_eq!(actual[0], floats(&output), "{entry} output");
            assert_eq!(actual[1], expected, "{entry} packed input and slots");
        }
    }
}

#[test]
#[ignore = "requires prebuilt binary shaders and a Vulkan adapter with matching float controls"]
fn binary_tiles2_cover_capped_broadcasts_and_reuse_transpose_scratch() {
    use clumsy_compute::{
        element::packet::{
            Axes,
            Dividers,
        },
        ops::Add,
    };
    use clumsy_kernels_binary::{
        BinaryArgs,
        accumulate,
        backward,
    };
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_BINARY {}", info.name);
    let (rows, cols) = (35usize, 65usize);
    let len = rows * cols;
    let lhs = floats(&(0..rows).map(|x| x as f32).collect::<Vec<_>>());
    let rhs = floats(&(0..cols).map(|x| x as f32).collect::<Vec<_>>());
    let mut expected = vec![99.; len + 2];
    for i in 0..len {
        expected[1 + i] = (i / cols + i % cols) as f32;
    }
    let packet = BinaryArgs::<f32>::new(at(0), at(0), at_mut(4), len)
        .with_parameter(Add)
        .with_inline(Axes::<5>::inline(&[35, 65], [&[1, 0], &[0, 1]], Dividers::Count));
    let initial = floats(&vec![99.; len + 2]);
    for shader in arithmetic_records(&gpu, &info, "clumsy_add_f32_inline_strided") {
        for groups in [1, 3] {
            assert_eq!(
                gpu.dispatch_packet(&shader, &packet, &[&lhs, &rhs, &initial], 2, groups),
                floats(&expected)
            );
        }
    }

    // Six tiles including partial edges, distributed over two workgroups.
    let pitch = rows + 3;
    let bf16 = |value: f32| BF16::from_f32(value).to_bits().to_le_bytes();
    let mut src = vec![bf16(77.); pitch * cols];
    let mut sums = vec![bf16(1.); len + 3];
    let mut saved = vec![99.; pitch * cols];
    for i in 0..len {
        let offset = i % cols * pitch + i / cols;
        let value = (i % 127) as f32;
        src[offset] = bf16(value);
        saved[offset] = value;
        sums[1 + i] = bf16(1. + value);
        expected[1 + i] = 99. + 2. * value;
    }
    let add = accumulate::transpose::Args::<BF16> {
        source: Global::new(at(0)),
        output: Global::new_mut(at_mut(2)),
        rows: rows as u64,
        cols: cols as u64,
        source_pitch: pitch as u64,
    };
    for shader in arithmetic_records(&gpu, &info, "clumsy_add_assign_bf16_transpose") {
        let result = gpu.dispatch_packet(&shader, &add, &[src.as_flattened(), &bf16(1.).repeat(len + 3)], 1, 2);
        assert_eq!(result, sums.as_flattened());
    }
    let mul = backward::transpose::Args::<f32, f32, f32> {
        seed: Global::new(at(0)),
        saved: Global::new(at(0)),
        output: Global::new_mut(at_mut(4)),
        rows: rows as u64,
        cols: cols as u64,
        seed_pitch: rows as u64,
        saved_pitch: pitch as u64,
        mode: 1,
    };
    for shader in arithmetic_records(&gpu, &info, "clumsy_mul_backward_f32_transpose") {
        let result = gpu.dispatch_packet(
            &shader,
            &mul,
            &[&floats(&vec![2.; len]), &floats(&saved), &initial],
            2,
            2,
        );
        assert_eq!(result, floats(&expected));
    }
}

#[test]
#[ignore = "requires prebuilt ternary shaders and a Vulkan adapter with matching float controls"]
fn ternary_tiles2_transpose_clamp_gradients_with_padded_columns() {
    use clumsy_kernels_ternary::clamp::backward::transpose::Args;
    let (info, gpu) = passthrough();
    let (rows, cols) = (33usize, 37usize);
    let packet = Args::<f32, f32, f32> {
        seed: Global::new(at(0)),
        input: Global::new(at(0)),
        min: Global::new(at(0)),
        max: Global::new(at(0)),
        output: Global::new_mut(at_mut(4)),
        rows: rows as u64,
        cols: cols as u64,
        pitches: [33, 34, 35, 36],
        mode: 0,
        parent: 0,
    };
    let mut x = vec![99.; 34 * cols];
    let mut expected = vec![99.; rows * cols + 2];
    for i in 0..rows * cols {
        x[i % cols * 34 + i / cols] = (i % 5) as f32;
        expected[1 + i] = if (1..=3).contains(&(i % 5)) { 7. } else { 0. };
    }
    let storage = [
        floats(&vec![7.; rows * cols]),
        floats(&x),
        floats(&vec![1.; 35 * cols]),
        floats(&vec![3.; 36 * cols]),
        floats(&vec![99.; rows * cols + 2]),
    ];
    for shader in arithmetic_records(&gpu, &info, "clumsy_clamp_tensor_backward_f32_transpose") {
        let result = gpu.dispatch_packet(&shader, &packet, &storage.each_ref().map(Vec::as_slice), 4, 1);
        assert_eq!(result, floats(&expected));
    }
}

#[test]
#[ignore = "requires prequalified Vulkan subgroups, float controls and prebuilt NN entries"]
fn nn_rows_combine_splits_and_publish_lse_at_byte_zero() {
    use clumsy_kernels_nn::paged::flash::CombineArgs;
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NN {}", info.name);
    for (entry, rows, dim, splits) in [
        ("clumsy_flash_combine_basis_d32_s2", 19, 29, 2),
        ("clumsy_flash_combine_basis_d512_s128", 7, 509, 93),
    ] {
        // The first and last splits carry masses 1 and 3. Row zero is
        // completely masked; its final marker is opposite to the partials'.
        let mut lse = vec![f32::NEG_INFINITY; rows * splits];
        let mut partial = vec![0.; rows * splits * dim];
        let mut expected = vec![99.; rows * dim + 2];
        expected[1..=dim].fill(0.);
        for row in 1..rows {
            let last = (splits - 1) * rows + row;
            lse[row] = 0.;
            lse[last] = 3f32.ln();
            for col in 0..dim {
                let x = (row + col % 7) as f32;
                partial[row * dim + col] = x;
                partial[last * dim + col] = x + 4.;
                expected[1 + row * dim + col] = x + 3.;
            }
        }
        let packet = CombineArgs::<f32> {
            partial: Global::new(at(0)),
            lse: Global::new(at(0)),
            output: Global::new_mut(at_mut(4)),
            final_lse: Global::new_mut(at_mut(0)),
            rows: rows as u32,
            dim: dim as u32,
            splits: splits as u32,
        };
        let storage = [
            floats(&partial),
            floats(&lse),
            floats(&vec![99.; expected.len()]),
            floats(&vec![99.; rows + 1]),
        ];
        let views = storage.each_ref().map(Vec::as_slice);
        let mut final_lse = vec![4f32.ln(); rows + 1];
        final_lse[0] = f32::INFINITY;
        final_lse[rows] = 99.;
        for shader in arithmetic_records(&gpu, &info, entry) {
            assert_eq!(shader.workgroup_x, 128);
            for groups in [1, 3] {
                let result = gpu.dispatch_packet_outputs(&shader, &packet, &views, &[2, 3], groups);
                check_floats(&result[0], &expected, 1..1 + rows * dim, 3e-5);
                check_floats(&result[1], &final_lse, 1..rows, 3e-5);
            }
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan subgroups, float controls and prebuilt NN entries"]
fn nn_rows_append_and_read_nonconsecutive_pages() {
    use clumsy_kernels_nn::paged::{
        AppendArgs,
        AttentionArgs,
    };
    let (info, gpu) = passthrough();
    let append = AppendArgs::<f32> {
        key: Global::new(at(0)),
        value: Global::new(at(0)),
        slots: Global::new(at(0)),
        cache: Global::new_mut(at_mut(0)),
        key_strides: [3, 2, 1],
        value_strides: [1, 2, 2],
        key_offset: 1,
        value_offset: 7,
        len: 4,
        heads: 1,
        dim: 2,
    };
    let cache = floats(&[99., 3., 4., 99., 99., 1., 2., 6., 8., 99., 99., 2., 4., 99.]);
    for shader in arithmetic_records(&gpu, &info, "clumsy_kv_append_f32") {
        let views: &[&[u8]] = &[
            &floats(&[1., 2., 99., 3., 4.]),
            &floats(&[2., 6., 4., 8.]),
            &words(&[2, 0]),
            &floats(&[99.; 14]),
        ];
        assert_eq!(gpu.dispatch_packet(&shader, &append, views, 3, 1), cache);
    }
    let packet = AttentionArgs {
        query: Global::new(at(0)),
        cache: Global::new(at(0)),
        tables: Global::new(at(0)),
        queries: Global::new(at(0)),
        weights: Global::new(at(0)),
        output: Global::new_mut(at_mut(4)),
        query_strides: [4, 2, 1],
        key_offset: 1,
        value_offset: 7,
        len: 6,
        heads: 2,
        kv_heads: 1,
        dim: 2,
        block_size: 1,
        max_len: 3,
        scale: 0.5,
    };
    let views: &[&[u8]] = &[
        &floats(&[2., 0., 0., 2.]),
        &cache,
        &words(&[2, 0]),
        &words(&[0, 1]),
        &floats(&[0.25, 0.75, 0., 0.5, 0.5, 0.]),
        &floats(&[99.; 8]),
    ];
    for shader in arithmetic_records(&gpu, &info, "clumsy_paged_qk_f32") {
        assert_eq!(
            gpu.dispatch_packet(&shader, &packet, views, 5, 2),
            floats(&[99., 1., 3., f32::NEG_INFINITY, 2., 4., f32::NEG_INFINITY, 99.])
        );
    }
    for shader in arithmetic_records(&gpu, &info, "clumsy_paged_av_f32") {
        assert_eq!(
            gpu.dispatch_packet(&shader, &AttentionArgs { len: 4, ..packet }, views, 5, 2),
            floats(&[99., 5., 7., 4., 6., 99., 99., 99.])
        );
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt NN entries"]
fn nn_rows_rotary_preserves_unrotated_bf16_channels() {
    use clumsy_kernels_nn::rotary::Rotary64Args;
    let (info, gpu) = passthrough();
    let packet = Rotary64Args {
        input: Global::new(at(0)),
        cos: Global::new(at(0)),
        sin: Global::new(at(0)),
        output: Global::new_mut(at_mut(0)),
        heads: 2,
    };
    let bf16 = |v: f32| BF16::from_f32(v).to_bits().to_le_bytes();
    let input = (1..=512).map(|i| bf16(i as f32)).collect::<Vec<_>>();
    let mut expected = input.clone();
    for i in 0..32 {
        for base in [0, 256] {
            expected[base + i] = bf16(-((base + 33 + i) as f32));
            expected[base + i + 32] = input[base + i];
        }
    }
    let sin = [bf16(1.); 32];
    for shader in arithmetic_records(&gpu, &info, "clumsy_rotary64_head256_bf16") {
        let views: &[&[u8]] = &[input.as_flattened(), &[0; 64], sin.as_flattened(), &[0; 1024]];
        assert_eq!(
            gpu.dispatch_packet(&shader, &packet, views, 3, 1),
            expected.as_flattened()
        );
    }
}

#[test]
#[ignore = "requires prequalified Vulkan subgroups, float controls and prebuilt NN entries"]
fn nn_attention_prepare_keeps_dot_rows_separate_from_scratch_padding() {
    use clumsy_kernels_nn::paged::flash::prepare::PrepareArgs;
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NN {}", info.name);
    let bf16 = |x: f32| BF16::from_f32(x).to_bits().to_le_bytes();
    for shader in arithmetic_records(&gpu, &info, "clumsy_attention_backward_prepare") {
        assert_eq!(shader.workgroup_x, 32);
        for (rows, dim, wide) in [(129, 31, false), (65, 33, false), (67, 127, false), (5, 65, true)] {
            let n = rows * dim;
            let scratch = if wide { n } else { n + 8193 };
            let packet = PrepareArgs {
                output: Global::new(at(2)),
                grad: Global::new(at(0)),
                delta: Global::new_mut(at_mut(4)),
                dq: Global::new_mut(at_mut(4)),
                rows: rows as u64,
                dim: dim as u32,
                grad_is_f32: wide.into(),
                dq_elements: scratch as u64,
            };
            let mut output = vec![bf16(99.); n + 1];
            let mut delta = vec![99.; rows + 2];
            for (row, values) in output[1..].chunks_exact_mut(dim).enumerate() {
                values.fill(bf16(row as f32));
                delta[1 + row] = row as f32 * dim as f32 * 0.5;
            }
            let grad = if wide {
                floats(&vec![0.5; n])
            } else {
                bf16(0.5).repeat(n)
            };
            let mut dq = vec![99.; scratch + 2];
            let storage = [
                padded(output.as_flattened().to_vec(), 0),
                padded(grad, 0),
                floats(&vec![99.; rows + 2]),
                floats(&dq),
            ];
            dq[1..=scratch].fill(0.);
            let result =
                gpu.dispatch_packet_outputs(&shader, &packet, &storage.each_ref().map(Vec::as_slice), &[2, 3], 1);
            assert_eq!(result[0], floats(&delta));
            assert_eq!(result[1], floats(&dq));
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan subgroups, float controls and prebuilt NN entries"]
fn nn_attention_finalize_rounds_before_grouping_heads() {
    use clumsy_kernels_nn::paged::flash::finalize::FinalizeArgs;
    let (info, gpu) = passthrough();
    for shader in arithmetic_records(&gpu, &info, "clumsy_attention_backward_finalize") {
        for group in [1, 4, 33] {
            let packet = FinalizeArgs {
                source: Global::new(at(0)),
                output: Global::new_mut(at_mut(2)),
                elements: 6,
                dim: 3,
                group,
                scale: 0.5,
                scaled: 1,
            };
            // The low bits in 2.006 disappear before cancellation, not after.
            let mut input = vec![0.; group as usize * 6];
            let mut expected = [[0x55; 2]; 8];
            for row in 0..2 {
                let base = row * group as usize * 3;
                input[base..base + 3].copy_from_slice(&[2.006, 4., 6.]);
                let mut values = [1., 2., 3.];
                if group > 1 {
                    let last = base + (group as usize - 1) * 3;
                    input[last..last + 3].copy_from_slice(&[-2., 6., 2. * row as f32]);
                    values = [0., 5., 3. + row as f32];
                }
                expected[1 + row * 3..4 + row * 3]
                    .copy_from_slice(&values.map(|v| BF16::from_f32(v).to_bits().to_le_bytes()));
            }
            let result = gpu.dispatch_packet(&shader, &packet, &[&floats(&input), &[0x55; 16]], 1, 2);
            assert_eq!(result, expected.as_flattened());
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt NN entries"]
fn nn_attention_turboquant_rotations_use_strided_heads_and_opposite_bases() {
    use clumsy_kernels_nn::paged::turboquant::TransformArgs;
    let (info, gpu) = passthrough();
    let packet = TransformArgs::<BF16, f32> {
        input: Global::new(at(0)),
        rotation: Global::new(at(0)),
        output: Global::new_mut(at_mut(0)),
        strides: [6, 1, 3],
        len: 8,
        heads: 2,
        dim: 2,
    };
    let rotation = floats(&[0., -1., 1., 0.]);
    let bf16 = |x: f32| BF16::from_f32(x).to_bits().to_le_bytes();
    let input = [1., 3., 99., 2., 4., 99., 5., 7., 99., 6., 8., 99.].map(bf16);
    let rotated = floats(&[-2., 1., -4., 3., -6., 5., -8., 7.]);
    for shader in arithmetic_records(&gpu, &info, "clumsy_turboquant_query") {
        let out = gpu.dispatch_packet(&shader, &packet, &[input.as_flattened(), &rotation, &[0; 32]], 2, 1);
        assert_eq!(out, rotated);
    }
    let inverse = TransformArgs::<f32, BF16> {
        input: Global::new(at(0)),
        rotation: Global::new(at(0)),
        output: Global::new_mut(at_mut(0)),
        strides: [4, 2, 1],
        len: 8,
        heads: 2,
        dim: 2,
    };
    for shader in arithmetic_records(&gpu, &info, "clumsy_turboquant_output") {
        let out = gpu.dispatch_packet(&shader, &inverse, &[&rotated, &rotation, &[0; 16]], 2, 1);
        assert_eq!(out, [1., 2., 3., 4., 5., 6., 7., 8.].map(bf16).as_flattened());
    }
}

#[test]
#[ignore = "requires prequalified Vulkan subgroups, float controls, nine bindings and prebuilt optimizer entries"]
fn optimizer_updates_parameters_moments_and_block_status() {
    let (info, gpu) = super::passthrough_with_limits(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 9,
        ..Default::default()
    });
    eprintln!("SPIRV_OPTIM {}", info.name);
    // A first AdamW step with lr=beta1=0.5, beta2=0, epsilon=1, no decay.
    // Origins, length, optional master/gradient flags, then prepared coefficients.
    let run = |entry: &str, inputs: &[Vec<u8>], layout: &[u32], writable: &[u32], expected: &[Vec<u8>]| {
        let mut metadata = vec![0; inputs.len() * 8];
        metadata.extend(words(layout));
        metadata.extend(floats(&[0.5, 0., 1., 1., 1., 1., 0., 1.]));
        for shader in arithmetic_records(&gpu, &info, entry) {
            let bindings = inputs
                .iter()
                .chain([&metadata])
                .enumerate()
                .map(|(i, bytes)| gpu.buffer(i as u32, bytes))
                .collect();
            let result = gpu.submit_outputs(&shader, bindings, writable, 2, entry);
            for ((actual, expected), binding) in result.iter().zip(expected).zip(writable) {
                assert_eq!(actual, expected, "{entry} binding {binding}");
            }
        }
    };
    run(
        "clumsy_adamw_f32",
        &[floats(&[2.; 129]), vec![0; 516], vec![0; 516], floats(&[1.; 129])],
        &[129, 0],
        &[0, 1, 2],
        &[floats(&[1.75; 129]), floats(&[0.5; 129]), floats(&[1.; 129])],
    );

    // Two groups for three blocks. The second has an invalid scale. The
    // third reuses the first group's scratch for a single negative gradient.
    for (entry, shadow) in [("clumsy_adamw_bnb8_f32", false), ("clumsy_adamw_bnb8_bf16", true)] {
        let store = |values: &[f32]| {
            if shadow {
                padded(
                    values
                        .iter()
                        .flat_map(|&x| BF16::from_f32(x).to_bits().to_le_bytes())
                        .collect(),
                    99,
                )
            } else {
                floats(values)
            }
        };
        let mut gradient = [1.; 513];
        gradient[512] = -3.;
        let mut weights = [2.; 513];
        let master = floats(&weights);
        let inputs = [
            store(&weights),
            master.clone(),
            store(&gradient),
            vec![127; 516],
            vec![0; 516],
            floats(&[0., -1., 0.]),
            vec![0; 12],
            vec![99; 4],
        ];
        weights[..256].fill(1.75);
        weights[512] = 2.375;
        let mut first = vec![127; 516];
        first[..256].fill(255);
        first[512] = 0;
        let mut second = vec![0; 516];
        second[..256].fill(255);
        second[512] = 255;
        run(
            entry,
            &inputs,
            &[513, 0, shadow.into(), shadow.into()],
            &[0, 1, 3, 4, 5, 6, 7],
            &[
                store(&weights),
                if shadow { floats(&weights) } else { master },
                first,
                second,
                floats(&[0.5, -1., 1.5]),
                floats(&[1., 0., 9.]),
                vec![0, 1, 0, 99],
            ],
        );
    }
}

#[test]
#[ignore = "requires prequalified Vulkan subgroups, float controls, nine bindings and prebuilt Transformer entries"]
fn transformer_rows_keep_head_order_and_disjoint_recurrence_outputs() {
    let (info, gpu) = super::passthrough_with_limits(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 9,
        ..Default::default()
    });
    eprintln!("SPIRV_TRANSFORMER {}", info.name);
    // The wire packet starts with one U64 byte origin per view. Norm takes
    // two U32 counts after those origins, gated delta a single U64 head count.
    let run = |entry: &str, views: &[&[u8]], counts: [u32; 2], outputs: &[u32], expected: &[&[f32]]| {
        let mut metadata = vec![0; views.len() * 8];
        metadata.extend(words(&counts));
        for shader in arithmetic_records(&gpu, &info, entry) {
            assert_eq!(shader.workgroup_x, 32);
            let buffers = views
                .iter()
                .copied()
                .chain([metadata.as_slice()])
                .enumerate()
                .map(|(i, bytes)| gpu.buffer(i as u32, bytes))
                .collect();
            let result = gpu.submit_outputs(&shader, buffers, outputs, 3, entry);
            for (actual, values) in result.iter().zip(expected) {
                check_floats(actual, values, 0..values.len(), 1e-6);
            }
        }
    };
    let mut input = [[0u8; 2]; 512];
    let mut normalized = [0.; 512];
    let mut gradient = [0.; 512];
    let mut backward = [0.; 512];
    for (row, target) in [0, 2, 1, 3].into_iter().enumerate() {
        let x = (row + 1) as f32;
        let col = 33 * row;
        input[128 * row + col] = BF16::from_f32(x).to_bits().to_le_bytes();
        let inv = (x * x + 1e-6).sqrt().recip();
        normalized[128 * target + col] = x * inv;
        gradient[128 * target + col + 1] = 2.;
        backward[128 * row + col + 1] = 2. * inv;
    }
    run(
        "clumsy_delta_norm128_bf16_f32",
        &[input.as_flattened(), &[0x5a; 2048]],
        [2, 2],
        &[1],
        &[&normalized],
    );
    run(
        "clumsy_delta_norm128_bf16_f32_backward",
        &[input.as_flattened(), &floats(&gradient), &[0x5a; 2048]],
        [2, 2],
        &[2],
        &[&backward],
    );

    let state = vec![2.; 2 * 128 * 128];
    let mut key = [0.; 256];
    let mut query = [0.; 256];
    let value = std::array::from_fn::<_, 256, _>(|i| i as f32);
    let decay = [0.5, 0.25];
    let beta = [0.5, 1.];
    let mut next = state.clone();
    let mut output = [0.; 256];
    for (h, k) in [7, 126].into_iter().enumerate() {
        key[128 * h + k] = 1.;
        query[128 * h + k] = 2.;
        let base = 2. * decay[h];
        let head = &mut next[16384 * h..16384 * (h + 1)];
        head.fill(base);
        for c in 0..128 {
            let i = h * 128 + c;
            head[k * 128 + c] = base + (value[i] - base) * beta[h];
            output[i] = 2. * head[k * 128 + c];
        }
    }
    run(
        "clumsy_gated_delta_step128_f32",
        &[
            &floats(&state),
            &floats(&key),
            &floats(&query),
            &floats(&value),
            &floats(&decay),
            &floats(&beta),
            &vec![0x5a; next.len() * 4],
            &[0x5a; 1024],
        ],
        [2, 0],
        &[6, 7],
        &[&next, &output],
    );
}

fn halves(values: &[BF16]) -> Vec<u8> {
    padded(
        values.iter().flat_map(|value| value.to_bits().to_le_bytes()).collect(),
        0x5a,
    )
}

/// BF16 codes within `slack` of the host's inside `range` and the host's bytes
/// outside it. Returns the largest distance it met.
fn check_halves(actual: &[u8], expected: &[BF16], range: Range<usize>, slack: u16, entry: &str) -> u16 {
    let bytes = halves(expected);
    assert_eq!(actual.len(), bytes.len(), "{entry}");
    assert_eq!(
        &actual[..range.start * 2],
        &bytes[..range.start * 2],
        "{entry}: prefix guard"
    );
    assert_eq!(
        &actual[range.end * 2..],
        &bytes[range.end * 2..],
        "{entry}: suffix guard"
    );
    range
        .map(|index| {
            let code = u16::from_le_bytes(actual[index * 2..index * 2 + 2].try_into().unwrap());
            let host = expected[index].to_bits();
            let distance = code.abs_diff(host);
            assert!(
                distance <= slack,
                "{entry}: element {index}: {code:#06x} versus {host:#06x}"
            );
            distance
        })
        .max()
        .unwrap_or(0)
}

#[test]
#[ignore = "requires the prebuilt Delta QKV WGSL shader and a Vulkan hardware adapter"]
fn wgsl_delta_qkv_keeps_silu_limits_in_each_output() {
    use clumsy_compute::ops::{
        Silu,
        SiluVariant,
    };
    use clumsy_kernels_transformer::delta_qkv::DeltaQkvArgs;

    let gpu = super::gpu();
    let shader = gpu.artifact("clumsy_delta_silu_qkv_bf16");
    let args = DeltaQkvArgs {
        input: Global::new(at(2)),
        query: Global::new_mut(at_mut(2)),
        key: Global::new_mut(at_mut(2)),
        value: Global::new_mut(at_mut(2)),
        tokens: 1,
        key_width: 2,
        width: 5,
        group_width: 2,
        copies: 2,
        silu: Silu::new(SiluVariant::Accurate),
    };
    let guard = BF16::from_bits(0x5a5a);
    let [neg, pos, zero, minus_zero] = [f32::NEG_INFINITY, f32::INFINITY, 0.0, -0.0].map(BF16::from_f32);
    let input = halves(&[guard, neg, pos, zero, neg, neg]);
    let expanded = halves(&[guard; 6]);
    let value = halves(&[guard; 3]);
    let results = gpu.dispatch_packet_outputs(&shader, &args, &[&input, &expanded, &expanded, &value], &[1, 2, 3], 1);
    assert_eq!(results[0], halves(&[guard, minus_zero, pos, minus_zero, pos, guard]));
    assert_eq!(results[1], halves(&[guard, zero, minus_zero, zero, minus_zero, guard]));
    assert_eq!(results[2], halves(&[guard, minus_zero, guard]));
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt Transformer entries"]
fn delta_conv_gates_and_qkv_match_the_host_kernels() {
    use clumsy_compute::ops::{
        Sigmoid,
        Silu,
    };
    use clumsy_kernels_transformer::{
        delta_conv::{
            DeltaConv4Args,
            clumsy_delta_conv4_bf16,
        },
        delta_gates::{
            DeltaGatesArgs,
            clumsy_delta_gates_bf16,
        },
        delta_qkv::{
            DeltaQkvArgs,
            clumsy_delta_silu_qkv_bf16,
        },
    };

    // Every view starts this many elements into its binding, between guards.
    const ORIGIN: usize = 3;
    fn framed<T: Copy>(len: usize, guard: T, value: impl Fn(usize) -> T) -> Vec<T> {
        let mut values = vec![guard; ORIGIN + len + ORIGIN];
        for (i, slot) in values[ORIGIN..ORIGIN + len].iter_mut().enumerate() {
            *slot = value(i);
        }
        values
    }

    let (info, gpu) = passthrough();
    eprintln!("SPIRV_TRANSFORMER {}", info.name);
    let guard = BF16::from_bits(0x5a5a);
    // Exact BF16 values from -8 to 8, ordered so that neighbours differ.
    let half = |i: usize| BF16::from_f32((i * 29 % 129) as f32 * 0.125 - 8.);
    // One workgroup repeats its grid stride over the longer cases; three
    // leave idle workers in every case.
    let group_counts = [1, 3];

    let shaders = arithmetic_records(&gpu, &info, "clumsy_delta_conv4_bf16");
    // A long prompt without and with history, a short fresh prompt that pads
    // to four rows, and one decoded token wider than a workgroup.
    for (tokens, channels, has_past) in [(5usize, 37usize, 0u32), (5, 37, 1), (2, 37, 0), (1, 150, 1)] {
        let input = framed(tokens * channels, guard, half);
        let weight = framed(channels * 4, 9.5f32, |i| (i * 7 % 23) as f32 * 0.0625 - 0.6875);
        let past = framed(channels * 4, guard, |i| half(i + 5));
        let output = vec![guard; ORIGIN + tokens * channels + ORIGIN];
        let next = vec![guard; ORIGIN + channels * 4 + ORIGIN];
        let args = |input: *const BF16, weight: *const f32, past: *const BF16, output: *mut BF16, next: *mut BF16| {
            DeltaConv4Args {
                input: Global::new(input),
                weight: Global::new(weight),
                past: Global::new(past),
                output: Global::new_mut(output),
                next: Global::new_mut(next),
                tokens: tokens as u32,
                channels: channels as u32,
                has_past,
            }
        };
        let (mut host_output, mut host_next) = (output.clone(), next.clone());
        // SAFETY: initialized token-major input, channel-major weights and
        // history, and two disjoint outputs of the contract's extents.
        unsafe {
            clumsy_delta_conv4_bf16(args(
                input.as_ptr().add(ORIGIN),
                weight.as_ptr().add(ORIGIN),
                past.as_ptr().add(ORIGIN),
                host_output.as_mut_ptr().add(ORIGIN),
                host_next.as_mut_ptr().add(ORIGIN),
            ));
        }
        let packet = args(
            at(ORIGIN * 2),
            at(ORIGIN * 4),
            at(ORIGIN * 2),
            at_mut(ORIGIN * 2),
            at_mut(ORIGIN * 2),
        );
        for (record, shader) in shaders.iter().enumerate() {
            assert_eq!(shader.workgroup_x, 128);
            for groups in group_counts {
                let result = gpu.dispatch_packet_outputs(
                    shader,
                    &packet,
                    &[
                        &halves(&input),
                        &floats(&weight),
                        &halves(&past),
                        &halves(&output),
                        &halves(&next),
                    ],
                    &[3, 4],
                    groups,
                );
                let case = format!(
                    "tokens={tokens}, channels={channels}, has_past={has_past}, record={record}, groups={groups}"
                );
                assert_eq!(result[0], halves(&host_output), "convolution output: {case}");
                assert_eq!(result[1], halves(&host_next), "next history: {case}");
            }
        }
    }

    // The gates and the QKV split evaluate the device's exponential, which need
    // not round like the host's. The decay gates on 1e-5 of the host's value,
    // and a few F32 ULPs move a BF16 result by one code at most.
    let shaders = arithmetic_records(&gpu, &info, "clumsy_delta_gates_bf16");
    let (mut decay_ulps, mut update_codes) = (0, 0);
    for (tokens, heads) in [(7usize, 23usize), (1, 150)] {
        let len = tokens * heads;
        // Every eleventh projection takes the linear branch above 20. Its
        // exponential overflows F32, so the other branch would return infinity.
        let a = framed(len, guard, |i| if i % 11 == 10 { BF16::from_f32(96.) } else { half(i) });
        let b = framed(len, guard, |i| half(i + 3));
        let bias = framed(heads, 9.5f32, |i| (i % 5) as f32 * 0.3 - 0.6);
        let rate = framed(heads, 9.5f32, |i| (i % 7) as f32 * 0.25 - 0.75);
        let decay = vec![-77.5f32; ORIGIN + len + ORIGIN];
        let update = vec![guard; ORIGIN + len + ORIGIN];
        let args =
            |a: *const BF16, b: *const BF16, bias: *const f32, rate: *const f32, g: *mut f32, beta: *mut BF16| {
                DeltaGatesArgs {
                    a: Global::new(a),
                    b: Global::new(b),
                    dt_bias: Global::new(bias),
                    rate: Global::new(rate),
                    g: Global::new_mut(g),
                    beta: Global::new_mut(beta),
                    tokens: tokens as u32,
                    heads: heads as u32,
                    sigmoid: Sigmoid::default(),
                }
            };
        let (mut host_decay, mut host_update) = (decay.clone(), update.clone());
        // SAFETY: initialized token-major projections, per-head bias and rate,
        // and two disjoint outputs of the contract's extents.
        unsafe {
            clumsy_delta_gates_bf16(args(
                a.as_ptr().add(ORIGIN),
                b.as_ptr().add(ORIGIN),
                bias.as_ptr().add(ORIGIN),
                rate.as_ptr().add(ORIGIN),
                host_decay.as_mut_ptr().add(ORIGIN),
                host_update.as_mut_ptr().add(ORIGIN),
            ));
        }
        let packet = args(
            at(ORIGIN * 2),
            at(ORIGIN * 2),
            at(ORIGIN * 4),
            at(ORIGIN * 4),
            at_mut(ORIGIN * 4),
            at_mut(ORIGIN * 2),
        );
        for (record, shader) in shaders.iter().enumerate() {
            assert_eq!(shader.workgroup_x, 128);
            for groups in group_counts {
                let result = gpu.dispatch_packet_outputs(
                    shader,
                    &packet,
                    &[
                        &halves(&a),
                        &halves(&b),
                        &floats(&bias),
                        &floats(&rate),
                        &floats(&decay),
                        &halves(&update),
                    ],
                    &[4, 5],
                    groups,
                );
                let case = format!(
                    "{}: tokens={tokens}, heads={heads}, record={record}, groups={groups}",
                    shader.name
                );
                check_floats(&result[0], &host_decay, ORIGIN..ORIGIN + len, 1e-5);
                for (i, host) in host_decay[ORIGIN..ORIGIN + len].iter().enumerate() {
                    let byte = (ORIGIN + i) * 4;
                    let value = f32::from_le_bytes(result[0][byte..byte + 4].try_into().unwrap());
                    assert!(
                        (value - host).abs() <= 1e-5 * host.abs(),
                        "{case}: decay {i}: {value} versus {host}"
                    );
                    decay_ulps = decay_ulps.max(super::ordered_f32(value).abs_diff(super::ordered_f32(*host)));
                }
                update_codes = update_codes.max(check_halves(&result[1], &host_update, ORIGIN..ORIGIN + len, 1, &case));
            }
        }
    }
    eprintln!("SPIRV_DELTA_GATES decay_max_ulp={decay_ulps} update_max_codes={update_codes}");

    let shaders = arithmetic_records(&gpu, &info, "clumsy_delta_silu_qkv_bf16");
    let mut codes = 0;
    // Two copies of three groups beside a narrow V slice, then a single group
    // whose row is wider than a workgroup.
    for (tokens, key_width, group_width, copies, value_width) in
        [(3usize, 24usize, 8usize, 2usize, 17usize), (1, 8, 8, 1, 140)]
    {
        let width = 2 * key_width + value_width;
        let input = framed(tokens * width, guard, half);
        let expanded = vec![guard; ORIGIN + tokens * key_width * copies + ORIGIN];
        let value = vec![guard; ORIGIN + tokens * value_width + ORIGIN];
        let args = |input: *const BF16, query: *mut BF16, key: *mut BF16, value: *mut BF16| DeltaQkvArgs {
            input: Global::new(input),
            query: Global::new_mut(query),
            key: Global::new_mut(key),
            value: Global::new_mut(value),
            tokens: tokens as u32,
            key_width: key_width as u32,
            width: width as u32,
            group_width: group_width as u32,
            copies: copies as u32,
            silu: Silu::default(),
        };
        let (mut host_query, mut host_key, mut host_value) = (expanded.clone(), expanded.clone(), value.clone());
        // SAFETY: initialized packed rows of two key slices and a nonempty V
        // slice, a group width dividing the key width, and three disjoint
        // outputs of the contract's extents.
        unsafe {
            clumsy_delta_silu_qkv_bf16(args(
                input.as_ptr().add(ORIGIN),
                host_query.as_mut_ptr().add(ORIGIN),
                host_key.as_mut_ptr().add(ORIGIN),
                host_value.as_mut_ptr().add(ORIGIN),
            ));
        }
        let packet = args(
            at(ORIGIN * 2),
            at_mut(ORIGIN * 2),
            at_mut(ORIGIN * 2),
            at_mut(ORIGIN * 2),
        );
        for (record, shader) in shaders.iter().enumerate() {
            assert_eq!(shader.workgroup_x, 128);
            for groups in group_counts {
                let result = gpu.dispatch_packet_outputs(
                    shader,
                    &packet,
                    &[&halves(&input), &halves(&expanded), &halves(&expanded), &halves(&value)],
                    &[1, 2, 3],
                    groups,
                );
                let case = format!(
                    "{}: tokens={tokens}, key_width={key_width}, copies={copies}, record={record}, groups={groups}",
                    shader.name
                );
                for (actual, host) in result.iter().zip([&host_query, &host_key, &host_value]) {
                    codes = codes.max(check_halves(actual, host, ORIGIN..host.len() - ORIGIN, 1, &case));
                }
            }
        }
    }
    eprintln!("SPIRV_DELTA_QKV max_codes={codes}");
}

#[test]
#[ignore = "requires prebuilt indexing shaders and Vulkan"]
fn indexing_uses_external_planes_and_preserves_packed_neighbors() {
    // Exercise the wire ABI independently of the host encoder. The four view
    // origins precede the external tag and metadata origin; even a read with
    // no base input keeps the output at binding 3.
    const EXTERNAL: u64 = 1 << 63;
    let (info, gpu) = passthrough();
    let run = |entry: &str, views: &[&[u8]], packet: &[u64], output: u32, expected: &[u8]| {
        let receipt = super::receipt(entry);
        let index = super::requirements(&receipt)
            .iter()
            .position(|[caps, modes]| *caps == serde_json::json!([]) && *modes == serde_json::json!([]))
            .expect("baseline record");
        // SAFETY: no optional capabilities or float controls.
        let shader = unsafe { gpu.record(entry, index) };
        let bytes: Vec<_> = packet.iter().flat_map(|w| w.to_le_bytes()).collect();
        for groups in [1, 3] {
            let buffers = views
                .iter()
                .copied()
                .chain([bytes.as_slice()])
                .enumerate()
                .map(|(binding, data)| gpu.buffer(binding as u32, data))
                .collect();
            assert_eq!(gpu.submit(&shader, buffers, output, groups, entry), expected, "{entry}");
        }
    };
    let wide = |values: &[u64]| values.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
    let ids = wide(&[99, 1, 2, i64::MAX as u64, 0, 1]);
    let input = (0..72).collect::<Vec<u8>>();
    let axes = wide(&[99, 17, 5, 4, 1, 0, 1, 0, 0]);
    let output = [0xa5; 92];
    let mut expected = output;
    for row in 0..17 {
        let start = 1 + 4 * row;
        expected[3 + row * 5..8 + row * 5].copy_from_slice(&[
            input[start + 1],
            input[start + 2],
            0,
            input[start],
            input[start + 1],
        ]);
    }
    let views: &[&[u8]] = &[&input, &ids, &[0; 4], &output, &axes];
    let mut packet = [1, 8, 0, 3, EXTERNAL | 2, 8, 1, 17, 3, 5, 1, 0, 0];
    run("clumsy_gather_i64_u8", views, &packet, 3, &expected);
    packet[5] = 4; // Misaligned axes must reject the whole invocation.
    run("clumsy_gather_i64_u8", views, &packet, 3, &output);

    // Adjacent axis lanes share physical words. Each lane sums repeated IDs
    // in source order, leaving destinations without a contributor at the base.
    let axes = wide(&[65, 11, 5, 1, 0, 1, 11, 1]);
    let source = (1..=326_u16).flat_map(u16::to_le_bytes).collect::<Vec<_>>();
    let base = vec![0x01; 65 * 11 * 2 + 2];
    let output = vec![0xa5; base.len() + 4];
    let mut expected = output.clone();
    for row in 0..65 {
        let first = 5 * row + 1;
        for column in 0..11 {
            let at = 2 * (1 + row * 11 + column);
            let delta = match column {
                0 => first + 3,
                1 => first * 2 + 4,
                2 => first + 1,
                _ => 0,
            };
            expected[at..at + 2].copy_from_slice(&(257 + delta as u16).to_le_bytes());
        }
    }
    run(
        "clumsy_scatter_add_i64_u16",
        &[&source, &ids, &base, &output, &axes],
        &[0, 8, 0, 2, EXTERNAL | 2, 0, 1, 65, 5, 11, 1, 0, 0],
        3,
        &expected,
    );

    let indices = [0, 2, 0, 0, 1, 0, 0, 255, 255, 255, 2, 0, 0, 0, 0, 0];
    let grad = [1.0, 2.0, 16.0, 3.0, 4.0, 0.0].map(|x| BF16::from_f32(x).to_bits().to_le_bytes());
    run(
        "clumsy_index_backward_u24_bf16_f32",
        &[&indices, grad.as_flattened(), &[0; 20], &wide(&[3, 5, 1, 1])],
        &[1, 0, 4, EXTERNAL | 1, 0, 3, 0, 5, 1 << 32],
        2,
        &floats(&[0., 4., 2., 4., 0.]),
    );

    for len in [0, 1025] {
        let mut indices = vec![0u64; 2050];
        indices[2] = i64::MAX as u64;
        indices[1024] = 7;
        indices[2048] = u64::MAX;
        let second = u64::from_ne_bytes([0xa5; 8]);
        let expected = if len == 0 { [0, second] } else { [513, 1025] };
        run(
            "clumsy_validate_indices_i64",
            &[&wide(&indices), &[0xa5; 16], &wide(&[len, 2])],
            &[0, 0, EXTERNAL | 1, 0, len, 7],
            1,
            &wide(&expected),
        );
    }
    eprintln!("SPIRV_INDEXING {} baseline records", info.name);
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt convolution shaders"]
fn spatial_packets_preserve_strides_window_order_and_guards() {
    let (info, gpu) = passthrough();
    // Construct the wire packet independently. Buffer byte origins precede
    // the dimensions and element strides; adjacent U32 fields share a word.
    let run = |entry: &str, views: &[&[u8]], packet: &[u64], output: u32, expected: &[u8]| {
        let bytes = packet.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        for shader in arithmetic_records(&gpu, &info, entry) {
            let buffers = views
                .iter()
                .copied()
                .chain([bytes.as_slice()])
                .enumerate()
                .map(|(binding, data)| gpu.buffer(binding as u32, data))
                .collect();
            assert_eq!(gpu.submit(&shader, buffers, output, 1, entry), expected, "{entry}");
        }
    };

    // Nine contiguous channels per point: a wrapping byte reduction, a
    // channel tail and more outputs than one workgroup has invocations.
    let input = (0..604).map(|i| i as u8).collect::<Vec<_>>();
    let weights = [0, 2, 5, 7, 11, 13, 17, 19, 23, 29, 0, 0];
    let mut expected = [0xa5; 72];
    for (i, values) in input[1..].as_chunks::<9>().0.iter().enumerate() {
        expected[3 + i] = values
            .iter()
            .zip(&weights[1..])
            .map(|(&x, &w)| u32::from(x) * u32::from(w))
            .sum::<u32>() as u8;
    }
    run(
        "clumsy_conv2d_u8",
        &[&input, &weights, &[0xa5; 72]],
        &[
            1, 1, 3, 67, 1, 67, 1, 67, 9, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 603, 1, 603, 9, 9, 1, 1, 1,
        ],
        2,
        &expected,
    );
    run(
        "clumsy_max_pool2d_u8",
        // Value-only pooling leaves the final winner binding untouched.
        &[&input, &[0xa5; 8], &[0xa5; 4]],
        &[251, 1, 3, 1, 3, 1, 1, 9, 1, 3, 15, 15, 15, 1, 0],
        1,
        &[0xa5, 255, 255, 9, 0xa5, 0xa5, 0xa5, 0xa5],
    );

    let source = floats(&[99., 1., 2., 3.]);
    let weights = floats(&[2., -1.]);
    let grad = floats(&[3., 5.]);
    let mut backward = [
        4, 0, 0, 4, 3, 1, 1, 1, 1, 1, 3, 1, 2, 1, 2, 1, 1, 1, 1, 0, 0, 3, 3, 0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 0,
    ];
    for (entry, expected) in [
        ("clumsy_conv_input_backward_f32", &[99., 6., 7., -5., 99.][..]),
        ("clumsy_conv_weight_backward_f32", &[99., 13., 21., 99.][..]),
    ] {
        backward[4] = (expected.len() - 2) as u64;
        run(
            entry,
            &[&source, &weights, &grad, &floats(&vec![99.; expected.len()])],
            &backward,
            3,
            &floats(expected),
        );
    }
    // Last NaN wins; the second window has two NaNs, the fourth a finite tie.
    run(
        "clumsy_max_pool2d_backward_f32",
        &[
            &floats(&[1., f32::NAN, f32::NAN, 4., 4.]),
            &floats(&[1., 2., 4., 8.]),
            &floats(&[99.; 7]),
        ],
        &[0, 0, 4, 5, 1, 5, 1, 4, 1, 1, 2, 1, 1, 5, 5, 5, 1, 4, 4, 4, 1],
        2,
        &floats(&[99., 0., 1., 6., 8., 0., 99.]),
    );
    run(
        "clumsy_col2im_f32",
        &[&floats(&[1., 2., 3., 4.]), &floats(&[99.; 5])],
        &[0, 4, 3, 1, 1, 3, 1, 2, 1, 2, 1, 1, 1, 1, 0, 0, 4, 2, 1, 0],
        1,
        &floats(&[99., 1., 5., 4., 99.]),
    );

    let offsets = [0u64, 2, 2, 3].map(u64::to_le_bytes);
    let indices = [0u64, 2, 1].map(u64::to_le_bytes);
    run(
        "clumsy_resize_bicubic_axis_f32",
        &[
            &source,
            &floats(&[99.; 5]),
            offsets.as_flattened(),
            indices.as_flattened(),
            &floats(&[0.25, 0.75, 1.]),
        ],
        &[4, 4, 0, 0, 0, 3, 1, 1, 1, 3, 3, 3, 3, 1, 3],
        1,
        &floats(&[99., 2.5, 0., 2., 99.]),
    );
    let scales = u64::from(1f32.to_bits()) | (u64::from(0.5f32.to_bits()) << 32);
    run(
        "clumsy_upsample_bilinear2d_f32",
        &[&floats(&[0., 4., 8., 12.]), &floats(&[99.; 10])],
        &[
            0,
            4,
            8,
            1,
            2,
            1,
            4,
            2,
            4,
            2,
            2,
            1,
            0,
            scales,
            1f64.to_bits(),
            0.5f64.to_bits(),
            1,
        ],
        1,
        &floats(&[99., 0., 1., 3., 4., 8., 9., 11., 12., 99.]),
    );
    run(
        "clumsy_bilinear2d_backward_f32",
        &[&floats(&[1., 2., 3., 4.]), &floats(&[99.; 4])],
        &[0, 4, 2, 1, 2, 1, 4, 1, 4, 4, 4, 1, 0],
        1,
        &floats(&[99., 3.25, 6.75, 99.]),
    );
    // A full identity copies the strided input, including signed zero.
    let identity = floats(&[-0., 99., f32::INFINITY, 99.]);
    let out = floats(&[99.; 4]);
    let expected = floats(&[99., -0., f32::INFINITY, 99.]);
    let ones = u64::from(1f32.to_bits()) * 0x1_0000_0001;
    run(
        "clumsy_upsample_bilinear2d_f32",
        &[&identity, &out],
        &[
            0,
            4,
            2,
            1,
            2,
            1,
            2,
            1,
            4,
            4,
            4,
            2,
            0,
            ones,
            1f64.to_bits(),
            1f64.to_bits(),
            1,
        ],
        1,
        &expected,
    );
    run(
        "clumsy_bilinear2d_backward_f32",
        &[&identity, &out],
        &[0, 4, 2, 1, 2, 1, 2, 1, 4, 4, 4, 2, 0],
        1,
        &expected,
    );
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
#[ignore = "requires prequalified Vulkan float controls and prebuilt reduction entries"]
fn reduction_grid_extrema_keep_first_index_and_scratch_fields() {
    use clumsy_kernels_reduce::arguments::ExtremeArgs;
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_REDUCE_GRID {}", info.name);
    // Misaligned rows exercise head and tail repair. Two NaNs outrank
    // finite values, and ties must use the first logical position.
    let mut source = vec![0u16; 1 + 3 * 259];
    for (row, first, second, peak) in [(0, 0, 256, 7.), (1, 37, 258, f32::NAN), (2, 257, 258, 9.)] {
        for col in [first, second] {
            source[1 + row * 259 + col] = BF16::from_f32(peak).to_bits();
        }
    }
    let input = source.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let axes = [259u64, 3, 1, 259, 1, 1].map(u64::to_le_bytes);
    let packet = ExtremeArgs::<BF16> {
        source: Global::new(at(2)),
        output: Global::new_mut(at_mut(4)),
        partials: Global::new_mut(at_mut(8)),
        axes: Global::new(at(0)),
        len: 3,
        reduced_len: 259,
        rank: 2,
        reduced_rank: 1,
        workgroup_size_x: 64,
        workgroup_size_y: 2,
        groups: 3,
        parts: 3,
        reduce_x: 1,
        reduce_y: 1,
        input_vec: 1,
        output_vec: 1,
        final_pass: 0,
        reserved: 0,
    };
    let initial = words(&[99; 5]);
    let expected = words(&[99, 0, 37, 257, 99]);
    let scratch = [0xa5; 8 + 9 * 16 + 8];
    for shader in arithmetic_records(&gpu, &info, "clumsy_extreme_argmax_strict_v1_bf16") {
        assert_eq!(shader.workgroup_x, 512);
        let outputs = gpu.dispatch_packet_outputs(
            &shader,
            &packet,
            &[&input, &initial, &scratch, axes.as_flattened()],
            &[1, 2],
            2,
        );
        assert_eq!(outputs[0], initial);
        let slots = &outputs[1];
        for (i, &byte) in slots.iter().enumerate() {
            if !(8..8 + 9 * 16).contains(&i) || (2..8).contains(&((i - 8) % 16)) {
                assert_eq!(byte, 0xa5, "guard/padding at {i}");
            }
        }
        let final_pass = ExtremeArgs {
            final_pass: 1,
            ..packet
        };
        let result = gpu.dispatch_packet_outputs(
            &shader,
            &final_pass,
            &[&input, &initial, slots, axes.as_flattened()],
            &[1, 2],
            1,
        );
        assert_eq!(result[0], expected);
        assert_eq!(&result[1], slots);
    }
    let simple = ExtremeArgs {
        parts: 1,
        workgroup_size_y: 1,
        reduce_y: 0,
        ..packet
    };
    for shader in arithmetic_records(&gpu, &info, "clumsy_extreme_argmax_simple_strict_bf16") {
        assert_eq!(shader.workgroup_x, 1024);
        assert_eq!(
            gpu.dispatch_packet(
                &shader,
                &simple,
                &[&input, &initial, &scratch, axes.as_flattened()],
                1,
                1
            ),
            expected
        );
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt reduction entries"]
fn reduction_grid_extrema_vectorize_retained_axes() {
    use clumsy_kernels_reduce::arguments::ExtremeArgs;
    let (info, gpu) = passthrough();
    let packet = ExtremeArgs::<f32> {
        source: Global::new(at(0)),
        output: Global::new_mut(at_mut(4)),
        partials: Global::new_mut(at_mut(0)),
        axes: Global::new(at(0)),
        len: 36,
        reduced_len: 79,
        rank: 2,
        reduced_rank: 1,
        workgroup_size_x: 8,
        workgroup_size_y: 8,
        groups: 2,
        parts: 1,
        reduce_x: 0,
        reduce_y: 1,
        input_vec: 0,
        output_vec: 4,
        final_pass: 0,
        reserved: 0,
    };
    let mut input = vec![0.; 79 * 36];
    let mut expected = [99; 38];
    for col in 0..36 {
        let peak = 78 - 2 * col;
        input[peak * 36 + col] = if col % 2 == 0 { 1. } else { f32::NAN };
        expected[col + 1] = peak as u32;
    }
    let axes = [79u64, 36, 36, 1, 1, 1].map(u64::to_le_bytes);
    for shader in arithmetic_records(&gpu, &info, "clumsy_extreme_argmax_strict_v4_f32") {
        assert_eq!(shader.workgroup_x, 128);
        let buffers: &[&[u8]] = &[&floats(&input), &words(&[99; 38]), &[0xa5; 16], axes.as_flattened()];
        for groups in [1, 3] {
            let result = gpu.dispatch_packet_outputs(&shader, &packet, buffers, &[1, 2], groups);
            assert_eq!(result[0], words(&expected));
            assert_eq!(result[1], [0xa5; 16]);
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt reduction entries"]
fn reduction_grid_columns_cover_short_tiles_and_partial_subgroups() {
    use clumsy_kernels_reduce::arguments::ColumnSumArgs;
    let (info, gpu) = passthrough();
    for shader in arithmetic_records(&gpu, &info, "clumsy_sum_columns_f32") {
        assert_eq!(shader.workgroup_x, 512);
        for (batches, columns, rows, reduce_x, parts) in
            [(2, 517, 128, false, 1), (1, 19, 131, true, 1), (1, 129, 128, false, 2)]
        {
            let packet = ColumnSumArgs::<f32> {
                source: Global::new(at(4)),
                output: Global::new_mut(at_mut(4)),
                columns,
                rows,
                column_stride: if reduce_x { rows } else { 1 },
                row_stride: if reduce_x { 1 } else { columns },
                batches,
                batch_stride: rows * columns,
                parts,
                height: 16,
                output_vec: 1,
                reduce_x: u32::from(reduce_x),
                final_pass: 0,
                reserved: [0; 4],
            };
            let input = (0..=batches * rows * columns)
                .map(|i| (i % 23) as f32)
                .collect::<Vec<_>>();
            let mut expected = vec![-99.; (batches * columns) as usize + 2];
            let output = floats(&expected);
            for b in 0..batches {
                for x in 0..columns {
                    let base = 1 + b * packet.batch_stride + x * packet.column_stride;
                    expected[1 + (b * columns + x) as usize] =
                        (0..rows).map(|y| input[(base + y * packet.row_stride) as usize]).sum();
                }
            }
            let mut source = floats(&input);
            if parts > 1 {
                let scratch = floats(&[-99.; 5 * 2 * 32 + 2]);
                source = gpu.dispatch_packet(&shader, &packet, &[&source, &scratch], 1, 1);
                assert_eq!(&source[..4], &scratch[..4]);
                assert_eq!(&source[source.len() - 4..], &scratch[scratch.len() - 4..]);
            }
            let last = ColumnSumArgs {
                final_pass: u32::from(parts > 1),
                ..packet
            };
            check_floats(
                &gpu.dispatch_packet(&shader, &last, &[&source, &output], 1, 1),
                &expected,
                1..expected.len() - 1,
                0.,
            );
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt reduction entries"]
fn reduction_grid_columns_finish_at_the_shader_index_limit() {
    use clumsy_kernels_reduce::arguments::ColumnSumArgs;
    let (info, gpu) = passthrough();
    // Split the broadcast so each lane has a short loop and each partial
    // is an exact F32 count. Only the last partition lacks its final row.
    let parts = 1 << 14;
    let packet = ColumnSumArgs::<f32> {
        source: Global::new(at(0)),
        output: Global::new_mut(at_mut(0)),
        columns: 1,
        rows: u64::from(u32::MAX),
        column_stride: 1,
        row_stride: 0,
        batches: 1,
        batch_stride: 0,
        parts,
        height: 16,
        output_vec: 1,
        reduce_x: 0,
        final_pass: 0,
        reserved: [0; 4],
    };
    let scratch = vec![0xff; parts as usize * 32 * 4];
    for shader in arithmetic_records(&gpu, &info, "clumsy_sum_columns_f32") {
        let output = gpu.dispatch_packet(&shader, &packet, &[&1f32.to_le_bytes(), &scratch], 1, parts);
        assert_eq!(output.len(), scratch.len());
        for (part, slots) in output.as_chunks::<{ 32 * 4 }>().0.iter().enumerate() {
            let rows = (1u64 << 32) / u64::from(parts) - u64::from(part + 1 == parts as usize);
            assert_eq!(&slots[..4], &(rows as f32).to_le_bytes(), "partition {part}");
            assert_eq!(&slots[4..], &[0; 31 * 4]);
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt reduction entries"]
fn reduction_grid_bf16_gradients_share_the_column_schedule() {
    use clumsy_kernels_reduce::{
        arguments::ColumnOutput,
        backward::bf16::{
            rows::SoftmaxArgs,
            weight_sum,
        },
    };
    let (info, gpu) = passthrough();
    let bf16 = |v: f32| BF16::from_f32(v).to_bits().to_le_bytes();
    let softmax = SoftmaxArgs {
        values: Global::new(at(0)),
        grad: Global::new(at(0)),
        output: Global::new_mut(at_mut(2)),
        rows: 9,
        cols: 131,
    };
    let mut values = vec![bf16(0.); 9 * 131];
    let mut seeds = values.clone();
    let mut expected = vec![bf16(0.); values.len() + 3];
    expected[0] = bf16(73.);
    expected[values.len() + 1..].fill(bf16(73.));
    for row in 0..9 {
        let start = row * 131;
        values[start] = bf16(0.5);
        values[start + 130] = bf16(0.5);
        let seed = 4. * (row + 1) as f32;
        seeds[start] = bf16(seed);
        expected[1 + start] = bf16(seed / 4.);
        expected[1 + start + 130] = bf16(-seed / 4.);
    }
    let input = padded(values.as_flattened().to_vec(), 0);
    let grad = padded(seeds.as_flattened().to_vec(), 0);
    let initial = vec![bf16(73.); expected.len()];
    for shader in arithmetic_records(&gpu, &info, "clumsy_softmax_backward_bf16") {
        assert_eq!(shader.workgroup_x, 128);
        let actual = gpu.dispatch_packet(&shader, &softmax, &[&input, &grad, initial.as_flattened()], 2, 1);
        assert_eq!(actual, expected.as_flattened());
    }
    let weight = weight_sum::Args::<f32> {
        source: Global::new(at(0)),
        grad: Global::new(at(0)),
        stats: Global::new(at(0)),
        partials: Global::new(at(4)),
        output: Global::new_mut(at_mut(4)),
        schedule: ColumnOutput {
            columns: 132,
            rows: 131,
            parts: 3,
            height: 4,
            output_vec: 4,
            final_pass: 0,
        },
    };
    let source = vec![bf16(2.); 131 * 132];
    let grad = floats(&(0..131 * 132).map(|i| (i % 132) as f32).collect::<Vec<_>>());
    let stats = floats(&[0., 0.5].repeat(131));
    let scratch = floats(&[-99.; 2 * 3 * 128 + 2]);
    let mut expected = [-99.; 134];
    let output = floats(&expected);
    for x in 0..132 {
        expected[x + 1] = x as f32 * 131.;
    }
    for shader in arithmetic_records(&gpu, &info, "clumsy_rmsnorm_weight_sum_f32") {
        assert_eq!(shader.workgroup_x, 512);
        let slots = gpu.dispatch_packet(
            &shader,
            &weight,
            &[source.as_flattened(), &grad, &stats, &[0; 8], &scratch],
            4,
            2,
        );
        assert_eq!(&slots[..4], &scratch[..4]);
        assert_eq!(&slots[slots.len() - 4..], &scratch[scratch.len() - 4..]);
        let final_pass = weight_sum::Args {
            schedule: ColumnOutput {
                final_pass: 1,
                ..weight.schedule
            },
            ..weight
        };
        let actual = gpu.dispatch_packet(
            &shader,
            &final_pass,
            &[source.as_flattened(), &grad, &stats, &slots, &output],
            4,
            1,
        );
        assert_eq!(actual, floats(&expected));
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt reduction entries"]
fn reduction_rows_use_strided_axes_and_reset_empty_outputs() {
    use clumsy_kernels_reduce::{
        arguments::ReduceArgs,
        cross_entropy::ClassArgs,
    };
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_REDUCE {}", info.name);
    // Keep the middle physical dimension. The two reduced coordinates
    // traverse a non-contiguous row longer than one logical subgroup.
    let input = floats(&(0..361).map(|i| i as f32).collect::<Vec<_>>());
    let output = floats(&[-99.; 7]);
    for shader in arithmetic_records(&gpu, &info, "clumsy_sum_to_f32") {
        assert_eq!(shader.workgroup_x, 32);
        for size in [0, 8] {
            let packet = ReduceArgs::<f32> {
                source: Global::new(at(4)),
                output: Global::new_mut(at_mut(4)),
                len: 5,
                reduced_len: 9 * size,
                axes: Global::new(at(8)),
                rank: 3,
                kept_rank: 1,
            };
            let axes = [99, 5u64, 9, size, 8, 40, 1].map(u64::to_le_bytes);
            let mut expected = [-99.; 7];
            for row in 0..5 {
                expected[row + 1] =
                    (0..9 * size).fold(0., |sum, i| sum + (1 + 40 * (i / 8) + 8 * row as u64 + i % 8) as f32);
            }
            for groups in [1, 7] {
                assert_eq!(
                    gpu.dispatch_packet(&shader, &packet, &[&input, &output, axes.as_flattened()], 1, groups),
                    floats(&expected)
                );
            }
        }
    }
    let labels = [0, 255, 255, 255, 1, 0, 0, 3, 0, 0, 0, 0];
    for shader in integer_records(&gpu, "clumsy_class_validate_u24") {
        for (rows, status) in [(0, 0u64), (3, 3)] {
            let packet = ClassArgs::<clumsy_compute::U24> {
                labels: Global::new(at(1)),
                output: Global::new_mut(at_mut(8)),
                rows,
                cols: 3,
            };
            let mut expected = [0x5a; 24];
            expected[8..16].copy_from_slice(&status.to_le_bytes());
            assert_eq!(
                gpu.dispatch_packet(&shader, &packet, &[&labels, &[0x5a; 24]], 1, 3),
                expected
            );
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt reduction entries"]
fn reduction_cross_entropy_keeps_masked_rows_and_unused_views_in_place() {
    use clumsy_kernels_reduce::cross_entropy::CrossEntropyArgs;
    let (info, gpu) = passthrough();
    // Beyond both wide-row thresholds, with an ignored middle row.
    let cols = 16_385;
    let input = vec![0u8; 3 * cols * 4];
    let labels = [0, u16::MAX, cols as u16 - 1, 0].map(u16::to_le_bytes);
    let seed = floats(&[2., 3., 4.]);
    let packet = CrossEntropyArgs::<f32, u16> {
        logits: Global::new(at(0)),
        labels: Global::new(at(0)),
        grad: Global::new(at(0)),
        output: Global::new_mut(at_mut(4)),
        rows: 3,
        cols: cols as u64,
    };
    for backward in [false, true] {
        let (entry, len) = if backward {
            ("clumsy_cross_entropy_backward_u16_f32", 3 * cols)
        } else {
            ("clumsy_cross_entropy_u16_f32", 3)
        };
        let mut expected = vec![73.; len + 2];
        let initial = floats(&expected);
        if backward {
            expected[1..=cols].fill(2. / cols as f32);
            expected[1] -= 2.;
            expected[cols + 1..=2 * cols].fill(0.);
            expected[2 * cols + 1..=len].fill(4. / cols as f32);
            expected[len] -= 4.;
        } else {
            let loss = (cols as f32).ln();
            expected[1..=3].copy_from_slice(&[loss, 0., loss]);
        }
        for shader in arithmetic_records(&gpu, &info, entry) {
            let actual = gpu.dispatch_packet(
                &shader,
                &packet,
                &[&input, labels.as_flattened(), &seed, &initial],
                3,
                1,
            );
            check_floats(&actual, &expected, 1..len + 1, 1e-6);
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt reduction entries"]
fn reduction_softmax_and_scan_reuse_worker_storage() {
    use clumsy_kernels_reduce::arguments::{
        RowArgs,
        ScanArgs,
    };
    let (info, gpu) = passthrough();
    for (entry, cols, width) in [
        ("clumsy_softmax_subgroup_7_f32", 113, 128),
        ("clumsy_softmax_reg_3_f32", 2065, 1024),
        ("clumsy_softmax_f32", 5237, 1024),
        ("clumsy_reverse_cumsum_rows_f32", 1029, 512),
    ] {
        let rows = 11;
        let len = rows * cols;
        let scan = entry == "clumsy_reverse_cumsum_rows_f32";
        let mut source = vec![73.; len + 3];
        let initial = floats(&source);
        for (i, value) in source[1..=len].iter_mut().enumerate() {
            *value = if scan || i < cols {
                (i / cols + 1) as f32
            } else {
                ((i * 17 % 97) as f64 / 6. - 8.) as f32
            };
        }
        let packet = RowArgs::<f32> {
            source: Global::new(at(4)),
            output: Global::new_mut(at_mut(8)),
            rows: rows as u64,
            cols: cols as u64,
        };
        for shader in arithmetic_records(&gpu, &info, entry) {
            assert_eq!(shader.workgroup_x, width);
            let actual = gpu.dispatch_packet(&shader, &packet, &[&floats(&source), &initial], 1, 1);
            assert_eq!(actual.len(), initial.len());
            assert_eq!(actual[..8], initial[..8]);
            assert_eq!(actual[(len + 2) * 4..], initial[(len + 2) * 4..]);
            let output = actual[8..(len + 2) * 4].as_chunks::<4>().0;
            for (row, data) in output.chunks_exact(cols).enumerate() {
                let values = &source[1 + row * cols..1 + (row + 1) * cols];
                if scan {
                    for (col, bytes) in data.iter().enumerate() {
                        assert_eq!(f32::from_le_bytes(*bytes), (cols - col) as f32 * values[col]);
                    }
                    continue;
                }
                // Use the reduction owner's F64 reference and F32 softmax tolerance.
                let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum = values.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>();
                for (col, bytes) in data.iter().enumerate() {
                    let value = f32::from_le_bytes(*bytes) as f64;
                    let expected = (values[col] as f64 - max).exp() / sum;
                    assert!(
                        (value - expected).abs() <= 1e-7 + 1e-5 * expected.abs(),
                        "{entry} [{row},{col}]: {value} versus {expected}"
                    );
                }
            }
        }
    }
    let packet = ScanArgs {
        source: Global::new(at(0)),
        output: Global::new_mut(at_mut(0)),
        partials: Global::new_mut(at_mut(4)),
        cols: 4101,
        part_cols: 2048,
        parts: 3,
        reserved: 0,
    };
    let input = floats(&vec![1.; 4101]);
    let initial = vec![0x5a; input.len()];
    let mut totals = floats(&[-1.; 5]);
    for shader in arithmetic_records(&gpu, &info, "clumsy_cumsum_part_totals_f32") {
        totals = gpu.dispatch_packet(&shader, &packet, &[&input, &initial, &floats(&[-1.; 5])], 2, 1);
        assert_eq!(totals, floats(&[-1., 2048., 2048., 5., -1.]));
    }
    for shader in arithmetic_records(&gpu, &info, "clumsy_cumsum_parts_f32") {
        let result = gpu.dispatch_packet_outputs(&shader, &packet, &[&input, &initial, &totals], &[1, 2], 1);
        assert_eq!(result[1], totals);
        assert_eq!(result[0], floats(&(1..=4101).map(|x| x as f32).collect::<Vec<_>>()));
    }
}

#[test]
#[ignore = "requires prequalified Vulkan Float64, SZN64, RTE64, ordered subgroups and software integers"]
fn reduction_softmax_keeps_dynamically_indexed_double_values() {
    use clumsy_kernels_reduce::arguments::RowArgs;
    let (info, gpu) = passthrough();
    let entry = "clumsy_softmax_subgroup_8_f64";
    assert_eq!(
        super::requirements(&super::receipt(entry)),
        [[
            serde_json::json!([10, 61, 65, 4466, 4467]),
            serde_json::json!([[4461, 64], [4462, 64]])
        ]]
    );
    assert!(
        gpu.device
            .features()
            .contains(wgpu::Features::SHADER_F64 | wgpu::Features::SUBGROUP)
    );
    assert!(info.subgroup_min_size.is_multiple_of(32));
    // SAFETY: the adapter has the required features, and the caller qualifies
    // float controls and subgroup ordering for the declared record.
    let shader = unsafe { gpu.record(entry, 0) };
    let values = (0..247).map(|n| ((n % 17) as f64 - 8.) / 13.).collect::<Vec<_>>();
    let input = values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let packet = RowArgs::<f64> {
        source: Global::new(at(0)),
        output: Global::new_mut(at_mut(0)),
        rows: 1,
        cols: values.len() as u64,
    };
    let actual = gpu.dispatch_packet(&shader, &packet, &[&input, &vec![0x5a; input.len()]], 1, 1);
    let sum: f64 = values.iter().map(|v| v.exp()).sum();
    for (bytes, v) in actual.as_chunks::<8>().0.iter().zip(values) {
        let expected = v.exp() / sum;
        let value = f64::from_le_bytes(*bytes);
        assert!((value - expected).abs() < 1e-14, "{value} versus {expected}");
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt reduction entries"]
fn reduction_gradients_preserve_separate_f32_rounding() {
    use clumsy_kernels_reduce::backward::bf16::{
        self,
        softmax_output,
    };

    let (info, gpu) = passthrough();
    // The rounded product cancels exactly. Contracting it into the subtraction
    // instead gives -2^-31, observable even after a BF16 store.
    let p = 129.0f32 / 256.;
    let dot = 1. + f32::EPSILON;
    let term = p + f32::EPSILON / 2.;
    assert_ne!((-p).mul_add(dot, term), 0.);
    let packet = softmax_output::Args {
        values: Global::new(at(0)),
        terms: Global::new(at(0)),
        dot: Global::new(at(0)),
        output: Global::new_mut(at_mut(4)),
        rows: 1,
        cols: 1,
    };
    let initial = floats(&[73.; 3]);
    let expected = floats(&[73., 0., 73.]);
    for shader in arithmetic_records(&gpu, &info, "clumsy_softmax_backward_bf16_f32_output") {
        let inputs: &[&[u8]] = &[&floats(&[p]), &floats(&[term]), &floats(&[dot]), &initial];
        assert_eq!(gpu.dispatch_packet(&shader, &packet, inputs, 3, 1), expected);
    }

    // x = w = 1 and inverse = dot. The projection makes the variance
    // contribution round to -term, cancelling the rounded seed * inverse.
    let packet = bf16::Args::<f32> {
        source: Global::new(at(0)),
        weight: Global::new(at(0)),
        grad: Global::new(at(0)),
        stats: Global::new(at(0)),
        projection: Global::new(at(0)),
        output: Global::new_mut(at_mut(4)),
        rows: 1,
        cols: 1,
    };
    let one = words(&[BF16::from_f32(1.).to_bits() as u32]);
    for shader in arithmetic_records(&gpu, &info, "clumsy_rmsnorm_input_f32_f32") {
        let inputs: &[&[u8]] = &[
            &one,
            &one,
            &floats(&[p]),
            &floats(&[0., dot]),
            &floats(&[p - f32::EPSILON]),
            &initial,
        ];
        assert_eq!(gpu.dispatch_packet(&shader, &packet, inputs, 5, 1), expected);
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt reduction entries"]
fn reduction_rms_stats_feed_disjoint_weight_gradients() {
    use clumsy_kernels_reduce::backward::{
        NormGradArgs,
        NormStatsArgs,
    };
    let (info, gpu) = passthrough();
    let (rows, cols) = (3, 35);
    let input = floats(&vec![2.; rows * cols]);
    let seeds = floats(&vec![3.; rows * cols]);
    let mut stats = vec![0x5a; 8 * rows];
    for shader in arithmetic_records(&gpu, &info, "clumsy_rmsnorm_stats_f32") {
        let packet = NormStatsArgs::<f32> {
            source: Global::new(at(0)),
            output: Global::new_mut(at_mut(0)),
            rows: rows as u64,
            cols: cols as u64,
            eps: 0.,
        };
        stats = gpu.dispatch_packet(&shader, &packet, &[&input, &vec![0x5a; 8 * rows]], 1, 1);
        assert_eq!(stats, floats(&[0., 0.5].repeat(rows)));
    }
    for shader in arithmetic_records(&gpu, &info, "clumsy_norm_weight_backward_f32") {
        let packet = NormGradArgs::<f32> {
            source: Global::new(at(0)),
            weight: Global::new(at(0)),
            grad: Global::new(at(0)),
            stats: Global::new(at(0)),
            output: Global::new_mut(at_mut(0)),
            rows: rows as u64,
            cols: cols as u64,
        };
        let output = vec![0x5a; cols * 4];
        let views: &[&[u8]] = &[&input, &[0; 4], &seeds, &stats, &output];
        assert_eq!(
            gpu.dispatch_packet(&shader, &packet, views, 4, 3),
            floats(&vec![9.; cols])
        );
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
#[ignore = "requires prebuilt NN tiles and a Vulkan adapter with 48 KiB workgroup storage, matching subgroups and float controls"]
fn nn_mma_reuses_panels_and_masks_the_m_tail() {
    let (info, gpu) = super::passthrough_with_limits(wgpu::Limits {
        max_compute_workgroup_storage_size: 48 * 1024,
        ..Default::default()
    });
    eprintln!("SPIRV_NN_TILES {}", info.name);
    let (m, n, k) = (65, 128, 128);
    let encode = |values: &[f32]| {
        let mut bytes = vec![0x5a; 16];
        bytes.extend(values.iter().flat_map(|&v| BF16::from_f32(v).to_bits().to_le_bytes()));
        bytes.resize(bytes.len() + 16, 0x5a);
        padded(bytes, 0x5a)
    };
    let lhs: Vec<_> = (0..m * k).map(|i| (i % 11) as f32 - 5.).collect();
    let rhs: Vec<_> = (0..n * k).map(|i| (i % 7) as f32 - 3.).collect();
    for bt in [false, true] {
        let mut expected = Vec::new();
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0.;
                for x in 0..k {
                    sum += lhs[row * k + x] * rhs[if bt { col * k + x } else { x * n + col }];
                }
                expected.push(sum);
            }
        }
        let expected = encode(&expected);
        for entry in [
            "clumsy_matmul_mma_bf16_f32_compact_m_tail",
            "clumsy_matmul_mma_bf16_f32_wide_s1_m_tail",
            "clumsy_matmul_mma_bf16_f32_wide_m_tail",
        ] {
            for shader in arithmetic_records(&gpu, &info, entry) {
                assert_eq!(shader.workgroup_x, 128);
                let result = gpu.dispatch_packet(
                    &shader,
                    &matrix_packet::<BF16>(m, n, k, 1, bt),
                    &[&encode(&lhs), &encode(&rhs), &vec![0x5a; expected.len()], &[0; 16]],
                    2,
                    1,
                );
                assert_eq!(result, expected, "{entry}, transposed={bt}");
            }
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan subgroups, float controls and prebuilt NN entries"]
fn nn_matrix_fp8_uses_original_grid_and_external_batch_strides() {
    use clumsy_compute::encoding::{
        Fp8BlockLayout,
        Fp8Grid,
    };
    use clumsy_kernels_nn::quantized::QuantizedMatmulArgs;
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NN_MATRIX {}", info.name);
    // Skip one physical weight row. Row32 scales vary across both complete
    // K panels and the one-element tail. Both batches read the same grid.
    let (n, k) = (33, 65);
    let grid = Fp8BlockLayout::new(n + 1, k, Fp8Grid::Row32).unwrap();
    let mut weights = grid.header().unwrap().to_vec();
    weights.resize(32 + (n + 1) * k, 0x38); // E4M3FN 1
    weights.resize(grid.scale_offset().unwrap(), 0);
    for i in 0..=n {
        weights.extend(floats(&[1., 2., (i + 1) as f32]));
    }
    grid.validate_bytes(&weights).unwrap();
    for (suffix, m) in [("mmvq", 1), ("mmq", 17)] {
        let entry = format!("clumsy_matmul_f32_block_scaled_f8e4m3fn_f32_{suffix}");
        let args = QuantizedMatmulArgs::new(matrix_packet::<f32>(m, n, k, 2, true), at(0), k);
        let mut input = vec![99.; 4];
        input.extend((0..2 * m * k).map(|i| (i / k + 1) as f32));
        let axes = [99, 2, (m * k) as u64, 0].map(u64::to_le_bytes);
        let mut expected = vec![99.; 8 + 2 * m * n];
        let initial = floats(&expected);
        for i in 0..2 * m * n {
            expected[4 + i] = (i / n + 1) as f32 * (98 + i % n) as f32;
        }
        let views: &[&[u8]] = &[&floats(&input), &weights, &initial, axes.as_flattened()];
        for shader in arithmetic_records(&gpu, &info, &entry) {
            for groups in [1, 9] {
                let result = gpu.dispatch_packet(&shader, &args, views, 2, groups);
                check_floats(&result, &expected, 4..4 + 2 * m * n, 0.);
            }
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan subgroups, float controls and prebuilt NN entries"]
fn nn_matrix_split_k_preserves_planes_and_reduces_in_a_second_launch() {
    use clumsy_kernels_nn::matmul::splitk::{
        SplitKArgs,
        SplitKReduceArgs,
    };
    let (info, gpu) = passthrough();
    let args = SplitKArgs {
        lhs: Global::new(at(0)),
        rhs: Global::new(at(0)),
        partial: Global::new_mut(at_mut(0)),
        m: 64,
        n: 128,
        k: 64,
        partitions: 2,
    };
    let lhs = floats(&vec![1.; 64 * 64]);
    let mut rhs = vec![2.; 64 * 128];
    rhs[32 * 128..].fill(-1.);
    let mut expected = vec![64.; 2 * 64 * 128];
    expected[64 * 128..].fill(-32.);
    let mut planes = Vec::new();
    for shader in arithmetic_records(&gpu, &info, "clumsy_gemm_alu_splitk_64x128_f32") {
        let views: &[&[u8]] = &[&lhs, &floats(&rhs), &vec![0x5a; expected.len() * 4]];
        planes = gpu.dispatch_packet(&shader, &args, views, 2, 1);
        check_floats(&planes, &expected, 0..expected.len(), 0.);
    }
    let reduce = SplitKReduceArgs {
        partial: Global::new(at(0)),
        output: Global::new_mut(at_mut(0)),
        m: 64,
        n: 128,
        partitions: 2,
    };
    for shader in arithmetic_records(&gpu, &info, "clumsy_gemm_alu_splitk_reduce_f32") {
        let output = gpu.dispatch_packet(&shader, &reduce, &[&planes, &vec![0x5a; 4 * 64 * 128]], 1, 3);
        check_floats(&output, &vec![32.; 64 * 128], 0..64 * 128, 0.);
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt NN entries"]
fn nn_matrix_triangular_reuses_bands_and_crosses_the_local_limit() {
    use clumsy_kernels_nn::triangular::SolveLowerUnitArgs;
    let (info, gpu) = passthrough();
    for shader in arithmetic_records(&gpu, &info, "clumsy_solve_lower_unit_f32") {
        for (rows, cols) in [(17, 11), (256, 9), (257, 3)] {
            let args = SolveLowerUnitArgs {
                a: Global::new(at(0)),
                b: Global::new(at(0)),
                output: Global::new_mut(at_mut(4)),
                batches: 2,
                rows: rows as u64,
                cols: cols as u64,
            };
            let mut a = vec![0.; 2 * rows * rows];
            let mut b = vec![0.; 2 * rows * cols];
            let mut expected = vec![99.; b.len() + 2];
            for r in 0..2 * rows {
                let row = r % rows;
                a[r * rows + row] = 77.; // ignored unit diagonal
                if row > 0 {
                    a[r * rows + row - 1] = -1.;
                }
                for c in 0..cols {
                    let value = (1 + r / rows + c) as f32;
                    b[r * cols + c] = value;
                    expected[1 + r * cols + c] = (row + 1) as f32 * value;
                }
            }
            let views: &[&[u8]] = &[&floats(&a), &floats(&b), &floats(&vec![99.; expected.len()])];
            let output = gpu.dispatch_packet(&shader, &args, views, 2, 1);
            check_floats(&output, &expected, 1..1 + b.len(), 0.);
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt NN entries"]
fn nn_matrix_empty_k_copies_bf16_bias_bits() {
    use clumsy_kernels_nn::matmul::bias::MatmulBiasArgs;
    let (info, gpu) = passthrough();
    let args = MatmulBiasArgs {
        product: matrix_packet(2, 2, 0, 1, false),
        bias: Global::new(at(0)),
        bias_stride: 2,
    };
    let bias = words(&[0x5555_8000, 0x5555_7fc3]);
    let mut expected = vec![0x5a; 28];
    let initial = expected.clone();
    expected[16..24].copy_from_slice(&words(&[0x7fc3_8000; 2]));
    for shader in arithmetic_records(&gpu, &info, "clumsy_matmul_bias_bf16") {
        let views: &[&[u8]] = &[&[0; 16], &[0; 16], &initial, &[0; 8], &bias];
        assert_eq!(gpu.dispatch_packet(&shader, &args, views, 2, 1), expected);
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
