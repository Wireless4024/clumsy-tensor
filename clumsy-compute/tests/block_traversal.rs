use clumsy_compute::{
    BF16,
    Contiguous,
    DType,
    F8E4M3FN,
    F16,
    KernelStatus,
    RawTensor,
    Simd128,
    encoding::{
        BlockScaledF8E4M3FN,
        Decoded,
        Fp8BlockHeader,
        Fp8BlockLayout,
        Fp8Grid,
        Fp8Header,
        Q8_0,
        QuantizedFormat,
        ScaledF8E4M3FN,
        empty,
        encode_grid,
        traversal,
    },
    memory::Global,
};

fn check_grid_fixture<X: clumsy_compute::memory::MemoryValue + clumsy_compute::CastImpl<f32>>(
    source: &[X],
    layout: Fp8BlockLayout,
    expected_codes: &[u8],
    expected_scales: &[f32],
    error: u32,
) {
    let header = Fp8BlockHeader {
        rows: layout.rows,
        columns: layout.columns,
        row_group: layout.grid.groups().0,
        column_group: layout.grid.groups().1,
        scale_offset: layout.scale_offset().unwrap() as u64,
        reserved: [0; 2],
    };
    let groups = layout.scale_count().unwrap();
    assert_eq!(expected_scales.len(), groups);
    assert_eq!(source.len(), expected_codes.len());
    let mut codes = vec![BlockScaledF8E4M3FN(F8E4M3FN::from_bits(0xa5)); source.len() + 2];
    let mut scales = vec![-123.5f32; groups + 2];
    let mut status = 8u32;
    // The header describes the source and guarded, disjoint output interiors.
    unsafe {
        encode_grid(
            &Global::from(source),
            &Global::new(&raw const header),
            &Global::new_mut(codes[1..].as_mut_ptr()),
            &Global::new_mut(scales[1..].as_mut_ptr()),
            &Global::new_mut(&raw mut status),
            groups,
        );
    }
    assert_eq!(status, 8 | error, "{layout:?}");
    assert_eq!(codes[0].0.to_bits(), 0xa5);
    assert_eq!(codes.last().unwrap().0.to_bits(), 0xa5);
    assert_eq!(scales[0], -123.5);
    assert_eq!(*scales.last().unwrap(), -123.5);
    let actual: Vec<_> = codes[1..codes.len() - 1].iter().map(|code| code.0.to_bits()).collect();
    assert_eq!(actual, expected_codes, "{layout:?}");
    let actual: Vec<_> = scales[1..scales.len() - 1]
        .iter()
        .map(|scale| scale.to_bits())
        .collect();
    let expected: Vec<_> = expected_scales.iter().map(|scale| scale.to_bits()).collect();
    assert_eq!(actual, expected, "{layout:?}");
}

#[test]
fn fp8_grid_physical_cells_and_partial_edges_preserve_all_source_types() {
    let rows = 129;
    let columns = 133;
    // Exact E4M3FN values. Every physical cell begins with its peak, and each
    // cell's power-of-two scale differs from its neighbors.
    let values = [448f32, -448., 224., -224., 1., -1., 0., -0.];
    let codes = [0x7e, 0xfe, 0x76, 0xf6, 0x38, 0xb8, 0, 0x80];
    for grid in [Fp8Grid::Cell128, Fp8Grid::Row128, Fp8Grid::FullRow] {
        let layout = Fp8BlockLayout::new(rows, columns, grid).unwrap();
        let cell_rows = if grid == Fp8Grid::Cell128 { 128 } else { 1 };
        let cell_columns = if grid == Fp8Grid::FullRow { columns } else { 128 };
        let grid_columns = columns.div_ceil(cell_columns);
        let scales: Vec<_> = (0..layout.scale_count().unwrap())
            .map(|cell| 2f32.powi((cell % 5) as i32 - 2))
            .collect();
        let mut source = Vec::with_capacity(rows * columns);
        let mut expected = Vec::with_capacity(rows * columns);
        for row in 0..rows {
            for column in 0..columns {
                let cell = row / cell_rows * grid_columns + column / cell_columns;
                let item = ((row % cell_rows) * cell_columns + column % cell_columns) % values.len();
                source.push(values[item] * scales[cell]);
                expected.push(codes[item]);
            }
        }
        check_grid_fixture(&source, layout, &expected, &scales, 0);
        let f16: Vec<_> = source.iter().copied().map(F16::from_f32).collect();
        check_grid_fixture(&f16, layout, &expected, &scales, 0);
        let bf16: Vec<_> = source.iter().copied().map(BF16::from_f32).collect();
        check_grid_fixture(&bf16, layout, &expected, &scales, 0);
    }
}

#[test]
fn fp8_grid_shares_the_last_peak_across_full_and_partial_cell_payloads() {
    let layout = Fp8BlockLayout::new(255, 128, Fp8Grid::Cell128).unwrap();
    let mut source = vec![2f32; 255 * 128];
    let mut codes = vec![0x38; 255 * 128];
    // The last position sets the scale even for the first subgroup's bytes.
    source[128 * 128 - 1] = -896.;
    codes[128 * 128 - 1] = 0xfe;
    source[255 * 128 - 1] = 448.;
    codes[128 * 128..].fill(0x40);
    codes[255 * 128 - 1] = 0x7e;
    check_grid_fixture(&source, layout, &codes, &[2., 1.], 0);

    // A nonfinite value in a middle stripe invalidates every stripe of just
    // that cell, even though the last stripe still has a large finite peak.
    source[64 * 128] = f32::NAN;
    codes[..128 * 128].fill(0);
    check_grid_fixture(&source, layout, &codes, &[f32::INFINITY, 1.], 1);
}

#[test]
fn fp8_full_rows_keep_half_truncation_ties_and_signed_zeros() {
    let source = [448f32, 1.0624, 1.0625, 1.0626, -1.0624, -1.0625, -1.0626, 0., -0.];
    let expected = [0x7e, 0x38, 0x38, 0x38, 0xb8, 0xb8, 0xb8, 0, 0x80];
    let layout = Fp8BlockLayout::new(1, source.len(), Fp8Grid::FullRow).unwrap();
    check_grid_fixture(&source, layout, &expected, &[1.], 0);
    assert_eq!(F8E4M3FN::from_f32_saturating(source[3]).to_bits(), 0x39);
    for grid in [Fp8Grid::Cell128, Fp8Grid::Row128, Fp8Grid::FullRow] {
        let layout = Fp8BlockLayout::new(1, 4, grid).unwrap();
        let scale = if grid == Fp8Grid::FullRow { 0. } else { 1. };
        check_grid_fixture(&[0f32, -0., 0., -0.], layout, &[0, 0x80, 0, 0x80], &[scale], 0);
        check_grid_fixture(&[f32::NAN, 1., -1., 0.], layout, &[0; 4], &[f32::INFINITY], 1);
    }
}

#[test]
fn fp8_grid_empty_and_import_only_requests_preserve_outputs() {
    use clumsy_compute::encoding::codec::{
        DecodeArgs,
        decode,
    };

    let mut status = 8u32;
    // Empty work must return before even reading the header.
    unsafe {
        encode_grid::<f32>(
            &Global::new(core::ptr::null()),
            &Global::new(core::ptr::null()),
            &Global::new_mut(core::ptr::null_mut()),
            &Global::new_mut(core::ptr::null_mut()),
            &Global::new_mut(&raw mut status),
            0,
        );
    }
    assert_eq!(status, 8);
    // An empty decode has no physical block to prepare, even without backing
    // for a header or output. All three output types share that contract.
    unsafe {
        decode(&DecodeArgs::<f32, BlockScaledF8E4M3FN>::new(
            core::ptr::null(),
            core::ptr::null_mut(),
            0,
            0,
        ));
        decode(&DecodeArgs::<F16, BlockScaledF8E4M3FN>::new(
            core::ptr::null(),
            core::ptr::null_mut(),
            0,
            0,
        ));
        decode(&DecodeArgs::<BF16, BlockScaledF8E4M3FN>::new(
            core::ptr::null(),
            core::ptr::null_mut(),
            0,
            0,
        ));
    }
    for grid in [Fp8Grid::Cell128, Fp8Grid::Row128, Fp8Grid::Row32, Fp8Grid::FullRow] {
        for (rows, columns) in [(0, 37), (2, 0)] {
            let layout = Fp8BlockLayout::new(rows, columns, grid).unwrap();
            let format = QuantizedFormat::BlockScaledF8E4M3FN(layout);
            assert_eq!(format.validate_bytes(&layout.header().unwrap()), Ok(0));
        }
    }
    let layout = Fp8BlockLayout::new(1, 4, Fp8Grid::Row32).unwrap();
    check_grid_fixture(&[f32::NAN; 4], layout, &[0xa5; 4], &[-123.5], 4);
}

#[test]
fn status_bits_keep_family_error_precedence() {
    use clumsy_compute::encoding::BlockError;
    for (bits, expected) in [
        (0, None),
        (1, Some(BlockError::NonFinite)),
        (2, Some(BlockError::Scale)),
        (3, Some(BlockError::NonFinite)),
        (4, Some(BlockError::EncoderStatus(4))),
        (6, Some(BlockError::Scale)),
        (7, Some(BlockError::NonFinite)),
        (8, Some(BlockError::EncoderStatus(8))),
    ] {
        assert_eq!(traversal::status_error(KernelStatus::from_raw(bits)), expected);
    }
}

#[test]
fn transcode_status_preserves_bits_and_scale_before_value_precedence() {
    use clumsy_compute::{
        F8E5M2,
        encoding::{
            E5M2Source,
            e5m2_to_e4,
        },
    };
    for (source_scale, scale, value, error) in [
        (1.0, 1.0, 1.0, 0),
        (1.0, 1.0, f32::NAN, 1),
        (0.0, 1.0, 1.0, 2),
        (1.0, 0.0, 1.0, 2),
        (0.0, 0.0, f32::NAN, 2),
    ] {
        let payload = [F8E5M2::from_f32(value)];
        let header = Fp8Header {
            scale,
            reserved: [0; 12],
        };
        let source = E5M2Source {
            payload: Global::from(&payload),
            scale: Global::new(&source_scale),
            axes: Global::new(core::ptr::null()),
            len: 1,
            origin: 0,
            rank: 0,
        };
        let mut output = [ScaledF8E4M3FN::default()];
        let mut status = 4u32;
        // One initialized payload/header and disjoint output/status word.
        unsafe {
            e5m2_to_e4(
                source,
                &Global::new(&header),
                &Global::from(&mut output[..]),
                &Global::new_mut(&raw mut status),
            );
        }
        assert_eq!(status, 4 | error);
        assert_eq!(
            output[0].0.to_bits(),
            if error == 0 {
                F8E4M3FN::from_f32_saturating(1.0).to_bits()
            } else {
                0
            }
        );
    }
}

#[test]
fn the_same_traversal_handles_dense_packets_and_quantized_blocks() {
    let input = [1f32, 2., 3., 4., 5., 6., 7., 8.];
    let mut blocks = [Simd128::<f32>::splat(0.); 2];
    let mut status = 0u32;
    unsafe {
        traversal::encode_blocks::<Simd128<f32>, f32>(
            &Global::from(&input[..]),
            &empty(),
            &Global::from(&mut blocks[..]),
            2,
            &Global::new_mut(&raw mut status),
        );
    }
    assert_eq!(traversal::status_error(KernelStatus::from_raw(status)), None);
    let mut output = [0f32; 8];
    unsafe {
        traversal::decode_blocks::<Simd128<f32>, f32>(
            &Global::from(&blocks[..]),
            &empty(),
            &Global::from(&mut output[..]),
            2,
        );
    }
    assert_eq!(output, input);
    assert_eq!(traversal::encoded_bytes::<Simd128<f32>, f32>(8).unwrap(), 32);
    assert_eq!(traversal::encoded_bytes::<Q8_0, f32>(96).unwrap(), 102);
    assert!(traversal::encoded_bytes::<Q8_0, f32>(31).is_err());
    assert!(traversal::encoded_bytes::<Q8_0, f32>(usize::MAX / 32 * 32).is_err());
}
#[test]
fn decoded_reader_and_raw_tensor_tile_share_physical_blocks() {
    let block = Q8_0 {
        scale: F16::from_f32(1.125),
        codes: [127; 32],
    };
    let view = Decoded::<Q8_0, f32, _, _>::new(Global::new(&raw const block), empty());
    let bf = view.as_type::<BF16>();
    assert_eq!(unsafe { view.read(0) }, 142.875);
    assert_eq!(unsafe { bf.read(0) }.to_f32(), 143.);
    let mut tile = [F16::ZERO; 32];
    unsafe {
        view.as_type::<F16>()
            .block_into(0, &Global::from(&mut tile[..]), |x| x + F16::from_f32(0.5));
    }
    let raw = RawTensor::new(Global::from(&tile[..]), Contiguous::new(32));
    assert_eq!(unsafe { raw.read(31) }, F16::from_f32(143.375));
    assert_eq!(block.scale, F16::from_f32(1.125));
}

#[test]
fn encoder_status_preserves_numeric_error_priority_and_other_bits() {
    use clumsy_compute::encoding::BlockError;
    let decode = |bits| traversal::status_error(KernelStatus::from_raw(bits));
    assert_eq!(decode(7), Some(BlockError::NonFinite));
    assert_eq!(decode(6), Some(BlockError::Scale));
    for bits in [4, 0x80, 0x84] {
        assert_eq!(decode(bits), Some(BlockError::EncoderStatus(bits)));
    }
}

#[test]
fn catalog_reports_encoders_and_sizes_without_fabricated_layouts() {
    use clumsy_compute::encoding::{
        BlockError,
        Q4_K,
        QuantizedBlock,
    };

    for descriptor in QuantizedFormat::ALL {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            assert!(descriptor.supports_decode(dtype));
        }
        for dtype in [DType::F64, DType::I8] {
            assert!(!descriptor.supports_decode(dtype));
        }
        if let Some(format) = descriptor.fixed_format() {
            assert_eq!(descriptor.is_ggml(), format.is_ggml());
            assert_eq!(
                descriptor.supports_decode(DType::BF16),
                format.supports_decode(DType::BF16)
            );
        }
    }

    let encoders = || QuantizedFormat::ALL.iter().filter(|f| f.supports_encode());
    let q4 = QuantizedFormat::Q4_K;
    let desc = encoders().find(|d| d.fixed_format() == Some(q4)).unwrap();
    assert_eq!(desc.name, q4.name());
    assert!(!encoders().any(|d| d.fixed_format() == Some(QuantizedFormat::Q2_K)));
    let pointwise = &[2, 256, 1, 1];
    let bytes = 2 * size_of::<Q4_K>();
    assert_eq!(Q4_K::bytes_for_shape(pointwise), Ok(bytes));
    assert_eq!(desc.bytes_for_shape(pointwise), Ok(bytes));
    assert_eq!(q4.bytes_for_shape(pointwise), Ok(bytes));
    assert!(matches!(
        q4.bytes_for_shape(&[2, 128]),
        Err(BlockError::RowLength {
            row: 128,
            block: 256,
            ..
        })
    ));
    assert_eq!(q4.bytes_for_shape(&[0, 128]), Ok(0));
    assert_eq!(q4.bytes_for_shape(&[usize::MAX, 256]), Err(BlockError::Overflow));

    for grid in [Fp8Grid::Cell128, Fp8Grid::Row128, Fp8Grid::FullRow, Fp8Grid::Row32] {
        let desc = QuantizedFormat::ALL
            .iter()
            .find(|d| d.grid_policy() == Some(grid))
            .unwrap();
        assert_eq!(desc.supports_encode(), grid != Fp8Grid::Row32);
        assert_eq!(desc.fixed_format(), None);
        let layout = Fp8BlockLayout::new(2, 129, grid).unwrap();
        let bound = QuantizedFormat::BlockScaledF8E4M3FN(layout).descriptor();
        assert!(!desc.is_ggml());
        assert_eq!(desc.supports_decode(DType::BF16), bound.supports_decode(DType::BF16));
        assert_eq!(desc.bytes_for_shape(&[2, 129]), layout.byte_len());
        assert_eq!(bound.bytes_for_shape(&[258]), layout.byte_len());
        assert_eq!(bound.bytes_for_shape(&[1, 129]), Err(BlockError::Length));
    }
}

#[test]
fn typed_block_dispatch_separates_decoding_from_direct_encoding() {
    use clumsy_compute::encoding::{
        Encode,
        QuantizedBlock,
    };
    macro_rules! select {
        ($family:ident, $b:ty) => {
            Some(size_of::<$b>())
        };
    }
    fn source_encoder<B: QuantizedBlock + Encode<f32>>() -> Option<QuantizedFormat> {
        Some(B::FORMAT)
    }
    macro_rules! encoder {
        ($family:ident, $b:ty) => {
            source_encoder::<$b>()
        };
    }
    let decode = |format| clumsy_compute::with_quantized_block!(format, decode, select, None);
    let encode = |format| clumsy_compute::with_quantized_block!(format, direct_encode, encoder, None);
    let grid = QuantizedFormat::BlockScaledF8E4M3FN(Fp8BlockLayout::new(2, 32, Fp8Grid::FullRow).unwrap());
    assert!(grid.supports_encode());
    assert_eq!(decode(grid), Some(size_of::<BlockScaledF8E4M3FN>()));
    assert_eq!(encode(grid), None);
    assert_eq!(decode(QuantizedFormat::Q2_K), Some(QuantizedFormat::Q2_K.block_bytes()));
    assert_eq!(encode(QuantizedFormat::Q2_K), None);
    assert_eq!(encode(QuantizedFormat::Q8_0), Some(QuantizedFormat::Q8_0));
}

#[test]
fn tensor_scaled_fp8_formats_support_encoding() {
    for format in [QuantizedFormat::ScaledF8E4M3FN, QuantizedFormat::ScaledF8E5M2] {
        assert!(!format.is_ggml(), "{format:?}");
        assert!(format.supports_encode(), "{format:?}");
    }
}

#[test]
fn indexed_format_keeps_block_geometry_and_validates_the_whole_grid() {
    use clumsy_compute::encoding::BlockError;

    let layout = Fp8BlockLayout::new(2, 3, Fp8Grid::Cell128).unwrap();
    let format = QuantizedFormat::BlockScaledF8E4M3FN(layout);
    assert_eq!(format.name(), "fp8.e4m3fn.block-f32.v1");
    assert_eq!(
        (format.block_values(), format.block_bytes(), format.block_alignment()),
        (1, 1, 1)
    );
    assert_eq!((format.header_bytes(), format.header_alignment()), (32, 16));
    // Six codes, ten padding bytes and one scale follow the 32-byte header.
    assert_eq!(format.bytes_for_shape(&[6]), Ok(52));
    assert_eq!(format.values_for_bytes(52), Ok(6));
    assert_eq!(format.values_for_bytes(38), Err(BlockError::Length));
    let mut bytes = [0u8; 52];
    bytes[..32].copy_from_slice(&layout.header().unwrap());
    bytes[48..].copy_from_slice(&1f32.to_le_bytes());
    assert_eq!(format.validate_header_bytes(&bytes[..32]), Ok(()));
    assert_eq!(format.validate_bytes(&bytes), Ok(6));
    assert_eq!(format.validate_fragment(32, &[1; 6]), Ok(())); // codes
    assert_eq!(format.validate_fragment(38, &[1; 6]), Err(BlockError::NonZeroPadding));
    assert_eq!(format.validate_fragment(38, &bytes[38..]), Ok(())); // padding through the final scale
    assert_eq!(
        format.validate_fragment(49, &bytes[49..]),
        Err(BlockError::PayloadAlignment)
    );
    assert_eq!(format.validate_fragment(48, &bytes[48..50]), Err(BlockError::Length));
    assert_eq!(layout.validate_header(&bytes[..31]), Err(BlockError::HeaderSize));
    bytes[38] = 1;
    assert_eq!(format.validate_bytes(&bytes), Err(BlockError::NonZeroPadding));
    bytes[38] = 0;
    bytes[4] ^= 1;
    assert_eq!(
        format.validate_header_bytes(&bytes[..32]),
        Err(BlockError::HeaderMismatch)
    );
    assert_eq!(
        format.validate_fragment(4, &bytes[4..5]),
        Err(BlockError::HeaderMismatch)
    );
}

#[cfg(feature = "serde")]
#[test]
fn grid_policies_preserve_the_archive_descriptor_and_native_header() {
    use serde_json::json;
    for (grid, row, column, scales) in [
        (Fp8Grid::Cell128, 128u32, 128u32, 2),
        (Fp8Grid::Row128, 1, 128, 6),
        (Fp8Grid::Row32, 1, 32, 15),
        (Fp8Grid::FullRow, 1, 0, 3),
    ] {
        let layout = Fp8BlockLayout::new(3, 129, grid).unwrap();
        assert_eq!(layout.scale_count(), Ok(scales));
        let mut header = [0; 32];
        for (field, value) in header[..16]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip([3u32, 129, row, column])
        {
            field.copy_from_slice(&value.to_le_bytes());
        }
        header[16..24].copy_from_slice(&432u64.to_le_bytes()); // align(32 + 3*129, 16)
        assert_eq!(layout.header().unwrap(), header);
        let format = QuantizedFormat::BlockScaledF8E4M3FN(layout);
        let mut wire = json!({"fp8.e4m3fn.block-f32.v1": {"rows":3, "columns":129, "row_group":row}});
        if column != 128 {
            wire[format.name()]["column_group"] = column.into();
        }
        assert_eq!(serde_json::to_value(format).unwrap(), wire);
        assert_eq!(serde_json::from_value::<QuantizedFormat>(wire.clone()).unwrap(), format);
        wire[format.name()]["column_group"] = column.into();
        assert_eq!(serde_json::from_value::<QuantizedFormat>(wire).unwrap(), format);
    }
    for (row, col) in [(0, 128), (128, 32), (128, 0), (1, 64)] {
        let invalid = json!({"rows":3, "columns":129, "row_group":row, "column_group":col});
        assert!(serde_json::from_value::<Fp8BlockLayout>(invalid).is_err());
    }
}

#[test]
fn per_tensor_fp8_reports_a_bad_scale_before_a_nonfinite_sample() {
    for (scale, error) in [(0., 2), (f32::NAN, 2), (1., 1)] {
        let header = Fp8Header {
            scale,
            reserved: [0; 12],
        };
        let mut output = [ScaledF8E4M3FN::default()];
        let mut status = 4u32;
        // One initialized sample and header, with disjoint payload and status.
        unsafe {
            traversal::encode_blocks::<ScaledF8E4M3FN, f32>(
                &Global::from(&[f32::NAN]),
                &Global::new(&header),
                &Global::from(&mut output[..]),
                1,
                &Global::new_mut(&raw mut status),
            );
        }
        assert_eq!(status, 4 | error);
    }
}

#[test]
fn per_tensor_fp8_uses_the_header_scale_for_each_payload() {
    let header = Fp8Header {
        scale: 0.3,
        reserved: [0; 12],
    };
    let codes = [1., -2.].map(|x| ScaledF8E4M3FN(F8E4M3FN::from_f32(x)));
    let view = Decoded::<_, f32, _, _>::new(Global::from(&codes), Global::new(&raw const header));
    for (i, expected) in [0.3, -0.6].into_iter().enumerate() {
        assert_eq!(unsafe { view.read(i) }, expected);
        assert_eq!(unsafe { view.as_type::<BF16>().read(i) }, BF16::from_f32(expected));
    }
}

#[test]
fn indexed_fp8_uses_original_row_and_column_for_each_one_value_block() {
    #[repr(C)]
    struct Grid {
        header: Fp8BlockHeader,
        codes: [BlockScaledF8E4M3FN; 96],
        scales: [f32; 4],
    }
    // The same 96 codes have either a partial or a complete scale cell at each row end.
    for (rows, columns, expected) in [
        (2, 48, [1., -2., 2., -4., 4., 8., -16.]),
        (3, 32, [1., -2., 2., -4., 2., 4., -8.]),
    ] {
        let grid = Grid {
            header: Fp8BlockHeader {
                rows,
                columns,
                row_group: 1,
                column_group: 32,
                scale_offset: core::mem::offset_of!(Grid, scales) as u64,
                reserved: [0; 2],
            },
            codes: core::array::from_fn(|i| BlockScaledF8E4M3FN(F8E4M3FN::from_f32(if i % 2 == 0 { 1. } else { -2. }))),
            scales: [1., 2., 4., 8.],
        };
        let params = Global::new((&raw const grid).cast::<Fp8BlockHeader>());
        let view = Decoded::<_, f32, _, _>::new(Global::from(&grid.codes), params);
        for (block, expected) in [0, 31, 32, 47, 48, 80, 95].into_iter().zip(expected) {
            assert_eq!(unsafe { view.read(block) }, expected);
            let mut tile = [f32::NAN];
            unsafe { view.block_into(block, &Global::from(&mut tile), |x| x) };
            assert_eq!(tile, [expected]);
        }
    }
}

/// The registry reports an encoder for exactly the cell geometries the grid
/// encoder accepts.
#[test]
fn fp8_grid_encode_capability_matches_the_encoder() {
    for (layout, encodes) in [
        (Fp8BlockLayout::new(2, 32, Fp8Grid::Cell128).unwrap(), true),
        (Fp8BlockLayout::new(2, 32, Fp8Grid::Row128).unwrap(), true),
        (Fp8BlockLayout::new(2, 32, Fp8Grid::FullRow).unwrap(), true),
        (Fp8BlockLayout::new(2, 32, Fp8Grid::Row32).unwrap(), false),
    ] {
        assert_eq!(layout.grid.supports_encode(), encodes, "{layout:?}");
        assert_eq!(
            QuantizedFormat::BlockScaledF8E4M3FN(layout).supports_encode(),
            encodes,
            "{layout:?}"
        );
        let header = Fp8BlockHeader {
            rows: layout.rows,
            columns: layout.columns,
            row_group: layout.grid.groups().0,
            column_group: layout.grid.groups().1,
            scale_offset: layout.scale_offset().unwrap() as u64,
            reserved: [0; 2],
        };
        let source = [1f32; 64];
        let mut codes = [BlockScaledF8E4M3FN(F8E4M3FN::from_bits(0)); 64];
        let mut scales = [0f32; 2];
        let mut status = 0u32;
        let groups = layout.scale_count().unwrap();
        assert!(groups <= scales.len());
        unsafe {
            encode_grid(
                &Global::from(&source),
                &Global::new(&raw const header),
                &Global::from(&mut codes),
                &Global::from(&mut scales),
                &Global::new_mut(&raw mut status),
                groups,
            );
        }
        assert_eq!(status == 0, encodes, "{layout:?} status {status}");
    }
}

/// A 128x128 weight cell keeps reciprocal-then-multiply while that multiplier
/// is finite and divides by `peak / 448` where it is not. Only a peak whose
/// scale is zero is refused.
#[test]
fn fp8_weight_cells_encode_peaks_below_the_multiplier_range() {
    let layout = Fp8BlockLayout::new(2, 32, Fp8Grid::Cell128).unwrap();
    let header = Fp8BlockHeader {
        rows: layout.rows,
        columns: layout.columns,
        row_group: layout.grid.groups().0,
        column_group: layout.grid.groups().1,
        scale_offset: layout.scale_offset().unwrap() as u64,
        reserved: [0; 2],
    };
    assert_eq!(layout.scale_count().unwrap(), 1);
    let encode = |peak: f32| {
        let source: [f32; 64] = core::array::from_fn(|i| match i % 4 {
            0 => peak,
            1 => -peak / 2.,
            2 => peak / 8.,
            _ => 0.,
        });
        let mut codes = [BlockScaledF8E4M3FN(F8E4M3FN::from_bits(0)); 64];
        let mut scale = f32::NAN;
        let mut status = 0u32;
        unsafe {
            encode_grid(
                &Global::from(&source),
                &Global::new(&raw const header),
                &Global::from(&mut codes),
                &Global::new_mut(&raw mut scale),
                &Global::new_mut(&raw mut status),
                1,
            );
        }
        (source, codes.map(|code| code.0.to_bits()), scale, status)
    };
    for peak in [2e-36f32, 1e-30, 1.] {
        let multiplier = (1. / peak) * 448.;
        assert!(multiplier.is_finite());
        let (source, codes, scale, status) = encode(peak);
        assert_eq!(status, 0, "{peak:e}");
        assert_eq!(scale.to_bits(), (1. / multiplier).to_bits(), "{peak:e}");
        assert_eq!(
            codes,
            source.map(|value| F8E4M3FN::from_f32_saturating(value * multiplier).to_bits()),
            "{peak:e}"
        );
    }
    for peak in [1e-36f32, 1e-37, 1e-39] {
        assert!(!((1. / peak) * 448.).is_finite());
        let (source, codes, scale, status) = encode(peak);
        assert_eq!(status, 0, "{peak:e}");
        assert_eq!(scale.to_bits(), (peak / 448.).to_bits(), "{peak:e}");
        assert_eq!(
            codes,
            source.map(|value| F8E4M3FN::from_f32_saturating(value / scale).to_bits()),
            "{peak:e}"
        );
        assert_eq!(codes[0], F8E4M3FN::from_f32(448.).to_bits(), "{peak:e}");
    }
    let (_, _, scale, status) = encode(f32::from_bits(1));
    assert_eq!((scale, status), (0., 2));
}
