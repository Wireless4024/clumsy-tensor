//! Reconstruct and multiply on the owner, distinguishing packed activation recipes.
use super::*;
use clumsy_compute::encoding::{
    BlockError,
    Q8_0,
};
use clumsy_tensor::{
    QuantizedFormat,
    operation::Projection,
    quantized,
};
use coverage::Routes;

const BLOCKS: [&str; 13] = [
    "q8_0", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs", "q2_k", "q4_k", "q5_k",
    "q6_k",
];

pub(super) fn formats() -> impl Iterator<Item = QuantizedFormat> {
    BLOCKS
        .map(|stem| QuantizedFormat::from_block_name(stem).unwrap())
        .into_iter()
}

#[test]
#[ignore = "requires the all-generated GGML inventory and embedded bundle"]
fn inventory() -> Result<()> {
    let mut routes = Routes::<Box<str>>::new();
    let mut excluded = Routes::<Box<str>>::new();
    for dtype in ["f32", "f16", "bf16"] {
        for stem in BLOCKS {
            routes.insert(format!("clumsy_dequantize_{stem}_{dtype}").into(), "dequantize");
        }
        routes.insert(format!("clumsy_quantize_q8_0_{dtype}").into(), "quantize");
        for (stem, why) in [
            ("iq4_xs", "IQ4 fit requires private byte arrays"),
            ("q4_k", "affine K fit requires private byte arrays"),
            ("q5_k", "affine K fit requires private byte arrays"),
            ("q6_k", "Q6 fit requires private byte arrays"),
        ] {
            excluded.insert(format!("clumsy_quantize_{stem}_{dtype}").into(), why);
        }
    }

    let mut stage = |name: &str, selected: bool| {
        let route = if selected {
            "Fast packed product"
        } else {
            "standalone packed specialization"
        };
        routes.insert(format!("clumsy_ggml_{name}").into(), route);
    };
    for pack in ["vector", "vector_rows", "d4", "ds4", "d2s6"] {
        stage(&format!("pack_{pack}"), pack != "vector_rows");
    }
    for stem in BLOCKS {
        let rows = if matches!(stem, "iq1_s" | "iq1_m" | "q2_k") {
            2
        } else {
            1
        };
        stage(&format!("mmvq_{stem}_1x{rows}"), true);
        stage(&format!("mmvq_{stem}_1x4"), !matches!(stem, "iq3_s" | "iq3_xxs"));
        for m in 2..=8 {
            stage(&format!("mmvq_{stem}_{m}x2"), m <= if stem == "q2_k" { 4 } else { 7 });
        }
        for tile in ["64x16", "64", "128"] {
            if tile == "128" && !matches!(stem, "q8_0" | "q4_k" | "q5_k" | "iq4_xs") {
                continue;
            }
            stage(&format!("mmq{tile}_{stem}"), tile == "64");
            stage(&format!("mmq{tile}_split_{stem}"), false);
            for k in [128, 256, 512] {
                stage(&format!("stream{k}_{tile}_{stem}"), false);
            }
        }
    }
    for stem in [
        "q5_k", "q6_k", "iq2_s", "iq2_xs", "iq2_xxs", "iq3_s", "iq3_xxs", "iq4_xs",
    ] {
        stage(&format!("mmq64_m64_{stem}"), false);
    }
    stage("mmq_sum_parts", false);
    for tile in ["64x16", "64", "128"] {
        for k in [128, 256] {
            stage(&format!("stream{k}_{tile}_finish"), false);
        }
    }
    coverage::verify(&clumsy_kernels::GGML, routes, &[], excluded)
}

// Ordinary CPU matmul can use MMVQ for prefill too. Run the requested
// packed recipe explicitly, rather than comparing to decoded weights.
fn packed_reference(
    format: QuantizedFormat,
    weights: &[u8],
    x: &[BF16],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<BF16>> {
    use clumsy_compute::nn::quantized::QuantizedMatmulArgs;
    use clumsy_kernels::{
        ggml::{
            PackedProduct,
            PackedRecipe,
        },
        nn::PreparedMatmul,
    };
    let layout = PreparedMatmul::new(&DynLayout::contiguous(&[m, k])?, &DynLayout::strided(&[k, n], &[1, k])?)?;
    let aligned: Vec<_> = weights
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    let mut output = vec![BF16::from_f32(f32::NAN); m * n];
    assert_eq!(x.len(), m * k);
    assert_eq!(aligned.len() * 2, format.bytes_for_shape(&[n, k])?);
    let args = QuantizedMatmulArgs::new(
        layout.bind(x.as_ptr(), core::ptr::null(), output.as_mut_ptr()),
        aligned.as_ptr().cast(),
        0,
    );
    let recipe = if m < 8 {
        PackedProduct::vector_recipe(format, m as u64, k as u64).unwrap()
    } else {
        PackedRecipe::Mmq { rows: 64, tokens: 32 }
    };
    let product = PackedProduct::prepare_recipe(format, DType::F32, &args, &[], None, recipe)?.unwrap();
    let mut scratch = vec![0u128; product.scratch_bytes.div_ceil(16)];
    for (entry, packet) in product.stages(&args, scratch.as_mut_ptr().cast()) {
        // SAFETY: whole aligned blocks and contiguous activation rows above;
        // disjoint, aligned scratch is packed before the product reads it.
        unsafe { entry.dispatch(packet) };
    }
    Ok(output)
}

#[clumsy_compute_macros::test]
#[ignore = "requires Fast WGPU with room for all GGML pack, MMVQ and MMQ shaders"]
async fn packed_products() -> Result<()> {
    let owner = device()?;
    log_shaders(&owner, &["ggml"]);
    let n = 9;
    for format in formats() {
        for k in [256, 4096] {
            let mut raw = arbitrary_blocks(format.bytes_for_shape(&[n + 1, k])?);
            if format == QuantizedFormat::IQ1_M {
                // IQ1_M assembles its half scale from four separate nibbles.
                for block in raw.chunks_exact_mut(format.block_bytes()) {
                    block[55] &= !0x40;
                }
            }
            let logical = quantized::from_encoded_format(format, &raw, &owner)
                .await?
                .reshape(&[n + 1, k])?
                .with_dequant_dtype(DType::BF16)?;
            let weight = logical.narrow(0, 1, n)?;
            // Exact unit scales and non-integral values away from rounding
            // ties: bypassing the activation pack changes the answer.
            let values: Vec<_> = (0..9 * k)
                .map(|i| {
                    BF16::from_f32(if i % 32 == 0 {
                        127.
                    } else {
                        (i * 37 % 121) as f32 * 0.25 - 15.125
                    })
                })
                .collect();
            let input = Tensor::from_slice_on(&values, &[9, k], &owner).await?;
            for m in [1, 7, 8] {
                if m == 7 && (k != 256 || !matches!(format, QuantizedFormat::Q2_K | QuantizedFormat::Q8_0)) {
                    continue;
                }
                let x = input.narrow(0, 1, m)?;
                let w = Projection::prepare_weight(&x, &weight)?;
                assert_eq!(w.dtype(), DType::F32, "missing packed {format:?} M={m} K={k}");
                assert!(std::ptr::eq(weight.storage(), w.storage()));
                let actual = x.matmul(&w.permute(&[1, 0])?, None).await?;
                assert!(actual.device().same_device(&owner.as_ref()));
                assert_eq!(actual.shape(), [m, n]);
                let actual = actual.to_device(&Device::Cpu).await?;
                let raw = &raw[format.bytes_for_shape(&[1, k])?..];
                let expected = packed_reference(format, raw, &values[k..(m + 1) * k], m, n, k)?;
                assert_eq!(
                    actual.as_slice::<BF16>()?,
                    expected.as_slice(),
                    "{format:?} M={m} K={k}"
                );
            }
            assert_eq!(quantized::encoded_bytes(&logical).await?, raw);
        }
        eprintln!("PACKED_PASS {format:?} MMVQ + MMQ");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Fast WGPU with Q8_0 products, decoders and dense GEMM"]
async fn packed_and_decoded_views() -> Result<()> {
    let owner = device()?;
    log_shaders(&owner, &["ggml", "nn"]);
    let Device::Dynamic(d) = &owner else { unreachable!() };
    let storage = clumsy_wgpu_backend::device_limits(d.erased())
        .unwrap()
        .max_compute_workgroup_storage_size;
    let shaders = clumsy_kernels::catalogue::with_variant(&clumsy_kernels::GGML, clumsy_wgpu_backend::KEY, |_, v| {
        v.unwrap().shaders().unwrap()
    });
    let spirv = shaders.spirv.is_some()
        && clumsy_wgpu_backend::device_features(d.erased())
            .unwrap()
            .contains(clumsy_wgpu_backend::SHADER_PASSTHROUGH);
    // Q8_0 has a portable record. A filtered archive may omit the two-row
    // consumer, and the matrix tile needs more than WebGPU's minimum grant.
    let fits = |name| {
        shaders.entries.iter().find(|e| e.name == name).is_some_and(|entry| {
            if spirv {
                entry.records.iter().any(|record| record.workgroup_bytes <= storage)
            } else {
                entry.wgsl_workgroup_bytes.is_some_and(|bytes| bytes <= storage)
            }
        })
    };
    let pair = fits("clumsy_ggml_mmvq_q8_0_2x2");
    let matrix = fits("clumsy_ggml_pack_d4") && fits("clumsy_ggml_mmq64_q8_0");
    eprintln!("Q8_0 workgroup_bytes={storage} spirv={spirv} pair={pair} matrix={matrix}");
    let mut block = [1u8; 34];
    block[..2].copy_from_slice(&F16::from_f32(1.).to_bits().to_le_bytes());
    let weight = quantized::from_encoded_format(QuantizedFormat::Q8_0, &block, &owner)
        .await?
        .reshape(&[1, 32])?;
    let mut values = [0.25f32; 32];
    values[0] = 127.;
    let rows = [values, values.map(|x| -x)];
    let input = Tensor::from_slice_on(rows.as_flattened(), &[2, 1, 32], &owner).await?;
    // Broadcast a physical weight over batches. The pack rounds away the
    // small inputs, whereas a dense product would add 31 / 4.
    for (m, packed) in [(1, true), (8, matrix)] {
        let x = input.broadcast_as(&[2, m, 32])?;
        let actual = x.matmul(&weight.permute(&[1, 0])?, None).await?;
        let value = if packed { 127. } else { 134.75 };
        let expected = [vec![value; m], vec![-value; m]].concat();
        assert_eq!(
            actual.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            expected.as_slice()
        );
    }
    let logical = weight.with_dequant_dtype(DType::BF16)?;
    let bf16 = values.map(BF16::from_f32);
    let x = Tensor::from_slice_on(&bf16, &[1, 32], &owner).await?;
    let y = x.matmul(&logical.permute(&[1, 0])?, None).await?;
    assert_eq!(
        y.to_device(&Device::Cpu).await?.as_slice::<BF16>()?,
        [BF16::from_f32(134.75)]
    );
    // A frozen projection keeps BF16 reconstruction if either pass is unavailable.
    for (m, packed) in [(2, pair), (8, matrix)] {
        let rows = x.broadcast_as(&[m, 32])?;
        let w = Projection::prepare_weight(&rows, &logical)?;
        assert_eq!(w.dtype(), if packed { DType::F32 } else { DType::BF16 });
        let y = rows.matmul(&w.permute(&[1, 0])?, None).await?;
        let expected = BF16::from_f32(if packed { 127. } else { 134.75 });
        assert_eq!(
            y.to_device(&Device::Cpu).await?.as_slice::<BF16>()?,
            vec![expected; m].as_slice()
        );
    }
    let cropped = logical.narrow(1, 1, 31)?;
    let x = x.narrow(1, 1, 31)?;
    let w = Projection::prepare_weight(&x, &cropped)?;
    assert_eq!(w.dtype(), DType::BF16);
    let y = x.matmul(&w.permute(&[1, 0])?, None).await?;
    assert_eq!(
        y.to_device(&Device::Cpu).await?.as_slice::<BF16>()?,
        [BF16::from_f32(7.75)]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan with GGML and data shaders"]
async fn q8_0_encode() -> Result<()> {
    let owner = vulkan(&["ggml", "data"])?;
    let format = QuantizedFormat::Q8_0;
    // One more block than a workgroup, and a half-word tail in the byte payload.
    let values: Vec<_> = (0..65 * 64 + 1).map(|i| ((i * 13 % 255) as f32 - 127.) / 16.).collect();
    let host = Tensor::from_slice(&values, &[values.len()])?;
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let cpu = host.to_dtype(dtype).await?;
        let gpu = cpu.to_device(&owner).await?;
        for stride in [1, 2] {
            let layout = DynLayout::strided(&[65, 32], &[32 * stride, stride])?;
            let expected = quantized::quantize::<Q8_0>(&cpu.view(layout.clone(), 1)?).await?;
            let actual = quantized::quantize_direct(&gpu.view(layout, 1)?, format).await?;
            assert!(actual.device().same_device(&owner.as_ref()));
            assert_eq!(actual.quantization(), Some(format));
            assert_eq!(actual.dtype(), dtype);
            assert_eq!(actual.shape(), [65, 32]);
            assert_eq!(
                quantized::encoded_bytes(&actual).await?,
                quantized::encoded_bytes(&expected).await?,
                "{dtype:?} stride {stride}"
            );
        }
    }
    let mut invalid = [1f32; 96];
    invalid[33] = f32::INFINITY;
    let source = Tensor::from_slice_on(&invalid, &[3, 32], &owner).await?;
    let error = quantized::quantize::<Q8_0>(&source).await.unwrap_err();
    assert!(
        matches!(error.downcast_ref::<BlockError>(), Some(BlockError::NonFinite)),
        "{error:#}"
    );
    assert!(quantized::quantize::<Q8_0>(&source.narrow(1, 0, 31)?).await.is_err());
    let empty = source.narrow(0, 0, 0)?;
    assert!(
        quantized::encoded_bytes(&quantized::quantize::<Q8_0>(&empty).await?)
            .await?
            .is_empty()
    );

    let weight = host.narrow(0, 1, 256)?.reshape(&[1, 256])?.to_device(&owner).await?;
    let error = quantized::quantize_direct(&weight, QuantizedFormat::Q4_K)
        .await
        .unwrap_err();
    assert!(
        matches!(
            error.downcast_ref::<TensorError>(),
            Some(TensorError::UnsupportedBackend { .. })
        ),
        "{error:#}"
    );
    let tracked = weight.with_grad()?;
    assert!(quantized::quantize::<Q8_0>(&tracked).await.is_err());
    let packed = quantized::quantize_weight_training(&tracked, format).await?;
    let seed = host.narrow(0, 7, 256)?.reshape(&[1, 256])?;
    let gradients = backward(&packed, Some(&seed.to_device(&owner).await?), BackwardMode::Detached).await?;
    coverage::exact(&seed, gradients.get(&tracked)?.unwrap(), &owner).await
}
