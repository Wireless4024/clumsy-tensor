use super::*;
use crate::{
    DType,
    Device,
    DynLayout,
};

fn decode(code: u8, mantissa_bits: u32, bias: i32) -> f32 {
    let magnitude = code & 127;
    let exponent = magnitude >> mantissa_bits;
    let mantissa = magnitude & ((1 << mantissa_bits) - 1);
    let value = if exponent == 0 {
        mantissa as f32 * 2f32.powi(1 - bias - mantissa_bits as i32)
    } else {
        (1. + mantissa as f32 / (1 << mantissa_bits) as f32) * 2f32.powi(exponent as i32 - bias)
    };
    if code & 128 == 0 { value } else { -value }
}

fn e4_code(value: f32) -> u8 {
    let mut best = 0;
    let mut distance = f64::INFINITY;
    for code in 0..=126 {
        let error = (f64::from(decode(code, 3, 7)) - f64::from(value.abs())).abs();
        if error < distance || error == distance && code & 1 == 0 {
            best = code;
            distance = error;
        }
    }
    best | if value.is_sign_negative() { 128 } else { 0 }
}

async fn conversion(device: &Device) -> Result<()> {
    let finite = (0..=255).filter(|code| code & 0x7c != 0x7c).collect::<Vec<u8>>();
    assert_eq!(finite.len(), 248);
    let small = finite
        .iter()
        .copied()
        .filter(|&code| decode(code, 2, 15).abs() <= 1.)
        .collect::<Vec<_>>();
    let dims = [2usize, 17, 124];
    let count = dims.iter().product::<usize>();
    for (codes, source_scale) in [
        (finite.as_slice(), 257f32 / 256.),
        (small.as_slice(), 0.7),
        (finite.as_slice(), f32::MIN_POSITIVE / 128.),
    ] {
        let logical = (0..count)
            .map(|i| decode(codes[i % codes.len()], 2, 15) * source_scale)
            .collect::<Vec<_>>();
        let peak = logical.iter().fold(0f32, |peak, value| peak.max(value.abs()));
        let scale = if peak == 0. {
            1.
        } else {
            (peak / 448.).max(f32::from_bits(1))
        };
        let mut expected = scale.to_le_bytes().to_vec();
        expected.resize(16, 0);
        expected.extend(logical.iter().map(|value| e4_code(*value / scale)));
        if source_scale == 257. / 256. {
            assert_eq!(scale, 128.5);
            let witness = codes.iter().position(|&code| code == 0x39).unwrap();
            assert_eq!(expected[16 + witness], 0x02);
            let negative = codes.iter().position(|&code| code == 0xb9).unwrap();
            assert_eq!(expected[16 + negative], 0x82);
        }
        for strided in [false, true] {
            let (strides, offset, extent) = if strided {
                ([6000, 300, 2], 3, 11050)
            } else {
                ([17 * 124, 124, 1], 0, count)
            };
            let mut bytes = source_scale.to_le_bytes().to_vec();
            bytes.resize(16 + extent, 0x7b);
            bytes[4..16].fill(0);
            for (i, code) in codes.iter().cycle().take(count).enumerate() {
                let at = offset + (i / (17 * 124)) * strides[0] + (i / 124 % 17) * strides[1] + (i % 124) * strides[2];
                bytes[16 + at] = *code;
            }
            let allocation =
                crate::quantized::from_encoded_format(QuantizedFormat::ScaledF8E5M2, &bytes, device).await?;
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                let input = allocation
                    .view(DynLayout::strided(&dims, &strides)?, offset)?
                    .with_dequant_dtype(dtype)?;
                let output = fp8_to_e4(&input).await?;
                assert_eq!(output.quantization(), Some(QuantizedFormat::ScaledF8E4M3FN));
                assert_eq!(output.dtype(), dtype);
                assert_eq!(output.layout().dims().collect::<Vec<_>>(), dims);
                assert_eq!(
                    crate::quantized::encoded_bytes(&output).await?,
                    expected,
                    "{device:?} source_scale={source_scale:e} {dtype:?} strided={strided}"
                );
                assert_eq!(crate::quantized::encoded_bytes(&allocation).await?, bytes);
            }
        }
    }
    for len in [0, 1, 257] {
        let mut bytes = 0.7f32.to_le_bytes().to_vec();
        bytes.resize(16 + len, 0);
        let input = crate::quantized::from_encoded_format(QuantizedFormat::ScaledF8E5M2, &bytes, device).await?;
        let output = fp8_to_e4(&input).await?;
        let mut expected = 1f32.to_le_bytes().to_vec();
        expected.resize(16 + len, 0);
        assert_eq!(
            crate::quantized::encoded_bytes(&output).await?,
            expected,
            "zero/empty E5 source len={len}"
        );
    }
    // Existing E4 payloads and views remain the same allocation and header.
    let mut bytes = 0.7f32.to_le_bytes().to_vec();
    bytes.resize(16 + 50, 0);
    let allocation = crate::quantized::from_encoded_format(QuantizedFormat::ScaledF8E4M3FN, &bytes, device).await?;
    let view = allocation
        .view(DynLayout::strided(&[2, 2, 3], &[20, 8, 2])?, 1)?
        .with_dequant_dtype(DType::BF16)?;
    let converted = fp8_to_e4(&view).await?;
    assert!(converted.shares_storage(&view));
    assert_eq!(converted.start_offset(), view.start_offset());
    assert_eq!(
        converted.layout().strides().collect::<Vec<_>>(),
        view.layout().strides().collect::<Vec<_>>()
    );
    assert_eq!(crate::quantized::encoded_bytes(&allocation).await?, bytes);
    for code in [0x7c, 0x7d, 0x7e, 0x7f, 0xfc, 0xfd, 0xfe, 0xff] {
        let mut bytes = 1f32.to_le_bytes().to_vec();
        bytes.resize(16, 0);
        bytes.push(code);
        let input = crate::quantized::from_encoded_format(QuantizedFormat::ScaledF8E5M2, &bytes, device).await?;
        assert!(fp8_to_e4(&input).await.is_err(), "nonfinite E5 code {code:#04x}");
    }
    let mut bytes = f32::MAX.to_le_bytes().to_vec();
    bytes.resize(16, 0);
    bytes.push(0x40); // 2 * finite source scale overflows during logical decoding.
    let input = crate::quantized::from_encoded_format(QuantizedFormat::ScaledF8E5M2, &bytes, device).await?;
    assert!(fp8_to_e4(&input).await.is_err(), "nonfinite decoded logical input");
    println!(
        "FP8_TRANSCODE_PASS {device:?}: every finite E5 code, F32 scale oracle, three decode dtypes, strided origins, chunk tails, nonfinite rejection"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_e5_to_e4() -> Result<()> {
    conversion(&Device::Cpu).await
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_e5_to_e4() -> Result<()> {
    let owner = Device::from_env()?;
    crate::transfer::set_auto_transfer(false);
    let Device::Dynamic(device) = &owner else {
        anyhow::bail!("select the WGPU provider through CLUMSY_DEVICE=wgpu");
    };
    let info = clumsy_wgpu_backend::adapter_info(device.erased()).expect("selected WGPU owner");
    let features = clumsy_wgpu_backend::device_features(device.erased()).expect("selected WGPU owner");
    eprintln!("WGPU_TENSOR_ADAPTER {info:?} features={features:?}");
    conversion(&owner).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA DATA/REDUCE images"]
async fn cuda_e5_to_e4() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    conversion(&Device::cuda_with_images(0, images)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP DATA/REDUCE images"]
async fn hip_e5_to_e4() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    conversion(&Device::hip_with_images(0, images)?).await
}
