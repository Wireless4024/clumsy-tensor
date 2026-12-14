//! Shared physical fixtures for forward and logical-weight gradient coverage.
use clumsy_compute::encoding::QuantizedFormat;
use clumsy_tensor::Result;
#[cfg(feature = "ggml")]
#[path = "../../../clumsy-compute/tests/common/ggml_reference.rs"]
mod reference;
pub async fn fixtures(batch: usize, n: usize, width: usize) -> Result<Vec<(QuantizedFormat, Vec<u8>, Vec<f32>)>> {
    let mut result = Vec::new();
    let levels = [0.25f32, 0.5, 1., 2., -0.25, -0.5, -1., -2.];
    for format in [QuantizedFormat::ScaledF8E4M3FN, QuantizedFormat::ScaledF8E5M2] {
        let scale = 0.7f32;
        let mut raw = scale.to_le_bytes().to_vec();
        let mut values = Vec::new();
        raw.resize(format.header_bytes(), 0);
        for i in 0..batch * n * width {
            let value = levels[(i * 5 + i / width) % 8];
            raw.push(if format == QuantizedFormat::ScaledF8E4M3FN {
                clumsy_tensor::F8E4M3FN::from_f32(value).to_bits()
            } else {
                clumsy_tensor::F8E5M2::from_f32(value).to_bits()
            });
            values.push(value * scale);
        }
        result.push((format, raw, values));
    }
    #[cfg(feature = "ggml")]
    {
        result.extend(ggml_fixtures(batch, n, width));
    }
    Ok(result)
}

#[cfg(feature = "ggml")]
pub fn ggml_fixtures(batch: usize, n: usize, width: usize) -> Vec<(QuantizedFormat, Vec<u8>, Vec<f32>)> {
    let cases = reference::cases(include_bytes!(
        "../../../clumsy-compute/tests/fixtures/ggml-reference.bin"
    ));
    let mut result = Vec::new();
    for group in cases.chunk_by(|a, b| a.format == b.format) {
        let format = group[0].format;
        let unit = format.block_values();
        let mut raw = Vec::new();
        let mut values = Vec::new();
        // The first two independent golden blocks are finite, unit-scale,
        // and differ in codes/signs; alternate across rows as well as K.
        for block in 0..batch * n * width / unit {
            let case = &group[(block + block / (width / unit)) % 2];
            raw.extend_from_slice(case.bytes);
            values.extend_from_slice(&case.values);
        }
        result.push((format, raw, values));
    }
    result
}
