use clumsy_nn::{
    DType,
    Device,
    Result,
    npy,
};
use clumsy_tensor::bytes::to_le_bytes;

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/generated/npy")
        .join(name)
}

fn array(header: &str, version: u8, payload: &[u8]) -> Vec<u8> {
    let prefix = if version == 1 { 10 } else { 12 };
    let padding = (64 - (prefix + header.len() + 1) % 64) % 64;
    let header = format!("{header}{}\n", " ".repeat(padding));
    let mut bytes = b"\x93NUMPY".to_vec();
    bytes.extend([version, 0]);
    if version == 1 {
        bytes.extend((header.len() as u16).to_le_bytes());
    } else {
        bytes.extend((header.len() as u32).to_le_bytes());
    }
    bytes.extend(header.bytes());
    bytes.extend(payload);
    bytes
}

async fn check_numpy_files(device: &Device) -> Result<()> {
    let bytes = std::fs::read(fixture("npy-c-f32.npy"))?;
    let value = npy::from_bytes(&bytes, device).await?;
    assert_eq!(value.dtype(), DType::F32);
    assert_eq!(value.layout().dims().collect::<Vec<_>>(), [2, 3]);
    assert_eq!(value.device(), device.as_ref());
    let expected = [1.25f32, -2.5, 3.75, 4.5, 5.5, -6.25];
    assert_eq!(
        to_le_bytes(&value).await?,
        expected.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>()
    );
    let path = fixture("npy-fortran-be-f64.npy");
    let value = npy::load(path, device).await?;
    assert_eq!(value.dtype(), DType::F64);
    assert_eq!(value.layout().dims().collect::<Vec<_>>(), [2, 3]);
    assert_eq!(value.layout().strides().collect::<Vec<_>>(), [1, 2]);
    assert_eq!(value.device(), device.as_ref());
    assert_eq!(
        to_le_bytes(&value).await?,
        expected
            .into_iter()
            .map(f64::from)
            .flat_map(f64::to_le_bytes)
            .collect::<Vec<_>>()
    );
    let contiguous = value.to_device(&Device::Cpu).await?.contiguous().await?;
    assert_eq!(contiguous.as_slice::<f64>()?, expected.map(f64::from));
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated NumPy fixtures: see clumsy-nn/MANUAL_TESTS.md"]
async fn numpy_files_preserve_values_shapes_and_layouts() -> Result<()> {
    check_numpy_files(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn numeric_dtypes_versions_scalars_and_empty_arrays() -> Result<()> {
    for (index, (code, dtype)) in [
        ("f2", DType::F16),
        ("f4", DType::F32),
        ("f8", DType::F64),
        ("i1", DType::I8),
        ("i2", DType::I16),
        ("i4", DType::I32),
        ("i8", DType::I64),
        ("u1", DType::U8),
        ("u2", DType::U16),
        ("u4", DType::U32),
        ("u8", DType::U64),
    ]
    .into_iter()
    .enumerate()
    {
        let width = dtype.size_in_bytes();
        let expected = (0..3 * width).map(|i| (i * 17) as u8).collect::<Vec<_>>();
        let endian = if width == 1 {
            "|"
        } else if index % 2 == 0 {
            ">"
        } else {
            "<"
        };
        let mut payload = expected.clone();
        if endian == ">" {
            for value in payload.chunks_exact_mut(width) {
                value.reverse();
            }
        }
        let header = format!("{{\"shape\": (3,), 'fortran_order': False, 'descr': '{endian}{code}'}}");
        let value = npy::from_bytes(&array(&header, (index % 3 + 1) as u8, &payload), &Device::Cpu).await?;
        assert_eq!(value.dtype(), dtype);
        assert_eq!(value.layout().dims().collect::<Vec<_>>(), [3]);
        assert_eq!(to_le_bytes(&value).await?, expected);
    }
    let bits = 0x7ff8_0000_0000_0042u64;
    let scalar = array(
        "{'descr': '=f8', 'fortran_order': True, 'shape': ()}",
        2,
        &bits.to_ne_bytes(),
    );
    let value = npy::from_bytes(&scalar, &Device::Cpu).await?;
    assert_eq!(value.layout().rank(), 0);
    assert_eq!(value.as_slice::<f64>()?[0].to_bits(), bits);
    let empty = array("{'descr': '<f4', 'fortran_order': True, 'shape': (2, 0, 3)}", 2, &[]);
    let value = npy::from_bytes(&empty, &Device::Cpu).await?;
    assert_eq!(value.layout().dims().collect::<Vec<_>>(), [2, 0, 3]);
    assert!(to_le_bytes(&value).await?.is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn malformed_headers_extents_and_unsupported_arrays_fail() {
    let c_array = array("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3)}", 1, &[0; 24]);
    let f_array = array("{'descr': '>f8', 'fortran_order': True, 'shape': (2, 3)}", 3, &[0; 48]);
    for length in [0, 6, 8, 9, 20, c_array.len() - 1] {
        assert!(npy::from_bytes(&c_array[..length], &Device::Cpu).await.is_err());
    }
    let mut trailing = c_array.clone();
    trailing.push(0);
    assert!(npy::from_bytes(&trailing, &Device::Cpu).await.is_err());
    let mut version = c_array;
    version[6] = 9;
    assert!(npy::from_bytes(&version, &Device::Cpu).await.is_err());
    let mut length = f_array;
    length[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(npy::from_bytes(&length, &Device::Cpu).await.is_err());
    for header in [
        "{}",
        "{'descr': '<f4', 'descr': '<f4', 'fortran_order': False, 'shape': (0,)}",
        "{'descr': '<f4', 'fortran_order': false, 'shape': (0,)}",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (1)}",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (-1,)}",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (999999999999999999999999999999,)}",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (0,)} __import__('os')",
        "{'descr': [('field', '<f4')], 'fortran_order': False, 'shape': (0,)}",
    ] {
        assert!(
            npy::from_bytes(&array(header, 1, &[]), &Device::Cpu).await.is_err(),
            "{header}"
        );
    }
    for dtype in ["|O", "|b1", "<c8", "|S4", "<U4", "|V2", "|f4", "f4", ""] {
        let header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': (0,)}}");
        assert!(
            npy::from_bytes(&array(&header, 1, &[]), &Device::Cpu).await.is_err(),
            "{dtype}"
        );
    }
    let overflow = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': ({}, 2)}}",
        usize::MAX
    );
    assert!(npy::from_bytes(&array(&overflow, 1, &[]), &Device::Cpu).await.is_err());
    let missing = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/missing-npy-input.npy");
    assert!(npy::load(missing, &Device::Cpu).await.is_err());
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA"]
async fn cuda_numpy_files_use_requested_device() -> Result<()> {
    check_numpy_files(&Device::cuda(0)?).await
}
