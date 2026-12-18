//! Load one NumPy array as an ordinary Tensor, without model metadata or dtype conversion.
//! NPY 1.0/2.0/3.0 scalar numeric arrays are supported. C/Fortran order and byte
//! order are preserved logically; Fortran arrays become strided tensor views.
//! Object/pickle, structured, boolean, complex and string arrays are unsupported.
//! File reads use owned host staging, not mmap or direct device file I/O.
use crate::{
    DType,
    Device,
    Result,
    Tensor,
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_runtime::{
    IoBufMut,
    fs::{
        File,
        ReadRequest,
    },
};
use clumsy_tensor::bytes::from_le_bytes;
use std::{
    borrow::Cow,
    path::Path,
};

/// Read one `.npy` file and copy its values onto `device`, preserving dtype and shape.
/// File I/O uses the owned runtime independently of the GPU completion policy.
/// Trailing bytes, including a second appended array, are rejected.
///
/// ```no_run
/// # async fn example() -> clumsy_nn::Result<()> {
/// let tensor = clumsy_nn::npy::load("input.npy", &clumsy_nn::Device::Cpu).await?;
/// println!("{:?}", tensor.dtype());
/// # Ok(())
/// # }
/// ```
pub async fn load(path: impl AsRef<Path>, device: &Device) -> Result<Tensor> {
    let path = path.as_ref();
    let file = File::open(path)
        .await
        .with_context(|| format!("opening NPY {}", path.display()))?;
    let length = usize::try_from(file.metadata().await?.length).context("NPY file is too large")?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).context("allocating NPY file buffer")?;
    bytes.resize(length, 0);
    let read = ReadRequest::new((), file, 0, bytes.slice_mut(0..length)).read().await;
    read.result.with_context(|| format!("reading NPY {}", path.display()))?;
    let bytes = read.buffer.into_inner();
    from_bytes(&bytes, device)
        .await
        .with_context(|| format!("loading NPY {}", path.display()))
}

/// Decode one complete `.npy` array into owned tensor storage on `device`.
/// Supports F16/F32/F64 and signed/unsigned 8/16/32/64-bit integers. No pickle or
/// Python expression is evaluated. Unsupported dtypes and malformed extents fail.
/// Fortran-order arrays retain their layout; use `contiguous()` for row-major storage.
pub async fn from_bytes(bytes: &[u8], device: &Device) -> Result<Tensor> {
    ensure!(bytes.starts_with(b"\x93NUMPY"), "invalid NPY magic");
    let version = bytes.get(6..8).context("truncated NPY version")?;
    let (start, length): (usize, usize) = match version {
        [1, 0] => (
            10,
            u16::from_le_bytes(bytes.get(8..10).context("truncated NPY header length")?.try_into()?) as usize,
        ),
        [2, 0] | [3, 0] => (
            12,
            usize::try_from(u32::from_le_bytes(
                bytes.get(8..12).context("truncated NPY header length")?.try_into()?,
            ))?,
        ),
        _ => bail!("unsupported NPY version {version:?}"),
    };
    let end = start.checked_add(length).context("NPY header length overflow")?;
    let header = bytes.get(start..end).context("truncated NPY header")?;
    ensure!(header.ends_with(b"\n"), "NPY header must end with a newline");
    let Header {
        dtype,
        big_endian,
        mut shape,
        fortran,
    } = Header::parse(clumsy_simd::utf8::from_utf8(header).context("invalid NPY header encoding")?)?;
    let mut payload = Cow::Borrowed(&bytes[end..]);
    if big_endian && dtype.size_in_bytes() > 1 {
        for value in payload.to_mut().chunks_exact_mut(dtype.size_in_bytes()) {
            value.reverse();
        }
    }
    // A column-major shape is a row-major reversed shape with its axes reversed.
    if fortran {
        shape.reverse();
    }
    let value = from_le_bytes(&payload, dtype, &shape, device).await?;
    if fortran {
        value.permute(&(0..shape.len()).rev().collect::<Vec<_>>())
    } else {
        Ok(value)
    }
}

struct Header {
    dtype: DType,
    big_endian: bool,
    shape: Vec<usize>,
    fortran: bool,
}
impl Header {
    fn parse(text: &str) -> Result<Self> {
        let mut cursor = Cursor(text);
        let (mut dtype, mut shape, mut fortran) = (None, None, None);
        cursor.expect("{")?;
        while !cursor.take("}") {
            let key = cursor.string()?;
            cursor.expect(":")?;
            match key {
                "descr" => {
                    ensure!(dtype.is_none(), "duplicate NPY descr");
                    dtype = Some(descriptor(cursor.string()?)?);
                }
                "fortran_order" => {
                    ensure!(fortran.is_none(), "duplicate NPY fortran_order");
                    fortran = Some(if cursor.take("True") {
                        true
                    } else {
                        cursor.expect("False")?;
                        false
                    });
                }
                "shape" => {
                    ensure!(shape.is_none(), "duplicate NPY shape");
                    shape = Some(cursor.shape()?);
                }
                _ => bail!("unsupported NPY header field {key:?}"),
            }
            if cursor.take("}") {
                break;
            }
            cursor.expect(",")?;
        }
        ensure!(cursor.0.trim().is_empty(), "unexpected text after NPY header");
        let (dtype, big_endian) = dtype.context("missing NPY descr")?;
        Ok(Self {
            dtype,
            big_endian,
            shape: shape.context("missing NPY shape")?,
            fortran: fortran.context("missing NPY fortran_order")?,
        })
    }
}
fn descriptor(text: &str) -> Result<(DType, bool)> {
    let big_endian = match text.as_bytes().first() {
        Some(b'>') => true,
        Some(b'<') | Some(b'|') => false,
        Some(b'=') => cfg!(target_endian = "big"),
        _ => bail!("unsupported NPY dtype {text:?}: expected an explicit byte order"),
    };
    let dtype = match &text[1..] {
        "f2" => DType::F16,
        "f4" => DType::F32,
        "f8" => DType::F64,
        "i1" => DType::I8,
        "i2" => DType::I16,
        "i4" => DType::I32,
        "i8" => DType::I64,
        "u1" => DType::U8,
        "u2" => DType::U16,
        "u4" => DType::U32,
        "u8" => DType::U64,
        _ => bail!("unsupported NPY dtype {text:?}: expected a real float or integer scalar"),
    };
    ensure!(
        !text.starts_with('|') || dtype.size_in_bytes() == 1,
        "NPY multi-byte dtype requires a byte order"
    );
    Ok((dtype, big_endian))
}

// Parse only the three standard scalar-array header fields, never Python code.
struct Cursor<'a>(&'a str);
impl<'a> Cursor<'a> {
    fn take(&mut self, token: &str) -> bool {
        self.0 = self.0.trim_start();
        if let Some(rest) = self.0.strip_prefix(token) {
            self.0 = rest;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, token: &str) -> Result<()> {
        ensure!(self.take(token), "invalid NPY header: expected {token:?}");
        Ok(())
    }
    fn string(&mut self) -> Result<&'a str> {
        self.0 = self.0.trim_start();
        let quote = match self.0.as_bytes().first() {
            Some(b'\'') => '\'',
            Some(b'"') => '"',
            _ => bail!("NPY keys and scalar dtype must be quoted strings"),
        };
        let end = self.0[1..].find(quote).context("unterminated NPY header string")? + 1;
        let value = &self.0[1..end];
        ensure!(!value.contains('\\'), "escaped NPY header strings are unsupported");
        self.0 = &self.0[end + 1..];
        Ok(value)
    }
    fn shape(&mut self) -> Result<Vec<usize>> {
        self.expect("(")?;
        let mut shape = Vec::new();
        while !self.take(")") {
            let end = self.0.bytes().take_while(u8::is_ascii_digit).count();
            ensure!(end > 0, "NPY dimensions must be nonnegative integers");
            shape.push(self.0[..end].parse::<usize>().context("NPY dimension overflow")?);
            self.0 = &self.0[end..];
            if self.take(",") {
                continue;
            }
            self.expect(")")?;
            ensure!(shape.len() > 1, "one-dimensional NPY shape requires a tuple comma");
            break;
        }
        Ok(shape)
    }
}
