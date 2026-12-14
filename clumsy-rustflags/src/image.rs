//! Device-emitted image facts. The wire representation is independent of Rust
//! layout, allocation, target endianness and host pointer width. It describes
//! compilation and implemented instructions; executable entry tables remain
//! authoritative for which kernels survived linking.

use core::fmt;

/// Stable carrier names; the schema version is inside the payload so an unknown
/// version cannot be mistaken for an image without a manifest.
pub const SYMBOL: &str = "CLUMSY_IMAGE_MANIFEST";
pub const SECTION: &str = ".clumsy.image";
const MAGIC: &[u8; 8] = b"CLMSIMG\0";
const VERSION: u16 = 1;
const HEADER: usize = 48;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ImageBackend {
    Cuda = 1,
    Hip = 2,
}

/// How one dense mode performs its matrix multiply. These are implementation
/// facts, not an accuracy preference or a promise that an entry is present.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum MmaImplementation {
    #[default]
    Software = 0,
    Native = 1,
    /// Widen the incoming F16 accumulator, run the F32 matrix instruction, then
    /// round back to F16 at each atom boundary before the next multiply.
    F32ThenF16 = 2,
}
impl MmaImplementation {
    pub const fn uses_matrix(self) -> bool {
        !matches!(self, Self::Software)
    }
    fn decode(byte: u8) -> Result<Self, ManifestError> {
        match byte {
            0 => Ok(Self::Software),
            1 => Ok(Self::Native),
            2 => Ok(Self::F32ThenF16),
            _ => Err(ManifestError("unknown dense MMA implementation")),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DenseMma {
    pub f16_f32: MmaImplementation,
    pub f16_f16: MmaImplementation,
    pub bf16_f32: MmaImplementation,
    pub tf32: MmaImplementation,
    pub e4m3_f32: MmaImplementation,
    pub e4m3_f16: MmaImplementation,
    pub e5m2_f32: MmaImplementation,
    pub e5m2_f16: MmaImplementation,
}
impl DenseMma {
    pub const NONE: Self = Self {
        f16_f32: MmaImplementation::Software,
        f16_f16: MmaImplementation::Software,
        bf16_f32: MmaImplementation::Software,
        tf32: MmaImplementation::Software,
        e4m3_f32: MmaImplementation::Software,
        e4m3_f16: MmaImplementation::Software,
        e5m2_f32: MmaImplementation::Software,
        e5m2_f16: MmaImplementation::Software,
    };
    const fn bytes(self) -> [u8; 8] {
        [
            self.f16_f32 as u8,
            self.f16_f16 as u8,
            self.bf16_f32 as u8,
            self.tf32 as u8,
            self.e4m3_f32 as u8,
            self.e4m3_f16 as u8,
            self.e5m2_f32 as u8,
            self.e5m2_f16 as u8,
        ]
    }
    fn decode(bytes: &[u8]) -> Result<Self, ManifestError> {
        Ok(Self {
            f16_f32: MmaImplementation::decode(bytes[0])?,
            f16_f16: MmaImplementation::decode(bytes[1])?,
            bf16_f32: MmaImplementation::decode(bytes[2])?,
            tf32: MmaImplementation::decode(bytes[3])?,
            e4m3_f32: MmaImplementation::decode(bytes[4])?,
            e4m3_f16: MmaImplementation::decode(bytes[5])?,
            e5m2_f32: MmaImplementation::decode(bytes[6])?,
            e5m2_f16: MmaImplementation::decode(bytes[7])?,
        })
    }
}

/// The integer MMQ instruction/operand ABI, retaining both AMD wave32 encodings.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum I8Mmq {
    #[default]
    None = 0,
    Cuda = 1,
    Hip2Words = 2,
    Hip4Words = 4,
}
impl I8Mmq {
    fn decode(byte: u8) -> Result<Self, ManifestError> {
        match byte {
            0 => Ok(Self::None),
            1 => Ok(Self::Cuda),
            2 => Ok(Self::Hip2Words),
            4 => Ok(Self::Hip4Words),
            _ => Err(ManifestError("unknown integer MMQ ABI")),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Capabilities {
    pub dense: DenseMma,
    pub mmq: I8Mmq,
}
impl Capabilities {
    pub const NONE: Self = Self {
        dense: DenseMma::NONE,
        mmq: I8Mmq::None,
    };
}

/// One image's compilation facts. `S` is borrowed text during constant emission
/// and decoding, or owned text in a host cache. Feature lists use comma-separated
/// names. `None` package features means unrecorded, distinct from a recorded
/// empty selection. This record does not prove source freshness.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageManifest<S> {
    pub backend: ImageBackend,
    pub cpu: S,
    pub ptx: Option<u32>,
    pub wave: u8,
    pub target_features: S,
    pub compute_features: S,
    pub package_features: Option<S>,
    pub capabilities: Capabilities,
}
impl<S> ImageManifest<S> {
    pub fn map_strings<T>(self, mut map: impl FnMut(S) -> T) -> ImageManifest<T> {
        ImageManifest {
            backend: self.backend,
            cpu: map(self.cpu),
            ptx: self.ptx,
            wave: self.wave,
            target_features: map(self.target_features),
            compute_features: map(self.compute_features),
            package_features: self.package_features.map(map),
            capabilities: self.capabilities,
        }
    }
}
impl<'a> ImageManifest<&'a str> {
    pub const fn encoded_len(&self) -> usize {
        HEADER
            + self.cpu.len()
            + self.target_features.len()
            + self.compute_features.len()
            + match self.package_features {
                Some(features) => features.len(),
                None => 0,
            }
    }

    /// Emit a byte array usable directly by a `#[used]` device static.
    pub const fn encode<const N: usize>(&self) -> [u8; N] {
        assert!(N == self.encoded_len(), "image manifest array has the wrong length");
        assert!(N <= u32::MAX as usize, "image manifest is too large");
        let mut bytes = [0; N];
        let mut i = 0;
        while i < MAGIC.len() {
            bytes[i] = MAGIC[i];
            i += 1;
        }
        bytes[8] = VERSION as u8;
        bytes[9] = (VERSION >> 8) as u8;
        bytes[10] = HEADER as u8;
        bytes[11] = (HEADER >> 8) as u8;
        put_u32(&mut bytes, 12, N as u32);
        bytes[16] = self.backend as u8;
        bytes[17] = self.wave;
        bytes[18] = self.capabilities.mmq as u8;
        bytes[19] = self.package_features.is_some() as u8;
        put_u32(
            &mut bytes,
            20,
            match self.ptx {
                Some(ptx) => ptx,
                None => 0,
            },
        );
        let dense = self.capabilities.dense.bytes();
        i = 0;
        while i < dense.len() {
            bytes[24 + i] = dense[i];
            i += 1;
        }
        let strings = [
            self.cpu,
            self.target_features,
            self.compute_features,
            match self.package_features {
                Some(features) => features,
                None => "",
            },
        ];
        let mut offset = HEADER;
        i = 0;
        while i < strings.len() {
            let string = strings[i].as_bytes();
            put_u32(&mut bytes, 32 + 4 * i, string.len() as u32);
            let mut j = 0;
            while j < string.len() {
                bytes[offset + j] = string[j];
                j += 1;
            }
            offset += string.len();
            i += 1;
        }
        bytes
    }

    pub fn decode(bytes: &'a [u8]) -> Result<Self, ManifestError> {
        if bytes.len() < HEADER || &bytes[..8] != MAGIC {
            return Err(ManifestError("invalid image manifest header"));
        }
        if u16::from_le_bytes([bytes[8], bytes[9]]) != VERSION {
            return Err(ManifestError("unsupported image manifest version; rebuild the image"));
        }
        if usize::from(u16::from_le_bytes([bytes[10], bytes[11]])) != HEADER
            || usize::try_from(u32_at(bytes, 12)).ok() != Some(bytes.len())
        {
            return Err(ManifestError("image manifest length mismatch"));
        }
        let backend = match bytes[16] {
            1 => ImageBackend::Cuda,
            2 => ImageBackend::Hip,
            _ => return Err(ManifestError("unknown image manifest backend")),
        };
        let wave = bytes[17];
        if !matches!(wave, 32 | 64) || (backend == ImageBackend::Cuda && wave != 32) {
            return Err(ManifestError("invalid image manifest wave width"));
        }
        let ptx = match u32_at(bytes, 20) {
            0 => None,
            level => Some(level),
        };
        if (backend == ImageBackend::Cuda) != ptx.is_some() {
            return Err(ManifestError("PTX level contradicts image manifest backend"));
        }
        let capabilities = Capabilities {
            dense: DenseMma::decode(&bytes[24..32])?,
            mmq: I8Mmq::decode(bytes[18])?,
        };
        if matches!(
            (backend, capabilities.mmq),
            (ImageBackend::Cuda, I8Mmq::Hip2Words | I8Mmq::Hip4Words) | (ImageBackend::Hip, I8Mmq::Cuda)
        ) {
            return Err(ManifestError("integer MMQ ABI contradicts image manifest backend"));
        }
        if backend == ImageBackend::Hip && wave != 32 && capabilities != Capabilities::NONE {
            return Err(ManifestError("native matrix capabilities require an AMD wave32 image"));
        }
        for index in [24, 26, 27, 28, 30] {
            if bytes[index] == MmaImplementation::F32ThenF16 as u8 {
                return Err(ManifestError("F16 accumulator conversion on an F32 mode"));
            }
        }
        let mut strings = [""; 4];
        let mut offset = HEADER;
        for (i, string) in strings.iter_mut().enumerate() {
            let length = usize::try_from(u32_at(bytes, 32 + 4 * i))
                .map_err(|_| ManifestError("image manifest string length overflow"))?;
            let end = offset
                .checked_add(length)
                .ok_or(ManifestError("image manifest string length overflow"))?;
            let raw = bytes
                .get(offset..end)
                .ok_or(ManifestError("truncated image manifest string"))?;
            *string = core::str::from_utf8(raw).map_err(|_| ManifestError("image manifest text is not UTF-8"))?;
            if string.contains('\0') {
                return Err(ManifestError("NUL in image manifest text"));
            }
            offset = end;
        }
        if offset != bytes.len() {
            return Err(ManifestError("trailing image manifest bytes"));
        }
        let [cpu, target_features, compute_features, selections] = strings;
        if !(match backend {
            ImageBackend::Cuda => cpu.starts_with("sm_"),
            ImageBackend::Hip => cpu.starts_with("gfx"),
        }) || cpu.len() <= 3
        {
            return Err(ManifestError("processor contradicts image manifest backend"));
        }
        let package_features = match bytes[19] {
            0 if selections.is_empty() => None,
            1 => Some(selections),
            _ => return Err(ManifestError("invalid package-feature presence tag")),
        };
        Ok(Self {
            backend,
            cpu,
            ptx,
            wave,
            target_features,
            compute_features,
            package_features,
            capabilities,
        })
    }
}

const fn put_u32<const N: usize>(bytes: &mut [u8; N], offset: usize, value: u32) {
    let value = value.to_le_bytes();
    let mut i = 0;
    while i < value.len() {
        bytes[offset + i] = value[i];
        i += 1;
    }
}
fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("checked manifest header"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ManifestError(&'static str);
impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl core::error::Error for ManifestError {}

#[cfg(test)]
mod tests {
    use super::*;

    const CUDA: ImageManifest<&str> = ImageManifest {
        backend: ImageBackend::Cuda,
        cpu: "sm_90a",
        ptx: Some(88),
        wave: 32,
        target_features: "sm_80,sm_89,sm_90a",
        compute_features: "alloc,strict-math",
        package_features: Some("dtype-f16,kernel-matmul"),
        capabilities: Capabilities {
            dense: DenseMma {
                e4m3_f16: MmaImplementation::F32ThenF16,
                ..DenseMma::NONE
            },
            mmq: I8Mmq::Cuda,
        },
    };
    const BYTES: [u8; CUDA.encoded_len()] = CUDA.encode();

    #[test]
    fn constant_payload_preserves_compile_target_modes_and_selections() {
        assert_eq!(&BYTES[..12], b"CLMSIMG\0\x01\x00\x30\x00");
        assert_eq!(ImageManifest::decode(&BYTES).unwrap(), CUDA);
        assert!(CUDA.capabilities.dense.e4m3_f16.uses_matrix());
        assert!(!CUDA.capabilities.dense.e4m3_f32.uses_matrix());
        const ABSENT: ImageManifest<&str> = ImageManifest {
            package_features: None,
            ..CUDA
        };
        const EMPTY: ImageManifest<&str> = ImageManifest {
            package_features: Some(""),
            ..CUDA
        };
        assert_eq!(
            ImageManifest::decode(&ABSENT.encode::<{ ABSENT.encoded_len() }>())
                .unwrap()
                .package_features,
            None
        );
        assert_eq!(
            ImageManifest::decode(&EMPTY.encode::<{ EMPTY.encoded_len() }>())
                .unwrap()
                .package_features,
            Some("")
        );
    }

    #[test]
    fn malformed_recognized_records_fail_instead_of_becoming_absent() {
        for length in 0..BYTES.len() {
            assert!(ImageManifest::decode(&BYTES[..length]).is_err());
        }
        for (at, value) in [
            (0, 0),
            (8, 2),
            (10, 0),
            (12, 0),
            (16, 3),
            (17, 64),
            (18, 3),
            (19, 2),
            (24, 3),
            (32, 255),
        ] {
            let mut bad = BYTES;
            bad[at] = value;
            assert!(ImageManifest::decode(&bad).is_err(), "field {at}");
        }
        let mut bad = BYTES;
        bad[HEADER] = 255;
        assert!(ImageManifest::decode(&bad).is_err());
        bad[HEADER] = 0;
        assert!(ImageManifest::decode(&bad).is_err());
    }

    #[test]
    fn hip_wave_and_operand_abis_survive_without_a_ptx_level() {
        const HIP: ImageManifest<&str> = ImageManifest {
            backend: ImageBackend::Hip,
            cpu: "gfx1100",
            ptx: None,
            wave: 32,
            target_features: "wavefrontsize32",
            compute_features: "",
            package_features: None,
            capabilities: Capabilities {
                dense: DenseMma::NONE,
                mmq: I8Mmq::Hip4Words,
            },
        };
        const BYTES: [u8; HIP.encoded_len()] = HIP.encode();
        assert_eq!(ImageManifest::decode(&BYTES).unwrap(), HIP);
        const WAVE64: ImageManifest<&str> = ImageManifest {
            wave: 64,
            capabilities: Capabilities::NONE,
            ..HIP
        };
        assert_eq!(
            ImageManifest::decode(&WAVE64.encode::<{ WAVE64.encoded_len() }>())
                .unwrap()
                .wave,
            64
        );
    }
}
