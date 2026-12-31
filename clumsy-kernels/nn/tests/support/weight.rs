//! Same guarded physical allocations and independent dense oracle on all backends.
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    DType,
    F16,
    encoding::{
        Fp8BlockLayout,
        Fp8Grid,
        Fp8Header,
        QuantizedFormat,
    },
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_nn::gemm::{
    Fp8Weight,
    Fp8WeightArgs,
    Fp8WeightProduct,
    GemmArgs,
};

pub trait Runner {
    fn run<T: MemoryValue>(&mut self, case: &Case<'_, T>, out: &mut [T])
    where
        Fp8WeightArgs<T>: Fp8WeightProduct;
}

pub struct Case<'a, T> {
    pub lhs: &'a [T],
    pub rhs: &'a [u8],
    pub axes: [u64; 6],
    weight: Fp8Weight,
    shape: [usize; 3],
    pitch: [u32; 2],
}

impl<T> Case<'_, T> {
    pub fn bind(&self, a: *const T, b: *const u8, axes: *const u64, out: *mut T) -> Fp8WeightArgs<T> {
        let [m, n, k] = self.shape;
        Fp8WeightArgs {
            gemm: GemmArgs {
                lhs: Global::new(a),
                rhs: Global::new(b),
                output: Global::new_mut(out.wrapping_add(1)),
                axes: Global::new(axes),
                len: (4 * m * n) as u64,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                batch_rank: 2,
                lhs_strides: [self.pitch[0], 1],
                rhs_strides: [1, self.pitch[1]],
            },
            weight: self.weight,
        }
    }
}

fn check_type<T>(runner: &mut impl Runner)
where
    T: MemoryValue + PartialEq + core::fmt::Debug + CastImpl<f32>,
    f32: CastImpl<T>,
    Fp8WeightArgs<T>: Fp8WeightProduct,
{
    // The two batch axes broadcast in opposite directions. A cropped weight
    // crosses both K and N scale boundaries, and each physical row has a tail.
    for (grid, e5, n, start, pitch) in [
        (None, false, 1, 3, 73),
        (None, true, 5, 1, 69),
        (Some(Fp8Grid::Cell128), false, 33, 127, 197),
        (Some(Fp8Grid::Row32), false, 7, 31, 101),
        (Some(Fp8Grid::Row32), false, 33, 3, 96),
    ] {
        let k = 67;
        let first_row = if grid == Some(Fp8Grid::Cell128) { 127 } else { 1 };
        let rows = first_row + 2 * n;
        let layout = grid.map(|g| Fp8BlockLayout::new(rows, pitch, g).unwrap());
        let format = match layout {
            Some(layout) => QuantizedFormat::BlockScaledF8E4M3FN(layout),
            None if e5 => QuantizedFormat::ScaledF8E5M2,
            None => QuantizedFormat::ScaledF8E4M3FN,
        };
        let header = layout.map_or(size_of::<Fp8Header>(), |_| {
            clumsy_compute::encoding::FP8_GRID_HEADER_BYTES
        });
        let extent = layout.map_or(header + rows * pitch, |l| l.byte_len().unwrap());
        let mut storage = vec![0u8; extent + 15];
        let skip = storage.as_ptr().align_offset(16);
        let bytes = &mut storage[skip..skip + extent];
        // Small binary fractions keep all products and sums exact in F32,
        // while the two narrow reconstruction precisions round differently.
        let scale = |i: usize| (1. + 11. / 4096.) * (1 + i % 3) as f32;
        if let Some(l) = layout {
            bytes[..header].copy_from_slice(&l.header().unwrap());
            let scales = bytes[l.scale_offset().unwrap()..].as_chunks_mut::<4>().0;
            for (i, dst) in scales.iter_mut().enumerate() {
                *dst = scale(i).to_le_bytes();
            }
        } else {
            bytes[..4].copy_from_slice(&scale(0).to_le_bytes());
        }
        let codes = if e5 {
            [0x3c, 0xbe, 0x40, 0x38]
        } else {
            [0x38, 0xbc, 0x40, 0x30]
        };
        let code = |r: usize, c: usize| (r + c + c / 5) % 4;
        for r in 0..rows {
            for c in 0..pitch {
                bytes[header + r * pitch + c] = codes[code(r, c)];
            }
        }
        let value = |r: usize, c: usize| {
            let cell = match grid {
                None => 0,
                Some(Fp8Grid::Cell128) => r / 128 * pitch.div_ceil(128) + c / 128,
                Some(Fp8Grid::Row32) => r * pitch.div_ceil(32) + c / 32,
                _ => unreachable!(),
            };
            [1., -1.5, 2., 0.5][code(r, c)] * scale(cell)
        };
        for m in [3, 33] {
            // A pitch coprime to the input period distinguishes rows and batches.
            let stride = k + 2;
            let a: Box<[T]> = (0..2 * m * stride).map(|i| ((i % 7) as f32 - 3.).conv()).collect();
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let case = Case {
                    lhs: &a,
                    rhs: bytes,
                    axes: [2, 2, (m * stride) as u64, 0, 0, (n * pitch) as u64],
                    weight: Fp8Weight::new(format, dtype, (first_row * pitch + start) as u64).unwrap(),
                    shape: [m, n, k],
                    pitch: [stride as u32, pitch as u32],
                };
                let guard = (-777f32).conv::<T>();
                let mut out = vec![guard; 4 * m * n + 2];
                runner.run(&case, &mut out);
                assert_eq!([out[0], out[out.len() - 1]], [guard; 2]);
                for (i, &got) in out[1..out.len() - 1].iter().enumerate() {
                    let batch = i / (m * n);
                    let row = batch / 2 * m + i / n % m;
                    let col = first_row + batch % 2 * n + i % n;
                    let mut sum = 0f32;
                    for j in 0..k {
                        let b = value(col, start + j);
                        let b = match dtype {
                            DType::F32 => b,
                            DType::F16 => F16::from_f32(b).to_f32(),
                            DType::BF16 => BF16::from_f32(b).to_f32(),
                            _ => unreachable!(),
                        };
                        sum += a[row * stride + j].conv::<f32>() * b;
                    }
                    assert_eq!(got, sum.conv::<T>(), "{format:?} {dtype:?} m={m} output={i}");
                }
            }
        }
    }
}

pub fn check(runner: &mut impl Runner) {
    check_type::<f32>(runner);
    check_type::<F16>(runner);
    check_type::<BF16>(runner);
}
