//! Dense activations times encoded weights. Decode at the vector read or
//! panel boundary so the working precision is independent of the activation.
use super::super::{
    self as gemm,
    GemmArgs,
    Memory,
    Panels,
    Stage,
    WORKGROUP_SIZE,
    vector,
};
use clumsy_compute::{
    BF16,
    Cast,
    F16,
    encoding::{
        BlockScaledF8E4M3FN,
        Decoded,
        IndexedDecode,
        ScaledF8E4M3FN,
        ScaledF8E5M2,
    },
    memory::MemoryValue,
};
#[cfg(clumsy_host)]
use clumsy_compute::{
    DType,
    Scalar,
    TypedKernel,
    encoding::{
        Fp8Grid,
        QuantizedFormat,
    },
    launch::{
        LaunchContext,
        LaunchError,
        PlanResult,
    },
    memory::MemoryInfo,
};

#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
#[cfg_attr(
    not(clumsy_host),
    expect(dead_code, reason = "only the host constructs FP8 storage tags")
)]
enum Storage {
    E4M3FN,
    E5M2,
    Grid,
    Mx,
}

#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
#[cfg_attr(
    not(clumsy_host),
    expect(dead_code, reason = "only the host constructs FP8 precision tags")
)]
enum Precision {
    F32,
    F16,
    BF16,
}

/// Interpretation of a weight allocation, including the logical view's
/// starting offset in codes from the first payload byte, not the header.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Fp8Weight {
    offset: u64,
    storage: Storage,
    precision: Precision,
}

impl Fp8Weight {
    /// `dtype` is the weight's reconstruction precision, not the output type.
    #[cfg(clumsy_host)]
    pub fn new(format: QuantizedFormat, dtype: DType, offset: u64) -> Option<Self> {
        let storage = match format {
            QuantizedFormat::ScaledF8E4M3FN => Storage::E4M3FN,
            QuantizedFormat::ScaledF8E5M2 => Storage::E5M2,
            QuantizedFormat::BlockScaledF8E4M3FN(layout) => match layout.grid {
                Fp8Grid::Row32 => Storage::Mx,
                _ => Storage::Grid,
            },
            _ => return None,
        };
        let precision = match dtype {
            DType::F32 => Precision::F32,
            DType::F16 => Precision::F16,
            DType::BF16 => Precision::BF16,
            _ => return None,
        };
        Some(Self {
            offset,
            storage,
            precision,
        })
    }

    #[inline(always)]
    unsafe fn read(self, source: impl Memory<u8>, index: usize) -> f32 {
        let index = self.offset as usize + index;
        // The launch-uniform choices apply only to the decoder. They do not
        // multiply the number of GEMM schedules by the number of codecs.
        let value: f32 = unsafe {
            match self.storage {
                Storage::E4M3FN => decode::<ScaledF8E4M3FN, _>(source, index),
                Storage::E5M2 => decode::<ScaledF8E5M2, _>(source, index),
                Storage::Grid | Storage::Mx => decode::<BlockScaledF8E4M3FN, _>(source, index),
            }
        };
        match self.precision {
            Precision::F32 => value,
            Precision::F16 => F16::from_f32(value).to_f32(),
            Precision::BF16 => BF16::from_f32(value).to_f32(),
        }
    }
}

// SAFETY: source starts at the validated header and index is an absolute
// code offset, including view origin, batch and both matrix strides.
#[inline(always)]
unsafe fn decode<B: IndexedDecode<D>, D: MemoryValue>(source: impl Memory<u8>, index: usize) -> D {
    let payload = source.offset_elements(B::HEADER_BYTES).cast::<B>();
    unsafe { Decoded::<B, D, _, _>::new(payload, source.cast()).read(index) }
}

// SAFETY: the default gather masks padding before decoding any weight.
unsafe impl Stage for Fp8Weight {
    type Source = u8;
    type Staged = f32;
    const PAD: f32 = 0.;

    #[inline(always)]
    unsafe fn load(self, source: impl Memory<u8>, origin: usize, offset: u32) -> f32 {
        unsafe { self.read(source, origin + offset as usize) }
    }
}

#[derive(Clone, Copy)]
struct Mx(usize);

// SAFETY: only the Row32 BF16 entry uses this stage, with the same masked
// gather and original allocation as the other grid products.
unsafe impl Stage for Mx {
    type Source = u8;
    type Staged = BF16;
    const PAD: BF16 = BF16::from_bits(0);

    #[inline(always)]
    unsafe fn load(self, source: impl Memory<u8>, origin: usize, offset: u32) -> BF16 {
        unsafe { decode::<BlockScaledF8E4M3FN, _>(source, self.0 + origin + offset as usize) }
    }
}

/// `gemm.rhs` is the aligned start of the entire encoded allocation, including
/// its header. The header and backing must match `weight` and cover every
/// addressed code and scale, including broadcast and cropped views. Both K
/// strides are one. Otherwise meet [`gemm::product`]'s single-plane contract.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Fp8WeightArgs<T> {
    pub gemm: GemmArgs<T, u8>,
    pub weight: Fp8Weight,
}

#[cfg(clumsy_host)]
pub trait Fp8WeightProduct: Sized {
    /// No fused entry for short or strided contractions. In that case the
    /// caller decodes once at the weight's working dtype and uses dense GEMM.
    fn select(&self) -> Option<TypedKernel<Self>>;
}

const TILE: Panels = Panels::new(gemm::SMALL, gemm::SMALL, false);

#[cfg(clumsy_host)]
#[derive(Clone, Copy, PartialEq)]
enum Worker {
    Vector,
    Tiled,
    Matrix,
}

#[cfg(clumsy_host)]
impl<T: Scalar> Fp8WeightArgs<T> {
    fn worker(&self) -> Option<Worker> {
        let args = &self.gemm;
        if args.k < 64 || args.lhs_strides[1] != 1 || args.rhs_strides[0] != 1 {
            return None;
        }
        Some(if args.m < 16 {
            Worker::Vector
        } else if T::DTYPE == DType::BF16
            && self.weight.storage == Storage::Mx
            && self.weight.precision == Precision::BF16
        {
            Worker::Matrix
        } else {
            Worker::Tiled
        })
    }

    fn check(&self, expected: Worker) -> Result<(), LaunchError> {
        let args = &self.gemm;
        if args.len == 0 {
            return Ok(());
        }
        if self.worker() != Some(expected) || !args.rhs.is_aligned_by(16) {
            return Err(LaunchError::InvalidWork(
                "ineligible FP8 weight entry or unaligned header",
            ));
        }
        let last = gemm::last_offset(args.k, args.n, args.rhs_strides);
        if args.len > isize::MAX as u64 / size_of::<T>() as u64
            || self.weight.offset.saturating_add(last) >= isize::MAX as u64
        {
            return Err(LaunchError::ArithmeticOverflow);
        }
        Ok(())
    }
}

#[clumsy_compute::kernel(plan)]
fn admit_vector<T: Scalar>(args: &Fp8WeightArgs<T>) -> Result<u64, LaunchError> {
    args.check(Worker::Vector)?;
    let batches = gemm::batches(&args.gemm)?;
    Ok(vector::Layout::new(&args.gemm).jobs(batches, 1))
}

#[clumsy_compute::kernel(plan)]
fn plan_vector<T: Scalar>(args: &Fp8WeightArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let jobs = admit_vector(args)?;
    if jobs == 0 {
        return Ok(clumsy_compute::launch::LaunchDecision::Skip);
    }
    let lanes = gemm::native_lanes(context.gpu)?;
    let work = jobs
        .checked_mul(WORKGROUP_SIZE as u64)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    clumsy_compute::launch::LaunchPlan::subgroups(work, WORKGROUP_SIZE as u32 / lanes, jobs, 0, context)
}

#[clumsy_compute::kernel(plan)]
fn admit_tile<T: Scalar, S: Scalar>(args: &Fp8WeightArgs<T>) -> Result<u64, LaunchError> {
    args.check(if S::DTYPE == DType::BF16 {
        Worker::Matrix
    } else {
        Worker::Tiled
    })?;
    gemm::jobs(&args.gemm, TILE)
}

#[clumsy_compute::kernel(plan)]
fn plan_tile<T: Scalar, S: Scalar>(args: &Fp8WeightArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let jobs = admit_tile::<T, S>(args)?;
    if jobs != 0 {
        gemm::native_lanes(context.gpu)?;
    }
    gemm::plan_tile::<S>(jobs, TILE, WORKGROUP_SIZE, context)
}

macro_rules! tiled {
    ($name:ident, $input:ty, $cell:ty, $unit:ty, $weight:ident => $stages:expr) => {
        /// Decode once per staged weight and reuse across the activation tile.
        /// # Safety
        /// Meet [`Fp8WeightArgs`]'s memory contract and the entry's admission or launch plan.
        #[clumsy_compute::kernel(admit = admit_tile::<$input, $cell>, launch = plan_tile::<$input, $cell>, max_threads = WORKGROUP_SIZE, target_registers_per_thread = 128)]
        pub unsafe fn $name(args: Fp8WeightArgs<$input>) {
            const SIZE: usize = TILE.elements();
            let $weight = args.weight;
            unsafe {
                gemm::LaunchShared::<$cell>::first(SIZE).with_scratch::<SIZE>(|a| {
                    let b = a.offset_elements(SIZE / 2);
                    gemm::product::<
                        $unit,
                        _,
                        _,
                        _,
                        _,
                        _,
                        { TILE.rows },
                        { TILE.cols },
                        { TILE.depth },
                        WORKGROUP_SIZE,
                        1,
                        false,
                        false,
                    >(args.gemm, 1, a, b, $stages, gemm::Accumulate, |sum, _| {
                        gemm::epilogue::cells(sum, |value: f32, _| value.conv::<$input>())
                    });
                });
            }
        }
    };
}

macro_rules! entries {
    ($name:ident, $input:ty, $matrix:expr) => {
        paste::paste! {
            /// One 32-lane reduction per output, with on-load weight reconstruction.
            /// # Safety
            /// Meet [`Fp8WeightArgs`]'s memory contract and the entry's admission or launch plan.
            #[clumsy_compute::kernel(admit = admit_vector::<$input>, launch = plan_vector::<$input>, max_threads = WORKGROUP_SIZE)]
            pub unsafe fn [<clumsy_gemm_ $name _fp8_mmvq>](args: Fp8WeightArgs<$input>) {
                let g = &args.gemm;
                unsafe {
                    vector::reduce::<f32, _, 1, 1>(
                        g, vector::Layout::new(g),
                        |a, b| ([g.lhs.get(a).conv()], [args.weight.read(g.rhs, b)]),
                        |sum, _| sum.conv(),
                    );
                }
            }

            tiled!([<clumsy_gemm_ $name _fp8_mmq>], $input, f32, gemm::SmallAlu,
                weight => (super::Widen::<$input, f32>::default(), weight));

            #[cfg(clumsy_host)]
            impl Fp8WeightProduct for Fp8WeightArgs<$input> {
                fn select(&self) -> Option<TypedKernel<Self>> {
                    match self.worker()? {
                        Worker::Vector => Some([<clumsy_gemm_ $name _fp8_mmvq>]::TYPED),
                        Worker::Tiled => Some([<clumsy_gemm_ $name _fp8_mmq>]::TYPED),
                        Worker::Matrix => $matrix,
                    }
                }
            }
        }
    };
}

tiled!(clumsy_gemm_bf16_mxfp8, BF16, BF16, gemm::Registers<gemm::BF16Step, 1, 1>,
    weight => (gemm::Identity::<BF16>::default(), Mx(weight.offset as usize)));
entries!(f32, f32, None);
entries!(f16, F16, None);
entries!(bf16, BF16, Some(clumsy_gemm_bf16_mxfp8::TYPED));
