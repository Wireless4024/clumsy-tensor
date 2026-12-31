//! Fast pointwise contractions. Narrow physical channel steps use subgroup-owned
//! dots; wider BF16 planes use a shared 32-by-16 matrix tile on wave32 targets.
//! Both keep the accumulator wide and convert once at the final output store.
use crate::arguments::{
    Conv1dArgsView,
    Conv2dArgsView,
    ConvValue,
};
use clumsy_compute::{
    memory::Memory,
    ops::NumericalPolicy,
};

pub(crate) const MATRIX_COLUMNS: usize = 16;
const MATRIX_SHARED: clumsy_compute::memory::LaunchShared<clumsy_compute::BF16> =
    clumsy_compute::nn::quantized::matrix::strided_shared::<MATRIX_COLUMNS>();
const MATRIX_WORKGROUP_SIZE: u32 = (clumsy_compute::nn::quantized::matrix::SUBGROUPS * 32) as u32;

pub(crate) struct Lifted1d<'a, A>(pub &'a A);
impl<T, A: Conv1dArgsView<T>> Conv2dArgsView<T> for Lifted1d<'_, A> {
    type SourceMemory = A::SourceMemory;
    type WeightMemory = A::WeightMemory;
    type OutputMemory = A::OutputMemory;
    #[inline(always)]
    fn source(&self) -> Self::SourceMemory {
        self.0.source()
    }
    #[inline(always)]
    fn weight(&self) -> Self::WeightMemory {
        self.0.weight()
    }
    #[inline(always)]
    fn output(&self) -> Self::OutputMemory {
        self.0.output()
    }
    #[inline(always)]
    fn len(&self) -> u64 {
        self.0.len()
    }
    #[inline(always)]
    fn input_size(&self) -> [u64; 2] {
        [1, self.0.input_length()]
    }
    #[inline(always)]
    fn output_size(&self) -> [u64; 2] {
        [1, self.0.output_length()]
    }
    #[inline(always)]
    fn input_channels_per_group(&self) -> u64 {
        self.0.input_channels_per_group()
    }
    #[inline(always)]
    fn output_channels(&self) -> u64 {
        self.0.output_channels()
    }
    #[inline(always)]
    fn output_channels_per_group(&self) -> u64 {
        self.0.output_channels_per_group()
    }
    #[inline(always)]
    fn kernel_size(&self) -> [u64; 2] {
        [1, self.0.kernel_length()]
    }
    #[inline(always)]
    fn stride(&self) -> [u64; 2] {
        [1, self.0.stride()]
    }
    #[inline(always)]
    fn dilation(&self) -> [u64; 2] {
        [1, self.0.dilation()]
    }
    #[inline(always)]
    fn padding_before(&self) -> [u64; 2] {
        [0, self.0.padding_left()]
    }
    #[inline(always)]
    fn source_strides(&self) -> [u64; 4] {
        let [n, c, x] = self.0.source_strides();
        [n, c, 0, x]
    }
    #[inline(always)]
    fn weight_strides(&self) -> [u64; 4] {
        let [o, c, x] = self.0.weight_strides();
        [o, c, 0, x]
    }
}

#[derive(Clone, Copy)]
enum Implementation {
    Scalar,
    Rows,
    Matrix,
}

#[inline(always)]
fn implementation<T: ConvValue>(args: &impl Conv2dArgsView<T>, matrix: bool) -> Implementation {
    let channels = args.input_channels_per_group();
    if cfg!(clumsy_spirv)
        || !matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
        || channels < 32
        || channels > isize::MAX as u64
        || args.kernel_size() != [1, 1]
    {
        return Implementation::Scalar;
    }
    let size = args.output_size();
    if matrix
        && T::POINTWISE_MATRIX
        && channels >= 64
        && args.output_channels() >= 16
        && args.output_channels() == args.output_channels_per_group()
        && args.input_size() == size
        && args.stride() == [1, 1]
        && args.padding_before() == [0, 0]
        && args.weight_strides()[1] == 1
        && (size[0] == 1 || size[1].checked_mul(args.source_strides()[3]) == Some(args.source_strides()[2]))
        && let Some(positions) = size[0].checked_mul(size[1])
        && positions >= 16
        && args.output_channels().checked_mul(positions) == Some(args.len())
        && channels.checked_mul(positions).is_some_and(|n| n <= isize::MAX as u64)
    {
        return Implementation::Matrix;
    }
    // Small physical channel steps keep each subgroup's source transactions compact.
    // Wider NCHW rows already coalesce across outputs in the scalar schedule.
    if args.source_strides()[1] <= 4 && args.weight_strides()[1] <= 1 {
        Implementation::Rows
    } else {
        Implementation::Scalar
    }
}

#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub(crate) fn plan<T: ConvValue>(
    args: &impl Conv2dArgsView<T>,
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::{
        launch::{
            Backend,
            LaunchDecision,
            LaunchPlan,
        },
        matrix::{
            AluBf16,
            CudaBf16,
            MatrixEngine,
        },
        nn::quantized::matrix,
    };
    let matrix_schedule = context.gpu.subgroup_size == 32;
    // A workgroup size of 128 identifies the shared matrix schedule to an image
    // built with Fast, whichever policy built the host. Resource limits may
    // shrink a direct launch to 128, so every direct launch reserves that size.
    let direct = || {
        let direct = LaunchPlan::elementwise(args.len(), context)?;
        if matches!(&direct, LaunchDecision::Run(plan) if plan.config.workgroup_size[0] == MATRIX_WORKGROUP_SIZE) {
            LaunchPlan::linear(args.len(), 64, 4, context)
        } else {
            Ok(direct)
        }
    };
    match implementation(args, matrix_schedule) {
        Implementation::Scalar => direct(),
        Implementation::Rows => clumsy_compute::row::plan(args.len(), context),
        Implementation::Matrix => {
            let size = args.output_size();
            let tiles = args.output_channels().div_ceil(matrix::BM as u64)
                * (size[0] * size[1]).div_ceil(MATRIX_COLUMNS as u64);
            // The N8 CUDA layout uses four accumulator subgroups; the N16 HIP
            // layout uses two. Require two independent accumulator subgroups per
            // compute unit before paying for shared staging and workgroup barriers.
            let (atom_rows, atom_columns) = match context.gpu.backend {
                Backend::Cuda => (CudaBf16::M, CudaBf16::N),
                Backend::Hip => (AluBf16::M, AluBf16::N),
            };
            let accumulator_subgroups = (matrix::BM / atom_rows * (MATRIX_COLUMNS / atom_columns)) as u64;
            let workgroups = tiles
                .min(u64::from(context.gpu.compute_unit_count) * 8)
                .min(u64::from(context.gpu.max_grid(0, MATRIX_WORKGROUP_SIZE)));
            if workgroups * accumulator_subgroups < u64::from(context.gpu.compute_unit_count) * 2 {
                return direct();
            }
            LaunchPlan::subgroups(
                tiles,
                matrix::SUBGROUPS as u32,
                workgroups,
                MATRIX_SHARED.end(),
                context,
            )
        }
    }
}

#[cfg(not(clumsy_spirv))]
#[inline(always)]
pub(crate) unsafe fn dispatch<T: ConvValue<Accumulator: clumsy_compute::subgroup::ShuffleValue>>(
    args: &impl Conv2dArgsView<T>,
) -> bool {
    use clumsy_compute::element::{
        Dense4,
        Strides4,
        window::Axis,
    };
    // Complete wave32 targets and the CPU use the same matrix schedule.
    // The adapter owns native/software selection; host GPU facts do not describe
    // a loaded image's instruction set. Wave64 retains the row/direct schedule.
    match implementation(args, clumsy_compute::subgroup::DEFAULT_LANES == 32) {
        Implementation::Scalar => false,
        Implementation::Matrix => {
            // The planner may choose direct ownership when the matrix grid
            // has too few active subgroups. That launch never uses this workgroup size.
            #[cfg(any(clumsy_cuda, clumsy_hip))]
            if clumsy_compute::execution::workgroup_size_x() != MATRIX_WORKGROUP_SIZE {
                return false;
            }
            T::pointwise_matrix(args);
            true
        }
        Implementation::Rows => {
            let size = args.output_size();
            let stride = args.stride();
            let dilation = args.dilation();
            let padding = args.padding_before();
            map(
                args.source(),
                args.weight(),
                args.output(),
                Geometry {
                    len: args.len() as usize,
                    channels: args.input_channels_per_group() as usize,
                    input: args.input_size().map(|n| n as usize),
                    dense: Dense4::new_unchecked([args.output_channels() as usize, size[0] as usize, size[1] as usize]),
                    per_group: args.output_channels_per_group() as usize,
                    source_strides: Strides4::new(args.source_strides().map(|n| n as usize)),
                    weight_strides: Strides4::new(args.weight_strides().map(|n| n as usize)),
                    axes: core::array::from_fn(|a| {
                        Axis::new_unchecked(stride[a] as usize, dilation[a] as usize, padding[a] as usize)
                    }),
                },
            );
            true
        }
    }
}

#[cfg(not(clumsy_spirv))]
#[inline(always)]
pub(crate) unsafe fn matrix(args: &impl Conv2dArgsView<clumsy_compute::BF16>) {
    use clumsy_compute::{
        matrix::Bf16Engine,
        memory::Global,
        nn::quantized::{
            Matmul,
            matrix,
        },
    };
    let [height, width] = args.output_size().map(|n| n as usize);
    let channels = args.input_channels_per_group() as usize;
    let source = args.source();
    let strides = args.source_strides().map(|n| n as usize);
    let work = Matmul {
        lhs: args.weight(),
        rhs: source.cast::<u8>(),
        output: args.output(),
        axes: Global::<u64>::new(core::ptr::null()),
        len: args.len() as usize,
        m: args.output_channels() as usize,
        n: height * width,
        k: channels,
        lhs_strides: [args.weight_strides()[0] as usize, 1],
        rhs_strides: [strides[1], strides[3]],
        batch_rank: 0,
        rhs_offset: 0,
    };
    MATRIX_SHARED.with_scratch::<{ MATRIX_SHARED.len() }>(
        #[inline(always)]
        |scratch| {
            matrix::run_strided::<Bf16Engine, 1, MATRIX_COLUMNS>(
                &work,
                scratch,
                #[inline(always)]
                |index| source.get(index),
            );
        },
    );
}

#[cfg(not(clumsy_spirv))]
pub(crate) struct Geometry {
    pub len: usize,
    pub channels: usize,
    pub input: [usize; 2],
    pub dense: clumsy_compute::element::Dense4,
    pub per_group: usize,
    pub source_strides: clumsy_compute::element::Strides4,
    pub weight_strides: clumsy_compute::element::Strides4,
    pub axes: [clumsy_compute::element::window::Axis; 2],
}

#[cfg(not(clumsy_spirv))]
#[inline(always)]
pub(crate) unsafe fn map<T: ConvValue<Accumulator: clumsy_compute::subgroup::ShuffleValue>>(
    source: impl clumsy_compute::memory::Memory<T>,
    weight: impl clumsy_compute::memory::Memory<T>,
    output: impl clumsy_compute::memory::Memory<T, Access: clumsy_compute::memory::Writable>,
    geometry: Geometry,
) {
    use clumsy_compute::row::{
        self,
        Value,
    };
    let Geometry {
        len,
        channels,
        input,
        dense,
        per_group,
        source_strides,
        weight_strides,
        axes,
    } = geometry;
    row::each_row(len, channels, || {
        #[inline(always)]
        |index, row| {
            let [batch, channel, y, x] = dense.unravel(index);
            let mut total = Value::splat(T::zero());
            if let (Some(iy), Some(ix)) = (axes[0].source_of(y, 0, input[0]), axes[1].source_of(x, 0, input[1])) {
                let base = Value::splat([
                    source_strides.offset([batch, channel / per_group * channels, iy, ix]),
                    weight_strides.offset([channel, 0, 0, 0]),
                ]);
                let partial = row.fold(
                    base,
                    T::zero(),
                    #[inline(always)]
                    |sum, c, [source_base, weight_base]| {
                        T::accumulate(
                            sum,
                            source.get(source_base + c * source_strides.get(1)),
                            weight.get(weight_base + c * weight_strides.get(1)),
                        )
                    },
                );
                total = row.combine_first(partial, T::combine);
            }
            total.map(T::finish).write_lane(output.offset_elements(index), 0);
        }
    });
}
