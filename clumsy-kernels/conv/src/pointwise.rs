//! Fast pointwise contractions. Narrow physical channel steps use subgroup-owned
//! dots. A BF16 channel projection over a wide spatial plane uses shared
//! matrix panels. Both round once, at the final store.
use crate::arguments::{
    Conv1dArgsView,
    Conv2dArgsView,
    ConvValue,
};
use clumsy_compute::{
    BF16,
    memory::Memory,
    nn::tile::projection,
    ops::NumericalPolicy,
};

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
    Matrix { positions: u64 },
}

#[inline(always)]
fn implementation<T: ConvValue>(args: &impl Conv2dArgsView<T>) -> Implementation {
    let channels = args.input_channels_per_group();
    if cfg!(clumsy_spirv)
        || !matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
        || channels < 32
        || channels > isize::MAX as u64
        || args.kernel_size() != [1, 1]
    {
        return Implementation::Scalar;
    }
    let [h, w] = args.output_size();
    if T::POINTWISE_MATRIX
        && channels >= 64
        && args.output_channels() >= 16
        && args.output_channels() == args.output_channels_per_group()
        && args.input_size() == [h, w]
        && args.stride() == [1, 1]
        && args.padding_before() == [0, 0]
        && args.weight_strides()[1] == 1
        && (h == 1 || w.checked_mul(args.source_strides()[3]) == Some(args.source_strides()[2]))
        && let Some(positions) = h.checked_mul(w)
        && positions >= 16
        && args.output_channels().checked_mul(positions) == Some(args.len())
    {
        return Implementation::Matrix { positions };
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
    match implementation(args) {
        Implementation::Scalar => clumsy_compute::launch::LaunchPlan::elementwise(args.len(), context),
        Implementation::Rows => clumsy_compute::row::plan(args.len(), context),
        Implementation::Matrix { positions } => {
            let jobs = projection::tiles(args.output_channels(), positions);
            let groups = projection::THREADS as u32 / context.gpu.lanes()?.get();
            clumsy_compute::launch::LaunchPlan::subgroups(jobs, groups, jobs, 0, context)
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
    match implementation(args) {
        Implementation::Scalar => false,
        Implementation::Matrix { .. } => {
            // A host built for a different numerical policy may request a
            // direct grid. Only run the collective with its exact geometry.
            #[cfg(any(clumsy_cuda, clumsy_hip))]
            if clumsy_compute::execution::workgroup_size_x() != projection::THREADS as u32 {
                return false;
            }
            unsafe { T::pointwise_matrix(args) };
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

#[inline(always)]
pub(crate) unsafe fn matrix(args: &impl Conv2dArgsView<BF16>) {
    #[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32", clumsy_gfx12_wave32_wmma))]
    type Step = clumsy_compute::nn::tile::mma::Mma<BF16>;
    #[cfg(not(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32", clumsy_gfx12_wave32_wmma)))]
    type Step = clumsy_compute::nn::tile::Fma<f32, 16, 2, 8, BF16>;
    let [h, w] = args.output_size();
    let (m, n, k) = (
        args.output_channels() as usize,
        (h * w) as usize,
        args.input_channels_per_group() as usize,
    );
    let [_, cs, _, xs] = args.source_strides().map(|x| x as usize);
    let ws = args.weight_strides()[0] as usize;
    // Static scratch keeps a direct plan safe even if host and image
    // disagree about Fast. Each plane is one [out,in] × [in,space] product.
    clumsy_compute::with_workgroup_scratch!(|scratch: [BF16; projection::SIZE]| {
        unsafe {
            projection::run::<BF16, Step>(
                [m, n, k],
                scratch,
                |r, d| args.weight().get(r * ws + d),
                |d, c| args.source().get(d * cs + c * xs),
                |r, c, sum| args.output().set(r * n + c, BF16::from_f32(sum)),
            );
        }
    });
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
