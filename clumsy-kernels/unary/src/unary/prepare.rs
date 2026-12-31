//! Validate/normalize one input layout before binding CPU or GPU allocations.
use super::UnaryArgs;
use clumsy_compute::{
    Contiguous,
    DynLayout,
    LayoutError,
    RawTensor,
    element::packet::{
        Axes,
        Dividers,
    },
    launch::LaunchError,
    memory::MemoryValue,
    prepared_axes::{
        PreparedAxes,
        contiguous_output,
    },
    raw_tensor::MapWork,
};

pub struct Prepared {
    output: DynLayout,
    metadata: PreparedAxes<1, Axes<4>>,
}
impl Prepared {
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn into_output_layout(self) -> DynLayout {
        self.output
    }
    pub fn metadata(&self) -> &[u8] {
        self.metadata.metadata()
    }
    pub fn bind<T, P, U>(&self, input: *const T, output: *mut U, parameter: P) -> UnaryArgs<T, P, U> {
        let args = UnaryArgs::new(input, output, self.output.numel(), parameter);
        match &self.metadata {
            PreparedAxes::Flat => args,
            PreparedAxes::Inline(axes) => args.with_inline(*axes),
            PreparedAxes::Wide { words, rank } => args.with_strides(words.as_ptr(), *rank),
        }
    }
    /// Layout proof using aligned numerical addresses. The descriptors do not
    /// access storage; actual addresses are resolved at kernel selection/launch.
    pub fn work<T: MemoryValue>(&self) -> Result<MapWork, LaunchError> {
        self.work_for::<T, T>()
    }
    /// Use the actual output element width, including real-valued magnitudes.
    pub fn work_for<T: MemoryValue, U: MemoryValue>(&self) -> Result<MapWork, LaunchError> {
        let len = self.output.numel();
        let output = RawTensor::from_raw_parts_mut(core::ptr::null_mut::<U>(), Contiguous::new(len));
        match &self.metadata {
            PreparedAxes::Flat => {
                RawTensor::from_raw_parts(core::ptr::null::<T>(), Contiguous::new(len)).map_work(&output)
            }
            PreparedAxes::Inline(axes) => {
                let rank = axes.rank();
                let planes = unsafe { axes.inline_planes() };
                RawTensor::from_raw_parts(core::ptr::null::<T>(), (len, (rank, &planes[0]), (rank, &planes[1])))
                    .map_work(&output)
            }
            PreparedAxes::Wide { words, rank } => {
                let (dims, strides) = words.split_at(*rank);
                RawTensor::from_raw_parts(core::ptr::null::<T>(), (len, dims, strides)).map_work(&output)
            }
        }
    }
}
/// Preserve the logical output shape, normalize only iteration metadata.
/// Read-only broadcasts are permitted; output is always fresh dense storage.
pub fn prepare(input: &DynLayout) -> Result<Prepared, LayoutError> {
    let output = contiguous_output::<LayoutError>(input.rank(), |axis| Ok(input.dim(axis)))?;
    let metadata = if output.numel() <= 1 || input.is_contiguous() {
        PreparedAxes::Flat
    } else {
        PreparedAxes::normalized::<6>(
            &output,
            |axis| [input.stride(axis)],
            |dims, [strides]| Axes::inline(dims, [strides], Dividers::CountAndSpans),
        )?
    };
    Ok(Prepared { output, metadata })
}
