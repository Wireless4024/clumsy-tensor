use crate::{
    Pool2dConfig,
    pool::Pool2dArgs,
};
use clumsy_compute::{
    DynLayout,
    LayoutError,
    element::window::Axis,
    memory::Global,
};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PoolError {
    #[error("{0}")]
    Layout(#[from] LayoutError),
    #[error("Pool2D requires rank-four NCHW input")]
    Rank,
    #[error("pooling kernel and stride dimensions must be positive")]
    Configuration,
}
/// Validates rectangular full windows and all metadata before any payload access.
pub struct PreparedPool2d {
    output: DynLayout,
    source_strides: [u64; 4],
    kernel: [usize; 2],
    stride: [usize; 2],
}
impl PreparedPool2d {
    pub fn new(source: &DynLayout, config: Pool2dConfig) -> Result<Self, PoolError> {
        if source.rank() != 4 {
            return Err(PoolError::Rank);
        }
        if !crate::admission::valid_window(config.kernel.map(|n| n as u64), config.stride.map(|n| n as u64), [1; 2]) {
            return Err(PoolError::Configuration);
        }
        config.kernel[0]
            .checked_mul(config.kernel[1])
            .ok_or(LayoutError::ArithmeticOverflow)?;
        let mut size = [0; 2];
        for (a, length) in size.iter_mut().enumerate() {
            let axis = unsafe { Axis::new_unchecked(config.stride[a], 1, 0) };
            *length = axis
                .checked_output_len(source.dim(a + 2), config.kernel[a], 0)
                .ok_or(LayoutError::ArithmeticOverflow)?;
        }
        let output = DynLayout::contiguous(&[source.dim(0), source.dim(1), size[0], size[1]])?;
        let source_strides = crate::kernel_strides(source);
        Ok(Self {
            output,
            source_strides,
            kernel: config.kernel,
            stride: config.stride,
        })
    }
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn into_output_layout(self) -> DynLayout {
        self.output
    }
    pub fn bind<T>(&self, source: *const T, output: *mut T) -> Pool2dArgs<T> {
        Pool2dArgs {
            source: Global::new(source),
            output: Global::new_mut(output),
            winners: Global::dangling(),
            len: self.output.numel() as u64,
            output_size: [self.output.dim(2) as u64, self.output.dim(3) as u64],
            channels: self.output.dim(1) as u64,
            kernel: self.kernel.map(|n| n as u64),
            stride: self.stride.map(|n| n as u64),
            source_strides: self.source_strides,
        }
    }
}
