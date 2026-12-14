use crate::{
    Resize2dMode,
    resize::Resize2dArgs,
};
use clumsy_compute::{
    DynLayout,
    LayoutError,
    memory::Global,
};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ResizeError {
    #[error("{0}")]
    Layout(#[from] LayoutError),
    #[error("image resizing requires rank-four NCHW input")]
    Rank,
    #[error("a nonempty resized image needs nonempty input spatial dimensions")]
    EmptySource,
    #[error("bilinear spatial dimensions must not exceed the exact F64 integer range")]
    CoordinatePrecision,
}
/// Output size and sampling extents are validated before any payload is read.
pub struct PreparedResize2d {
    output: DynLayout,
    input_size: [usize; 2],
    strides: [u64; 4],
    mode: Resize2dMode,
}
impl PreparedResize2d {
    pub fn new(source: &DynLayout, size: [usize; 2], mode: Resize2dMode) -> Result<Self, ResizeError> {
        if source.rank() != 4 {
            return Err(ResizeError::Rank);
        }
        let output = DynLayout::contiguous(&[source.dim(0), source.dim(1), size[0], size[1]])?;
        let input_size = [source.dim(2), source.dim(3)];
        if !output.is_empty() {
            if input_size.contains(&0) {
                return Err(ResizeError::EmptySource);
            }
            match mode {
                Resize2dMode::Nearest => {
                    for a in 0..2 {
                        (size[a] - 1)
                            .checked_mul(input_size[a])
                            .ok_or(LayoutError::ArithmeticOverflow)?;
                    }
                }
                Resize2dMode::Bilinear { .. } => {
                    if input_size.into_iter().chain(size).any(|n| n as u64 > (1u64 << 53)) {
                        return Err(ResizeError::CoordinatePrecision);
                    }
                }
            }
        }
        let strides = crate::kernel_strides(source);
        Ok(Self {
            output,
            input_size,
            strides,
            mode,
        })
    }
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn into_output_layout(self) -> DynLayout {
        self.output
    }
    pub fn bind<T>(&self, source: *const T, output: *mut T) -> Resize2dArgs<T> {
        let scales = if !self.output.is_empty()
            && let Resize2dMode::Bilinear { align_corners } = self.mode
        {
            core::array::from_fn(|a| crate::resize::scale(self.input_size[a], self.output.dim(a + 2), align_corners))
        } else {
            [(0., 0.); 2]
        };
        Resize2dArgs {
            source: Global::new(source),
            output: Global::new_mut(output),
            len: self.output.numel() as u64,
            input_size: self.input_size.map(|n| n as u64),
            output_size: [self.output.dim(2) as u64, self.output.dim(3) as u64],
            channels: self.output.dim(1) as u64,
            source_strides: self.strides,
            align_corners: u32::from(matches!(self.mode, Resize2dMode::Bilinear { align_corners: true })),
            reserved: 0,
            scale_f32: scales.map(|s| s.0),
            scale_f64: scales.map(|s| s.1),
            batches: self.output.dim(0) as u64,
        }
    }
}
