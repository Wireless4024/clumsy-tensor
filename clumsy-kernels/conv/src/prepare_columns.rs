use crate::{
    Patch1dConfig,
    Patch2dConfig,
    columns::ColumnsArgs,
};
use clumsy_compute::{
    DynLayout,
    LayoutError,
    element::window::Axis,
    memory::Global,
};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ColumnError {
    #[error("{0}")]
    Layout(#[from] LayoutError),
    #[error("image/column rank does not match the requested spatial operation")]
    Rank,
    #[error("patch kernel, stride and dilation dimensions must be positive")]
    Configuration,
    #[error("columns must have shape [batch, channels * kernel_area, number_of_windows]")]
    Shape,
}
fn geometry(size: [usize; 2], c: Patch2dConfig) -> Result<([usize; 2], usize, usize), ColumnError> {
    if !crate::admission::valid_window(
        c.kernel.map(|n| n as u64),
        c.stride.map(|n| n as u64),
        c.dilation.map(|n| n as u64),
    ) {
        return Err(ColumnError::Configuration);
    }
    let area = c.kernel[0]
        .checked_mul(c.kernel[1])
        .ok_or(LayoutError::ArithmeticOverflow)?;
    let mut grid = [0; 2];
    for a in 0..2 {
        let effective = Axis::effective_kernel(c.kernel[a], c.dilation[a]).ok_or(LayoutError::ArithmeticOverflow)?;
        let axis = unsafe { Axis::new_unchecked(c.stride[a], c.dilation[a], c.padding[a][0]) };
        grid[a] = axis
            .checked_output_len(size[a], effective, c.padding[a][1])
            .ok_or(LayoutError::ArithmeticOverflow)?;
    }
    let windows = grid[0].checked_mul(grid[1]).ok_or(LayoutError::ArithmeticOverflow)?;
    Ok((grid, area, windows))
}
/// Shared 2D descriptor also represents 1D with height/kernel-height one.
/// Image source strides are NCHW; column source strides occupy the first three
/// slots for `[N,C*kernel_area,windows]`. No Tensor data is materialized here.
pub struct PreparedColumns {
    output: DynLayout,
    image_size: [usize; 2],
    grid: [usize; 2],
    channels: usize,
    source_strides: [u64; 4],
    config: Patch2dConfig,
}
impl PreparedColumns {
    pub fn unfold2d(source: &DynLayout, config: Patch2dConfig) -> Result<Self, ColumnError> {
        if source.rank() != 4 {
            return Err(ColumnError::Rank);
        }
        let image_size = [source.dim(2), source.dim(3)];
        let (grid, area, windows) = geometry(image_size, config)?;
        let channels = source.dim(1);
        let rows = channels.checked_mul(area).ok_or(LayoutError::ArithmeticOverflow)?;
        let output = DynLayout::contiguous(&[source.dim(0), rows, windows])?;
        let source_strides = crate::kernel_strides(source);
        Ok(Self {
            output,
            image_size,
            grid,
            channels,
            source_strides,
            config,
        })
    }
    pub fn unfold1d(source: &DynLayout, config: Patch1dConfig) -> Result<Self, ColumnError> {
        if source.rank() != 3 {
            return Err(ColumnError::Rank);
        }
        let image = DynLayout::strided(
            &[source.dim(0), source.dim(1), 1, source.dim(2)],
            &[source.stride(0), source.stride(1), 0, source.stride(2)],
        )?;
        Self::unfold2d(&image, config.spatial())
    }
    pub fn fold2d(source: &DynLayout, image_size: [usize; 2], config: Patch2dConfig) -> Result<Self, ColumnError> {
        if source.rank() != 3 {
            return Err(ColumnError::Rank);
        }
        let (grid, area, windows) = geometry(image_size, config)?;
        if !source.dim(1).is_multiple_of(area) || source.dim(2) != windows {
            return Err(ColumnError::Shape);
        }
        let channels = source.dim(1) / area;
        let output = DynLayout::contiguous(&[source.dim(0), channels, image_size[0], image_size[1]])?;
        let source_strides = crate::kernel_strides(source);
        Ok(Self {
            output,
            image_size,
            grid,
            channels,
            source_strides,
            config,
        })
    }
    pub fn fold1d(source: &DynLayout, length: usize, config: Patch1dConfig) -> Result<Self, ColumnError> {
        let mut p = Self::fold2d(source, [1, length], config.spatial())?;
        p.output = DynLayout::contiguous(&[source.dim(0), p.channels, length])?;
        Ok(p)
    }
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn into_output_layout(self) -> DynLayout {
        self.output
    }
    pub fn bind<T>(&self, source: *const T, output: *mut T) -> ColumnsArgs<T> {
        ColumnsArgs {
            source: Global::new(source),
            output: Global::new_mut(output),
            len: self.output.numel() as u64,
            channels: self.channels as u64,
            image_size: self.image_size.map(|n| n as u64),
            grid: self.grid.map(|n| n as u64),
            kernel: self.config.kernel.map(|n| n as u64),
            stride: self.config.stride.map(|n| n as u64),
            dilation: self.config.dilation.map(|n| n as u64),
            padding_before: self.config.padding.map(|p| p[0] as u64),
            source_strides: self.source_strides,
        }
    }
}
