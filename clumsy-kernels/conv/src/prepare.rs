use crate::{
    Conv1dConfig,
    Conv1dPadding,
    arguments::Conv1dArgs,
};
use clumsy_compute::{
    DynLayout,
    LayoutError,
    element::window::Axis,
    memory::Global,
};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ConvError {
    #[error("{0}")]
    Layout(#[from] LayoutError),
    #[error("convolution input and weight ranks must match the requested spatial dimensionality")]
    Rank,
    #[error("convolution strides, dilations, groups and kernel dimensions must be positive")]
    Configuration,
    #[error(
        "convolution input channels must equal weight channels times groups, and output channels must divide into groups"
    )]
    Channels,
    #[error("transposed convolution input channels must match the first weight axis and divide into groups")]
    TransposeChannels,
    #[error("output_padding must be smaller than stride or dilation")]
    OutputPadding,
}
/// Shape-only preparation. No input values, pointers, device state or temporary
/// convolution workspace are needed. Empty operands' unused strides are zeroed.
pub struct PreparedConv1d {
    output: DynLayout,
    source_strides: [u64; 3],
    weight_strides: [u64; 3],
    input_length: usize,
    input_channels: usize,
    kernel_length: usize,
    padding: [usize; 2],
    config: Conv1dConfig,
}
impl PreparedConv1d {
    pub fn new(source: &DynLayout, weight: &DynLayout, config: Conv1dConfig) -> Result<Self, ConvError> {
        if source.rank() != 3 || weight.rank() != 3 {
            return Err(ConvError::Rank);
        }
        let kernel_length = weight.dim(2);
        if config.groups == 0
            || !crate::admission::valid_window([kernel_length as u64], [config.stride as u64], [config.dilation as u64])
        {
            return Err(ConvError::Configuration);
        }
        let input_channels = weight.dim(1);
        let channels = input_channels
            .checked_mul(config.groups)
            .ok_or(LayoutError::ArithmeticOverflow)?;
        if channels != source.dim(1) || !weight.dim(0).is_multiple_of(config.groups) {
            return Err(ConvError::Channels);
        }
        let effective =
            Axis::effective_kernel(kernel_length, config.dilation).ok_or(LayoutError::ArithmeticOverflow)?;
        let padding = match config.padding {
            Conv1dPadding::Explicit(p) => p,
            Conv1dPadding::Causal => [effective - 1, 0],
        };
        let input_length = source.dim(2);
        let axis = unsafe { Axis::new_unchecked(config.stride, config.dilation, padding[0]) };
        let length = axis
            .checked_output_len(input_length, effective, padding[1])
            .ok_or(LayoutError::ArithmeticOverflow)?;
        let output = DynLayout::contiguous(&[source.dim(0), weight.dim(0), length])?;
        Ok(Self {
            output,
            source_strides: crate::kernel_strides(source),
            weight_strides: crate::kernel_strides(weight),
            input_length,
            input_channels,
            kernel_length,
            padding,
            config,
        })
    }
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn into_output_layout(self) -> DynLayout {
        self.output
    }
    pub fn padding(&self) -> [usize; 2] {
        self.padding
    }
    pub fn bind<T>(&self, source: *const T, weight: *const T, output: *mut T) -> Conv1dArgs<T> {
        Conv1dArgs {
            source: Global::new(source),
            weight: Global::new(weight),
            output: Global::new_mut(output),
            len: self.output.numel() as u64,
            input_length: self.input_length as u64,
            output_length: self.output.dim(2) as u64,
            input_channels_per_group: self.input_channels as u64,
            output_channels: self.output.dim(1) as u64,
            output_channels_per_group: (self.output.dim(1) / self.config.groups) as u64,
            kernel_length: self.kernel_length as u64,
            stride: self.config.stride as u64,
            dilation: self.config.dilation as u64,
            padding_left: self.padding[0] as u64,
            source_strides: self.source_strides,
            weight_strides: self.weight_strides,
        }
    }
}
