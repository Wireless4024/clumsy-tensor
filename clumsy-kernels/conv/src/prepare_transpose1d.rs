use crate::{
    ConvError,
    ConvTranspose1dConfig,
    arguments::ConvTranspose1dArgs,
};
use clumsy_compute::{
    DynLayout,
    LayoutError,
    element::window::Axis,
    memory::Global,
};

/// Shape-only NCL/IOK preparation. Strides remain inline; no payload, scatter
/// workspace or device state is needed. Empty operands have zero unused strides.
pub struct PreparedConvTranspose1d {
    output: DynLayout,
    source_strides: [u64; 3],
    weight_strides: [u64; 3],
    input_length: usize,
    input_channels: usize,
    output_channels_per_group: usize,
    kernel_length: usize,
    config: ConvTranspose1dConfig,
}
impl PreparedConvTranspose1d {
    pub fn new(source: &DynLayout, weight: &DynLayout, config: ConvTranspose1dConfig) -> Result<Self, ConvError> {
        if source.rank() != 3 || weight.rank() != 3 {
            return Err(ConvError::Rank);
        }
        let kernel_length = weight.dim(2);
        if config.groups == 0
            || !crate::admission::valid_window([kernel_length as u64], [config.stride as u64], [config.dilation as u64])
        {
            return Err(ConvError::Configuration);
        }
        if config.output_padding >= config.stride && config.output_padding >= config.dilation {
            return Err(ConvError::OutputPadding);
        }
        if source.dim(1) != weight.dim(0) || !source.dim(1).is_multiple_of(config.groups) {
            return Err(ConvError::TransposeChannels);
        }
        let input_channels = source.dim(1) / config.groups;
        let output_channels_per_group = weight.dim(1);
        let channels = output_channels_per_group
            .checked_mul(config.groups)
            .ok_or(LayoutError::ArithmeticOverflow)?;
        let effective =
            Axis::effective_kernel(kernel_length, config.dilation).ok_or(LayoutError::ArithmeticOverflow)?;
        let input_length = source.dim(2);
        let axis = unsafe { Axis::new_unchecked(config.stride, config.dilation, config.padding[0]) };
        let length = axis
            .checked_transposed_len(input_length, effective, config.padding[1], config.output_padding)
            .ok_or(LayoutError::ArithmeticOverflow)?;
        let output = DynLayout::contiguous(&[source.dim(0), channels, length])?;
        Ok(Self {
            output,
            source_strides: crate::kernel_strides(source),
            weight_strides: crate::kernel_strides(weight),
            input_length,
            input_channels,
            output_channels_per_group,
            kernel_length,
            config,
        })
    }
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn into_output_layout(self) -> DynLayout {
        self.output
    }
    pub fn bind<T>(&self, source: *const T, weight: *const T, output: *mut T) -> ConvTranspose1dArgs<T> {
        ConvTranspose1dArgs {
            source: Global::new(source),
            weight: Global::new(weight),
            output: Global::new_mut(output),
            len: self.output.numel() as u64,
            input_length: self.input_length as u64,
            output_length: self.output.dim(2) as u64,
            input_channels_per_group: self.input_channels as u64,
            output_channels: self.output.dim(1) as u64,
            output_channels_per_group: self.output_channels_per_group as u64,
            kernel_length: self.kernel_length as u64,
            stride: self.config.stride as u64,
            dilation: self.config.dilation as u64,
            padding_left: self.config.padding[0] as u64,
            source_strides: self.source_strides,
            weight_strides: self.weight_strides,
        }
    }
}
