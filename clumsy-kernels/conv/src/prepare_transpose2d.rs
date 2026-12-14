use crate::{
    ConvError,
    ConvTranspose2dConfig,
    arguments::ConvTranspose2dArgs,
};
use clumsy_compute::{
    DynLayout,
    LayoutError,
    element::window::Axis,
    memory::Global,
};

/// Checked spatial expansion/cropping without inspecting input values.
pub struct PreparedConvTranspose2d {
    output: DynLayout,
    source_strides: [u64; 4],
    weight_strides: [u64; 4],
    input_size: [usize; 2],
    input_channels: usize,
    output_channels_per_group: usize,
    kernel_size: [usize; 2],
    config: ConvTranspose2dConfig,
}
impl PreparedConvTranspose2d {
    pub fn new(source: &DynLayout, weight: &DynLayout, config: ConvTranspose2dConfig) -> Result<Self, ConvError> {
        if source.rank() != 4 || weight.rank() != 4 {
            return Err(ConvError::Rank);
        }
        let kernel_size = [weight.dim(2), weight.dim(3)];
        if config.groups == 0
            || !crate::admission::valid_window(
                kernel_size.map(|n| n as u64),
                config.stride.map(|n| n as u64),
                config.dilation.map(|n| n as u64),
            )
        {
            return Err(ConvError::Configuration);
        }
        for axis in 0..2 {
            if config.output_padding[axis] >= config.stride[axis]
                && config.output_padding[axis] >= config.dilation[axis]
            {
                return Err(ConvError::OutputPadding);
            }
        }
        if source.dim(1) != weight.dim(0) || !source.dim(1).is_multiple_of(config.groups) {
            return Err(ConvError::TransposeChannels);
        }
        let input_channels = source.dim(1) / config.groups;
        let output_channels_per_group = weight.dim(1);
        let channels = output_channels_per_group
            .checked_mul(config.groups)
            .ok_or(LayoutError::ArithmeticOverflow)?;
        let input_size = [source.dim(2), source.dim(3)];
        let mut size = [0; 2];
        for axis in 0..2 {
            let effective = Axis::effective_kernel(kernel_size[axis], config.dilation[axis])
                .ok_or(LayoutError::ArithmeticOverflow)?;
            let window =
                unsafe { Axis::new_unchecked(config.stride[axis], config.dilation[axis], config.padding[axis][0]) };
            size[axis] = window
                .checked_transposed_len(
                    input_size[axis],
                    effective,
                    config.padding[axis][1],
                    config.output_padding[axis],
                )
                .ok_or(LayoutError::ArithmeticOverflow)?;
        }
        let output = DynLayout::contiguous(&[source.dim(0), channels, size[0], size[1]])?;
        Ok(Self {
            output,
            source_strides: crate::kernel_strides(source),
            weight_strides: crate::kernel_strides(weight),
            input_size,
            input_channels,
            output_channels_per_group,
            kernel_size,
            config,
        })
    }
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn into_output_layout(self) -> DynLayout {
        self.output
    }
    pub fn bind<T>(&self, source: *const T, weight: *const T, output: *mut T) -> ConvTranspose2dArgs<T> {
        ConvTranspose2dArgs {
            source: Global::new(source),
            weight: Global::new(weight),
            output: Global::new_mut(output),
            len: self.output.numel() as u64,
            input_size: self.input_size.map(|n| n as u64),
            output_size: [self.output.dim(2) as u64, self.output.dim(3) as u64],
            input_channels_per_group: self.input_channels as u64,
            output_channels: self.output.dim(1) as u64,
            output_channels_per_group: self.output_channels_per_group as u64,
            kernel_size: self.kernel_size.map(|n| n as u64),
            stride: self.config.stride.map(|n| n as u64),
            dilation: self.config.dilation.map(|n| n as u64),
            padding_before: self.config.padding.map(|p| p[0] as u64),
            source_strides: self.source_strides,
            weight_strides: self.weight_strides,
        }
    }
}
