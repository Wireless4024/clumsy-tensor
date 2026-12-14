//! Convolution kernels with an ordered direct path on CPU/CUDA/HIP. Fast
//! pointwise contractions use cooperative row reductions or shared BF16 tiles;
//! the matrix path stages existing operands without an im2col allocation.
#![no_std]
#![feature(stmt_expr_attributes)]
#![cfg_attr(clumsy_cuda, feature(abi_ptx))]
#![cfg_attr(clumsy_hip, feature(abi_gpu_kernel))]
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

clumsy_compute::device_runtime!();
#[cfg(test)]
extern crate std;
mod admission;
pub mod arguments;
pub mod backward;
pub mod bicubic;
#[cfg(test)]
mod capabilities;
pub mod columns;
pub mod conv2d;
pub mod exports;
#[cfg(not(clumsy_spirv))]
mod pointwise;
pub mod pool;
pub mod pool_backward;
pub mod reference;
pub mod resize;
pub mod resize_backward;
pub mod transpose1d;
pub mod transpose2d;

clumsy_compute::__cfg_if! {
    if #[cfg(all(feature = "alloc", not(any(clumsy_cuda, clumsy_hip))))] {
        /// Empty layouts and unused packet slots have zero strides.
        fn kernel_strides<const R: usize>(layout: &clumsy_compute::DynLayout) -> [u64; R] {
            core::array::from_fn(|axis| {
                if layout.is_empty() || axis >= layout.rank() {
                    0
                } else {
                    layout.stride(axis) as u64
                }
            })
        }
        mod prepare;
        pub use prepare::{
            ConvError,
            PreparedConv1d,
        };
        mod prepare2d;
        pub use prepare2d::PreparedConv2d;
        mod prepare_transpose1d;
        pub use prepare_transpose1d::PreparedConvTranspose1d;
        mod prepare_transpose2d;
        pub use prepare_transpose2d::PreparedConvTranspose2d;
        mod prepare_pool;
        pub use prepare_pool::{
            PoolError,
            PreparedPool2d,
        };
        mod prepare_resize;
        pub use prepare_resize::{
            PreparedResize2d,
            ResizeError,
        };
        mod prepare_bicubic;
        pub use prepare_bicubic::{
            BicubicCoefficients,
            BicubicError,
            BicubicPlan,
        };
        mod prepare_columns;
        pub use prepare_columns::{
            ColumnError,
            PreparedColumns,
        };
    }
}

/// NCL patch extraction/folding; defaults to unit stride/dilation and no padding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Patch1dConfig {
    pub kernel: usize,
    pub stride: usize,
    pub dilation: usize,
    pub padding: [usize; 2],
}
impl Patch1dConfig {
    pub const fn new(kernel: usize) -> Self {
        Self {
            kernel,
            stride: 1,
            dilation: 1,
            padding: [0; 2],
        }
    }
    #[cfg(all(feature = "alloc", not(any(clumsy_cuda, clumsy_hip))))]
    pub(crate) fn spatial(self) -> Patch2dConfig {
        Patch2dConfig {
            kernel: [1, self.kernel],
            stride: [1, self.stride],
            dilation: [1, self.dilation],
            padding: [[0, 0], self.padding],
        }
    }
}
/// NCHW patches. Spatial arrays use height/width; padding is top/bottom then left/right.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Patch2dConfig {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [[usize; 2]; 2],
}
impl Patch2dConfig {
    pub const fn new(kernel: [usize; 2]) -> Self {
        Self {
            kernel,
            stride: [1; 2],
            dilation: [1; 2],
            padding: [[0; 2]; 2],
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Resize2dMode {
    Nearest,
    Bilinear { align_corners: bool },
}

/// Full-window NCHW pooling, without padding or dilation. `new(kernel)` uses
/// nonoverlapping windows by setting stride equal to the rectangular kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Pool2dConfig {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
}
impl Pool2dConfig {
    pub const fn new(kernel: [usize; 2]) -> Self {
        Self { kernel, stride: kernel }
    }
}

/// Virtual zero padding; no padded input allocation. Causal resolves to
/// `[dilation * (kernel_length - 1), 0]` during checked shape preparation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Conv1dPadding {
    Explicit([usize; 2]),
    Causal,
}
impl Default for Conv1dPadding {
    fn default() -> Self {
        Self::Explicit([0, 0])
    }
}

/// NCL input, OIK weights with I = input channels / groups. Defaults to an
/// unpadded stride-one, dilation-one, single-group cross-correlation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Conv1dConfig {
    pub padding: Conv1dPadding,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
}
impl Default for Conv1dConfig {
    fn default() -> Self {
        Self {
            padding: Conv1dPadding::default(),
            stride: 1,
            dilation: 1,
            groups: 1,
        }
    }
}

/// NCHW input, OIHW weights with I = input channels / groups. Padding is
/// `[[top,bottom],[left,right]]`; stride/dilation are `[height,width]`.
/// Defaults to no padding, unit stride/dilation and one group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Conv2dConfig {
    pub padding: [[usize; 2]; 2],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}
impl Default for Conv2dConfig {
    fn default() -> Self {
        Self {
            padding: [[0; 2]; 2],
            stride: [1; 2],
            dilation: [1; 2],
            groups: 1,
        }
    }
}

/// NCHW input and IOHW weights. Spatial arrays use height then width; padding
/// crops `[[top,bottom],[left,right]]`. Output padding extends bottom/right.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConvTranspose2dConfig {
    pub padding: [[usize; 2]; 2],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub output_padding: [usize; 2],
    pub groups: usize,
}
impl Default for ConvTranspose2dConfig {
    fn default() -> Self {
        Self {
            padding: [[0; 2]; 2],
            stride: [1; 2],
            dilation: [1; 2],
            output_padding: [0; 2],
            groups: 1,
        }
    }
}

/// NCL input, IOK weights with O = output channels / groups. Padding crops
/// `[left,right]` from the expanded domain; output_padding extends its right
/// boundary before cropping, and must be smaller than stride or dilation.
/// Empty spatial input or a fully cropped domain gives zero output length.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConvTranspose1dConfig {
    pub padding: [usize; 2],
    pub output_padding: usize,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
}
impl Default for ConvTranspose1dConfig {
    fn default() -> Self {
        Self {
            padding: [0; 2],
            output_padding: 0,
            stride: 1,
            dilation: 1,
            groups: 1,
        }
    }
}
