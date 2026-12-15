//! By-value ABI. Every handle addresses a dense array in the same execution space.
use crate::AdamWCoefficients;
use clumsy_compute::{
    TypedKernel,
    memory::{
        Global,
        ReadWrite,
    },
};

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct AdamWArgs {
    pub parameter: Global<f32, ReadWrite>,
    pub first: Global<f32, ReadWrite>,
    pub second: Global<f32, ReadWrite>,
    pub gradient: Global<f32>,
    pub len: u64,
    pub coefficients: AdamWCoefficients,
}
impl AdamWArgs {
    pub fn kernel(&self) -> TypedKernel<Self> {
        crate::exports::clumsy_adamw_f32::TYPED
    }
    #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
    /// # Safety
    /// Arguments satisfy adamw::map's full extent, initialization and alias contract.
    pub unsafe fn dispatch(self) {
        self.kernel().dispatch(self);
    }
}
