//! Shared author-side commands. Workspace frontends add only their input policy.
use clap::{
    Parser,
    Subcommand,
};
use std::path::Path;

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Build and validate downstream Clumsy kernel artifacts without a GPU"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Task,
}
#[derive(Subcommand, Debug)]
pub enum Task {
    /// Build Rust kernel crates or PTX as CUDA cubins for explicit targets.
    #[command(after_help=crate::cuda::HELP)]
    Cuda(crate::cuda::Options),
    /// Build native AMD images for explicit gfx processors.
    Amdgpu(crate::amdgpu::Options),
    /// Build resource-rooted Rust kernels as validated SPIR-V and WGSL.
    #[cfg(feature = "spirv")]
    Spirv(crate::shader_build::Options),
    /// Print device compiler flags for an explicit target without building.
    Rustflags(crate::rustflags::PrintRustflags),
    /// Print Cargo configuration for an explicit downstream CUDA target.
    PrintConfig(crate::cuda_config::PrintConfig),
}
impl Task {
    pub fn run(self, root: &Path) -> anyhow::Result<()> {
        match self {
            Self::Cuda(options) => crate::cuda::build(root, options),
            Self::Amdgpu(options) => crate::amdgpu::build(root, options).map(|_| ()),
            #[cfg(feature = "spirv")]
            Self::Spirv(options) => crate::shader_build::build(root, options),
            Self::Rustflags(options) => {
                print!("{}", options.render()?);
                Ok(())
            }
            Self::PrintConfig(options) => {
                print!("{}", options.render());
                Ok(())
            }
        }
    }
}
