//! Install with cargo install --path clumsy-kernels/artifact --features cli.
use clap::{
    Parser,
    Subcommand,
};
#[derive(Parser)]
#[command(
    version,
    about = "Build and validate downstream Clumsy kernel artifacts without a GPU"
)]
struct Cli {
    #[command(subcommand)]
    command: Task,
}
#[derive(Subcommand)]
enum Task {
    /// Print device compiler flags for an explicit target without building.
    Rustflags(clumsy_kernels_artifact::rustflags::PrintRustflags),
    /// Print Cargo configuration for an explicit downstream CUDA target.
    PrintConfig(clumsy_kernels_artifact::cuda_config::PrintConfig),
    /// Compile a no_std Rust library into one validated, exact-target HSA image.
    BuildHsa(clumsy_kernels_artifact::hsa::BuildHsa),
    /// Compile resource-rooted Rust kernels into portable SPIR-V and WGSL.
    #[cfg(feature = "spirv")]
    BuildSpirv(clumsy_kernels_artifact::spirv::BuildSpirv),
}
fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Task::Rustflags(options) => print!("{}", options.render()?),
        Task::PrintConfig(options) => print!("{}", options.render()),
        Task::BuildHsa(options) => {
            for built in clumsy_kernels_artifact::hsa::build_many(&options)? {
                println!("{}", built.path.display());
            }
        }
        #[cfg(feature = "spirv")]
        Task::BuildSpirv(options) => {
            for built in clumsy_kernels_artifact::spirv::build(&options)? {
                for record in &built.records {
                    println!("{}", record.spirv.display());
                }
                if let Some(wgsl) = &built.wgsl {
                    println!("{}", wgsl.display());
                }
            }
        }
    }
    Ok(())
}
