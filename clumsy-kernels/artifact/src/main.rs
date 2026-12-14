//! Install with cargo install --path clumsy-kernels/artifact --features cli.
use clap::Parser;
fn main() -> anyhow::Result<()> {
    clumsy_kernels_artifact::cli::Cli::parse()
        .command
        .run(&std::env::current_dir()?)
}
