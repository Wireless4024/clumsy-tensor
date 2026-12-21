use std::process::ExitCode;

fn main() -> anyhow::Result<ExitCode> {
    // Distinguish an unavailable adapter from a compilation or driver error.
    Ok(if clumsy_wgpu_backend::verify_pipelines()? {
        ExitCode::SUCCESS
    } else {
        eprintln!("No hardware adapter with Vulkan SPIR-V passthrough");
        ExitCode::from(77)
    })
}
