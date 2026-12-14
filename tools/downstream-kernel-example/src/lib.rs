//! A downstream host library can register typed payloads without depending on the linker crate.
use clumsy_kernels::{
    BackendKey,
    Module,
    Variant,
};

pub struct PtxSource(pub &'static str);

#[clumsy_kernels::module(default)]
fn register_example() -> Module {
    let source = PtxSource(concat!(include_str!("../kernels/write_value.ptx"), "\0"));
    Module::new("write_value").with_variant(Variant::new(BackendKey::CUDA).with_ptx(source.0).with_artifact(source))
}
