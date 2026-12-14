//! Exercise the host build adapter at its own packaging layer.
#![cfg(feature = "hip")]
fn amd_rebuild(gfx: &str) -> String {
    format!("cargo xtask amdgpu --family binary --gfx {gfx}")
}
#[allow(dead_code)]
#[path = "../build/hip.rs"]
mod hip;
