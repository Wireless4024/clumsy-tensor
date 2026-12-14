//! Select device artifacts on the standalone Cargo build root. Keeping features
//! on the requested dependency avoids enabling GGML or dtype selectors on siblings.
use std::process::Command;

pub const PACKAGE: &str = "clumsy-kernel-images";

pub fn select(cargo: &mut Command, family: &str, features: &[String]) {
    let image = format!("image-{family}");
    cargo.arg("--features").arg(&image);
    for feature in features {
        let qualified = match feature.split_once('/') {
            Some((package, name)) if package.strip_prefix("clumsy-kernels-") == Some(family) => {
                format!("{image}/{name}")
            }
            Some(_) => feature.clone(),
            None => format!("{image}/{feature}"),
        };
        cargo.arg("--features").arg(qualified);
    }
}
