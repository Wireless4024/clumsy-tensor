//! Workspace defaults and family selection for the shared CUDA builder.
use crate::Family;
use anyhow::{
    Result,
    ensure,
};
use clap::Args;
use clumsy_kernels_artifact::cuda::{
    self,
    Request,
};
use std::path::Path;

#[derive(Args, Clone, Debug, Eq, PartialEq)]
#[group(id = "WorkspaceCuda")]
pub struct Options {
    #[command(flatten)]
    pub build: cuda::Options,
    /// Built-in families, repeatable or comma-separated; defaults to unary without modules.
    #[arg(long, value_enum, value_delimiter = ',', conflicts_with = "all_families")]
    pub family: Vec<Family>,
    /// Build every built-in family (including GGML with --ggml).
    #[arg(long)]
    pub all_families: bool,
    /// Include packed GGML entries for ggml/nn families.
    #[arg(long)]
    pub ggml: bool,
}
fn requests(root: &Path, options: &Options) -> Result<Vec<Request>> {
    let families = if options.all_families {
        Family::all_for_build(options.ggml).collect()
    } else if options.family.is_empty() && options.build.module.is_empty() {
        vec![Family::Unary]
    } else {
        options.family.clone()
    };
    ensure!(
        !options.ggml || families.iter().any(|f| matches!(f, Family::Ggml | Family::Nn)),
        "--ggml requires --family ggml, nn, or --all-families"
    );
    let mut requests = Vec::new();
    for family in families {
        ensure!(
            !requests
                .iter()
                .any(|request: &Request| request.family.as_deref() == Some(family.name())),
            "duplicate family {}",
            family.name()
        );
        let ggml = family == Family::Ggml || (options.ggml && family == Family::Nn);
        requests.push(Request {
            name: family.name().into(),
            family: Some(family.name().into()),
            path: root.join("clumsy-kernels").join(family.name()).join("Cargo.toml"),
            options: options.build.clone(),
            implicit_features: if ggml {
                vec!["ggml".into()].into_boxed_slice()
            } else {
                Box::new([])
            },
        });
    }
    let mut downstream = options.build.clone();
    if !requests.is_empty() {
        downstream.features.clear();
        downstream.panic_messages = false;
    }
    requests.extend(downstream.requests());
    Ok(requests)
}
pub fn build(root: &Path, mut options: Options) -> Result<()> {
    options.build.locked = true;
    let requests = requests(root, &options)?;
    cuda::build_requests(root, options.build, requests)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    fn parse(args: &[&str]) -> Options {
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            options: Options,
        }
        Cli::try_parse_from(
            ["cuda", "--sm", "89", "--ptx", "8.8"]
                .into_iter()
                .chain(args.iter().copied()),
        )
        .unwrap()
        .options
    }
    #[test]
    fn workspace_defaults_and_mixed_module_policy() {
        let default = requests(Path::new("."), &parse(&[])).unwrap();
        assert_eq!(default[0].family.as_deref(), Some("unary"));
        let options = parse(&[
            "--family",
            "binary",
            "--features",
            "kernel-add",
            "--panic-messages",
            "--module",
            "custom=unused",
        ]);
        let selected = requests(Path::new("."), &options).unwrap();
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].options.features, ["kernel-add"]);
        assert!(selected[0].options.panic_messages);
        assert!(selected[1].options.features.is_empty() && !selected[1].options.panic_messages);
        assert!(requests(Path::new("."), &parse(&["--family", "binary,binary"])).is_err());
        assert!(requests(Path::new("."), &parse(&["--ggml"])).is_err());
        let standalone = requests(
            Path::new("."),
            &parse(&["--module", "custom=unused", "--panic-messages"]),
        )
        .unwrap();
        assert_eq!(standalone.len(), 1);
        assert!(standalone[0].family.is_none() && standalone[0].options.panic_messages);
    }
}
