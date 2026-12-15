//! Shader donor compilation, parallel entry lowering and image-store publication.
use crate::{
    ImageStore,
    SHADER_PROFILE,
    archive::Compression,
    spirv::{
        self,
        BuildSpirv,
    },
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::Args;
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
};

#[derive(Args, Debug, Clone)]
pub struct Options {
    #[command(flatten)]
    pub build: BuildSpirv,
    /// Build a named kernel crate; repeat for additional modules.
    #[arg(long, value_name="NAME=PATH", value_parser=crate::cuda::parse_module)]
    pub module: Vec<(String, PathBuf)>,
    /// Use level-19 zstd with size-based threading instead of development level 9.
    #[arg(long)]
    pub distribution: bool,
    /// Image directory; defaults to the caller's target/kernels/images.
    #[arg(long)]
    pub store: Option<PathBuf>,
}
/// A frontend-selected donor with an explicit output module and build policy.
pub struct Request {
    pub name: Box<str>,
    pub build: BuildSpirv,
}

pub fn build(root: &Path, options: Options) -> Result<()> {
    if options.module.is_empty() {
        ensure!(
            !options.distribution && options.store.is_none(),
            "--distribution and --store require --module NAME=PATH"
        );
        for built in spirv::build(&options.build)? {
            for record in built.records {
                println!("{}", record.spirv.display());
            }
            if let Some(wgsl) = built.wgsl {
                println!("{}", wgsl.display());
            }
        }
        return Ok(());
    }
    ensure!(
        options.build.package.is_none() && options.build.name.is_none() && options.build.manifest_path.is_none(),
        "--module selects manifests and names; do not combine it with --manifest-path, --package or --name"
    );
    let mut requests = Vec::new();
    for (name, path) in &options.module {
        let mut build = options.build.clone();
        build.manifest_path = Some(if path.is_dir() {
            path.join("Cargo.toml")
        } else {
            path.clone()
        });
        let directory = options
            .build
            .target_dir
            .clone()
            .unwrap_or_else(|| root.join("target/kernels/spirv"))
            .join(name);
        build.out_dir = Some(
            options
                .build
                .out_dir
                .as_ref()
                .map(|base| base.join(name))
                .unwrap_or_else(|| directory.join("out")),
        );
        build.target_dir = Some(directory);
        requests.push(Request {
            name: name.as_str().into(),
            build,
        });
    }
    build_requests(root, &options, requests)
}

/// Each donor needs its own `cargo rustc --emit=llvm-bc=…` output. Finish its
/// parallel entry lowering before starting another Cargo process.
pub fn build_requests(root: &Path, options: &Options, requests: Vec<Request>) -> Result<()> {
    ensure!(!requests.is_empty(), "select at least one shader module");
    let mut names = std::collections::HashSet::new();
    for request in &requests {
        crate::validate_module_name(&request.name).map_err(anyhow::Error::msg)?;
        ensure!(names.insert(&request.name), "duplicate shader module {}", request.name);
    }
    let store = options
        .store
        .clone()
        .map(ImageStore::new)
        .unwrap_or_else(|| ImageStore::workspace(root, false));
    let compression = if options.distribution {
        Compression::Distribution {
            workers: options.build.workers()?.try_into()?,
        }
    } else {
        Compression::Development
    };
    // Publication belongs to this batch, after every donor succeeds.
    let mut built = Vec::with_capacity(requests.len());
    for mut request in requests {
        request.build.jobs = options.build.jobs;
        request.build.name = None;
        let entries = spirv::build(&request.build).with_context(|| format!("build {} shaders", request.name))?;
        built.push((request.name, entries));
    }
    fs::create_dir_all(store.directory())?;
    for (name, entries) in built {
        if entries.is_empty() {
            if store.withdraw_shaders(&name, SHADER_PROFILE)? {
                eprintln!("SPIRV_STORE_WITHDRAWN {name}");
            }
            continue;
        }
        let stored = store.publish_shaders(&name, SHADER_PROFILE, &entries, compression)?;
        eprintln!("SPIRV_STORE_PASS {} ({} entries)", stored.path.display(), entries.len());
    }
    Ok(())
}
