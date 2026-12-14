//! A grouped model with twenty weights, bounded reusable staging, and cache reuse.
//! Creates a small example checkpoint in the supplied output directory.
mod example {
    use clumsy_nn::*;
    use std::path::Path;
    struct Expert {
        layers: Vec<Linear>,
        group: Option<ExecutionGroup>,
    }
    impl Expert {
        async fn new(vb: VarBuilder, count: usize) -> Result<Self> {
            vb.with_group("expert", async |vb| {
                let mut layers = Vec::with_capacity(count);
                for i in 0..count {
                    layers.push(linear(2, 2, vb.pp(i)).await?);
                }
                Ok(Self {
                    layers,
                    group: vb.execution_group()?,
                })
            })
            .await
        }
    }
    impl ModuleImpl for Expert {
        type Parameters = [Tensor; 1];
        type Output = Tensor;
        fn parameter_names() -> &'static [&'static str] {
            &["input"]
        }
        fn execution_group(&self) -> Option<&ExecutionGroup> {
            self.group.as_ref()
        }
        fn validate_placement_inputs(&self, [input]: &Self::Parameters) -> Result<()> {
            anyhow::ensure!(
                input.dtype() == DType::F32 && input.layout().rank() == 2 && input.layout().dim(1) == 2,
                "expert expects F32 rows of width two"
            );
            Ok(())
        }
        async fn forward_impl_t(&self, [input]: &Self::Parameters, train: bool) -> Result<Tensor> {
            let mut layers = self.layers.iter();
            let mut output = layers.next().unwrap().forward_single_t(input, train).await?;
            for layer in layers {
                output = output.add(&layer.forward_single_t(input, train).await?).await?;
            }
            Ok(output)
        }
    }
    async fn write_example(path: &Path) -> Result<()> {
        let store = VarStore::new();
        for (expert, count) in [("large", 10), ("small", 1)] {
            for i in 0..count {
                let k = (i + 1) as f32;
                store.insert_parameter(
                    &format!("{expert}.{i}.weight"),
                    TensorMut::from_slice(&[k, 0., 0., k], &[2, 2])?,
                )?;
                store.insert_parameter(&format!("{expert}.{i}.bias"), TensorMut::from_slice(&[k, k], &[2])?)?;
            }
        }
        store.save(path).await
    }
    pub fn run() -> Result<()> {
        // The entry point owns the local executor and its I/O driver.
        clumsy_runtime::run(async {
            let mut args = std::env::args_os().skip(1);
            let directory = args
                .next()
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| "target/concurrent-loading-example".into());
            anyhow::ensure!(args.next().is_none(), "usage: concurrent_loading [output-directory]");
            std::fs::create_dir_all(&directory)?;
            let path = directory.join("weights.safetensors");
            write_example(&path).await?;
            let device = Device::from_env()?;
            let placement = Placement::new(
                SourceArchive::open(&path).await?,
                vec![PlacementOwner::new("compute", device.clone(), 240)],
            )?;
            let variables = placement.builder(DType::F32)?;
            let large = Expert::new(variables.pp("large"), 10).await?;
            let small = Expert::new(variables.pp("small"), 1).await?;
            let input = Tensor::from_slice_on(&[2f32, 3.], &[1, 2], &device).await?;
            let loader = WeightLoader::new(
                placement.clone(),
                LoadOptions {
                    slot_bytes: 16,
                    slots_per_owner: 4,
                },
            )
            .await?;
            placement.resolve(Some(&PlacementProfile {
                default_residency: Residency::Streamed,
                staging_bytes: Some(64),
                ..Default::default()
            }))?;
            for (name, expert, expected) in [
                ("large", &large, [165., 220.]),
                ("small", &small, [3., 4.]),
                ("large again", &large, [165., 220.]),
            ] {
                let output = loader
                    .forward_single(expert, &input)
                    .await?
                    .to_device(&Device::Cpu)
                    .await?;
                assert_eq!(output.as_slice::<f32>()?, expected);
                println!("{name}: {:?}", &*output.as_slice::<f32>()?);
            }
            let stats = loader.stats()?;
            let cache = placement.stats()?;
            println!(
                "Staging: {:?} bytes; source bytes read: {}; reused allocations: {}",
                stats.staging_bytes, cache.source.payload_bytes, cache.cache.reused_allocations
            );
            placement.trim_evictable().await?;
            Ok(())
        })
    }
}
fn main() -> clumsy_nn::Result<()> {
    example::run()
}
