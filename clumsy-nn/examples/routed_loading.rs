//! Selected experts with serial loading or explicit bounded read-ahead.
fn main() -> clumsy_nn::Result<()> {
    use clumsy_nn::*;
    clumsy_runtime::run(async {
        let mut args = std::env::args_os().skip(1);
        let directory = args
            .next()
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "target/routed-loading-example".into());
        let mode = args.next().unwrap_or_else(|| "serial".into());
        anyhow::ensure!(
            mode == "serial" || mode == "pipeline" || mode == "pipeline-copy",
            "mode must be serial, pipeline or pipeline-copy"
        );
        let pipeline = mode != "serial";
        let budget = args
            .next()
            .map(|v| v.to_string_lossy().parse::<u64>())
            .transpose()?
            .unwrap_or(if pipeline { 48 } else { 24 });
        anyhow::ensure!(
            args.next().is_none(),
            "usage: routed_loading [directory] [serial|pipeline|pipeline-copy] [weight-budget-bytes]"
        );
        std::fs::create_dir_all(&directory)?;
        let path = directory.join("experts.safetensors");
        let store = VarStore::new();
        for id in 0..4 {
            let k = (id + 1) as f32;
            store.insert_parameter(
                &format!("experts.{id}.weight"),
                TensorMut::from_slice(&[k, 0., 0., k], &[2, 2])?,
            )?;
            store.insert_parameter(&format!("experts.{id}.bias"), TensorMut::from_slice(&[k, k], &[2])?)?;
        }
        store.save(&path).await?;
        let device = Device::from_env()?;
        let placement = Placement::new(
            SourceArchive::open(&path).await?,
            vec![PlacementOwner::new("compute", device.clone(), budget)],
        )?;
        let vb = placement.builder(DType::F32)?;
        let mut experts = Vec::with_capacity(4);
        for id in 0..4 {
            experts.push(linear(2, 2, vb.pp(format!("experts.{id}"))).await?);
        }
        let loader = WeightLoader::new(
            placement.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 2,
            },
        )
        .await?;
        if mode == "pipeline-copy" {
            loader.enable_copy_stream()?;
        }
        placement.resolve(Some(&PlacementProfile {
            default_residency: Residency::Streamed,
            staging_bytes: Some(32),
            ..Default::default()
        }))?;
        let routing = ExpertRouting::new(
            4,
            vec![0, 3, 4],
            vec![
                ExpertChoice { expert: 2, weight: 0.5 },
                ExpertChoice {
                    expert: 0,
                    weight: 0.25,
                },
                ExpertChoice {
                    expert: 2,
                    weight: 0.25,
                },
                ExpertChoice { expert: 1, weight: 1. },
            ],
        )?;
        let input = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], &device).await?;
        let result = if pipeline {
            let (result, stats) = routing.execute_pipelined(&input, 2, 4, &loader, &experts).await?;
            println!(
                "Ahead admissions: {}; serial fallbacks: {}",
                stats.ahead_admissions, stats.capacity_fallbacks
            );
            result
        } else {
            routing
                .execute(&input, 2, 4, async |id, rows: &Tensor| {
                    loader.forward_single(&experts[id], rows).await
                })
                .await?
        };
        let host = result.output.to_device(&Device::Cpu).await?;
        assert_eq!(host.as_slice::<f32>()?, [5., 7.5, 8., 10.]);
        println!(
            "Output: {:?}; expert calls: {}; source bytes: {}",
            &*host.as_slice::<f32>()?,
            result.stats.expert_calls,
            placement.stats()?.source.payload_bytes
        );
        println!("Dedicated upload streams in use: {:?}", loader.stats()?.copy_streams);
        Ok(())
    })
}
