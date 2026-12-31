//! Deterministic host routing, exact combine order, and tiny-cache expert waves.

use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use safetensors::tensor::TensorView;
use std::{
    fs,
    path::PathBuf,
};
#[path = "moe/async_routing.rs"]
mod async_routing;
#[path = "moe/pipeline.rs"]
mod pipeline;

fn run(future: impl std::future::Future<Output = Result<()>>) -> Result<()> {
    clumsy_runtime::run(future)
}
fn run_native(future: impl std::future::Future<Output = Result<()>>) -> Result<()> {
    let mut runtime = clumsy_runtime::Runtime::builder()
        .backend(clumsy_runtime::Backend::IoUring)
        .build()?;
    runtime.block_on(future)
}

struct Fixture(PathBuf);
impl Fixture {
    fn new(label: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("clumsy-moe-{}-{label}", std::process::id()));
        fs::create_dir(&path)?;
        let fixture = Self(path);
        let mut data = Vec::new();
        for expert in 0..5 {
            for layer in ["a", "b"] {
                let shift = expert as f32;
                data.push((
                    format!("experts.{expert}.{layer}.weight"),
                    vec![2, 2],
                    [1., 2., 3., 4.].map(f32::to_le_bytes).as_flattened().to_vec(),
                ));
                data.push((
                    format!("experts.{expert}.{layer}.bias"),
                    vec![2],
                    [shift, shift + 1.].map(f32::to_le_bytes).as_flattened().to_vec(),
                ));
            }
        }
        let views = data
            .iter()
            .map(|(n, s, b)| Ok((n.as_str(), TensorView::new(safetensors::Dtype::F32, s.clone(), b)?)))
            .collect::<Result<Vec<_>>>()?;
        fs::write(
            fixture.0.join("model.safetensors"),
            safetensors::serialize(views, None)?,
        )?;
        Ok(fixture)
    }
    async fn placement(&self, device: Device) -> Result<Placement> {
        Placement::new(
            SourceArchive::open(&self.0).await?,
            vec![PlacementOwner::new("compute", device, 48)],
        )
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
struct Expert {
    a: Linear,
    b: Linear,
    group: Option<ExecutionGroup>,
}
impl Expert {
    async fn new(vb: VarBuilder) -> Result<Self> {
        vb.with_group("expert", async |vb| {
            Ok(Self {
                a: linear(2, 2, vb.pp("a")).await?,
                b: linear(2, 2, vb.pp("b")).await?,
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
    async fn forward_impl_t(&self, [x]: &Self::Parameters, train: bool) -> Result<Tensor> {
        self.b
            .forward_single_t(&self.a.forward_single_t(x, train).await?.sqr().await?, train)
            .await
    }
}
async fn experts(vb: VarBuilder) -> Result<Vec<Expert>> {
    let mut modules = Vec::new();
    for i in 0..5 {
        modules.push(Expert::new(vb.pp(format!("experts.{i}"))).await?);
    }
    Ok(modules)
}
fn choice(expert: usize, weight: f32) -> ExpertChoice {
    ExpertChoice { expert, weight }
}
fn routing() -> Result<ExpertRouting> {
    ExpertRouting::new(
        5,
        vec![0, 3, 5, 7, 9, 9],
        vec![
            choice(2, 0.5),
            choice(0, 0.25),
            choice(2, 0.25),
            choice(3, 1.),
            choice(0, -0.5),
            choice(2, 0.25),
            choice(3, 0.75),
            choice(0, 0.),
            choice(2, 2.),
        ],
    )
}
fn oracle(input: &[f32], r: &ExpertRouting) -> Result<Vec<f32>> {
    let mut output = vec![0f32; input.len()];
    for token in 0..r.tokens() {
        for c in r.choices(token)? {
            let x = input[2 * token];
            let y = input[2 * token + 1];
            let bias = c.expert as f32;
            let a = x + 2. * y + bias;
            let b = 3. * x + 4. * y + bias + 1.;
            let aa = a * a;
            let bb = b * b;
            let value = [aa + 2. * bb + bias, 3. * aa + 4. * bb + bias + 1.];
            for lane in 0..2 {
                output[2 * token + lane] += value[lane] * c.weight;
            }
        }
    }
    Ok(output)
}
async fn exercise(device: Device, label: &str) -> Result<()> {
    let fixture = Fixture::new(label)?;
    let p = fixture.placement(device.clone()).await?;
    let modules = experts(p.builder(DType::F32)?).await?;
    p.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }))?;
    let x = [0.25f32, 0.5, 1., 0.75, 2., 1., 0.5, 0.25, 3., 2.];
    let input = Tensor::from_slice_on(&x, &[5, 2], &device).await?;
    let routes = routing()?;
    let mut calls = Vec::new();
    let run = routes
        .execute(&input, 2, 16, async |id, x| {
            calls.push((id, x.layout().dim(0)));
            modules[id].forward_single(x).await
        })
        .await?;
    assert_eq!(calls, [(0, 3), (2, 3), (3, 2)]);
    assert_eq!(run.stats.routed_rows, 9);
    assert_eq!(run.stats.evaluated_rows, 8);
    assert_eq!(run.stats.expert_calls, 3);
    assert_eq!(run.stats.token_batches, 1);
    assert_eq!(run.stats.peak_buffered_rows, 8);
    assert_eq!(
        run.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        oracle(&x, &routes)?
    );
    assert_eq!(input.to_device(&Device::Cpu).await?.as_slice::<f32>()?, x);
    assert_eq!(p.stats()?.source.payload_bytes, 3 * 48);
    assert_eq!(p.stats()?.active_leases, 0);
    assert!(p.stats()?.cache.peak_allocated_bytes[0] <= 48);
    assert!(
        p.cache_entries()?
            .iter()
            .filter(|e| e.name.starts_with("experts.1.") || e.name.starts_with("experts.4."))
            .all(|e| e.state == ResidencyState::Absent)
    );
    // Same routing with smaller microbatches and erased modules preserves values.
    let erased = modules.into_iter().map(DynModule::new).collect::<Vec<_>>();
    let small = routes
        .execute(&input, 2, 3, async |id, x| {
            Ok(erased[id].forward_single(x).await?.remove(0))
        })
        .await?;
    assert_eq!(to_le_bytes(&small.output).await?, to_le_bytes(&run.output).await?);
    assert!(small.stats.peak_buffered_rows <= 3);
    assert!(small.stats.token_batches > 1);
    assert!(p.stats()?.cache.peak_allocated_bytes[0] <= 48);
    // An expert error never returns a partially combined output or leaves a lease.
    assert!(
        routes
            .execute(&input, 2, 16, async |id, x| {
                if id == 2 {
                    anyhow::bail!("deliberate expert error");
                }
                Ok(erased[id].forward_single(x).await?.remove(0))
            })
            .await
            .is_err()
    );
    assert_eq!(p.stats()?.active_leases, 0);
    println!(
        "ROUTED_MOE_PASS {label}: nine choices, eight token/expert rows, three expert calls, 144 source bytes, one-expert cache"
    );
    Ok(())
}
#[test]
fn cpu_routed_experts() -> Result<()> {
    run(async { exercise(Device::Cpu, "cpu").await })
}
#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires native WGPU, no shaders"]
fn wgpu_can_drain_uploads_but_rejects_routing_before_expert_work() -> Result<()> {
    run(async {
        let device = Device::from_env()?;
        assert!(matches!(device, Device::Dynamic(_)));
        let input = Tensor::from_slice_on(&[1f32], &[1, 1], &device).await?;
        device.drain()?;
        let routes = ExpertRouting::new(1, vec![0, 1], vec![choice(0, 1.)])?;
        let Err(error) = routes.execute(&input, 1, 1, async |_, _| unreachable!()).await else {
            panic!("routed output requires retained completion");
        };
        assert!(error.to_string().contains("cannot await routed output"), "{error:#}");
        Ok(())
    })
}
#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA/HIP data, arity and NN kernels"]
fn native_routed_experts() -> Result<()> {
    run(async {
        #[cfg(feature = "cuda")]
        exercise(clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?, "cuda").await?;
        #[cfg(feature = "hip")]
        exercise(clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?, "hip").await?;
        Ok(())
    })
}

#[test]
fn invalid_routing_and_exact_combine_order() -> Result<()> {
    run(async {
        assert!(ExpertRouting::new(1, vec![], vec![]).is_err());
        assert!(ExpertRouting::new(1, vec![0, 2, 1], vec![choice(0, 1.)]).is_err());
        assert!(ExpertRouting::new(1, vec![0, 1], vec![choice(1, 1.)]).is_err());
        assert!(ExpertRouting::new(1, vec![0, 1], vec![choice(0, f32::NAN)]).is_err());
        let routes = ExpertRouting::new(3, vec![0, 3], vec![choice(0, 1.), choice(2, 1.), choice(1, 1.)])?;
        let input = Tensor::from_slice(&[0f32], &[1, 1])?;
        let mut calls = 0;
        assert!(
            routes
                .execute(&input, 1, 2, async |_, _| {
                    calls += 1;
                    unreachable!()
                })
                .await
                .is_err()
        );
        assert_eq!(calls, 0);
        let run = routes
            .execute(&input, 1, 3, async |id, x| {
                Tensor::from_slice(
                    &vec![[16_777_216f32, 1., -16_777_216.][id]; x.layout().dim(0)],
                    &[x.layout().dim(0), 1],
                )
            })
            .await?;
        assert_eq!(run.output.as_slice::<f32>()?, [1.]); // Sorted-expert accumulation would produce zero.
        let empty = ExpertRouting::new(3, vec![0, 0, 0], vec![])?;
        let run = empty
            .execute(
                &Tensor::from_slice(&[1f32, 2.], &[2, 1])?,
                2,
                1,
                async |_, _| unreachable!(),
            )
            .await?;
        assert_eq!(run.output.as_slice::<f32>()?, [0.; 4]);
        assert_eq!(run.stats.expert_calls, 0);
        assert!(
            routes
                .execute(&input, 1, 3, async |_, _| Tensor::from_slice(&[1f64], &[1, 1]))
                .await
                .is_err()
        );
        assert!(
            routes
                .execute(&input.clone().with_grad()?, 1, 3, async |_, _| unreachable!())
                .await
                .is_err()
        );
        assert!(
            clumsy_tensor::capture::with_capture(async {
                routes
                    .execute(&input, 1, 3, async |_, _| unreachable!())
                    .await
                    .map(|r| r.output)
            })
            .await
            .is_err()
        );
        Ok(())
    })
}

const EXPERT_BYTES: u64 = if cfg!(feature = "ggml") { 68 } else { 80 };

/// FP8 experts each own a scale header. With GGML, exercise the same routing
/// and eviction checks on independently loadable slices of one Q8_0 parent.
async fn encoded_experts(
    fixture: &Fixture,
    device: &Device,
    capacity: u64,
) -> Result<(Placement, Vec<Linear>, Tensor)> {
    let store = VarStore::new();
    let mut row = [0.25f32; 32];
    if cfg!(feature = "ggml") {
        let blocks = (0..10)
            .map(|i| clumsy_compute::encoding::Q8_0 {
                scale: clumsy_tensor::F16::from_f32((i / 2 + 1) as f32 * 0.5),
                codes: [1; 32],
            })
            .collect::<Vec<_>>();
        store.insert_quantized_parameter(
            "packed",
            clumsy_tensor::quantized::from_blocks(&blocks, &Device::Cpu)
                .await?
                .reshape(&[5, 2, 32])?
                .with_dequant_dtype(DType::BF16)?,
        )?;
        // Same sum as 32 quarters, with exact integer codes if the input is packed.
        row.fill(0.);
        row[..2].copy_from_slice(&[127., -119.]);
    } else {
        let codes = Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 64], &[2, 32])?;
        for expert in 0..5 {
            store.insert_quantized_parameter(
                &format!("experts.{expert}.weight"),
                clumsy_tensor::quantized::with_fp8_scale(&codes, (expert + 1) as f32 * 0.5)
                    .await?
                    .with_dequant_dtype(DType::BF16)?,
            )?;
        }
    }
    let path = fixture.0.join("packed.safetensors");
    store.save(&path).await?;
    let p = Placement::from_archive(
        SourceArchive::open(&path).await?,
        vec![PlacementOwner::new("compute", device.clone(), capacity * EXPERT_BYTES)],
    )?;
    if cfg!(feature = "ggml") {
        let full = &store.info()[0];
        for expert in 0..5 {
            p.declare_leading_region(&format!("experts.{expert}.weight"), full, expert..expert + 1, &[2, 32])?;
        }
    }
    let mut modules = Vec::new();
    for i in 0..5 {
        modules.push(linear_b(32, 2, false, p.builder(DType::BF16)?.pp(format!("experts.{i}"))).await?);
    }
    Ok((
        p,
        modules,
        Tensor::from_slice_on(&row.repeat(5), &[5, 32], device).await?,
    ))
}

async fn quantized_regions(device: Device, label: &str) -> Result<()> {
    let fixture = Fixture::new(label)?;
    let (p, modules, input) = encoded_experts(&fixture, &device, 1).await?;
    p.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }))?;
    let routes = routing()?;
    let run = routes
        .execute(&input, 2, 16, async |id, x| modules[id].forward_single(x).await)
        .await?;
    let mut expected = Vec::new();
    for token in 0..routes.tokens() {
        let mut sum = 0f32;
        for c in routes.choices(token)? {
            sum += 4. * (c.expert + 1) as f32 * c.weight;
        }
        expected.extend_from_slice(&[sum, sum]);
    }
    assert_eq!(run.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, expected);
    assert_eq!(p.stats()?.source.payload_bytes, 3 * EXPERT_BYTES);
    assert!(p.stats()?.cache.peak_allocated_bytes[0] <= EXPERT_BYTES);
    println!("ROUTED_ENCODED_PASS {label}: three {EXPERT_BYTES}-byte experts, exact weighted output");
    Ok(())
}
#[test]
fn cpu_quantized_routing() -> Result<()> {
    run(async { quantized_regions(Device::Cpu, "encoded-cpu").await })
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA/HIP quantized kernels"]
fn native_quantized_routing() -> Result<()> {
    run(async {
        quantized_regions(Device::cuda(0)?, "encoded-cuda").await?;
        quantized_regions(Device::hip(0)?, "encoded-hip").await
    })
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires both native owners; normal synchronous HIP allocation"]
fn mixed_expert_owners_and_returned_weight_views() -> Result<()> {
    run(async {
        let fixture = Fixture::new("mixed")?;
        let cuda = Device::cuda(0)?;
        let hip = Device::hip(0)?;
        let p = Placement::new(
            SourceArchive::open(&fixture.0).await?,
            vec![
                PlacementOwner::new("host", Device::Cpu, 48),
                PlacementOwner::new("nvidia", cuda.clone(), 48),
                PlacementOwner::new("amd", hip, 48),
            ],
        )?;
        let modules = experts(p.builder(DType::F32)?).await?;
        let mut profile = PlacementProfile {
            default_residency: Residency::Streamed,
            ..Default::default()
        };
        for (id, owner) in [(2, "amd"), (3, "nvidia")] {
            profile.rules.push(PlacementRule {
                select: PlacementSelector::Group(format!("experts.{id}").into()),
                compute: owner.into(),
                residency: Residency::Streamed,
            });
        }
        p.resolve(Some(&profile))?;
        let x = [0.25f32, 0.5, 1., 0.75, 2., 1., 0.5, 0.25, 3., 2.];
        let input = Tensor::from_slice_on(&x, &[5, 2], &cuda).await?;
        let routes = routing()?;
        let run = routes
            .execute(&input, 2, 16, async |id, x| modules[id].forward_single(x).await)
            .await?;
        assert!(run.output.device().same_device(&cuda.as_ref()));
        assert_eq!(
            run.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            oracle(&x, &routes)?
        );
        assert!(p.stats()?.cache.peak_allocated_bytes.iter().all(|&n| n <= 48));
        assert_eq!(p.stats()?.active_leases, 0);
        // A returned weight view must not pin the previous group and block the next.
        let q = fixture.placement(cuda.clone()).await?;
        let modules = experts(q.builder(DType::F32)?).await?;
        q.resolve(Some(&PlacementProfile {
            default_residency: Residency::Streamed,
            ..Default::default()
        }))?;
        let routes = ExpertRouting::new(5, vec![0, 2], vec![choice(0, 1.), choice(2, 1.)])?;
        let input = Tensor::from_slice_on(&[0f32; 2], &[1, 2], &cuda).await?;
        let run = routes
            .execute(&input, 2, 2, async |id, _| {
                let lease = modules[id].a.bias().unwrap().acquire().await?;
                let view = lease.reshape(&[1, 2])?;
                lease.finish().await?;
                Ok(view)
            })
            .await?;
        assert_eq!(run.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [2., 4.]);
        assert!(q.stats()?.cache.peak_allocated_bytes[0] <= 48);
        println!(
            "ROUTED_MIXED_PASS: CPU/CUDA/HIP experts, CUDA combine owner, escaped weight outputs compacted before the next wave"
        );
        Ok(())
    })
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA/HIP devices, no kernel images"]
fn empty_router_batch_needs_no_kernel_images() -> Result<()> {
    run(async {
        let routes = ExpertRouting::new(1, vec![0], vec![])?;
        for device in [
            Device::cuda_with_images(0, Vec::new())?,
            Device::hip_with_images(0, Vec::new())?,
        ] {
            let input = Tensor::from_slice_on::<f32>(&[], &[0, 2], &device).await?;
            let run = routes.execute(&input, 3, 1, async |_, _| unreachable!()).await?;
            assert_eq!(run.output.layout().dims().collect::<Vec<_>>(), [0, 3]);
            assert_eq!(run.stats.expert_calls, 0);
        }
        Ok(())
    })
}
