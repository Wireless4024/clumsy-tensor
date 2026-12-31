//! Isolate each declaration: identical inputs and nonuniform output seeds,
//! so rounding in an earlier block cannot hide a bad port or a lost adjoint.
use super::*;
use clumsy_tensor::mesh::{
    LocalExchange,
    LogicalTensor,
    follow,
};

fn signal(dims: &[usize], salt: usize) -> Result<Tensor> {
    let values = (0..dims.iter().product::<usize>())
        .map(|i| {
            let x = (i + salt * 17) as u32;
            (x.wrapping_mul(2654435761).rotate_left(x % 17) as i32 as f32) / (8. * i32::MAX as f32)
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(values, dims)
}

async fn part(t: &Tensor, label: &ValueLabel, coord: MeshCoord) -> Result<Tensor> {
    let Some(Spread::Shard { tensor_axis, pieces }) = label.layout.spread(Slice) else {
        return Ok(t.clone());
    };
    let parts = pieces
        .held_by(coord.index(Slice))
        .ranges()
        .map(|(r, _)| t.narrow(*tensor_axis, r.start, r.len()))
        .collect::<Result<Vec<_>>>()?;
    shape::cat(&parts, *tensor_axis).await
}

async fn compare(name: &str, actual: &Tensor, expected: &Tensor) -> Result<f32> {
    let read = async |t: &Tensor| {
        t.detach()
            .to_device(&Device::Cpu)
            .await?
            .to_dtype(DType::F32)
            .await?
            .contiguous()
            .await
    };
    let (a, b) = (read(actual).await?, read(expected).await?);
    assert_eq!(a.shape(), b.shape());
    let (mut max, mut error, mut norm) = (0f32, 0., 0.);
    for (&x, &y) in a.as_slice::<f32>()?.iter().zip(b.as_slice::<f32>()?.iter()) {
        max = max.max((x - y).abs());
        error += (x - y).powi(2);
        norm += y * y;
    }
    ensure!(
        error.sqrt() <= 0.02 * norm.sqrt(),
        "{name}: relative L2 {}, max {max:e}",
        (error / norm).sqrt()
    );
    Ok(max)
}

async fn check<K: Kernel>(kernel: K, dims: &[&[usize]], devices: &[Device; 2]) -> Result<()> {
    let mut inputs = Vec::new();
    for (i, (&name, &shape)) in K::INPUTS.iter().zip(dims).enumerate() {
        let value = match name {
            "labels" | "tokens" => Tensor::from_vec(
                [1, 19, 17, 6, 20, 31, 1, 0, 14, 25, 7, 12].map(U24::new).to_vec(),
                shape,
            )?,
            "A_log" | "dt_bias" => signal(shape, i)?,
            _ => signal(shape, i)?.to_dtype(DType::BF16).await?,
        };
        inputs.push(value);
    }
    let logical: Box<[_]> = inputs
        .iter()
        .map(|t| LogicalTensor {
            dims: t.shape().into(),
            format: t.format(),
        })
        .collect();
    let declaration = kernel.declare(&logical)?;
    let seed = signal(&declaration.output.dims, 97)?;
    // Cut the summed family, or the sample family for norm and loss.
    let family = declaration.families.last().unwrap();
    let plan = async |mesh: MeshShape| {
        let cut = if mesh == MeshShape::ONE {
            PieceMap::whole(family.count)
        } else {
            PieceMap::new(family.count, 1, &[family.count / 2], &[0, 1], 2)?
        };
        let ports = logical
            .iter()
            .zip(&family.inputs)
            .map(|(t, axis)| {
                let spread = axis
                    .as_ref()
                    .map(|a| a.shard(&cut))
                    .transpose()?
                    .unwrap_or(Spread::Replica);
                let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN)?.across(Slice, spread)?;
                Ok(Declared::new(
                    ValueLabel {
                        dims: t.dims.clone(),
                        format: t.format,
                        layout,
                    },
                    t.format != StorageFormat::Dense(DType::U24),
                ))
            })
            .collect::<Result<Box<[_]>>>()?;
        let op = Op(kernel.clone());
        let plan = dry_run(mesh, ports, async |values: Box<[MeshValue]>| {
            Ok([local(&op, &values.iter().collect::<Vec<_>>()).await?.into()])
        })
        .await?;
        Ok::<_, anyhow::Error>(Rc::new(plan))
    };
    let run = |plan: Rc<SemanticPlan>, coord: MeshCoord, exchange: Rc<LocalExchange>| {
        let op = Op(kernel.clone());
        let inputs = inputs.clone();
        let seed = seed.clone();
        let device = devices[coord.index(Slice) as usize].clone();
        clumsy_runtime::spawn(async move {
            let mut ports = Vec::new();
            for (input, value) in inputs.iter().zip(plan.values()) {
                ports.push(Some(part(input, &value.label, coord).await?.to_device(&device).await?));
            }
            let label = &plan.value(plan.outputs()[0]).unwrap().label;
            let seed = part(&seed, label, coord).await?.to_device(&device).await?;
            let run = follow(
                &plan,
                coord,
                0,
                &device,
                exchange,
                ports.into(),
                async |values: Box<[MeshValue]>| Ok([local(&op, &values.iter().collect::<Vec<_>>()).await?.into()]),
            )
            .await?;
            let output = run.outputs()[0]
                .as_ref()
                .unwrap()
                .detach()
                .to_device(&Device::Cpu)
                .await?;
            let gradients = run.backward([Some(seed)]).await?;
            Ok::<_, anyhow::Error>((output, gradients))
        })
    };
    let (reference, gradients) = run(
        plan(MeshShape::ONE).await?,
        MeshCoord::ORIGIN,
        Rc::new(LocalExchange::new()),
    )
    .await??;
    let mesh = MeshShape::new(1, 1, 2)?;
    let plan = plan(mesh).await?;
    let exchange = Rc::new(LocalExchange::new());
    let jobs: Box<[_]> = mesh
        .coords()
        .map(|coord| (coord, run(plan.clone(), coord, exchange.clone())))
        .collect();
    let mut worst = [0f32; 2];
    for (coord, job) in jobs {
        let (result, parts) = job.await??;
        let label = &plan.value(plan.outputs()[0]).unwrap().label;
        worst[0] = worst[0].max(compare(K::KEY, &result, &part(&reference, label, coord).await?).await?);
        for (i, (whole, got)) in gradients.iter().zip(parts).enumerate() {
            assert_eq!(whole.is_some(), got.is_some());
            if let Some(whole) = whole {
                let expected = part(&whole.to_device(&Device::Cpu).await?, &plan.values()[i].label, coord).await?;
                worst[1] = worst[1].max(compare(K::INPUTS[i], &got.unwrap(), &expected).await?);
            }
        }
    }
    eprintln!("{}: worst abs [output, input gradients] {worst:?}", K::KEY);
    Ok(())
}

async fn operations(devices: [Device; 2]) -> Result<()> {
    let mut c = Config::from_json(serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen3_5/config.json"
    ))?)?;
    let x: &[usize] = &[2, 6, 32];
    check(Lookup(c.embedding), &[&[2, 6], &[32, 32]], &devices).await?;
    check(Normalize(c.norm), &[x, &[32]], &devices).await?;
    check(c.mlp, &[x, &[48, 32], &[48, 32], &[32, 48]], &devices).await?;
    let ports: &[&[usize]] = &[
        x,
        &[64, 32],
        &[16, 32],
        &[16, 32],
        &[32, 32],
        &[8],
        &[8],
        &[64],
        &[16],
        &[16],
    ];
    check(
        Heads::<false>(c.attention.clone(), c.rope.clone()),
        &ports[..7],
        &devices,
    )
    .await?;
    c.attention.attention_bias = true;
    check(Heads::<true>(c.attention, c.rope), ports, &devices).await?;
    check(
        c.delta,
        &[
            x,
            &[64, 32],
            &[32, 32],
            &[4, 32],
            &[4, 32],
            &[32, 32],
            &[64, 1, 4],
            &[4],
            &[4],
            &[8],
        ],
        &devices,
    )
    .await?;
    check(Loss, &[x, &[2, 6]], &devices).await
}

#[clumsy_compute_macros::test]
async fn local_replay_keeps_only_the_declared_ports() -> Result<()> {
    use clumsy_tensor::mesh::{
        LocalDeclaration,
        PieceSet,
        UnitFamily,
    };
    use std::cell::RefCell;

    thread_local! {
        static INTERIORS: RefCell<Vec<Tensor>> = const { RefCell::new(Vec::new()) };
    }
    #[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Probe;
    impl Kernel for Probe {
        const KEY: &'static str = "probe";
        const INPUTS: &'static [&'static str] = &["x"];
        fn partition(&self) -> Option<UnitFamily> {
            None
        }
        fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration> {
            Ok(LocalDeclaration {
                output: inputs[0].clone(),
                families: Box::new([]),
            })
        }
        async fn apply(self, inputs: &[Tensor], _: &[PieceSet]) -> Result<Tensor> {
            let hidden = inputs[0].mul(&inputs[0]).await?;
            INTERIORS.with_borrow_mut(|values| values.push(hidden.detach()));
            hidden.mul(&hidden).await
        }
    }
    let x = Tensor::from_slice(&[2f32], &[1])?;
    let label = ValueLabel {
        dims: [1].into(),
        format: x.format(),
        layout: MeshLayout::world_of_one(),
    };
    let region = async |[x]: [MeshValue; 1]| Ok([local(&Op(Probe), &[&x]).await?.into()]);
    let plan = Rc::new(dry_run(MeshShape::ONE, [Declared::new(label, true)], region).await?);
    let run = follow(
        &plan,
        MeshCoord::ORIGIN,
        0,
        &Device::Cpu,
        Rc::new(LocalExchange::new()),
        [Some(x)],
        region,
    )
    .await?;
    let original = INTERIORS.take();
    assert_eq!(original.len(), 1);
    assert!(original[0].is_storage_unique());
    let [gradient] = run.backward([Some(Tensor::from_slice(&[1f32], &[1])?)]).await?;
    let replay = INTERIORS.take();
    assert_eq!(replay.len(), 1);
    assert!(replay[0].is_storage_unique());
    assert_eq!(gradient.unwrap().as_slice::<f32>()?, &[32.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn declared_operations() -> Result<()> {
    operations([Device::Cpu, Device::Cpu]).await
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and HIP devices with matching kernel images"]
async fn native_declared_operations() -> Result<()> {
    use clumsy_tensor::DeviceSelector::{
        Cuda,
        Hip,
    };
    operations([Cuda(0).open_with_env_images()?, Hip(0).open_with_env_images()?]).await
}
