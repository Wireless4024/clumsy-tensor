//! One dense Qwen checkpoint, the resident forward, and a real training
//! window on one owner or on one or two gangs. No downloaded model.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    AdamWOptions,
    BF16,
    DType,
    Device,
    FullRank,
    Held,
    LoadMode,
    MomentPolicy,
    Tensor,
    TensorMut,
    U24,
    VarBuilder,
    VarStore,
    mesh::{
        At,
        Decision,
        Lineage,
        Position,
        Seat,
        Trainer,
    },
};
use clumsy_runtime::gang::{
    End,
    Entries,
    Fabric,
    Job,
    arrive,
    launch,
};
use clumsy_tensor::{
    autograd::{
        BackwardMode,
        backward,
    },
    mesh::{
        ExchangeEntry,
        MeshAxis,
        MeshCoord,
        MeshShape,
        MeshValue,
        PieceMap,
        SemanticPlan,
        ValueId,
        World,
        follow,
    },
};
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    ModelLoadOptions,
    causal_lm_loss,
    qwen::qwen3_5::{
        Config,
        mesh::{
            MatrixPlacement,
            Slices,
            Training,
            Weights,
        },
    },
};
use safetensors::{
    Dtype,
    tensor::TensorView,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    collections::{
        BTreeMap,
        BTreeSet,
    },
    path::{
        Path,
        PathBuf,
    },
    process::Command,
    time::{
        Duration,
        Instant,
    },
};

const TOKENS: [[u32; 6]; 3] = [[1, 17, 13, 4, 29, 2], [31, 1, 9, 22, 3, 1], [4, 5, 1, 3, 11, 7]];
const LENGTH: usize = TOKENS[0].len();

#[path = "qwen3_5_mesh/pipeline.rs"]
mod pipeline;

fn labels(mut row: [u32; LENGTH]) -> [u32; LENGTH] {
    row[..2].fill(U24::MAX);
    row
}

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum Case {
    Dense,
    Uneven,
    AllLayers,
    Combined,
    SixLayers,
    Sharded(Zero),
    FrozenQ8,
    Bnb8,
    Pipeline(pipeline::Mode),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum Zero {
    One,
    Two,
    Three,
}

impl Zero {
    fn matrices(self) -> Result<MatrixPlacement> {
        let width = PieceMap::from_shares(32, &[3, 1])?.into();
        Ok(match self {
            Self::One => MatrixPlacement::Zero1(width),
            Self::Two => MatrixPlacement::Zero2(width),
            Self::Three => MatrixPlacement::Zero3(width),
        })
    }
}

// Include nonzero output biases, mixed delta dtypes and a tensor the text
// decoder must not read.
fn fixture(tied: bool, name: &str, case: Case) -> Result<Fixture> {
    let mut config: serde_json::Value = serde_json::from_str(include_str!("fixtures/qwen3_5/config.json"))?;
    config["attention_bias"] = (!tied).into();
    config["tie_word_embeddings"] = tied.into();
    let layers = if case == Case::SixLayers { 6 } else { 3 };
    let mut types = vec!["full_attention"; layers];
    types[0] = "linear_attention";
    config["num_hidden_layers"] = layers.into();
    config["layer_types"] = types.into();
    // Match the 9B gate vectors for BNB8. Each slice has 64 Q and K rows
    // (256 convolution taps apiece) and 256 output-projection columns.
    let (keys, heads, width) = if case == Case::Bnb8 { (16, 32, 16) } else { (2, 4, 8) };
    config["linear_num_key_heads"] = keys.into();
    config["linear_num_value_heads"] = heads.into();
    config["linear_value_head_dim"] = width.into();
    let mut data = Vec::new();
    let mut seed = 20261227u32;
    let mut weight = |name: String, dims: &[usize]| {
        let scale = if name.ends_with("conv1d.weight") { 0.5 } else { 0.06 };
        let offset = if name.ends_with("linear_attn.norm.weight") {
            1.
        } else {
            0.
        };
        let float = name.ends_with("A_log") || (case != Case::Bnb8 && name.ends_with("dt_bias"));
        let mut bytes = Vec::new();
        for _ in 0..dims.iter().product::<usize>() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let value = offset + scale * (seed as i32 as f32 / i32::MAX as f32);
            if float {
                bytes.extend(value.to_le_bytes());
            } else {
                bytes.extend(BF16::from_f32(value).to_bits().to_le_bytes());
            }
        }
        let dtype = if float { Dtype::F32 } else { Dtype::BF16 };
        data.push((
            name.into_boxed_str(),
            Box::<[usize]>::from(dims),
            dtype,
            bytes.into_boxed_slice(),
        ));
    };
    weight("model.visual.unused".into(), &[16, 32]);
    weight("model.embed_tokens.weight".into(), &[32, 32]);
    if !tied {
        weight("lm_head.weight".into(), &[32, 32]);
    }
    weight("model.norm.weight".into(), &[32]);
    for i in 0..layers {
        let mut add = |name: &str, shape: &[usize]| weight(format!("model.layers.{i}.{name}"), shape);
        add("input_layernorm.weight", &[32]);
        add("post_attention_layernorm.weight", &[32]);
        add("mlp.gate_proj.weight", &[48, 32]);
        add("mlp.up_proj.weight", &[48, 32]);
        add("mlp.down_proj.weight", &[32, 48]);
        if i == 0 {
            let values = heads * width;
            let packed = 2 * keys * 8 + values;
            for (proj, rows) in [("qkv", packed), ("z", values), ("a", heads), ("b", heads)] {
                add(&format!("linear_attn.in_proj_{proj}.weight"), &[rows, 32]);
            }
            add("linear_attn.out_proj.weight", &[32, values]);
            add("linear_attn.conv1d.weight", &[packed, 1, 4]);
            add("linear_attn.A_log", &[heads]);
            add("linear_attn.dt_bias", &[heads]);
            add("linear_attn.norm.weight", &[width]);
        } else {
            for (proj, rows) in [("q", 64), ("k", 16), ("v", 16), ("o", 32)] {
                add(&format!("self_attn.{proj}_proj.weight"), &[rows, 32]);
                if !tied {
                    add(&format!("self_attn.{proj}_proj.bias"), &[rows]);
                }
            }
            for norm in ["q", "k"] {
                add(&format!("self_attn.{norm}_norm.weight"), &[8]);
            }
        }
    }
    let path = std::env::temp_dir().join(format!("qwen-{name}-{}-{tied}", std::process::id()));
    std::fs::create_dir(&path)?;
    let fixture = Fixture(path);
    std::fs::write(fixture.0.join("config.json"), serde_json::to_vec(&config)?)?;
    let views = data
        .iter()
        .map(|(name, dims, dtype, bytes)| Ok((name.as_ref(), TensorView::new(*dtype, dims.to_vec(), bytes)?)))
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize_to_file(views, None, &fixture.0.join("model.safetensors"))?;
    Ok(fixture)
}

fn selection() -> FullRank {
    FullRank {
        subtrees: ["model.layers.0", "model.layers.2", "model.norm", "lm_head"]
            .map(Into::into)
            .into(),
        ..Default::default()
    }
}

async fn values(x: &Tensor) -> Result<Box<[f32]>> {
    Ok(x.to_dtype(DType::F32)
        .await?
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .as_ref()
        .into())
}

#[derive(Serialize, Deserialize)]
struct Shard {
    held: Held,
    storage: Held,
    first: Box<[f32]>,
    second: Box<[f32]>,
    updated: Box<[f32]>,
}

#[derive(Default, Serialize, Deserialize)]
struct Report {
    total: f64,
    start: usize,
    logits: Box<[f32]>,
    losses: Box<[f32]>,
    initial: BTreeMap<Box<str>, (Held, Box<[f32]>)>,
    parameters: BTreeMap<Box<str>, Shard>,
}

fn positions(held: &Held) -> Vec<usize> {
    let mut positions = vec![0];
    for (axis, &width) in held.whole().iter().enumerate() {
        let indices = match held.cuts().iter().find(|cut| cut.axis() == axis) {
            Some(cut) => cut.ranges().flatten().collect::<Vec<_>>(),
            None => (0..width).collect(),
        };
        positions = positions
            .into_iter()
            .flat_map(|i| indices.iter().map(move |j| i * width + j))
            .collect();
    }
    positions
}

// Compare the committed shards either in place after a veto, or reassembled
// on one owner after reopening the checkpoint. Neither operation rounds.
async fn unchanged(seat: &Seat<f32>, reports: &[Report]) -> Result<()> {
    let adam = seat.optimizer();
    assert_eq!(adam.step_count()?, 1);
    for report in reports {
        for (name, shard) in &report.parameters {
            assert_eq!(adam.parameter_update_count(name)?, 1);
            let (first, second) = adam.moments(name)?;
            let weight = seat.model().get(name)?;
            for (tensor, held, expected) in [
                (first, &shard.held, &shard.first),
                (second, &shard.held, &shard.second),
                (&weight, &shard.storage, &shard.updated),
            ] {
                let data = values(tensor).await?;
                if reports.len() == 1 {
                    assert_eq!(&data, expected, "{name}");
                } else {
                    let part: Box<[_]> = positions(held).iter().map(|&i| data[i]).collect();
                    assert_eq!(&part, expected, "{name}");
                }
            }
        }
    }
    Ok(())
}

async fn seat(
    store: VarStore,
    coord: MeshCoord,
    plan: &SemanticPlan,
    device: &Device,
    case: Case,
) -> Result<Seat<f32>> {
    let state = VarStore::new();
    // With beta1 zero the first moment exposes the applied gradient,
    // up to quantization in the BNB8 case.
    let adam = AdamW::for_mesh(
        store.parameters(),
        AdamWConfig {
            beta1: 0f32,
            ..Default::default()
        },
        Default::default(),
        AdamWOptions {
            moments: if case == Case::Bnb8 {
                MomentPolicy::Bnb8 { min_elements: 0 }
            } else {
                MomentPolicy::Dense
            },
            ..Default::default()
        },
        VarBuilder::from_store(state.clone(), DType::F32, device.clone()).pp("optimizer"),
        plan,
        coord,
    )
    .await?;
    Seat::new(coord, store, state, adam)
}

async fn capture(
    seat: &Seat<f32>,
    report: &mut Report,
    mut updates: BTreeMap<std::rc::Rc<str>, Held>,
    version: u64,
    case: Case,
) -> Result<()> {
    let adam = seat.optimizer();
    assert_eq!(adam.step_count()?, version);
    for p in &seat.model().parameters() {
        let name = p.name();
        if !p.options().enabled {
            assert!(adam.moments(name).is_err());
            assert_eq!(adam.parameter_update_count(name)?, 0);
            assert_eq!(values(p.variable().tensor()).await?, report.initial[name].1, "{name}");
            continue;
        }
        assert_eq!(adam.parameter_update_count(name)?, version);
        assert!(adam.master_weight(name)?.is_none());
        let (first, second) = if case == Case::Bnb8 {
            adam.encoded_moments(name)?.decode().await?
        } else {
            let (first, second) = adam.moments(name)?;
            (first.clone(), second.clone())
        };
        report.parameters.insert(
            name.into(),
            Shard {
                held: updates.remove(name).unwrap(),
                storage: p.variable().held().unwrap().clone(),
                first: values(&first).await?,
                second: values(&second).await?,
                updated: values(p.variable().tensor()).await?,
            },
        );
    }
    assert!(updates.is_empty());
    Ok(())
}

fn slices(mesh: MeshShape, keys: usize) -> Result<Slices> {
    let cut = |count, split| {
        if mesh.extent(MeshAxis::Slice) == 1 {
            Ok(PieceMap::whole(count))
        } else {
            PieceMap::new(count, 1, &[split], &[0, 1], 2)
        }
    };
    Ok(Slices {
        vocabulary: cut(32, 12)?,
        attention: cut(2, 1)?,
        delta: cut(keys, keys / 2)?,
        mlp: cut(48, 16)?,
    })
}

async fn train(path: &Path, mesh: MeshShape, device: Device, case: Case, saved: Option<&[Report]>) -> Result<Report> {
    let world = World::enter(mesh, &device).await?;
    let [coord] = *world.coords() else {
        anyhow::bail!("expected one local seat")
    };
    let (config, mut file) = clumsy_transformer::open_archive::<Config>(path).await?;
    let slices = slices(mesh, config.delta.linear_num_key_heads)?;
    // Preserve the two-sequence resident, BNB8 and frozen comparisons. The
    // ZeRO runs and their single-owner and TP references use three for 1:2 DP.
    let count = match case {
        Case::Dense | Case::Bnb8 | Case::FrozenQ8 => 2,
        Case::Uneven | Case::AllLayers | Case::Sharded(_) => TOKENS.len(),
        Case::Combined => pipeline::COMBINED,
        Case::SixLayers => pipeline::WINDOW.len(),
        Case::Pipeline(_) => unreachable!(),
    };
    let samples = if mesh.extent(MeshAxis::Replica) == 1 {
        PieceMap::whole(count)
    } else {
        PieceMap::new(count, 1, &[1], &[0, 1], 2)?
    };
    let q8_frozen_rows = case == Case::FrozenQ8;
    let weights = Weights {
        matrices: match case {
            Case::Sharded(zero) => Some(zero.matrices()?),
            _ => None,
        },
        selection: if case == Case::Bnb8 {
            FullRank {
                subtrees: ["model.layers.0.linear_attn".into()].into(),
                ..Default::default()
            }
        } else if matches!(case, Case::AllLayers | Case::SixLayers) {
            pipeline::all_layers()
        } else {
            selection()
        },
        q8_frozen_rows,
    };
    let decoder = Training::declare(config, &file, mesh, samples, LENGTH, &slices, &weights).await?;
    let plan = decoder.plan();
    world.agree(plan).await?;
    assert_eq!(file.stats().requested_bytes, 0);
    let store = decoder.load(coord, &mut file, &device).await?;
    let mut bytes = 0;
    let mut resident_bytes = 0;
    let mut gradient_bytes = 0;
    let mut updates = BTreeMap::new();
    let mut initial = BTreeMap::new();
    for (i, weight) in decoder.parameters().iter().enumerate() {
        let p = weight.parameter();
        let local = weight.local(coord)?;
        assert_eq!(plan.cotangent(ValueId(i as u32 + 2)).is_some(), p.policy.enabled);
        if case == Case::Sharded(Zero::Three) && p.policy.enabled && p.dims.len() == 2 {
            let uses = if p.name.as_ref() == "model.embed_tokens.weight" {
                2
            } else {
                1
            };
            for entries in [plan.forward_entries(), plan.backward_entries()] {
                let gathered = entries
                    .iter()
                    .filter(|entry| {
                        matches!(entry,
                    ExchangeEntry::Gather { shard, .. } if shard.0 as usize == i + 2)
                    })
                    .count();
                assert_eq!(gathered, uses, "{} must gather once per use", p.name);
            }
        }
        assert_eq!(store.contains(&p.name)?, local.storage.is_some());
        if mesh.extent(MeshAxis::Slice) == 2
            && let Some(port @ ("A_log" | "dt_bias" | "conv1d.weight")) =
                p.name.strip_prefix("model.layers.0.linear_attn.")
        {
            assert!(p.policy.enabled);
            let compute = local.compute.as_ref().unwrap();
            assert!(compute.is_cut());
            // The small convolution fills exactly one block. The wider one
            // spans several and must stay sharded, including its updates.
            let storage = if port == "conv1d.weight" && case == Case::Bnb8 {
                Some(compute.clone())
            } else {
                (coord == MeshCoord::ORIGIN).then(|| Held::entire(&p.dims))
            };
            assert_eq!(local.storage, storage, "{}", p.name);
            assert_eq!(local.gradient, storage, "{}", p.name);
        }
        if let Some(held) = local.storage {
            let value = store.get(&p.name)?;
            assert_eq!(value.requires_grad(), p.policy.enabled);
            bytes += value.numel() * p.dtype.size_in_bytes();
            resident_bytes += value.format().bytes_for_shape(&value.shape())?;
            if p.policy.enabled {
                let update = local.update.unwrap();
                let gradient = local.gradient.unwrap();
                if p.dims.len() == 2 && weights.matrices.is_some() {
                    let owned = if coord.index(MeshAxis::Replica) == 0 { 24 } else { 8 };
                    let full = local.compute.unwrap();
                    assert_eq!(
                        update.dims().iter().product::<usize>() * 32,
                        full.dims().iter().product::<usize>() * owned
                    );
                    assert_eq!(
                        &held,
                        if case == Case::Sharded(Zero::Three) {
                            &update
                        } else {
                            &full
                        }
                    );
                    assert_eq!(
                        &gradient,
                        if case == Case::Sharded(Zero::One) {
                            &full
                        } else {
                            &update
                        }
                    );
                }
                gradient_bytes += gradient.dims().iter().product::<usize>() * 4;
                updates.insert(p.name.clone(), update);
            }
            let value = if value.quantization().is_some() {
                assert!(q8_frozen_rows && !p.policy.enabled && store.named_parameter(&p.name).is_err());
                clumsy_tensor::quantized::dequantize::<BF16>(&value).await?
            } else {
                value
            };
            initial.insert(Box::from(&*p.name), (held, values(&value).await?));
        }
    }
    assert_eq!(file.stats().requested_bytes, bytes as u64);
    assert_eq!(file.stats().payload_bytes, bytes as u64);
    assert_eq!(resident_bytes < bytes, q8_frozen_rows);
    let seat = seat(store, coord, plan, &device, case).await?;
    // Compare a resident one-card reference with slices that spill part of
    // their gradients. The CPU fixtures must never spend a GPU allowance.
    let budget = if mesh == MeshShape::ONE {
        u64::MAX
    } else {
        gradient_bytes as u64 / 2
    };
    let mut trainer = if saved.is_some() || world.lineage().is_some() {
        let directory = path.join("lineage");
        let lineage = Lineage::enter(&world, saved.map(|_| directory.as_path()))?;
        Trainer::resume(&world, vec![seat], decoder.samples(), 0, &lineage).await?
    } else {
        Trainer::new(&world, vec![seat], decoder.samples(), 0, Position::default())?
    };
    let n = count as u64;
    if let Some(saved) = saved {
        assert_eq!(trainer.position(), Position { version: 1, cursor: n });
        unchanged(&trainer.seats()[0], saved).await?;
    }
    device.synchronize().await?;
    world.start().await?;
    let report = RefCell::new(Report::default());
    let gpu = Cell::new(0);
    let each = async |at: &At<'_, f32>| {
        let range = at.samples();
        // Repeat the dataset for the veto and continuation windows.
        let start = (range.start % n) as usize;
        let batch = &pipeline::WINDOW[start..start + (range.end - range.start) as usize];
        let ids = async |rows: Box<[U24]>| Tensor::from_slice_on(&rows, &[batch.len(), LENGTH], &device).await;
        let tokens = ids(batch.as_flattened().iter().copied().map(U24::new).collect()).await?;
        let targets = ids(batch.iter().copied().flat_map(labels).map(U24::new).collect()).await?;
        let inputs = at.inputs(|i| Ok(Some([&tokens, &targets][i].clone())))?;
        let run = follow(
            plan,
            at.coord(),
            at.pass(),
            &device,
            world.exchange(),
            inputs,
            async |ports: Box<[MeshValue]>| decoder.forward(ports).await,
        )
        .await?;
        let [Some(scores), Some(loss)] = run.outputs() else {
            anyhow::bail!("missing decoder outputs")
        };
        let logits = values(scores).await?;
        let losses = values(loss).await?;
        at.loss(losses.iter().copied().map(f64::from).sum());
        *report.borrow_mut() = Report {
            start,
            logits,
            losses,
            ..Default::default()
        };
        let seed = TensorMut::full(1f32, &[batch.len()], &device).await?.into_tensor();
        at.backward(run, [None, Some(seed)], budget).await?;
        if world.lineage().is_some() && range.start >= n && coord == MeshCoord::new(1, 0, 1) {
            at.loss(f64::NAN);
        }
        let bytes = at.gradient_bytes();
        gpu.set(bytes.gpu);
        assert_eq!(bytes.host + bytes.gpu, gradient_bytes);
        if matches!(device, Device::Cpu) {
            assert_eq!(bytes.gpu, 0);
        } else if mesh == MeshShape::ONE {
            assert_eq!(bytes.host, 0);
        } else {
            assert!(
                bytes.gpu > 0 && bytes.gpu as u64 <= budget && bytes.host > 0,
                "{bytes:?}"
            );
        }
        Ok(())
    };
    let version = trainer.position().version + 1;
    let end = Position {
        version,
        cursor: version * n,
    };
    let start = Instant::now();
    let step = trainer.step(end, plan, &each).await?.context("missing window")?;
    device.synchronize().await?;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    assert_eq!(step.verdict, Decision::Commit);
    assert_eq!(step.at, end);
    let (loss, count) = step.loss.unwrap();
    assert_eq!(count, n);
    let mut report = report.take();
    report.total = loss;
    report.initial = initial;
    capture(&trainer.seats()[0], &mut report, updates, version, case).await?;
    if case != Case::Bnb8 {
        let moments = report
            .parameters
            .values()
            .map(|v| (v.first.len() + v.second.len()) * 4)
            .sum::<usize>();
        let gpu = gpu.get();
        let host = gradient_bytes - gpu;
        eprintln!(
            "{case:?} {coord} {device:?}: read {bytes}, stored/gradient/moment bytes {resident_bytes}/{gradient_bytes}/{moments}, gradients GPU/host {gpu}/{host}, window {ms:.3} ms"
        );
    }
    if case == Case::Bnb8 && coord == MeshCoord::ORIGIN {
        for name in ["model.layers.0.linear_attn.A_log", "model.layers.0.linear_attn.dt_bias"] {
            let gate = &report.parameters[name];
            for half in [0..16, 16..32] {
                assert!(gate.first[half.clone()].iter().any(|&x| x != 0.), "{name} {half:?}");
                assert_ne!(gate.updated[half.clone()], report.initial[name].1[half], "{name}");
            }
        }
    }
    if world.lineage().is_some() {
        let saved = trainer.checkpoint(Duration::from_secs(30)).await?.unwrap();
        saved.kept.map_err(|cause| anyhow::anyhow!("checkpoint: {cause}"))?;
        let next = Position {
            version: 2,
            cursor: 2 * n,
        };
        let skipped = trainer.step(next, plan, &each).await?.unwrap();
        assert_eq!(skipped.verdict, Decision::Skip);
        assert_eq!(
            skipped.at,
            Position {
                version: 1,
                cursor: 2 * n
            }
        );
        assert!(skipped.loss.is_none());
        unchanged(&trainer.seats()[0], std::slice::from_ref(&report)).await?;
    }
    world.finish().await?;
    Ok(report)
}

#[test]
fn member() -> Result<()> {
    let Some(b) = arrive()? else { return Ok(()) };
    let path = Path::new(b.job.get("path").unwrap());
    let result = clumsy_runtime::run(async {
        let device = b
            .member
            .get(&format!("device{}", b.gang.gang))
            .unwrap()
            .parse::<clumsy_tensor::DeviceSelector>()?
            .open_with_env_images()?;
        eprintln!("gang {} slot {}: {device:?}", b.gang.gang, b.slot);
        let case = serde_json::from_str(b.job.get("case").unwrap())?;
        if let Case::Pipeline(mode) = case {
            return pipeline::train(path, b.gangs, b.gang.slots, device, mode).await;
        }
        train(path, MeshShape::new(b.gangs, 1, b.gang.slots)?, device, case, None).await
    })?;
    std::fs::write(
        path.join(format!("{}-{}", b.gang.gang, b.slot)),
        serde_json::to_vec(&result)?,
    )?;
    Ok(())
}

fn launch_mesh<const G: usize, const S: usize>(
    path: &Path,
    devices: [[&str; S]; G],
    case: Case,
    lineage: Option<PathBuf>,
) -> Result<Box<[Report]>> {
    let gangs = G as u32;
    let job = Job {
        name: "Qwen decoder".into(),
        rendezvous_deadline: Duration::from_secs(300),
        pass_deadline: Duration::from_secs(90),
        settings: Entries::new([
            ("path", path.to_str().unwrap()),
            ("case", &serde_json::to_string(&case)?),
        ])?,
        members: (0..S)
            .map(|s| Entries::new((0..G).map(|g| (format!("device{g}"), devices[g][s]))))
            .collect::<std::io::Result<_>>()?,
        gangs,
        starts: None,
        memory_node_per_run: false,
        fabric: Fabric::LOOPBACK,
        record: true,
        restarts: 0,
        lineage: lineage.map(PathBuf::into_boxed_path),
        base: None,
        holds: Box::default(),
        trace: None,
    };
    let mut command = Command::new(std::env::current_exe()?);
    command.args(["--exact", "member", "--nocapture"]);
    // The combined native fixture has four processes per card. Reserve each
    // device once for the job, not in children waiting for one another.
    let cards: BTreeSet<_> = devices.iter().flatten().copied().filter(|&d| d != "cpu").collect();
    let _locks = cards
        .iter()
        .map(|backend| clumsy_gpu_driver::DeviceReservation::from_env(backend, 0))
        .collect::<Result<Box<[_]>, _>>()?;
    command.env("CLUMSY_DEVICE_LOCK", "off");
    let end = launch(&job, &mut command)?;
    if case == Case::Pipeline(pipeline::Mode::Interrupt) {
        assert!(
            path.join("interrupted").is_file() && matches!(end, End::Failed(_)),
            "{end:?}"
        );
        assert!(!path.join("0-0").exists(), "peer committed");
        return Ok(Box::default());
    }
    assert_eq!(end, End::Finished);
    (0..gangs)
        .flat_map(|g| (0..S).map(move |s| (g, s)))
        .map(|(g, s)| {
            let file = path.join(format!("{g}-{s}"));
            let result = serde_json::from_slice(&std::fs::read(&file)?)?;
            std::fs::remove_file(file)?;
            Ok(result)
        })
        .collect()
}

// A second reference for one owner: ordinary training without any mesh
// operations. Each sequence sees only its own context and shifted labels.
async fn resident(path: &Path, owner: &Report, tied: bool, q8_frozen_rows: bool) -> Result<()> {
    let model = AutoTransformerModel::load_with_options(
        path,
        Device::Cpu,
        ModelLoadOptions {
            mode: LoadMode::Training,
            lanes: None,
            full_rank: Some(selection()),
            ..Default::default()
        },
    )
    .await?;
    if q8_frozen_rows {
        // Match the effective weights independently of the mesh loader. The
        // resident decoder runs ordinary dense BF16 math without replay.
        let parameters = model.parameters()?;
        for projection in ["self_attn.q", "self_attn.k", "self_attn.v", "mlp.gate", "mlp.up"] {
            let p = parameters.get(&format!("model.layers.1.{projection}_proj.weight"))?;
            let rows =
                clumsy_tensor::quantized::quantize_direct(p.variable().tensor(), clumsy_tensor::QuantizedFormat::Q8_0)
                    .await?;
            let dense = clumsy_tensor::quantized::dequantize::<BF16>(&rows).await?;
            p.variable().mutable().set(&dense).await?;
        }
    }
    let mut losses = Vec::new();
    let mut logits = Vec::new();
    for &row in &TOKENS[..owner.losses.len()] {
        let scores = model.forward(&row.map(U24::new), Logits::All).await?;
        logits.extend(values(&scores).await?);
        losses.push(causal_lm_loss(&scores, &labels(row).map(U24::new)).await?);
    }
    assert_eq!(&*owner.logits, logits.as_slice());
    for (i, loss) in losses.iter().enumerate() {
        assert_eq!(owner.losses[i], values(loss).await?[0]);
    }
    let mut sum = losses[0].clone();
    for loss in &losses[1..] {
        sum = sum.add(loss).await?;
    }
    let mean = sum.affine(1f32 / losses.len() as f32, 0.).await?;
    let grads = backward(&mean, None, BackwardMode::Detached).await?;
    let mut worst = 0f32;
    for p in &model.parameters()? {
        assert_eq!(
            owner.initial[p.name()].1,
            values(p.variable().tensor()).await?,
            "{}",
            p.name()
        );
        let selected = !p.name().starts_with("model.layers.1.") && (tied || p.name() != "model.embed_tokens.weight");
        assert_eq!(p.options().enabled, selected);
        assert_eq!(owner.parameters.contains_key(p.name()), selected, "{}", p.name());
        if selected {
            let grad = values(grads.get(p.variable().tensor())?.context("missing resident gradient")?).await?;
            let got = &owner.parameters[p.name()].first;
            assert!(got.iter().any(|&v| v != 0.), "lost gradient: {}", p.name());
            worst = worst.max(compare(p.name(), got, &grad, 0.02)?);
        }
    }
    eprintln!("resident vs one owner: logits and loss exact, worst gradient max abs {worst:e}");
    Ok(())
}

fn compare(name: &str, got: &[f32], expected: &[f32], tolerance: f32) -> Result<f32> {
    assert_eq!(got.len(), expected.len(), "{name}");
    let mut max = 0f32;
    let mut error = 0.;
    let mut norm = 0.;
    for (&a, &b) in got.iter().zip(expected) {
        max = max.max((a - b).abs());
        error += (a - b).powi(2);
        norm += b * b;
    }
    ensure!(
        error.sqrt() <= tolerance * norm.sqrt(),
        "{name}: relative L2 {}, max abs {max:e}",
        (error / norm).sqrt()
    );
    Ok(max)
}

fn check(owner: &Report, reports: Box<[Report]>) -> Result<()> {
    let mut samples = BTreeMap::new();
    let mut worst = [0f32; 2];
    for report in &reports {
        for (i, &loss) in report.losses.iter().enumerate() {
            if let Some(other) = samples.insert(report.start + i, loss) {
                assert_eq!(loss, other, "two slices disagree on loss");
            }
        }
        let at = report.start * LENGTH * 32;
        worst[0] = worst[0].max(compare(
            "logits",
            &report.logits,
            &owner.logits[at..at + report.logits.len()],
            0.04,
        )?);
        worst[1] = worst[1].max(compare(
            "loss",
            &report.losses,
            &owner.losses[report.start..report.start + report.losses.len()],
            0.002,
        )?);
    }
    assert_eq!(samples.len(), owner.losses.len());
    eprintln!("worst abs [logits, loss] {worst:?}");
    check_window(owner, reports)
}

fn check_window(owner: &Report, reports: Box<[Report]>) -> Result<()> {
    let mut coverage = BTreeSet::new();
    let mut worst = [0f32; 3];
    for report in reports {
        assert!((report.total - owner.total).abs() <= 0.002 * owner.total.abs());
        // Check columns and packed sections against a whole read by the
        // owner. A member never opens a second reader for an oracle.
        for (name, (held, data)) in report.initial {
            let full = &owner.initial[&name].1;
            let expected: Box<[_]> = positions(&held).iter().map(|&i| full[i]).collect();
            assert_eq!(data, expected, "{name}");
        }
        for (name, shard) in report.parameters {
            let (name, reference) = owner.parameters.get_key_value(&name).unwrap();
            let owned = positions(&shard.held);
            let stored = positions(&shard.storage);
            for &i in &owned {
                assert!(coverage.insert((name, i)), "two updates for {name}[{i}]");
            }
            for (field, got, expected, indices, tolerance) in [
                (0, shard.first, &reference.first, &owned, 0.08),
                (1, shard.second, &reference.second, &owned, 0.16),
                (2, shard.updated, &reference.updated, &stored, 0.02),
            ] {
                let part: Box<[_]> = indices.iter().map(|&i| expected[i]).collect();
                worst[field] = worst[field].max(compare(&format!("{name} field {field}"), &got, &part, tolerance)?);
            }
        }
    }
    assert_eq!(
        coverage.len(),
        owner.parameters.values().map(|p| p.first.len()).sum::<usize>()
    );
    eprintln!(
        "{} trained elements; worst abs [first moment, second moment, weight] {worst:?}",
        coverage.len()
    );
    Ok(())
}

#[test]
fn refuse_invalid_matrix_cuts_before_loading() -> Result<()> {
    let path = fixture(true, "invalid", Case::Dense)?;
    clumsy_runtime::run(async {
        let (config, file) = clumsy_transformer::open_archive::<Config>(&path.0).await?;
        let mesh = MeshShape::new(2, 1, 1)?;
        let cuts = Slices {
            vocabulary: PieceMap::whole(32),
            attention: PieceMap::whole(2),
            delta: PieceMap::whole(2),
            mlp: PieceMap::whole(48),
        };
        let norm = FullRank {
            subtrees: ["model.norm".into()].into(),
            ..Default::default()
        };
        for (selection, cut, reason) in [
            (selection(), PieceMap::from_shares(31, &[3, 1])?, "Shape"),
            (selection(), PieceMap::new(32, 1, &[], &[0], 2)?, "EmptyShard"),
            (norm, PieceMap::from_shares(32, &[3, 1])?, "selected matrix"),
        ] {
            let policy = Weights {
                selection,
                matrices: Some(MatrixPlacement::Zero2(cut.into())),
                ..Default::default()
            };
            let samples = PieceMap::from_shares(TOKENS.len(), &[1, 2])?;
            let err = Training::declare(config.clone(), &file, mesh, samples, LENGTH, &cuts, &policy)
                .await
                .err()
                .context("accepted invalid cut")?;
            assert!(err.to_string().contains(reason), "{err:#}");
            assert_eq!(file.stats().requested_bytes, 0);
        }
        Ok(())
    })
}

#[test]
fn decoder_across_gangs_of_slices() -> Result<()> {
    let path = fixture(true, "distributed", Case::Uneven)?;
    let owner = clumsy_runtime::run(async {
        let owner = train(&path.0, MeshShape::ONE, Device::Cpu, Case::Uneven, None).await?;
        resident(&path.0, &owner, true, false).await?;
        Ok::<_, anyhow::Error>(owner)
    })?;
    check(&owner, launch_mesh(&path.0, [["cpu"; 2]], Case::Uneven, None)?)?;
    for zero in [Zero::One, Zero::Two, Zero::Three] {
        let lineage = (zero == Zero::Three).then(|| path.0.join("lineage"));
        let reports = launch_mesh(&path.0, [["cpu"; 2]; 2], Case::Sharded(zero), lineage)?;
        if zero == Zero::Three {
            clumsy_runtime::run(train(
                &path.0,
                MeshShape::ONE,
                Device::Cpu,
                Case::Uneven,
                Some(&reports),
            ))?;
        }
        check(&owner, reports)?;
    }
    Ok(())
}

#[test]
fn decoder_training_on_slices() -> Result<()> {
    for tied in [false, true] {
        let path = fixture(tied, "cpu", Case::Dense)?;
        let owner = clumsy_runtime::run(async {
            let owner = train(&path.0, MeshShape::ONE, Device::Cpu, Case::Dense, None).await?;
            resident(&path.0, &owner, tied, false).await?;
            Ok::<_, anyhow::Error>(owner)
        })?;
        check(&owner, launch_mesh(&path.0, [["cpu"; 2]], Case::Dense, None)?)?;
        if !tied {
            check(&owner, launch_mesh(&path.0, [["cpu"; 2]; 2], Case::Dense, None)?)?;
        }
    }
    Ok(())
}

#[test]
fn bnb8_delta_on_slices() -> Result<()> {
    let path = fixture(false, "bnb8", Case::Bnb8)?;
    let owner = clumsy_runtime::run(train(&path.0, MeshShape::ONE, Device::Cpu, Case::Bnb8, None))?;
    check(&owner, launch_mesh(&path.0, [["cpu"; 2]], Case::Bnb8, None)?)
}

#[cfg(feature = "ggml")]
#[test]
fn frozen_rows_are_encoded_once_and_replayed_through_the_middle_block() -> Result<()> {
    let path = fixture(false, "frozen", Case::FrozenQ8)?;
    let owner = clumsy_runtime::run(async {
        let owner = train(&path.0, MeshShape::ONE, Device::Cpu, Case::FrozenQ8, None).await?;
        resident(&path.0, &owner, false, true).await?;
        Ok::<_, anyhow::Error>(owner)
    })?;
    check(&owner, launch_mesh(&path.0, [["cpu"; 2]; 2], Case::FrozenQ8, None)?)
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA and HIP devices with matching kernel images"]
fn cuda_and_hip_decoder_training() -> Result<()> {
    // The reference exits before the pair starts, even with a process-wide device pool.
    for case in [
        Case::Dense,
        Case::Bnb8,
        #[cfg(feature = "ggml")]
        Case::FrozenQ8,
    ] {
        let path = fixture(false, "native", case)?;
        let owner = launch_mesh(&path.0, [["cuda"]], case, None)?;
        check(&owner[0], launch_mesh(&path.0, [["cuda", "hip"]], case, None)?)?;
    }
    Ok(())
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA and HIP devices with matching kernel images"]
fn cuda_and_hip_decoder_replicas() -> Result<()> {
    let path = fixture(true, "replicas", Case::Uneven)?;
    let owner = launch_mesh(&path.0, [["cuda"]], Case::Uneven, None)?;
    check(&owner[0], launch_mesh(&path.0, [["cuda", "hip"]], Case::Uneven, None)?)?;
    for zero in [Zero::One, Zero::Two, Zero::Three] {
        check(
            &owner[0],
            launch_mesh(&path.0, [["cuda"], ["hip"]], Case::Sharded(zero), None)?,
        )?;
    }
    Ok(())
}
