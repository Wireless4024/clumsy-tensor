use super::*;
use clumsy_nn::mesh::{
    Log,
    log_path,
};
use clumsy_transformer::qwen::qwen3_5::mesh::{
    Pipeline,
    PipelineCuts,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Mode {
    Window,
    HeadOnly,
    Save,
    Interrupt,
    Recut,
}

pub(super) fn all_layers() -> FullRank {
    FullRank {
        subtrees: ["model.layers", "model.norm", "lm_head"].map(Into::into).into(),
        ..Default::default()
    }
}

fn cuts(boundaries: &[usize], microbatch: usize) -> PipelineCuts<'_> {
    PipelineCuts {
        boundaries,
        samples: TOKENS.len(),
        microbatch,
        length: LENGTH,
    }
}

pub(super) async fn train(path: &Path, stages: u32, device: Device, mode: Mode) -> Result<Report> {
    let world = World::enter(MeshShape::new(1, stages, 1)?, &device).await?;
    let coord = world.coords()[0];
    let rank = coord.index(MeshAxis::Stage);
    let last = rank + 1 == stages;
    let (config, mut file) = clumsy_transformer::open_archive::<Config>(path).await?;
    let cut = match (mode, stages) {
        (Mode::Recut, _) => cuts(&[2], 1),
        (Mode::HeadOnly, _) => cuts(&[1], TOKENS.len()),
        (_, 3) => cuts(&[1, 2], 2),
        _ => cuts(&[1], 2),
    };
    let weights = match (mode, stages) {
        (Mode::HeadOnly, _) => FullRank {
            subtrees: ["lm_head".into()].into(),
            ..Default::default()
        },
        (_, 3) => selection(),
        _ => all_layers(),
    };
    let decoder = Pipeline::declare(config, &file, &world, &device, cut, &weights).await?;
    assert_eq!(file.stats().requested_bytes, 0);
    let store = decoder.load(&mut file).await?;
    let mut report = Report::default();
    let mut updates = BTreeMap::new();
    let mut bytes = 0;
    let mut gradients = 0;
    for p in &store.parameters() {
        let held = p.variable().held().unwrap();
        assert!(!held.is_cut());
        let value = p.variable().tensor();
        bytes += value.numel() * value.dtype().size_in_bytes();
        report
            .initial
            .insert(p.name().into(), (held.clone(), values(value).await?));
        if p.options().enabled {
            gradients += value.numel() * 4;
            updates.insert(p.name().into(), held.clone());
        }
    }
    assert_eq!(file.stats().requested_bytes, bytes as u64);
    let plan = decoder.plan();
    let seat = seat(store, coord, plan, &device, Case::Pipeline(mode)).await?;
    let mut trainer = if world.lineage().is_some() {
        let lineage = Lineage::enter(&world, None)?;
        Trainer::resume(&world, vec![seat], decoder.samples(), 0, &lineage).await?
    } else {
        Trainer::new(&world, vec![seat], decoder.samples(), 0, Position::default())?
    };
    let n = TOKENS.len() as u64;
    if matches!(mode, Mode::Interrupt | Mode::Recut) {
        assert_eq!(trainer.position(), Position { version: 1, cursor: n });
        let mut saved: Box<[Report]> = serde_json::from_slice(&std::fs::read(path.join("saved"))?)?;
        if mode == Mode::Recut {
            let moved = "model.layers.1.mlp.down_proj.weight";
            assert!(saved[1].parameters.contains_key(moved));
            assert_eq!(updates.contains_key(moved), rank == 0);
        }
        for old in &mut saved {
            old.parameters.retain(|name, _| updates.contains_key(&**name));
        }
        assert_eq!(saved.iter().map(|r| r.parameters.len()).sum::<usize>(), updates.len());
        unchanged(&trainer.seats()[0], &saved).await?;
    }
    // Only the two endpoints read the data, repeating it for subsequent windows.
    let data = if rank == 0 || last {
        let rows = if last { TOKENS.map(labels) } else { TOKENS };
        let ids: Box<[_]> = rows.into_iter().flatten().map(U24::new).collect();
        Some(Tensor::from_slice_on(&ids, &[TOKENS.len(), LENGTH], &device).await?)
    } else {
        None
    };
    let trace = RefCell::new(Vec::new());
    let each = async |at: &At<'_, f32>| {
        decoder
            .run(at, data.as_ref(), u64::MAX, |event| {
                if last && mode == Mode::Interrupt && !event.backward && event.microbatch == 1 {
                    // The peer still needs the last activation gradient.
                    std::fs::write(path.join("interrupted"), []).unwrap();
                    std::process::exit(42);
                }
                trace.borrow_mut().push(event);
            })
            .await?;
        let kept = at.gradient_bytes();
        assert_eq!(kept.gpu + kept.host, gradients);
        if mode == Mode::Save && last && at.samples().start == n {
            at.loss(f64::NAN);
        }
        Ok(())
    };
    let version = trainer.position().version + 1;
    let end = Position {
        version,
        cursor: version * n,
    };
    device.synchronize().await?;
    device.take_allocation_peak();
    world.start().await?;
    let before = world.payload_bytes();
    let start = Instant::now();
    let step = trainer.step(end, plan, &each).await?.context("missing window")?;
    device.synchronize().await?;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    let peak = device.take_allocation_peak();
    let payload = world.payload_bytes() - before;
    // One BF16 activation per boundary and an F32 cotangent where tracked.
    let neighbors = u64::from(!last) + u64::from(rank > 0);
    let per_element = if mode == Mode::HeadOnly { 2 } else { 2 + 4 };
    assert_eq!(payload, neighbors * n * LENGTH as u64 * 32 * per_element);
    assert_eq!(step.verdict, Decision::Commit);
    assert_eq!(step.at, end);
    let (loss, count) = step.loss.unwrap();
    assert_eq!(count, n);
    report.total = loss;
    capture(&trainer.seats()[0], &mut report, updates, version, Case::Pipeline(mode)).await?;
    let events = trace.take();
    let order: Vec<_> = events.iter().map(|e| (e.microbatch, e.backward, e.live)).collect();
    let expected: &[_] = match (mode, last) {
        (Mode::HeadOnly, _) => &[(0, false, 1), (0, true, 0)],
        (Mode::Recut, false) => &[
            (0, false, 1),
            (1, false, 2),
            (0, true, 1),
            (2, false, 2),
            (1, true, 1),
            (2, true, 0),
        ],
        (Mode::Recut, true) => &[
            (0, false, 1),
            (0, true, 0),
            (1, false, 1),
            (1, true, 0),
            (2, false, 1),
            (2, true, 0),
        ],
        (_, false) => &[(0, false, 1), (1, false, 2), (0, true, 1), (1, true, 0)],
        (_, true) => &[(0, false, 1), (0, true, 0), (1, false, 1), (1, true, 0)],
    };
    assert_eq!(order, expected);
    let wait: Duration = events.iter().map(|e| e.wait).sum();
    eprintln!(
        "1F1B {coord} {device:?} {mode:?} loss {loss}/{count}, window {ms:.3} ms, handoffs {wait:?}, payload {payload}, stored/gradients/moments {bytes}/{gradients}/{}, device peak {peak:?}: {events:?}",
        gradients * 2
    );
    if mode == Mode::Save {
        trainer
            .checkpoint(Duration::from_secs(30))
            .await?
            .unwrap()
            .kept
            .map_err(|e| anyhow::anyhow!("checkpoint: {e}"))?;
        let skipped = trainer
            .step(
                Position {
                    version: 2,
                    cursor: 2 * n,
                },
                plan,
                &each,
            )
            .await?
            .unwrap();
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

fn compare_stages(owner: &Report, reports: Box<[Report]>) -> Result<()> {
    let mut seen = BTreeSet::new();
    for report in &reports {
        for name in report.initial.keys() {
            assert!(seen.insert(name), "stored twice: {name}");
        }
    }
    assert_eq!(seen.len(), owner.initial.len());
    eprintln!("owner vs pipeline loss sums {}/{}", owner.total, reports[0].total);
    check_window(owner, reports)
}

#[test]
fn uneven_window_and_recovery() -> Result<()> {
    let path = fixture(false, "pipeline", Case::AllLayers)?;
    let owner = launch_mesh(&path.0, [["cpu"]], Case::AllLayers, None)?;
    let launch = |mode| {
        launch_mesh(
            &path.0,
            [["cpu"; 2]],
            Case::Pipeline(mode),
            Some(path.0.join("lineage")),
        )
    };
    let reports = launch(Mode::Save)?;
    std::fs::write(path.0.join("saved"), serde_json::to_vec(&reports)?)?;
    compare_stages(&owner[0], reports)?;
    launch(Mode::Interrupt)?;
    let interrupted = Log::<f32>::read(&log_path(&path.0.join("lineage"), 2))?;
    assert!(interrupted.windows.is_empty());
    launch(Mode::Recut)?;
    Ok(())
}

#[test]
fn one_microbatch_over_a_frozen_prefix() -> Result<()> {
    let path = fixture(false, "prefix", Case::Uneven)?;
    let reports = launch_mesh(&path.0, [["cpu"; 2]], Case::Pipeline(Mode::HeadOnly), None)?;
    assert!(reports[0].parameters.is_empty());
    assert!(reports[1].parameters["lm_head.weight"].first.iter().any(|&x| x != 0.));
    Ok(())
}

#[test]
fn fewer_microbatches_than_stages() -> Result<()> {
    let path = fixture(false, "short", Case::Uneven)?;
    let owner = launch_mesh(&path.0, [["cpu"]], Case::Uneven, None)?;
    let reports = launch_mesh(&path.0, [["cpu"; 3]], Case::Pipeline(Mode::Window), None)?;
    assert!(reports[1].parameters.is_empty()); // frozen, but the gradient must cross it
    compare_stages(&owner[0], reports)
}

#[test]
fn invalid_cuts_and_ties() -> Result<()> {
    clumsy_runtime::run(async {
        let world = World::enter(MeshShape::new(1, 2, 1)?, &Device::Cpu).await?;
        for (tied, cut, reason) in [
            (true, cuts(&[1], 2), "tied"),
            (false, cuts(&[3], 2), "nonempty"),
            (false, cuts(&[1], 0), "empty"),
        ] {
            let path = fixture(tied, "invalid-pipeline", Case::Uneven)?;
            let (config, file) = clumsy_transformer::open_archive::<Config>(&path.0).await?;
            let err = Pipeline::declare(config, &file, &world, &Device::Cpu, cut, &selection())
                .await
                .err()
                .context("admitted invalid pipeline")?;
            assert!(err.to_string().contains(reason), "{err:#}");
            assert_eq!(file.stats().requested_bytes, 0);
        }
        Ok(())
    })
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA and HIP devices with matching kernel images"]
fn cuda_and_hip() -> Result<()> {
    let path = fixture(false, "pipeline-native", Case::AllLayers)?;
    let owner = launch_mesh(&path.0, [["cuda"]], Case::AllLayers, None)?;
    let reports = launch_mesh(&path.0, [["cuda", "hip"]], Case::Pipeline(Mode::Window), None)?;
    compare_stages(&owner[0], reports)
}
