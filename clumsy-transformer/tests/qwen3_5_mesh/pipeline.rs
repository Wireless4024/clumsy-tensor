use super::*;
use clumsy_nn::mesh::{
    Log,
    PipelineOp,
    PipelineSchedule,
    log_path,
};
use clumsy_transformer::qwen::qwen3_5::mesh::{
    Pipeline,
    PipelineCuts,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Mode {
    Baseline,
    Folded,
    Window,
    HeadOnly,
    Save,
    Interrupt,
    Recut,
}

// Six microbatches including a one-sample tail. At three ranks this
// is exactly the minimum folded window, at two it has a longer steady state.
pub(super) const WINDOW: [[u32; LENGTH]; 11] = [
    TOKENS[0],
    TOKENS[1],
    TOKENS[2],
    [1, 3, 8, 20, 7, 5],
    [8, 17, 11, 15, 2, 9],
    [3, 3, 5, 15, 14, 2],
    [2, 8, 22, 4, 8, 31],
    [0, 11, 7, 2, 6, 12],
    [9, 5, 5, 12, 22, 5],
    [4, 11, 6, 1, 19, 27],
    [30, 27, 14, 31, 18, 5],
];

pub(super) fn all_layers() -> FullRank {
    FullRank {
        subtrees: ["model.layers", "model.norm", "lm_head"].map(Into::into).into(),
        ..Default::default()
    }
}

fn cuts(boundaries: &[usize], microbatch: usize) -> PipelineCuts<'_> {
    PipelineCuts {
        schedule: PipelineSchedule::OneFOneB,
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
        (Mode::Baseline, _) => PipelineCuts {
            samples: WINDOW.len(),
            ..cuts(&[3], 2)
        },
        (Mode::Folded, _) => PipelineCuts {
            schedule: PipelineSchedule::DualPipeV,
            samples: WINDOW.len(),
            ..cuts(if stages == 2 { &[1, 3, 5] } else { &[1, 2, 3, 4, 5] }, 2)
        },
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
        (Mode::Window, 3) => selection(),
        _ => all_layers(),
    };
    let folded = cut.schedule == PipelineSchedule::DualPipeV;
    let rows = if cut.samples == WINDOW.len() {
        &WINDOW[..]
    } else {
        &TOKENS[..]
    };
    let batches = cut.samples.div_ceil(cut.microbatch);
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
    let n = rows.len() as u64;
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
    let data = async |here: bool, target: bool| -> Result<Option<Tensor>> {
        if !here {
            return Ok(None);
        }
        let ids: Box<[_]> = rows
            .iter()
            .copied()
            .flat_map(|x| if target { labels(x) } else { x })
            .map(U24::new)
            .collect();
        Ok(Some(Tensor::from_slice_on(&ids, &[rows.len(), LENGTH], &device).await?))
    };
    let tokens = data(rank == 0, false).await?;
    let targets = data(if folded { rank == 0 } else { last }, true).await?;
    let trace = RefCell::new(Vec::new());
    let veto_after_drain = folded && stages == 3;
    let each = async |at: &At<'_, f32>| {
        decoder
            .run(at, [tokens.as_ref(), targets.as_ref()], u64::MAX, |event| {
                if last && mode == Mode::Interrupt && event.op == PipelineOp::Forward && event.microbatch == 1 {
                    // The peer still needs the last activation gradient.
                    std::fs::write(path.join("interrupted"), []).unwrap();
                    std::process::exit(42);
                }
                if veto_after_drain
                    && last
                    && at.samples().start == n
                    && event.partition == rank as usize
                    && event.microbatch + 1 == batches
                    && event.op == PipelineOp::Weights
                {
                    // This rank has no loss of its own, but still gets a veto.
                    at.loss(f64::NAN);
                }
                let end = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_micros();
                trace.borrow_mut().push((end, event));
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
    let rss = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).map(str::to_owned));
    let payload = world.payload_bytes() - before;
    // One BF16 activation per boundary and an F32 cotangent where tracked.
    let neighbors = u64::from(!last) + u64::from(rank > 0);
    let per_element = if mode == Mode::HeadOnly { 2 } else { 2 + 4 };
    let edges = if folded { 2 * neighbors } else { neighbors };
    assert_eq!(payload, edges * n * LENGTH as u64 * 32 * per_element);
    assert_eq!(step.verdict, Decision::Commit);
    assert_eq!(step.at, end);
    let (loss, count) = step.loss.unwrap();
    assert_eq!(count, n);
    report.total = loss;
    capture(&trainer.seats()[0], &mut report, updates, version, Case::Pipeline(mode)).await?;
    let events = trace.take();
    if folded || mode == Mode::Baseline {
        let mut live = BTreeSet::new();
        let mut deferred = BTreeSet::new();
        let mut forwards = 0;
        for (_, e) in &events {
            let key = (e.partition, e.microbatch);
            match e.op {
                PipelineOp::Forward => {
                    assert!(live.insert(key));
                    forwards += 1;
                }
                PipelineOp::Backward => assert!(live.remove(&key)),
                PipelineOp::Input => assert!(live.remove(&key) && deferred.insert(key)),
                PipelineOp::Weights => assert!(deferred.remove(&key)),
            }
            assert_eq!((e.live, e.deferred), (live.len(), deferred.len()));
        }
        assert_eq!(forwards, batches * if folded { 2 } else { 1 });
        assert_eq!(events.iter().any(|(_, e)| e.deferred != 0), folded);
        assert!(live.is_empty() && deferred.is_empty());
    } else {
        let order: Vec<_> = events
            .iter()
            .map(|(_, e)| (e.microbatch, e.op == PipelineOp::Backward, e.live))
            .collect();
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
    }
    let wait: Duration = events.iter().map(|(_, e)| e.wait).sum();
    let tapes = events.iter().map(|(_, e)| e.live + e.deferred).max().unwrap();
    assert!(tapes <= (if folded { 2 * stages + 1 } else { stages - rank }) as usize);
    assert_eq!(events.last().unwrap().1.sending, 0);
    let mut timeline = String::new();
    for (end, e) in &events {
        use std::fmt::Write;
        let op = match e.op {
            PipelineOp::Forward => 'F',
            PipelineOp::Backward => 'B',
            PipelineOp::Input => 'X',
            PipelineOp::Weights => 'W',
        };
        write!(
            timeline,
            " {op}{}:{}@{end}+{}/{}[{},{},{}]",
            e.partition,
            e.microbatch,
            e.work.as_micros(),
            e.wait.as_micros(),
            e.live,
            e.deferred,
            e.sending
        )?;
    }
    eprintln!(
        "{coord} {device:?} {mode:?} loss {loss}/{count}, window {ms:.3} ms, handoffs {wait:?}, payload {payload}, stored/gradients/moments {bytes}/{gradients}/{}, tapes {tapes}, device peak {peak:?}, process peak {rss:?}: {timeline}",
        gradients * 2
    );
    if mode == Mode::Save {
        trainer
            .checkpoint(Duration::from_secs(30))
            .await?
            .unwrap()
            .kept
            .map_err(|e| anyhow::anyhow!("checkpoint: {e}"))?;
    }
    if mode == Mode::Save || veto_after_drain {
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
            (
                false,
                PipelineCuts {
                    schedule: PipelineSchedule::DualPipeV,
                    ..cuts(&[1, 2, 3], 1)
                },
                "two microbatches per rank",
            ),
            (true, cuts(&[1], 2), "tied"),
            (false, cuts(&[6], 2), "nonempty"),
            (false, cuts(&[1], 0), "empty"),
        ] {
            let path = fixture(tied, "invalid-pipeline", Case::SixLayers)?;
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

fn compare_schedules(devices: [&str; 2]) -> Result<()> {
    let path = fixture(false, "schedules", Case::SixLayers)?;
    let owner = launch_mesh(&path.0, [[devices[0]]], Case::SixLayers, None)?;
    for mode in [Mode::Baseline, Mode::Folded] {
        compare_stages(&owner[0], launch_mesh(&path.0, [devices], Case::Pipeline(mode), None)?)?;
    }
    Ok(())
}

#[test]
fn same_window() -> Result<()> {
    compare_schedules(["cpu"; 2])
}

#[test]
fn folded_minimum_with_interior_rank() -> Result<()> {
    let path = fixture(false, "minimum", Case::SixLayers)?;
    let owner = launch_mesh(&path.0, [["cpu"]], Case::SixLayers, None)?;
    compare_stages(
        &owner[0],
        launch_mesh(&path.0, [["cpu"; 3]], Case::Pipeline(Mode::Folded), None)?,
    )
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA and HIP devices with matching kernel images"]
fn cuda_and_hip() -> Result<()> {
    compare_schedules(["cuda", "hip"])
}
