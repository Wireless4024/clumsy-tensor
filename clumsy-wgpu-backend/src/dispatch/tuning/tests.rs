use super::*;
use crate::{
    Wgpu,
    device::tests::{
        load,
        selected,
    },
    transfer,
};
use clumsy_compute::{
    BF16,
    DType,
    memory::Global,
};
use clumsy_kernels::{
    TuningPolicy::{
        Bypass,
        Enabled,
    },
    backend::{
        Access,
        Adapter,
        BufferSpec,
        ErasedDevice,
        Format,
        Initialization,
        KernelPacket,
        PrepareOptions,
        ResourceView,
    },
    reduce::arguments::RmsNormArgs,
};

#[test]
fn only_distinct_nonempty_grids_are_eligible() {
    use RowGrid::{
        Full,
        Strided,
    };
    assert_eq!(Full.workgroups(0), None);
    assert_eq!(Full.workgroups(1), Some(1));
    assert_eq!(Strided.workgroups(0), None);
    assert_eq!(Strided.workgroups(1), None);
    for (full, strided) in [(2, 1), (3, 2), (128, 64), (65535, 32768)] {
        assert_eq!(Full.workgroups(full), Some(full));
        assert_eq!(Strided.workgroups(full), Some(strided));
    }
}

fn invocation(rows: usize, cols: usize) -> Result<(KernelPacket, u64)> {
    let args = RmsNormArgs::<BF16, f32> {
        source: Global::new(std::ptr::null()),
        weight: Global::new(std::ptr::null()),
        output: Global::new_mut(std::ptr::null_mut()),
        rows: rows as u64,
        cols: cols as u64,
        eps: 1e-6,
    };
    let work = TYPED.admission().unwrap()(&args)?;
    Ok((KernelPacket::new(&args, &[0, 1, 2])?, work))
}

fn spec(count: usize) -> Result<BufferSpec> {
    BufferSpec::new(Format::Dense(DType::BF16), count * 2, 2)
}

fn read(b: &dyn clumsy_kernels::backend::ErasedBuffer) -> Result<ResourceView<'_>> {
    ResourceView::new(b, 0, b.spec().bytes(), Access::Read, Initialization::Initialized)
}

fn encode(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(|x| BF16::from_f32(x).to_bits().to_le_bytes()).collect()
}

// Exercise each recipe independently of which wins on this device. A fresh
// output for each grid catches missed rows even if the first pass was right.
async fn compare_grids(device: &Rc<Device>, module: &Loaded, rows: usize, cols: usize) -> Result<()> {
    let (packet, work) = invocation(rows, cols)?;
    let pipeline = module.entry(device, TYPED.name()).await?;
    let source = Rc::new(device.allocate(spec(rows * cols)?).await?);
    let weight = Rc::new(device.allocate(spec(cols)?).await?);
    let x = |i: usize| (1 + i % 61) as f32 / 16.;
    let w = |i: usize| 0.5 + (i % 29) as f32 / 16.;
    // SAFETY: private dense inputs with exactly representable BF16 values.
    unsafe {
        transfer::write(device.clone(), source.clone(), 0, encode((0..rows * cols).map(x))).await?;
        transfer::write(device.clone(), weight.clone(), 0, encode((0..cols).map(w))).await?;
    }
    let mut reference = None;
    for choice in [RowGrid::Full, RowGrid::Strided] {
        let output = Rc::new(device.allocate(spec(rows * cols)?).await?);
        let mut dispatch = Dispatch::new(
            device,
            pipeline.clone(),
            &[&source.raw, &weight.raw, &output.raw],
            packet.bytes(),
            work,
        )
        .await?;
        let args = (dispatch.workgroups, packet.bytes().into());
        let mut runtime = (device.as_ref(), &mut dispatch);
        let mut grid = choice.prepare(&mut runtime, &args)?.unwrap();
        // SAFETY: the admitted packet covers the two inputs and a disjoint,
        // exclusively owned output. Readback follows the complete overwrite.
        let bytes = unsafe {
            choice.run(&mut runtime, &mut grid)?;
            transfer::read(device.clone(), output, 0..rows * cols * 2).await?
        };
        let mut max_ulp = 0;
        for (row, values) in bytes.chunks_exact(2 * cols).enumerate() {
            let sum: f32 = (0..cols).map(|i| x(row * cols + i).powi(2)).sum();
            let scale = (sum / cols as f32 + 1e-6).sqrt().recip();
            for (i, &pair) in values.as_chunks::<2>().0.iter().enumerate() {
                let expected = BF16::from_f32(x(row * cols + i) * scale * w(i));
                max_ulp = max_ulp.max(u16::from_le_bytes(pair).abs_diff(expected.to_bits()));
            }
        }
        assert!(max_ulp <= 2, "{choice:?} {rows}x{cols}: {max_ulp} ULP");
        if let Some(full) = &reference {
            assert!(full == &bytes, "{rows}x{cols}: changing the grid changed the result");
        } else {
            reference = Some(bytes);
        }
        let sample = dispatch.time(device, 32).await?;
        eprintln!(
            "WGPU_RMS_GRID {rows}x{cols} {choice:?} grid={grid} max_ulp={max_ulp} mean_us={:?}",
            sample.map(|t| t.mean_us())
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a reserved hardware adapter and the reduce shader store"]
fn native_rmsnorm_grids_and_prepared_policy() -> Result<()> {
    use TuningLevel::{
        Heuristic,
        Plans,
    };
    for features in ["features=none", "features=all"] {
        clumsy_runtime::block_on_bare(async {
            let owner = Adapter::<Wgpu>::new(Device::open(&selected(features)?)?);
            let device = owner.device();
            eprintln!("WGPU_RMS_ADAPTER {features} {:?}", device.raw.adapter_info());
            // Load an alias first. Sharing the compiled shader is correct;
            // mistaking the alias for the owner of the recipe is not.
            let shaders = clumsy_kernels::catalogue::with_variant(&REDUCE, crate::KEY, |_, v| {
                v.and_then(clumsy_kernels::Variant::shaders)
            })
            .context("missing reduce shaders")?;
            // SAFETY: this is the registered shader table, unchanged.
            let alias = clumsy_kernels::Module::new("alias")
                .with_variant(unsafe { clumsy_kernels::Variant::new(crate::KEY).with_shaders(shaders) });
            let other = owner.load_module(&alias).await?;
            let module = load(device, &REDUCE).await?;
            let spirv = module.format == crate::artifact::ShaderFormat::Spirv;
            let pipeline = module.entry(device, TYPED.name()).await?;
            if spirv && features == "features=all" {
                for (rows, cols) in [(3, 131), (128, 256), (513, 1024)] {
                    compare_grids(device, &module, rows, cols).await?;
                }
            }
            let timestamps = device.grants.features.contains(crate::TIMESTAMP_QUERY);
            let loaded = owner.load_module(&REDUCE).await?;
            let (packet, work) = invocation(128, 256)?;
            let key = (128, packet.bytes().into());
            let matrix = spec(128 * 256)?;
            let weight = owner.upload(spec(256)?, encode((0..256).map(|_| 1.))).await?;
            let effort = if timestamps { Plans } else { Heuristic };
            for (tuning, cached, sign) in [
                (Bypass, None, 1.),
                (Enabled(Heuristic), Some(Heuristic), -1.),
                (Enabled(Plans), Some(effort), 1.),
                (Enabled(Heuristic), Some(effort), -1.),
                (Bypass, Some(effort), 1.),
            ] {
                let expected = encode((0..128 * 256).map(|_| sign));
                let source = owner.upload(matrix, expected.clone()).await?;
                let output = owner.upload(matrix, vec![0; matrix.bytes()]).await?;
                let views = [
                    read(&*source)?,
                    read(&*weight)?,
                    ResourceView::new(
                        &*output,
                        0,
                        matrix.bytes(),
                        Access::Write,
                        Initialization::Uninitialized,
                    )?,
                ];
                let operation = packet.operation(Some(&REDUCE), TYPED.name(), work);
                // SAFETY: each invocation has fresh, exclusively held roots and
                // the same admitted offsets. All accesses are ordered on this queue.
                unsafe {
                    if cached.is_none() {
                        let alias_call = packet.operation(Some(&alias), TYPED.name(), work);
                        owner
                            .prepare(
                                alias_call,
                                &views,
                                Some(&*other),
                                PrepareOptions { tuning: Enabled(Plans) },
                            )
                            .await?;
                        assert!(pipeline.row_grids.get().is_none());
                    }
                    let mut dispatch = owner
                        .prepare(operation, &views, Some(&*loaded), PrepareOptions { tuning })
                        .await?;
                    if let Some(level) = cached.filter(|_| spirv) {
                        let cache = pipeline.row_grids.get().unwrap().as_ref().unwrap().borrow();
                        let record = cache.get(&key).unwrap();
                        assert_eq!(record.searched_level, level);
                        eprintln!("WGPU_RMS_PREPARE {tuning:?} timestamps={timestamps} {record:?}");
                    } else {
                        assert!(pipeline.row_grids.get().is_none());
                    }
                    if !spirv || tuning != Enabled(Plans) || !timestamps {
                        assert!(owner.readback(read(&*output)?).await?.iter().all(|&x| x == 0));
                    }
                    dispatch.run()?;
                    assert!(owner.readback(read(&*output)?).await? == expected);
                }
            }
            Ok::<_, anyhow::Error>(())
        })?;
    }
    Ok(())
}
