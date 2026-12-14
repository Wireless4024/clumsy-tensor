//! Manual synthetic comparison. No injected I/O sleeps or global cache changes.
//! Linux page-cache advice and process CPU time use the libc bindings:
//! https://man7.org/linux/man-pages/man2/posix_fadvise.2.html
//! https://man7.org/linux/man-pages/man2/mincore.2.html
//! https://man7.org/linux/man-pages/man3/clock_gettime.3.html
#[cfg(target_os = "linux")]
mod comparison {
    use anyhow::{
        Context,
        ensure,
    };
    use clumsy_nn::*;
    use std::{
        fs,
        io::Read,
        os::fd::AsRawFd,
        path::PathBuf,
        time::Instant,
    };

    struct Files(PathBuf);
    impl Drop for Files {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn cpu_time() -> Result<f64> {
        let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(time.tv_sec as f64 + time.tv_nsec as f64 * 1e-9)
    }
    fn cache_state(file: &fs::File, cold: bool) -> Result<(usize, usize)> {
        if cold {
            let code = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
            if code != 0 {
                return Err(std::io::Error::from_raw_os_error(code).into());
            }
        } else {
            let mut file = file.try_clone()?;
            let mut buffer = [0u8; 65_536];
            use std::io::{
                Seek,
                SeekFrom,
            };
            file.seek(SeekFrom::Start(0))?;
            while file.read(&mut buffer)? != 0 {}
        }
        let len = usize::try_from(file.metadata()?.len())?;
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
        ensure!(len != 0 && page != 0, "invalid page-cache probe extent");
        let mut pages = vec![0u8; len.div_ceil(page)];
        // No mapped bytes are accessed. The file is private to this example,
        // immutable, and retained throughout mincore; no mmap populating flags.
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        ensure!(address != libc::MAP_FAILED, "page-cache mapping failed");
        let code = unsafe { libc::mincore(address, len, pages.as_mut_ptr()) };
        let error = std::io::Error::last_os_error();
        let unmapped = unsafe { libc::munmap(address, len) };
        ensure!(unmapped == 0, "page-cache probe unmapping failed");
        if code != 0 {
            return Err(error.into());
        }
        let resident = pages.iter().filter(|&&v| v & 1 != 0).count();
        // Report the observation rather than infer coldness from successful advice.
        ensure!(
            !cold || resident == 0,
            "task-file cold advice left {resident} pages resident"
        );
        ensure!(cold || resident == pages.len(), "warm control is not fully page-cached");
        Ok((resident, pages.len()))
    }
    fn median(values: &[f64]) -> f64 {
        let mut values = values.to_vec();
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    }
    pub fn run() -> Result<()> {
        clumsy_runtime::run(async {
            let mut args = std::env::args().skip(1);
            let width = args.next().map(|s| s.parse::<usize>()).transpose()?.unwrap_or(1024);
            let tokens = args.next().map(|s| s.parse::<usize>()).transpose()?.unwrap_or(16);
            let trials = args.next().map(|s| s.parse::<usize>()).transpose()?.unwrap_or(7);
            ensure!(
                args.next().is_none()
                    && (1..=2048).contains(&width)
                    && (1..=64).contains(&tokens)
                    && (1..=31).contains(&trials),
                "usage: pipeline_compare [width:1..2048] [tokens:1..64] [trials:1..31]"
            );
            let root = PathBuf::from(format!("target/pipeline-compare-{}", std::process::id()));
            fs::create_dir_all("target")?;
            fs::create_dir(&root)?;
            let files = Files(root);
            let path = files.0.join("weights.safetensors");
            let store = VarStore::new();
            for id in 0..4 {
                let mut values = vec![0f32; width * width];
                for i in 0..width {
                    values[i * width + i] = (id + 1) as f32;
                }
                store.insert_parameter(
                    &format!("experts.{id}.weight"),
                    TensorMut::from_vec(values, &[width, width])?,
                )?;
            }
            store.save(&path).await?;
            drop(store);
            let file = fs::File::open(&path)?;
            file.sync_all()?;
            let device = Device::from_env()?;
            let bytes = width * width * 4;
            let input = Tensor::from_slice_on(&vec![0.25f32; tokens * width], &[tokens, width], &device).await?;
            let choices = (0..tokens)
                .flat_map(|t| {
                    [
                        ExpertChoice {
                            expert: t % 4,
                            weight: 0.75,
                        },
                        ExpertChoice {
                            expert: (t + 1) % 4,
                            weight: 0.25,
                        },
                    ]
                })
                .collect();
            let routing = ExpertRouting::new(4, (0..=tokens).map(|i| 2 * i).collect(), choices)?;
            let expected = (0..tokens)
                .flat_map(|t| {
                    std::iter::repeat_n(
                        0.25 * ((t % 4 + 1) as f32 * 0.75 + ((t + 1) % 4 + 1) as f32 * 0.25),
                        width,
                    )
                })
                .collect::<Vec<_>>();
            let selected = (0..tokens)
                .flat_map(|t| [t % 4, (t + 1) % 4])
                .collect::<std::collections::BTreeSet<_>>()
                .len();
            let mut samples = Vec::new();
            for cold in [false, true] {
                for trial in 0..trials {
                    // Alternating order prevents one mode always receiving the hotter GPU.
                    let modes = if trial % 2 == 0 {
                        ["serial-one", "serial-two", "pipeline", "pipeline-copy", "resident"]
                    } else {
                        ["resident", "pipeline-copy", "pipeline", "serial-two", "serial-one"]
                    };
                    for mode in modes {
                        let budget = bytes
                            * match mode {
                                "serial-one" => 1,
                                "resident" => 4,
                                _ => 2,
                            };
                        let p = Placement::new(
                            SourceArchive::open(&path).await?,
                            vec![PlacementOwner::new("compute", device.clone(), budget as u64)],
                        )?;
                        let mut modules = Vec::with_capacity(4);
                        for id in 0..4 {
                            modules.push(
                                linear_b(width, width, false, p.builder(DType::F32)?.pp(format!("experts.{id}")))
                                    .await?,
                            );
                        }
                        let loader = WeightLoader::new(
                            p.clone(),
                            LoadOptions {
                                slot_bytes: bytes,
                                slots_per_owner: 2,
                            },
                        )
                        .await?;
                        if mode == "pipeline-copy" {
                            loader.enable_copy_stream()?;
                        }
                        p.resolve(Some(&PlacementProfile {
                            default_residency: if mode == "resident" {
                                Residency::Resident
                            } else {
                                Residency::Streamed
                            },
                            ..Default::default()
                        }))?;
                        if mode == "resident" {
                            loader.materialize_resident().await?;
                        }
                        let warm = routing
                            .execute(&input, width, tokens * 2, async |id, rows: &Tensor| {
                                loader.forward_single(&modules[id], rows).await
                            })
                            .await?;
                        assert_eq!(warm.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, expected);
                        drop(warm);
                        p.trim_evictable().await?;
                        device.synchronize().await?;
                        let (resident_pages, total_pages) = cache_state(&file, cold)?;
                        let before = p.stats()?.source.payload_bytes;
                        let cpu = cpu_time()?;
                        let start = Instant::now();
                        let (out, pipeline) = if mode == "pipeline" || mode == "pipeline-copy" {
                            routing
                                .execute_pipelined(&input, width, tokens * 2, &loader, &modules)
                                .await?
                        } else {
                            (
                                routing
                                    .execute(&input, width, tokens * 2, async |id, rows: &Tensor| {
                                        loader.forward_single(&modules[id], rows).await
                                    })
                                    .await?,
                                PipelineStats::default(),
                            )
                        };
                        let wall_ms = start.elapsed().as_secs_f64() * 1000.;
                        let cpu_ms = (cpu_time()? - cpu) * 1000.;
                        assert_eq!(out.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, expected);
                        let stats = p.stats()?;
                        let loaded = stats.source.payload_bytes - before;
                        assert_eq!(
                            loaded,
                            if mode == "resident" {
                                0
                            } else {
                                (selected * bytes) as u64
                            }
                        );
                        assert!(stats.cache.peak_allocated_bytes[0] <= budget as u64);
                        assert_eq!(stats.active_leases, 0);
                        assert_eq!(stats.cache.reserved_bytes, [0]);
                        let staging = loader.stats()?.staging_bytes.iter().sum::<usize>();
                        samples.push(serde_json::json!({"mode":mode,"cold":cold,"trial":trial,"wall_ms":wall_ms,"cpu_ms":cpu_ms,
                    "source_bytes":loaded,"weight_budget":budget,"peak_weight_bytes":stats.cache.peak_allocated_bytes[0],"staging_bytes":staging,
                    "resident_file_pages":resident_pages,"total_file_pages":total_pages,"ahead_admissions":pipeline.ahead_admissions,"capacity_fallbacks":pipeline.capacity_fallbacks,
                    "copy_streams":loader.stats()?.copy_streams}));
                    }
                }
            }
            let mut summaries = Vec::new();
            for cold in [false, true] {
                for mode in ["serial-one", "serial-two", "pipeline", "pipeline-copy", "resident"] {
                    let rows = samples
                        .iter()
                        .filter(|s| s["mode"] == mode && s["cold"] == cold)
                        .collect::<Vec<_>>();
                    let wall = median(&rows.iter().map(|s| s["wall_ms"].as_f64().unwrap()).collect::<Vec<_>>());
                    let cpu = median(&rows.iter().map(|s| s["cpu_ms"].as_f64().unwrap()).collect::<Vec<_>>());
                    println!(
                        "{} {mode}: median {wall:.3} ms wall, {cpu:.3} ms process CPU",
                        if cold { "cold page cache" } else { "warm page cache" }
                    );
                    summaries
                        .push(serde_json::json!({"mode":mode,"cold":cold,"median_wall_ms":wall,"median_cpu_ms":cpu}));
                }
            }
            fs::write(
                "target/pipeline-compare.json",
                serde_json::to_vec_pretty(
                    &serde_json::json!({"device":std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_|"cpu".into()),
            "width":width,"tokens":tokens,"experts":4,"trials":trials,"samples":samples,"summaries":summaries}),
                )?,
            )
            .context("write comparison report")?;
            println!("Exact outputs verified; report: target/pipeline-compare.json");
            Ok(())
        })
    }
}
#[cfg(target_os = "linux")]
fn main() -> clumsy_nn::Result<()> {
    comparison::run()
}
#[cfg(not(target_os = "linux"))]
fn main() -> clumsy_nn::Result<()> {
    anyhow::bail!("pipeline_compare requires Linux")
}
