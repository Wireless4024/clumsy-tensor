//! Manual event-time versus executor-wakeup comparison; no production telemetry.
//! Uses the explicitly built clumsy-gpu-driver/tests/completion_kernel.cpp fixture.
//! Native event time is distinct from wall time and process CPU time.
//! https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html
#[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
mod measurement {
    use anyhow::{
        Context,
        ensure,
    };
    use clumsy_gpu_driver::{
        Buffer,
        Completion,
        Device,
        GpuBackend,
        Module,
        Stream,
    };
    use clumsy_nn::Result;
    use std::{
        future::Future,
        pin::Pin,
        rc::Rc,
        sync::{
            Arc,
            Mutex,
            atomic::{
                AtomicBool,
                Ordering,
            },
        },
        task::{
            Wake,
            Waker,
        },
        time::{
            Duration,
            Instant,
        },
    };
    struct Signal {
        thread: std::thread::Thread,
        start: Instant,
        notified: AtomicBool,
        wakes: Mutex<Vec<f64>>,
    }
    impl Wake for Signal {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.wakes
                .lock()
                .unwrap()
                .push(self.start.elapsed().as_secs_f64() * 1e6);
            self.notified.store(true, Ordering::Release);
            self.thread.unpark();
        }
    }
    fn cpu_time() -> Result<f64> {
        let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(time.tv_sec as f64 + time.tv_nsec as f64 * 1e-9)
    }
    fn drive<B: GpuBackend>(mut value: Completion<B>, start: Instant) -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
        let signal = Arc::new(Signal {
            thread: std::thread::current(),
            start,
            notified: AtomicBool::new(false),
            wakes: Mutex::new(Vec::new()),
        });
        let waker = Waker::from(signal.clone());
        let mut cx = std::task::Context::from_waker(&waker);
        let mut polls = Vec::new();
        loop {
            let begin = start.elapsed().as_secs_f64() * 1e6;
            let result = Pin::new(&mut value).poll(&mut cx);
            polls.push([begin, start.elapsed().as_secs_f64() * 1e6, f64::from(result.is_ready())]);
            if let std::task::Poll::Ready(result) = result {
                result?;
                break;
            }
            while !signal.notified.swap(false, Ordering::AcqRel) {
                ensure!(
                    start.elapsed() < Duration::from_secs(10),
                    "completion did not wake its executor"
                );
                std::thread::park_timeout(Duration::from_millis(10));
            }
        }
        let wakes = signal.wakes.lock().unwrap().clone();
        Ok((polls, wakes))
    }
    type Launch<B> = fn(&Rc<Stream<B>>, &Module<B>, &mut Buffer<B, u32>, u32, u32) -> Result<()>;
    fn median(mut values: Vec<f64>) -> f64 {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    }
    fn expected(mut value: u32, n: u32) -> u32 {
        for _ in 0..n {
            value ^= value << 13;
            value ^= value >> 17;
            value ^= value << 5;
        }
        value
    }
    fn measure<B: GpuBackend>(path: &str, trials: usize, launch: Launch<B>) -> Result<()> {
        let device = Device::<B>::new(0)?;
        let stream = device.new_stream()?;
        let module = unsafe { Module::<B>::load(&device, std::fs::read(path)?)? };
        let mut output = unsafe { stream.alloc::<u32>(1)? };
        let mut samples = Vec::new();
        for iterations in [1_000u32, 10_000, 100_000] {
            for trial in 0..trials + 4 {
                let modes = if trial % 2 == 0 {
                    ["future", "native-wait"]
                } else {
                    ["native-wait", "future"]
                };
                for mode in modes {
                    let mut begin = device.new_event(true)?;
                    let mut end = device.new_event(true)?;
                    stream.synchronize()?;
                    let cpu = cpu_time()?;
                    let start = Instant::now();
                    begin.record(&stream)?;
                    launch(&stream, &module, &mut output, iterations, 7)?;
                    end.record(&stream)?;
                    let completion = stream.completion()?;
                    let submitted_us = start.elapsed().as_secs_f64() * 1e6;
                    let (polls, wakes) = if mode == "future" {
                        drive(completion, start)?
                    } else {
                        completion.wait()?;
                        (Vec::new(), Vec::new())
                    };
                    let wall_us = start.elapsed().as_secs_f64() * 1e6;
                    let cpu_us = (cpu_time()? - cpu) * 1e6;
                    let gpu_us = begin.elapsed_ms(&end)? as f64 * 1000.;
                    ensure!(
                        stream.clone_dtoh(&output)? == [expected(7, iterations)],
                        "native fixture output mismatch"
                    );
                    if trial >= 4 {
                        samples.push(serde_json::json!({"iterations":iterations,"mode":mode,"trial":trial-4,
                        "wall_us":wall_us,"cpu_us":cpu_us,"gpu_us":gpu_us,"submitted_us":submitted_us,"polls":polls,"wakes_us":wakes}));
                    }
                }
            }
        }
        let mut summaries = Vec::new();
        for iterations in [1_000u32, 10_000, 100_000] {
            for mode in ["future", "native-wait"] {
                let rows = samples
                    .iter()
                    .filter(|s| s["iterations"] == iterations && s["mode"] == mode)
                    .collect::<Vec<_>>();
                let wall = median(rows.iter().map(|s| s["wall_us"].as_f64().unwrap()).collect());
                let gpu = median(rows.iter().map(|s| s["gpu_us"].as_f64().unwrap()).collect());
                let cpu = median(rows.iter().map(|s| s["cpu_us"].as_f64().unwrap()).collect());
                println!(
                    "{} {iterations} iterations {mode}: {wall:.1} us host, {gpu:.1} us native GPU, {cpu:.1} us process CPU",
                    B::BACKEND.name()
                );
                summaries.push(serde_json::json!({"iterations":iterations,"mode":mode,"median_wall_us":wall,"median_gpu_us":gpu,"median_cpu_us":cpu}));
            }
        }
        std::fs::create_dir_all("target")?;
        std::fs::write(
            "target/completion-latency.json",
            serde_json::to_vec_pretty(
                &serde_json::json!({"backend":B::BACKEND.name(),"trials":trials,"samples":samples,"summaries":summaries}),
            )?,
        )?;
        Ok(())
    }
    #[cfg(feature = "cuda")]
    fn cuda(
        stream: &Rc<Stream<clumsy_gpu_driver::Cuda>>,
        module: &Module<clumsy_gpu_driver::Cuda>,
        out: &mut Buffer<clumsy_gpu_driver::Cuda, u32>,
        mut n: u32,
        mut seed: u32,
    ) -> Result<()> {
        let function = module.function(c"completion_work")?;
        let (mut pointer, _guard) = out.device_ptr_mut(stream)?;
        let mut args = [
            (&mut pointer as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut seed as *mut u32).cast(),
        ];
        unsafe {
            clumsy_gpu_driver::cuda::check(stream.context().api().cuLaunchKernel(
                function,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                stream.raw(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ))?;
        }
        Ok(())
    }
    #[cfg(feature = "hip")]
    fn hip(
        stream: &Rc<Stream<clumsy_gpu_driver::Hip>>,
        module: &Module<clumsy_gpu_driver::Hip>,
        out: &mut Buffer<clumsy_gpu_driver::Hip, u32>,
        mut n: u32,
        mut seed: u32,
    ) -> Result<()> {
        let function = module.function(c"completion_work")?;
        let (mut pointer, _guard) = out.device_ptr_mut(stream)?;
        let mut args = [
            (&mut pointer as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
            (&mut seed as *mut u32).cast(),
        ];
        unsafe {
            clumsy_gpu_driver::hip::check(stream.context().api().hipModuleLaunchKernel(
                function,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                stream.raw(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ))?;
        }
        Ok(())
    }
    pub fn run() -> Result<()> {
        let mut args = std::env::args().skip(1);
        let backend = args.next().context("backend: cuda or hip")?;
        let path = args.next().context("path to trusted completion fixture")?;
        let trials = args.next().map(|s| s.parse::<usize>()).transpose()?.unwrap_or(31);
        ensure!(
            args.next().is_none() && (1..=101).contains(&trials),
            "usage: completion_latency cuda|hip <fixture> [trials:1..101]"
        );
        match backend.as_str() {
            #[cfg(feature = "cuda")]
            "cuda" => measure(&path, trials, cuda),
            #[cfg(feature = "hip")]
            "hip" => measure(&path, trials, hip),
            _ => anyhow::bail!("requested backend is not compiled"),
        }
    }
}
#[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
fn main() -> clumsy_nn::Result<()> {
    measurement::run()
}
#[cfg(not(all(target_os = "linux", any(feature = "cuda", feature = "hip"))))]
fn main() -> clumsy_nn::Result<()> {
    anyhow::bail!("completion_latency requires Linux and CUDA or HIP")
}
