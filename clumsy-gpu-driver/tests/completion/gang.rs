//! A mixed-device recording for offline inspection. Run this test alone; the
//! launcher and both members each install a process-wide gang file reporter.
use super::{
    Device,
    GpuBackend,
    Launch,
    Module,
    cuda_launch,
    expected,
    hip_launch,
};
use clumsy_gpu_driver::profiling::{
    drain_gpu,
    gpu_span,
};
use clumsy_runtime::gang::{
    self,
    Entries,
};
use fastrace::{
    future::FutureExt as _,
    local::LocalSpan,
};
use std::{
    process::Command,
    time::{
        Duration,
        Instant,
    },
};

type Check = Result<(), Box<dyn std::error::Error>>;

#[test]
#[ignore = "requires both completion images, fastrace/enable and CLUMSY_GANG_SPANS"]
fn mixed_recording() -> Check {
    let seat = gang::arrive()?;
    gang::report_spans_from_env()?.expect("set CLUMSY_GANG_SPANS to a fresh directory");
    if let Some(seat) = seat {
        let result = match seat.slot {
            0 => clumsy_runtime::run(member(&seat, "CLUMSY_COMPLETION_CUDA_IMAGE", cuda_launch)),
            1 => clumsy_runtime::run(member(&seat, "CLUMSY_COMPLETION_HIP_IMAGE", hip_launch)),
            _ => unreachable!(),
        };
        if let Err(error) = &result {
            gang::leaving(false, &error.to_string());
        }
        gang::flush_spans();
        return result;
    }
    let job = gang::Job {
        name: "mixed-recording".into(),
        rendezvous_deadline: Duration::from_secs(60),
        pass_deadline: Duration::from_secs(60),
        settings: Entries::default(),
        members: [Entries::default(), Entries::default()].into(),
        gangs: 1,
        starts: None,
        memory_node_per_run: false,
        fabric: gang::Fabric::LOOPBACK,
        record: false,
        restarts: 0,
        lineage: None,
        base: None,
        holds: Box::default(),
        trace: None,
    };
    let mut program = Command::new(std::env::current_exe()?);
    program.args(["--exact", "gang::mixed_recording", "--ignored", "--nocapture"]);
    let end = gang::launch(&job, &mut program)?;
    gang::flush_spans();
    assert_eq!(end, gang::End::Finished);
    Ok(())
}

async fn member<B: GpuBackend>(seat: &gang::Bootstrap, image: &str, launch: Launch<B>) -> Check {
    let device = Device::<B>::new(0)?;
    // SAFETY: the explicit fixture exports completion_work with the ABI used
    // by launch. Each stream writes its own word before we read it back.
    let module = unsafe { Module::load(&device, std::fs::read(std::env::var_os(image).expect(image))?)? };
    let lane = || -> clumsy_gpu_driver::Result<_> {
        let stream = device.new_stream()?;
        let output = unsafe { stream.alloc::<u32>(1)? };
        Ok((stream, output))
    };
    let mut lanes = [lane()?, lane()?];
    let steps = [200_000, 2_000_000];
    let seeds = [7, 13];
    let answers = steps.map(|n| seeds.map(|seed| expected(seed, n)));
    let attempt = gang::join(seat, &Entries::default(), None).await?;
    let peer = attempt.route(1 - seat.slot)?;
    attempt.start().await?;

    // Warm up both roles, then time the whole batch including both drains.
    for (first, last) in [(1_u64, 2), (3, 26)] {
        let start = Instant::now();
        for pass in first..=last {
            if seat.slot == 0 {
                attempt.begin(pass, &[]).await?;
            } else {
                assert_eq!(attempt.announced().await?.unwrap().pass, pass);
            }
            let long = pass % 2 == u64::from(seat.slot);
            let work = usize::from(long);
            let iterations = steps[work];
            let span =
                gang::pass_span("completion.pass", pass).with_property(|| ("iterations", iterations.to_string()));
            async {
                // Submit both kernels before waiting on either stream.
                for ((stream, output), seed) in lanes.iter_mut().zip(seeds) {
                    let _host = LocalSpan::enter_with_local_parent("completion_work");
                    let mut gpu = gpu_span(stream, "kernel", "completion_work");
                    launch(stream, &module, output, iterations, seed).inspect_err(|_| gpu.submission_failed())?;
                }
                let mut got = [0; 2];
                for ((stream, output), word) in lanes.iter().zip(&mut got) {
                    stream.memcpy_dtoh_async(output, std::slice::from_mut(word)).await?;
                }
                assert_eq!(got, answers[work]);
                if long {
                    peer.send(b"result", &got[0].to_be_bytes()).await?;
                } else {
                    let mut landing = gang::HostLanding::new(4);
                    peer.receive(b"result", 4, &mut landing).await?;
                    assert_eq!(landing.into_bytes(), answers[1][0].to_be_bytes());
                }
                Check::Ok(())
            }
            .in_span(span)
            .await?;
        }
        let stats = drain_gpu().await;
        assert_eq!(stats.completed, 4 * last, "{stats:?}");
        peer.agree("drained", &last.to_be_bytes()).await?;
        if seat.slot == 0 {
            println!("passes={first}..={last} elapsed_ns={}", start.elapsed().as_nanos());
        }
    }
    attempt.finish().await?;
    Ok(())
}
