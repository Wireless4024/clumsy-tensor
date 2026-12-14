//! Bind a declared token axis to native packed profiles for a real residual MLP.
//! Select CUDA/HIP with CLUMSY_DEVICE and supply images with CLUMSY_KERNEL_IMAGES.
//! CPU execution exercises the same shape/scope contracts without native timing.

#[path = "support/axis_profile_mlp.rs"]
mod fixture;

#[clumsy_tensor::main]
async fn main() -> clumsy_nn::Result<()> {
    use clumsy_nn::{
        tuning::ModelProfile,
        *,
    };
    use clumsy_tensor::{
        TuningLevel,
        do_tuning,
    };

    let device = Device::from_env()?;
    let profile = ModelProfile::new();
    let model = fixture::AxisMlp::new(&device, &profile).await?;
    let sweep = fixture::capture_sweep(&model, &device).await?;
    let prefill = sweep.bind(&profile, fixture::partition("prefill"))?;
    anyhow::ensure!(
        prefill.row_bindings().len() == 3 && prefill.row_bindings().iter().all(|binding| binding.scale == 2),
        "native MLP trace did not establish M=2*tokens for every projection"
    );

    // ANCHOR: model_axis_profile
    for &tokens in sweep.anchors() {
        let input = fixture::input(&device, tokens).await?;
        let output = do_tuning(TuningLevel::Plans, || {
            prefill.scope_at(tokens, std::slice::from_ref(&input), || model.forward_single(&input))
        })
        .await?;
        fixture::check_output(&model, &input, output).await?;
    }
    let input = fixture::input(&device, 100).await?;
    let output = prefill
        .scope_at(100, std::slice::from_ref(&input), || model.forward_single(&input))
        .await?;
    fixture::check_output(&model, &input, output).await?;
    // The root coordinate is tokens=100; actual packed preparation receives M=200.
    // Native shape facts established this relation before entering the scope.
    // ANCHOR_END: model_axis_profile

    let report = profile.report();
    for workload in &report.workloads {
        println!(
            "phase={} axis={} domain={:?}",
            workload.partition.phase, workload.axis, workload.domain
        );
        #[cfg(any(feature = "cuda", feature = "hip"))]
        for packed in &workload.packed {
            println!(
                "packed N={} K={} rows_per_token={} measured_tokens={:?}",
                packed.fixed.n,
                packed.fixed.k,
                packed.rows_per_root,
                packed
                    .observations
                    .iter()
                    .map(|observation| observation.extent)
                    .collect::<Vec<_>>()
            );
        }
        for point in &workload.points {
            println!("tokens={} coverage={:?}", point.extent, point.groups);
        }
    }
    if matches!(device, Device::Cpu) {
        println!("CPU shape and scope checks completed; native family measurements are unavailable.");
    }
    println!("MODEL_AXIS_PROFILE_PASS input=[2,tokens,32] actual_rows=2*tokens held_out=100");
    Ok(())
}
