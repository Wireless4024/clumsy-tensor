#[path = "transform_cost/measure.rs"]
#[allow(dead_code)] // Retained for the explicitly enabled profiling entry point.
mod measure;
#[path = "transform_cost/workload.rs"]
mod workload;
use clumsy_tensor::{
    DType,
    Device,
    Result,
};
#[clumsy_compute_macros::test]
async fn analytic_qualification() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let (requests, complete) = workload::qualify(dtype, &Device::Cpu, dtype == DType::F64, || true).await?;
        assert!(complete);
        println!("TRANSFORM_COST_QUALIFY {dtype:?}: {requests} requests");
    }
    Ok(())
}
// Manual only: use tools/profile-transform-cost.py after enabling registration.
// #[clumsy_compute_macros::test]
#[allow(dead_code)]
async fn cpu_profile() -> Result<()> {
    let mut session = measure::Session::new("cpu-f64")?;
    let result = (async {
        if session.qualify(DType::F32, &Device::Cpu, false).await?
            && session.qualify(DType::F64, &Device::Cpu, true).await?
        {
            session.profile(DType::F64, &Device::Cpu).await?;
        }
        Ok(())
    })
    .await;
    session.finish(&result)?;
    result
}
