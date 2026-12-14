//! One device timing protocol for every recipe; preparation/readback stay outside it.
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::launch::LaunchDecision;
use clumsy_tensor::{
    Device,
    operation::kernel::Prepared,
};
use clumsy_tensor_benchmark::Mode;
use serde_json::{
    Value,
    json,
};

pub struct Protocol {
    pub warmup: usize,
    pub repetitions: usize,
    pub samples: usize,
}
impl Protocol {
    pub async fn execute<A: Copy, W>(
        &self,
        prepared: &mut Prepared<'_, '_, A, W>,
        device: &Device,
        mode: Mode,
        logical_bytes: u64,
    ) -> Result<Value> {
        let describe = |decision| -> Result<Value> {
            Ok(match decision {
                Some(LaunchDecision::Run(plan)) => {
                    json!({"workgroup_count":plan.config.workgroup_count,"workgroup_size":plan.config.workgroup_size,
                "dynamic_shared_bytes":plan.config.dynamic_shared_bytes,"cooperative":plan.config.cooperative,
                "work_items":plan.work_items})
                }
                other => anyhow::bail!("expected a nonempty device launch, got {other:?}"),
            })
        };
        let launch = describe(prepared.launch_decision())?;
        let mut result = json!({"launch":launch,"entrypoint":prepared.entry_name()});
        if let Some(second) = prepared.second_launch_decision() {
            result["second_launch"] = describe(Some(second))?;
            result["second_entrypoint"] = json!(prepared.second_entry_name());
        }
        if mode == Mode::Timing {
            for _ in 0..self.warmup {
                prepared.run()?;
            }
            device.synchronize().await?;
            // Prime retained timing resources and the first batch outside the samples.
            let priming = prepared.time(self.repetitions)?;
            let mut samples = Vec::with_capacity(self.samples);
            for _ in 0..self.samples {
                samples.push(prepared.time(self.repetitions)?.mean_us());
            }
            ensure!(
                samples.iter().all(|v| v.is_finite() && *v > 0.),
                "invalid device timing sample"
            );
            let mut sorted = samples.clone();
            sorted.sort_by(f64::total_cmp);
            let median = if sorted.len() % 2 == 0 {
                (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.
            } else {
                sorted[sorted.len() / 2]
            };
            result["status"] = json!("measured");
            result["timing"] = json!({"method":priming.method,"sample_mean_us":samples,"median_us":median,
                "min_us":sorted[0],"max_us":sorted[sorted.len()-1],"warmup":self.warmup,
                "repetitions":self.repetitions,"priming_batches":1,"samples":self.samples,
                "logical_bytes_per_invocation":logical_bytes,"logical_gb_s":logical_bytes as f64/median/1000.,
                "correctness":"unqualified; join separate matching correctness evidence",
                "scope":"device interval around a serial batch, includes device dispatch scheduling and any queue gaps; excludes preparation, host encoding and readback"});
        } else {
            prepared.run()?;
        }
        Ok(result)
    }
}
