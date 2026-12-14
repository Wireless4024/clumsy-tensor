//! Deferred execution paired with its mapper-owned GPU launch plan.
use crate::launch::{
    LaunchContext,
    PlanResult,
};

/// Metadata-only policies for flat and general-strided scalar maps. Traversal
/// captures the policy without retaining a device, function or calculated plan.
pub(crate) enum MapPolicy {
    Contiguous { input_bytes: usize, output_bytes: usize },
    Strided { rank: usize },
}
impl MapPolicy {
    #[inline]
    pub(crate) fn plan(&self, numel: u64, context: &LaunchContext<'_>) -> PlanResult {
        match *self {
            Self::Contiguous {
                input_bytes,
                output_bytes,
            } => {
                let gpu = context.gpu;
                let workgroups_per_unit =
                    if input_bytes == 4 && output_bytes == 4 && numel > u64::from(gpu.compute_unit_count) * 1024 {
                        32
                    } else {
                        4
                    };
                let mut decision = context.linear(numel, 256, workgroups_per_unit)?;
                if let crate::launch::LaunchDecision::Run(plan) = &mut decision
                    && gpu.backend == crate::launch::Backend::Hip
                {
                    // Cap narrow types at four jobs per work item; larger tensors target 16 bytes.
                    let jobs_per_item = if numel >= 32 * 1024 {
                        (16 / input_bytes.max(1)).clamp(1, 4)
                    } else {
                        4
                    };
                    let workgroups = numel.div_ceil(u64::from(plan.config.workgroup_size[0]) * jobs_per_item as u64);
                    plan.config.workgroup_count[0] = workgroups.min(u64::from(plan.config.workgroup_count[0])) as u32;
                }
                Ok(decision)
            }
            Self::Strided { rank } => {
                let (workgroup_size, workgroups_per_unit) = if rank > 4 { (128, 8) } else { (256, 4) };
                context.linear(numel, workgroup_size, workgroups_per_unit)
            }
        }
    }
}

#[must_use = "lazy work does not execute until execute() is called"]
pub trait LazyWork {
    type Output;
    /// Execute once on the calling processor.
    /// # Safety
    /// Satisfy the constructing mapper's memory, metadata and participation
    /// contracts. GPU execution must use its successful launch plan; the host
    /// execution adapter, when provided, runs without a GPU launch.
    unsafe fn execute(self) -> Self::Output;
    /// Calculate a plan from current runtime facts without executing the callback
    /// or dereferencing device pointers. The dispatcher may retain the result.
    fn launch_plan(&self, context: &LaunchContext<'_>) -> PlanResult;
}

/// Statically dispatched execution and planning callbacks. Neither construction
/// nor planning executes tensor work; no plan or runtime resources are cached.
/// The mapper documents the execution callback's unsafe obligations.
#[must_use = "lazy work does not execute until execute() is called"]
pub struct LazyFnWork<F, P> {
    callback: F,
    planner: P,
}

impl<F, P> LazyFnWork<F, P> {
    #[inline(always)]
    pub const fn new(callback: F, planner: P) -> Self {
        Self { callback, planner }
    }
}

impl<F: FnOnce() -> O, P: Fn(&LaunchContext<'_>) -> PlanResult, O> LazyWork for LazyFnWork<F, P> {
    type Output = O;
    #[inline(always)]
    unsafe fn execute(self) -> Self::Output {
        (self.callback)()
    }
    #[inline(always)]
    fn launch_plan(&self, context: &LaunchContext<'_>) -> PlanResult {
        (self.planner)(context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn planning_uses_current_facts_without_executing_or_caching() {
        let called = core::cell::Cell::new(false);
        let owned = core::cell::Cell::new(7);
        let plans = core::cell::Cell::new(0);
        let work = LazyFnWork::new(
            || {
                called.set(true);
                owned
            },
            |context: &LaunchContext<'_>| {
                plans.set(plans.get() + 1);
                context.linear(1024, 256, 4)
            },
        );
        // Synthetic device limits; the plan only has to come from the hook.
        let gpu = crate::launch::Gpu {
            backend: crate::launch::Backend::Cuda,
            compute_capability: (8, 9),
            compute_unit_count: 16,
            multiprocessor_count: 16,
            subgroup_size: 32,
            max_work_items_per_workgroup: 1024,
            max_workgroup_size: [1024, 1024, 64],
            max_grid_dim: [65535, 65535, 65535],
            max_work_items_per_multiprocessor: 1536,
            max_workgroups_per_multiprocessor: 24,
            registers_per_workgroup: 65536,
            registers_per_multiprocessor: 65536,
            shared_bytes_per_multiprocessor: 102400,
            shared_bytes_per_workgroup: 49152,
            shared_bytes_per_workgroup_optin: 99328,
            l2_bytes: 1 << 20,
        };
        let function = crate::launch::KernelResources {
            max_work_items_per_workgroup: 1024,
            registers_per_work_item: 16,
            static_shared_bytes: 1024,
            local_bytes: 0,
            max_dynamic_shared_bytes: 48128,
        };
        let context = LaunchContext {
            gpu: &gpu,
            function: &function,
        };
        let crate::launch::LaunchDecision::Run(plan) = work.launch_plan(&context).unwrap() else {
            panic!("nonempty work");
        };
        assert_eq!(plan.work_items, 1024);
        assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
        assert_eq!(plans.get(), 1);
        assert!(!called.get());
        let limited = crate::launch::KernelResources {
            max_work_items_per_workgroup: 64,
            ..function
        };
        let current = LaunchContext {
            gpu: &gpu,
            function: &limited,
        };
        let crate::launch::LaunchDecision::Run(plan) = work.launch_plan(&current).unwrap() else {
            panic!("nonempty work");
        };
        assert_eq!(plan.work_items, 1024);
        assert_eq!(plan.config.workgroup_size, [64, 1, 1]);
        assert_eq!(plan.config.workgroup_count, [16, 1, 1]);
        assert_eq!(plans.get(), 2);
        assert!(!called.get());
        assert_eq!(unsafe { work.execute() }.get(), 7);
        assert!(called.get());
    }
}
