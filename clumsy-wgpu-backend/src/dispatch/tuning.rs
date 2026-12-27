//! The BF16 RMSNorm workgroup entry strides over rows by the actual grid
//! width. Changing that stride never splits a row or changes its reduction.
//! Each pass overwrites the disjoint output and initializes its own workgroup
//! storage, so neither warmups nor timed repetitions need a reset dispatch.
use super::{
    Device,
    Dispatch,
    KernelOperation,
    Loaded,
};
use anyhow::{
    Context,
    Result,
};
use clumsy_kernels::{
    REDUCE,
    TuningLevel,
    autotune::{
        AutotunableImpl,
        Measurement,
        ModuleTuning,
        TuningCache,
        TuningNamespace,
        TuningOptions,
    },
    reduce::exports::clumsy_rmsnorm_bf16_workgroup::TYPED,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::RefCell,
    rc::Rc,
};

pub(crate) type RowGrids = Rc<RefCell<TuningCache<RowGrid>>>;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) enum RowGrid {
    Full,
    Strided,
}

fn enroll(device: &Device, module: &Loaded, dispatch: &Dispatch) -> Option<RowGrids> {
    let executable = module.registered_source(&REDUCE, dispatch.pipeline.entry)?;
    let info = device.raw.adapter_info();
    let compatibility = format!(
        "vulkan-spirv-v1\0{}\0{}\0{}\0{}\0{}\0{}\0{}\0{}",
        info.vendor,
        info.device,
        info.name,
        info.driver,
        info.driver_info,
        info.subgroup_min_size,
        info.subgroup_max_size,
        dispatch.pipeline.workgroup,
    );
    let namespace = TuningNamespace::new(crate::KEY, REDUCE.name(), compatibility.as_bytes(), executable);
    Some(ModuleTuning::for_namespace(namespace).cache())
}

/// # Safety
/// The caller holds the invocation's grants for preparation, including trials.
pub(super) unsafe fn select(
    device: &Device,
    call: &KernelOperation<'_>,
    module: &Loaded,
    dispatch: &mut Dispatch,
    packet: Vec<u8>,
    level: TuningLevel,
) -> Result<()> {
    // The device shares a pipeline across aliases of the same shader table.
    // Only the logical reduce module may use this tuning namespace.
    if module.format != crate::artifact::ShaderFormat::Spirv
        || dispatch.workgroups < 2
        || call.entry != TYPED.name()
        || call.module.is_none_or(|module| module.name() != REDUCE.name())
    {
        return Ok(());
    }
    let Some(cache) = dispatch
        .pipeline
        .row_grids
        .get_or_init(|| enroll(device, module, dispatch))
        .clone()
    else {
        return Ok(());
    };
    // The rebased packet contains offsets (not addresses), rows, columns and
    // epsilon. Keep the original capped grid even as trials change the launch.
    let args = (dispatch.workgroups, packet.into_boxed_slice());
    let mut timer = PassTimer(device.grants.features.contains(crate::TIMESTAMP_QUERY));
    // SAFETY: enrollment verified the actual shader. All trials use the same
    // admitted pipeline, packet and live bindings, on their device's queue.
    let (_, winner) = unsafe {
        cache.borrow_mut().prepare(
            &mut (device, &mut *dispatch),
            &args,
            TuningOptions::new(level),
            &mut timer,
        )?
    };
    dispatch.workgroups = winner;
    Ok(())
}

impl RowGrid {
    fn workgroups(self, full: u32) -> Option<u32> {
        match self {
            Self::Full if full > 0 => Some(full),
            Self::Strided if full > 1 => Some(full.div_ceil(2)),
            _ => None,
        }
    }
}

impl AutotunableImpl for RowGrid {
    const CACHE_FAMILY: &'static str = "wgpu-rmsnorm-bf16-row-grid-v1";
    type Key = (u32, Box<[u8]>);
    type Args = Self::Key;
    type Runtime<'a> = (&'a Device, &'a mut Dispatch);
    type Prepared = u32;

    fn key(args: &Self::Args) -> Self::Key {
        args.clone()
    }
    fn key_heap_bytes(key: &Self::Key) -> usize {
        key.1.len()
    }
    fn heuristic(_: &mut Self::Runtime<'_>, args: &Self::Args) -> Result<(Self, u32)> {
        Ok((Self::Full, args.0))
    }
    fn candidates(_: &Self::Runtime<'_>, _: &Self::Args, level: TuningLevel) -> Result<Vec<Self>> {
        Ok(if level == TuningLevel::Heuristic {
            vec![Self::Full]
        } else {
            vec![Self::Full, Self::Strided]
        })
    }
    fn prepare(&self, _: &mut Self::Runtime<'_>, args: &Self::Args) -> Result<Option<u32>> {
        Ok(self.workgroups(args.0))
    }
    unsafe fn run(&self, (device, dispatch): &mut Self::Runtime<'_>, grid: &mut u32) -> Result<()> {
        dispatch.workgroups = *grid;
        dispatch.enqueue(device)
    }
}

struct PassTimer(bool);
impl Measurement<RowGrid> for PassTimer {
    fn is_available(&mut self) -> Result<bool> {
        Ok(self.0)
    }
    unsafe fn measure(
        &mut self,
        (device, dispatch): &mut (&Device, &mut Dispatch),
        _: &RowGrid,
        grid: &mut u32,
        repeats: usize,
    ) -> Result<f32> {
        dispatch.workgroups = *grid;
        let timing = clumsy_runtime::block_on_bare(dispatch.time(device, repeats))?
            .context("WGPU pass timestamps unavailable during tuning")?;
        Ok((timing.elapsed_ms / timing.repetitions as f64) as f32)
    }
}

#[cfg(test)]
mod tests;
