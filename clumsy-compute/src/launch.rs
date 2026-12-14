//! Driver-independent GPU facts and checked, allocation-free launch planning.
//!
//! Gpu owns backend identity and numeric limits: it is a 'static type, not a global or a leaked
//! &'static reference. A runtime probes it when constructing a device. Loaded
//! function resources remain a separate, artifact-specific record.
//! <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html>

/// Native execution backend, independent of driver handles and artifact formats.
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Backend {
    Cuda,
    Hip,
}
impl Backend {
    /// Native API name used in diagnostics and device visibility reports.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::Hip => "HIP",
        }
    }
    /// Stable key used by discovery, catalogues and image selection.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Hip => "hip",
        }
    }
}

/// Validated lane widths supported by cooperative family planners.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Lanes {
    L32,
    L64,
}
impl Lanes {
    /// Number of lanes in one native subgroup.
    pub const fn get(self) -> u32 {
        match self {
            Self::L32 => 32,
            Self::L64 => 64,
        }
    }
}

/// Owned device facts, reusable for the lifetime of an execution device.
/// No CUDA handles, borrowed tables, locks, driver calls or estimated core counts.
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Gpu {
    pub backend: Backend,
    pub compute_capability: (u32, u32),
    /// Work distribution: SMs on NVIDIA, compute units on AMD.
    pub compute_unit_count: u32,
    /// Driver units for occupancy and all `*_per_multiprocessor` limits. HIP can
    /// report WGPs here even when the work-distribution count is in CUs.
    pub multiprocessor_count: u32,
    /// Work items in a native subgroup (CUDA warp or HIP wave). The selected
    /// image can override the device default. Cooperative planners use [`Gpu::lanes`].
    pub subgroup_size: u32,
    /// Total work items across all three axes of a workgroup.
    pub max_work_items_per_workgroup: u32,
    /// Per-axis limits, independent of the total work-item limit.
    pub max_workgroup_size: [u32; 3],
    /// Raw driver grid limits. Use [`Gpu::max_grid`] for the maximum number
    /// of workgroups on an axis at a given workgroup size.
    pub max_grid_dim: [u32; 3],
    pub max_work_items_per_multiprocessor: u32,
    pub max_workgroups_per_multiprocessor: u32,
    pub registers_per_workgroup: u32,
    pub registers_per_multiprocessor: u32,
    pub shared_bytes_per_multiprocessor: usize,
    /// Default per-workgroup shared memory limit, before any function opt-in.
    pub shared_bytes_per_workgroup: usize,
    /// Hardware opt-in ceiling; it does not itself configure any function.
    pub shared_bytes_per_workgroup_optin: usize,
    pub l2_bytes: usize,
}

/// Attributes of the actual function loaded on this GPU. The runtime owns and
/// caches these with its function handle, not in a global architecture table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KernelResources {
    pub max_work_items_per_workgroup: u32,
    pub registers_per_work_item: u32,
    pub static_shared_bytes: usize,
    pub local_bytes: usize,
    /// Configured function limit, not the GPU's theoretical opt-in ceiling.
    pub max_dynamic_shared_bytes: usize,
}

/// Geometry of one GPU launch, normal or cooperative (no clusters).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LaunchConfig {
    /// Number of workgroups along X, Y and Z.
    pub workgroup_count: [u32; 3],
    /// Work items per workgroup along X, Y and Z.
    pub workgroup_size: [u32; 3],
    /// Per workgroup, in addition to the compiled function's static shared memory.
    pub dynamic_shared_bytes: usize,
    /// Submit cooperatively: every workgroup is resident at once, so a
    /// grid-wide barrier in the entry completes. The grid is one-dimensional
    /// and bounded by what the loaded function keeps resident, which the
    /// runtime takes from the driver's occupancy count; a zero X count asks
    /// for all of it. CUDA and HIP only.
    pub cooperative: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LaunchPlan {
    pub config: LaunchConfig,
    /// Independent jobs in this implementation, not necessarily tensor elements.
    pub work_items: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaunchDecision {
    Run(LaunchPlan),
    Skip,
}

/// Why a checked launch cannot be planned. Only a device/function geometry
/// mismatch is a candidate rejection; the other variants describe a descriptor,
/// work packet or arithmetic failure that the caller must report.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum LaunchError {
    /// The descriptor has no host launch policy. CPU dispatch may still exist.
    #[error("kernel has no launch policy")]
    MissingPolicy,
    /// The arguments or work violate the selected entry's contract, including
    /// its supported shapes, index domain, flags or layout. Independent of the
    /// queried device and loaded function's resource limits.
    #[error("invalid kernel work: {0}")]
    InvalidWork(&'static str),
    /// The entry cannot run with this backend, subgroup size or device/function
    /// limits, or its requested geometry does not fit. Another candidate may
    /// fit; this variant must not hide an invalid argument/work packet.
    #[error("invalid launch geometry: {0}")]
    InvalidGeometry(&'static str),
    /// A checked planning calculation or representation conversion overflowed.
    /// An explicit bound on an entry's supported input domain is InvalidWork.
    #[error("launch arithmetic overflow")]
    ArithmeticOverflow,
}
pub type PlanResult = Result<LaunchDecision, LaunchError>;

/// Grid-stride workgroup budget. Fixed distribution policies count compute units;
/// caps derived from driver resource limits count driver multiprocessors.
#[derive(Clone, Copy)]
pub enum GridCap {
    PerComputeUnit(u32),
    PerMultiprocessor(u32),
}
impl From<u32> for GridCap {
    fn from(workgroups: u32) -> Self {
        Self::PerComputeUnit(workgroups)
    }
}

/// Borrowed runtime facts shared by typed and lazy metadata-only planning.
/// The runtime supplies the selected function's device facts and current cached
/// resources on each planning call. This view is never a device argument packet.
#[derive(Clone, Copy, Debug)]
pub struct LaunchContext<'a> {
    pub gpu: &'a Gpu,
    pub function: &'a KernelResources,
}
impl LaunchContext<'_> {
    pub fn validate(&self, config: &LaunchConfig) -> Result<(), LaunchError> {
        self.gpu.validate(self.function, config)
    }
    /// Grid-stride planning from the device's queried limits.
    pub fn linear(&self, work_items: u64, preferred_workgroup_size: u32, cap: impl Into<GridCap>) -> PlanResult {
        LaunchPlan::linear(work_items, preferred_workgroup_size, cap, self)
    }
}

impl Gpu {
    /// Validate the lane width for cooperative family planning. An unsupported
    /// width is a geometry rejection, just like other device/function limits.
    pub const fn lanes(&self) -> Result<Lanes, LaunchError> {
        match self.subgroup_size {
            32 => Ok(Lanes::L32),
            64 => Ok(Lanes::L64),
            _ => Err(LaunchError::InvalidGeometry("native lane width must be 32 or 64")),
        }
    }

    /// Largest workgroup count on `axis`. HIP counts the total work items
    /// on each axis in 32 bits; CUDA bounds the count and size separately.
    pub fn max_grid(&self, axis: usize, workgroup_size: u32) -> u32 {
        match self.backend {
            Backend::Cuda => self.max_grid_dim[axis],
            Backend::Hip => self.max_grid_dim[axis].min(u32::MAX / workgroup_size.max(1)),
        }
    }
    /// Validate numeric hardware/function limits. This does not prove allocation
    /// validity, work coverage, subgroup/barrier participation or algorithmic scratch
    /// requirements. Those belong to the entry's policy and unsafe IO contract.
    pub fn validate(&self, function: &KernelResources, config: &LaunchConfig) -> Result<(), LaunchError> {
        let mut total = 1u32;
        for axis in 0..3 {
            // A cooperative X count of zero asks for every resident workgroup.
            let fill = config.cooperative && axis == 0 && config.workgroup_count[0] == 0;
            if config.workgroup_size[axis] == 0
                || config.workgroup_size[axis] > self.max_workgroup_size[axis]
                || (config.workgroup_count[axis] == 0 && !fill)
                || config.workgroup_count[axis] > self.max_grid(axis, config.workgroup_size[axis])
            {
                return Err(LaunchError::InvalidGeometry(
                    "workgroup size or count exceeds device axis limits",
                ));
            }
            total = total
                .checked_mul(config.workgroup_size[axis])
                .ok_or(LaunchError::ArithmeticOverflow)?;
        }
        if total > self.max_work_items_per_workgroup || total > function.max_work_items_per_workgroup {
            return Err(LaunchError::InvalidGeometry(
                "workgroup exceeds device/function work-item limit",
            ));
        }
        if config.dynamic_shared_bytes > u32::MAX as usize {
            return Err(LaunchError::ArithmeticOverflow);
        }
        let shared = function
            .static_shared_bytes
            .checked_add(config.dynamic_shared_bytes)
            .ok_or(LaunchError::ArithmeticOverflow)?;
        if config.dynamic_shared_bytes > function.max_dynamic_shared_bytes
            || shared > self.shared_bytes_per_workgroup_optin
        {
            return Err(LaunchError::InvalidGeometry(
                "shared memory exceeds configured device/function limit",
            ));
        }
        Ok(())
    }
    /// Fit a cooperative, one-dimensional grid to the workgroups the loaded function
    /// keeps resident. `per_multiprocessor` is the driver's occupancy count for
    /// the workgroup size and dynamic shared memory. An X count of zero
    /// takes every resident workgroup; a grid that asks for more, or an entry that
    /// keeps none resident, does not fit this device.
    pub fn resident_grid(&self, per_multiprocessor: u32, config: LaunchConfig) -> Result<LaunchConfig, LaunchError> {
        let resident = per_multiprocessor.saturating_mul(self.multiprocessor_count);
        if resident == 0 {
            return Err(LaunchError::InvalidGeometry("no workgroup of the entry stays resident"));
        }
        if config.workgroup_count[0] > resident {
            return Err(LaunchError::InvalidGeometry(
                "cooperative grid exceeds the workgroups the entry keeps resident",
            ));
        }
        Ok(LaunchConfig {
            workgroup_count: [
                if config.workgroup_count[0] == 0 {
                    resident
                } else {
                    config.workgroup_count[0]
                },
                1,
                1,
            ],
            ..config
        })
    }
}

impl LaunchPlan {
    /// An exact one-dimensional grid with a full participating workgroup. Neither
    /// dimension is shrunk or clamped. Empty work skips hardware validation.
    pub fn fixed_workgroup(
        work_items: u64,
        workgroups: u32,
        workgroup_size: u32,
        dynamic_shared_bytes: usize,
        context: &LaunchContext<'_>,
    ) -> PlanResult {
        if work_items == 0 {
            return Ok(LaunchDecision::Skip);
        }
        let config = LaunchConfig {
            workgroup_count: [workgroups, 1, 1],
            workgroup_size: [workgroup_size, 1, 1],
            dynamic_shared_bytes,
            cooperative: false,
        };
        context.validate(&config)?;
        Ok(LaunchDecision::Run(Self { config, work_items }))
    }

    /// Full native subgroups per workgroup, with an automatic grid clamped to
    /// the device's axis limit. The caller selects supported subgroup sizes and
    /// any compute-unit cap before supplying `requested_workgroups`. Work counts and
    /// requested grids remain U64 until the grid has been clamped.
    pub fn subgroups(
        work_items: u64,
        subgroups_per_workgroup: u32,
        requested_workgroups: u64,
        dynamic_shared_bytes: usize,
        context: &LaunchContext<'_>,
    ) -> PlanResult {
        if work_items == 0 {
            return Ok(LaunchDecision::Skip);
        }
        let workgroup_size = subgroups_per_workgroup
            .checked_mul(context.gpu.subgroup_size)
            .ok_or(LaunchError::ArithmeticOverflow)?;
        let workgroups = requested_workgroups.min(u64::from(context.gpu.max_grid(0, workgroup_size))) as u32;
        Self::fixed_workgroup(work_items, workgroups, workgroup_size, dynamic_shared_bytes, context)
    }

    /// Default one-dimensional grid-stride traversal: at most 256 work items per
    /// workgroup and four workgroups per compute unit. Small work and function/device
    /// limits may shrink the workgroup. `work_items` counts logical jobs, which need
    /// not equal the number of output elements.
    pub fn elementwise(work_items: u64, context: &LaunchContext<'_>) -> PlanResult {
        Self::linear(work_items, 256, 4, context)
    }

    /// Independent one-dimensional grid-stride jobs, with no shared memory.
    /// Small workloads shrink to a subgroup (or a smaller legal function limit).
    /// The grid cap is a policy choice, not a claimed occupancy estimate.
    /// Counts stay U64 until each dimension has been clamped to a queried limit.
    pub fn linear(
        work_items: u64,
        preferred_workgroup_size: u32,
        cap: impl Into<GridCap>,
        context: &LaunchContext<'_>,
    ) -> PlanResult {
        if work_items == 0 {
            return Ok(LaunchDecision::Skip);
        }
        let gpu = context.gpu;
        let function = context.function;
        let limit = preferred_workgroup_size
            .min(gpu.max_work_items_per_workgroup)
            .min(gpu.max_workgroup_size[0])
            .min(function.max_work_items_per_workgroup);
        let (units, workgroups) = match cap.into() {
            GridCap::PerComputeUnit(n) => (gpu.compute_unit_count, n),
            GridCap::PerMultiprocessor(n) => (gpu.multiprocessor_count, n),
        };
        if limit == 0 || gpu.subgroup_size == 0 || units == 0 || workgroups == 0 {
            return Err(LaunchError::InvalidGeometry(
                "workgroup and subgroup sizes, unit count and grid cap must be nonzero",
            ));
        }
        let desired = work_items.min(u64::from(limit));
        let subgroup = u64::from(gpu.subgroup_size);
        let workgroup_size = if limit >= gpu.subgroup_size {
            (desired.div_ceil(subgroup) * subgroup).min(u64::from(limit / gpu.subgroup_size) * subgroup)
        } else {
            desired
        } as u32;
        let cap = (u64::from(units) * u64::from(workgroups)).min(u64::from(gpu.max_grid(0, workgroup_size)));
        if cap == 0 {
            return Err(LaunchError::InvalidGeometry("no legal workgroups"));
        }
        let config = LaunchConfig {
            workgroup_count: [work_items.div_ceil(u64::from(workgroup_size)).min(cap) as u32, 1, 1],
            workgroup_size: [workgroup_size, 1, 1],
            dynamic_shared_bytes: 0,
            cooperative: false,
        };
        context.validate(&config)?;
        Ok(LaunchDecision::Run(Self { config, work_items }))
    }
}
