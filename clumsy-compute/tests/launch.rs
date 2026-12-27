use clumsy_compute::launch::{
    Backend,
    Gpu,
    KernelResources,
    Lanes,
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
};

// Synthetic limits, deliberately not a promise about a particular GPU model.
fn gpu() -> Gpu {
    Gpu {
        backend: Backend::Cuda,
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
    }
}
fn resources() -> KernelResources {
    KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 16,
        static_shared_bytes: 1024,
        local_bytes: 0,
        max_dynamic_shared_bytes: 48128,
    }
}
fn run(work: u64, gpu: &Gpu, resources: &KernelResources) -> LaunchPlan {
    let LaunchDecision::Run(plan) = LaunchPlan::elementwise(
        work,
        &LaunchContext {
            gpu,
            function: resources,
        },
    )
    .unwrap() else {
        panic!("expected work");
    };
    plan
}

#[test]
fn gpu_is_owned_static_and_policies_need_no_runtime_or_borrowed_tables() {
    fn owned<T: 'static + Send + Sync>() {}
    owned::<Gpu>();
    owned::<KernelResources>();
    let description = gpu();
    let copy = description;
    assert_eq!(
        std::thread::spawn(move || description.compute_unit_count)
            .join()
            .unwrap(),
        copy.compute_unit_count
    );
}

#[test]
#[cfg(feature = "serde")]
fn device_report_keeps_distribution_and_occupancy_in_their_own_units() {
    let facts = Gpu {
        backend: Backend::Hip,
        compute_unit_count: 32,
        ..gpu()
    };
    let report = serde_json::to_value(facts).unwrap();
    assert_eq!(report["compute_unit_count"], 32);
    assert_eq!(report["multiprocessor_count"], 16);
    assert_eq!(report["subgroup_size"], 32);
    assert_eq!(report["max_workgroup_size"], serde_json::json!([1024, 1024, 64]));
    assert_eq!(report["max_work_items_per_workgroup"], 1024);
    assert_eq!(report["max_work_items_per_multiprocessor"], 1536);
    assert_eq!(report["max_workgroups_per_multiprocessor"], 24);
    assert_eq!(report["shared_bytes_per_workgroup_optin"], 99328);
}

#[test]
fn cooperative_plans_use_validated_lanes_and_preserve_empty_work() {
    let function = resources();
    for backend in [Backend::Cuda, Backend::Hip] {
        for (subgroup_size, lanes) in [(32, Lanes::L32), (64, Lanes::L64)] {
            let facts = Gpu {
                backend,
                subgroup_size,
                ..gpu()
            };
            assert_eq!(facts.lanes(), Ok(lanes));
            assert_eq!(lanes.get(), subgroup_size);
            let LaunchDecision::Run(plan) = clumsy_compute::row::plan(
                5,
                &LaunchContext {
                    gpu: &facts,
                    function: &function,
                },
            )
            .unwrap() else {
                panic!("nonempty rows");
            };
            assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
            assert_eq!(
                plan.config.workgroup_count,
                [if subgroup_size == 32 { 2 } else { 3 }, 1, 1]
            );
        }
        for subgroup_size in [0, 16, 31, 33, 48, 63, 65, 128, u32::MAX] {
            let facts = Gpu {
                backend,
                subgroup_size,
                ..gpu()
            };
            assert!(matches!(facts.lanes(), Err(LaunchError::InvalidGeometry(_))));
            let context = LaunchContext {
                gpu: &facts,
                function: &function,
            };
            assert!(matches!(
                clumsy_compute::row::plan(1, &context),
                Err(LaunchError::InvalidGeometry(_))
            ));
            assert_eq!(clumsy_compute::row::plan(0, &context), Ok(LaunchDecision::Skip));
        }
    }
    let no_units = Gpu {
        compute_unit_count: 0,
        ..gpu()
    };
    assert_eq!(no_units.lanes(), Ok(Lanes::L32));
    assert!(matches!(
        clumsy_compute::row::plan(
            1,
            &LaunchContext {
                gpu: &no_units,
                function: &function
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
}

#[test]
fn driver_and_compute_unit_caps_use_their_own_counts() {
    use clumsy_compute::launch::GridCap;
    let gpu = Gpu {
        backend: Backend::Hip,
        compute_unit_count: 64,
        multiprocessor_count: 32,
        ..gpu()
    };
    for (cap, grid) in [(GridCap::PerMultiprocessor(4), 128), (GridCap::PerComputeUnit(4), 256)] {
        let LaunchDecision::Run(plan) = LaunchPlan::linear(
            1 << 20,
            256,
            cap,
            &LaunchContext {
                gpu: &gpu,
                function: &resources(),
            },
        )
        .unwrap() else {
            panic!("expected work")
        };
        assert_eq!(plan.config.workgroup_count, [grid, 1, 1]);
    }
    assert_eq!(run(1 << 20, &gpu, &resources()).config.workgroup_count, [256, 1, 1]);
}

#[test]
fn small_work_shrinks_workgroups_and_large_counts_are_not_truncated() {
    let gpu = gpu();
    let f = resources();
    assert_eq!(
        LaunchPlan::elementwise(
            0,
            &LaunchContext {
                gpu: &gpu,
                function: &f
            }
        )
        .unwrap(),
        LaunchDecision::Skip
    );
    for (work, size, grid) in [
        (1, 32, 1),
        (17, 32, 1),
        (32, 32, 1),
        (33, 64, 1),
        (65, 96, 1),
        (255, 256, 1),
        (256, 256, 1),
        (257, 256, 2),
        (4096, 256, 16),
    ] {
        let plan = run(work, &gpu, &f);
        assert_eq!(plan.work_items, work);
        assert_eq!(
            plan.config,
            LaunchConfig {
                workgroup_count: [grid, 1, 1],
                workgroup_size: [size, 1, 1],
                dynamic_shared_bytes: 0,
                cooperative: false
            }
        );
    }
    assert_eq!(run(u64::MAX, &gpu, &f).config.workgroup_count, [64, 1, 1]);
    let larger = Gpu {
        compute_unit_count: 128,
        ..gpu
    };
    assert_eq!(run(u64::MAX, &larger, &f).config.workgroup_count, [512, 1, 1]);
}

#[test]
fn actual_function_device_and_subgroup_limits_control_the_choice() {
    let mut g = gpu();
    let mut f = resources();
    f.max_work_items_per_workgroup = 80;
    assert_eq!(run(1000, &g, &f).config.workgroup_size, [64, 1, 1]);
    f.max_work_items_per_workgroup = 20;
    assert_eq!(run(17, &g, &f).config.workgroup_size, [17, 1, 1]);
    f.max_work_items_per_workgroup = 1024;
    g.max_workgroup_size[0] = 48;
    assert_eq!(run(1000, &g, &f).config.workgroup_size, [32, 1, 1]);
    g.subgroup_size = 16;
    assert_eq!(run(33, &g, &f).config.workgroup_size, [48, 1, 1]);
    g.max_grid_dim[0] = 2;
    assert_eq!(run(1000, &g, &f).config.workgroup_count, [2, 1, 1]);
    g.compute_unit_count = 0;
    assert!(LaunchPlan::elementwise(1, &LaunchContext { gpu: &g, function: &f }).is_err());
    assert!(
        LaunchPlan::linear(
            1,
            0,
            4,
            &LaunchContext {
                gpu: &gpu(),
                function: &f
            }
        )
        .is_err()
    );
    assert!(
        LaunchPlan::linear(
            1,
            256,
            0,
            &LaunchContext {
                gpu: &gpu(),
                function: &f
            }
        )
        .is_err()
    );
}

#[test]
fn fixed_workgroups_keep_every_participant_and_exact_grid_requests() {
    let g = gpu();
    let f = resources();
    let LaunchDecision::Run(plan) =
        LaunchPlan::fixed_workgroup(1, 7, 256, 512, &LaunchContext { gpu: &g, function: &f }).unwrap()
    else {
        panic!("expected work");
    };
    assert_eq!(plan.work_items, 1);
    assert_eq!(plan.config.workgroup_count, [7, 1, 1]);
    assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
    assert_eq!(plan.config.dynamic_shared_bytes, 512);
    assert!(!plan.config.cooperative);
    let limited = KernelResources {
        max_work_items_per_workgroup: 128,
        ..f
    };
    for result in [
        LaunchPlan::fixed_workgroup(
            1,
            1,
            256,
            0,
            &LaunchContext {
                gpu: &g,
                function: &limited,
            },
        ),
        LaunchPlan::fixed_workgroup(
            1,
            g.max_grid_dim[0] + 1,
            256,
            0,
            &LaunchContext { gpu: &g, function: &f },
        ),
        LaunchPlan::fixed_workgroup(
            1,
            1,
            256,
            f.max_dynamic_shared_bytes + 1,
            &LaunchContext { gpu: &g, function: &f },
        ),
        LaunchPlan::fixed_workgroup(1, 0, 256, 0, &LaunchContext { gpu: &g, function: &f }),
        LaunchPlan::fixed_workgroup(1, 1, 0, 0, &LaunchContext { gpu: &g, function: &f }),
    ] {
        assert!(matches!(result, Err(LaunchError::InvalidGeometry(_))), "{result:?}");
    }
    assert_eq!(
        LaunchPlan::fixed_workgroup(
            0,
            0,
            0,
            usize::MAX,
            &LaunchContext {
                gpu: &g,
                function: &limited
            }
        ),
        Ok(LaunchDecision::Skip)
    );
}

#[test]
fn subgroups_keep_full_workgroups_and_clamp_only_automatic_grid_axes() {
    let f = resources();
    for (backend, subgroup_size) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
        let g = Gpu {
            backend,
            subgroup_size,
            compute_unit_count: 1,
            multiprocessor_count: 1,
            max_grid_dim: [u32::MAX, 1, 1],
            ..gpu()
        };
        for (work, requested, grid) in [
            (1, 37, 37),
            (
                u64::MAX,
                u64::MAX,
                if backend == Backend::Hip {
                    u32::MAX / (4 * subgroup_size)
                } else {
                    u32::MAX
                },
            ),
        ] {
            let LaunchDecision::Run(plan) =
                LaunchPlan::subgroups(work, 4, requested, 512, &LaunchContext { gpu: &g, function: &f }).unwrap()
            else {
                panic!("expected work");
            };
            assert_eq!(plan.work_items, work);
            assert_eq!(plan.config.workgroup_count, [grid, 1, 1]);
            assert_eq!(plan.config.workgroup_size, [4 * subgroup_size, 1, 1]);
            assert_eq!(plan.config.dynamic_shared_bytes, 512);
        }
        let limited = KernelResources {
            max_work_items_per_workgroup: 2 * subgroup_size,
            ..f
        };
        assert!(matches!(
            LaunchPlan::subgroups(
                1,
                4,
                1,
                0,
                &LaunchContext {
                    gpu: &g,
                    function: &limited
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
        assert_eq!(
            LaunchPlan::subgroups(1, u32::MAX, 1, 0, &LaunchContext { gpu: &g, function: &f }),
            Err(LaunchError::ArithmeticOverflow)
        );
        assert_eq!(
            LaunchPlan::subgroups(0, u32::MAX, 0, usize::MAX, &LaunchContext { gpu: &g, function: &f }),
            Ok(LaunchDecision::Skip)
        );
        assert!(matches!(
            LaunchPlan::subgroups(1, 0, 1, 0, &LaunchContext { gpu: &g, function: &f }),
            Err(LaunchError::InvalidGeometry(_))
        ));
    }
}

#[test]
fn validation_covers_all_axes_function_limits_and_configured_shared_memory() {
    let g = gpu();
    let f = resources();
    let good = LaunchConfig {
        workgroup_count: [2, 3, 4],
        workgroup_size: [16, 4, 2],
        dynamic_shared_bytes: 1024,
        cooperative: false,
    };
    g.validate(&f, &good).unwrap();
    // A cooperative grid may leave x at zero for the runtime to fill; nothing else may be zero.
    g.validate(
        &f,
        &LaunchConfig {
            workgroup_count: [0, 1, 1],
            cooperative: true,
            ..good
        },
    )
    .unwrap();
    assert!(
        g.validate(
            &f,
            &LaunchConfig {
                workgroup_count: [0, 1, 1],
                ..good
            }
        )
        .is_err()
    );
    assert!(
        g.validate(
            &f,
            &LaunchConfig {
                workgroup_count: [2, 0, 1],
                cooperative: true,
                ..good
            }
        )
        .is_err()
    );
    for axis in 0..3 {
        let mut bad = good;
        bad.workgroup_size[axis] = 0;
        assert!(g.validate(&f, &bad).is_err());
        bad = good;
        bad.workgroup_count[axis] = 0;
        assert!(g.validate(&f, &bad).is_err());
        bad = good;
        bad.workgroup_size[axis] = g.max_workgroup_size[axis] + 1;
        assert!(g.validate(&f, &bad).is_err());
        bad = good;
        bad.workgroup_count[axis] = g.max_grid_dim[axis] + 1;
        assert!(g.validate(&f, &bad).is_err());
    }
    let limited = KernelResources {
        max_work_items_per_workgroup: 64,
        ..f
    };
    assert!(g.validate(&limited, &good).is_err());
    let bad = LaunchConfig {
        dynamic_shared_bytes: f.max_dynamic_shared_bytes + 1,
        ..good
    };
    assert!(
        g.validate(&f, &bad).is_err(),
        "hardware opt-in does not authorize an unconfigured function"
    );
    let opted_in = KernelResources {
        max_dynamic_shared_bytes: 98304,
        ..f
    };
    g.validate(
        &opted_in,
        &LaunchConfig {
            dynamic_shared_bytes: 98304,
            ..good
        },
    )
    .unwrap();
    assert!(
        g.validate(
            &opted_in,
            &LaunchConfig {
                dynamic_shared_bytes: 98305,
                ..good
            }
        )
        .is_err()
    );
    let overflow = KernelResources {
        static_shared_bytes: usize::MAX,
        ..f
    };
    assert_eq!(g.validate(&overflow, &good), Err(LaunchError::ArithmeticOverflow));
    let enormous = Gpu {
        max_workgroup_size: [u32::MAX; 3],
        ..g
    };
    assert_eq!(
        enormous.validate(
            &f,
            &LaunchConfig {
                workgroup_size: [65536, 65536, 1],
                ..good
            }
        ),
        Err(LaunchError::ArithmeticOverflow)
    );
}

#[test]
fn cooperative_grid_fits_the_resident_workgroups() {
    let g = gpu();
    let config = |x: u32| LaunchConfig {
        workgroup_count: [x, 1, 1],
        workgroup_size: [256, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: true,
    };
    // Two workgroups on each of 16 multiprocessors: zero takes all of them.
    assert_eq!(g.resident_grid(2, config(0)).unwrap().workgroup_count, [32, 1, 1]);
    assert_eq!(g.resident_grid(2, config(32)).unwrap(), config(32));
    assert_eq!(g.resident_grid(2, config(7)).unwrap(), config(7));
    for (per_multiprocessor, x) in [(2, 33), (0, 0), (0, 1)] {
        assert!(matches!(
            g.resident_grid(per_multiprocessor, config(x)),
            Err(LaunchError::InvalidGeometry(_))
        ));
    }
    // An occupancy count too large for the product still bounds the grid.
    assert_eq!(
        g.resident_grid(u32::MAX, config(0)).unwrap().workgroup_count,
        [u32::MAX, 1, 1]
    );
}

#[test]
fn hip_bounds_work_item_count_on_each_axis() {
    let cuda = Gpu {
        max_grid_dim: [i32::MAX as u32; 3],
        ..gpu()
    };
    let hip = Gpu {
        backend: Backend::Hip,
        ..cuda
    };
    let config = |axis: usize, grid: u32, size: u32| {
        let mut config = LaunchConfig {
            workgroup_count: [1; 3],
            workgroup_size: [1; 3],
            dynamic_shared_bytes: 0,
            cooperative: false,
        };
        (config.workgroup_count[axis], config.workgroup_size[axis]) = (grid, size);
        config
    };
    let unfit = Err(LaunchError::InvalidGeometry(
        "workgroup size or count exceeds device axis limits",
    ));
    // HIP counts an axis's work items in 32 bits: 2^24 workgroups of 256 work items is one too many.
    for (axis, size) in [(0, 256), (1, 1024)] {
        let limit = u32::MAX / size;
        assert_eq!(hip.max_grid(axis, size), limit);
        hip.validate(&resources(), &config(axis, limit, size)).unwrap();
        assert_eq!(hip.validate(&resources(), &config(axis, limit + 1, size)), unfit);
        assert_eq!(cuda.max_grid(axis, size), cuda.max_grid_dim[axis]);
        cuda.validate(&resources(), &config(axis, limit + 1, size)).unwrap();
    }
    // The device's own grid limit still applies when it is the smaller one.
    let narrow = Gpu {
        max_grid_dim: [7, 1, 1],
        ..hip
    };
    assert_eq!(narrow.max_grid(0, 256), 7);
    assert_eq!(narrow.validate(&resources(), &config(0, 8, 256)), unfit);
}

#[test]
fn hip_grid_stride_plans_clamp_to_the_axis_work_item_limit() {
    // Enough compute units that only the grid limit bounds either plan.
    let hip = Gpu {
        backend: Backend::Hip,
        compute_unit_count: u32::MAX,
        multiprocessor_count: u32::MAX,
        max_grid_dim: [i32::MAX as u32; 3],
        ..gpu()
    };
    let linear = run(1 << 40, &hip, &resources());
    assert_eq!(linear.config.workgroup_size, [256, 1, 1]);
    assert_eq!(linear.config.workgroup_count, [u32::MAX / 256, 1, 1]);
    let LaunchDecision::Run(rows) = clumsy_compute::row::plan(
        1 << 40,
        &LaunchContext {
            gpu: &hip,
            function: &resources(),
        },
    )
    .unwrap() else {
        panic!("expected rows");
    };
    assert_eq!(rows.config.workgroup_size, [128, 1, 1]);
    assert_eq!(rows.config.workgroup_count, [u32::MAX / 128, 1, 1]);
    let cuda = Gpu {
        backend: Backend::Cuda,
        ..hip
    };
    assert_eq!(
        run(1 << 40, &cuda, &resources()).config.workgroup_count,
        [i32::MAX as u32, 1, 1]
    );
}

#[repr(C)]
struct Arguments {
    output: *mut u32,
    len: u64,
    scratch: u32,
}
struct Work {
    preferred_workgroup_size: u32,
}
static POLICY_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn policy(args: &Arguments, work: &Work, context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    POLICY_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let decision = LaunchPlan::linear(args.len, work.preferred_workgroup_size, 4, context)?;
    Ok(match decision {
        LaunchDecision::Run(mut plan) => {
            plan.config.dynamic_shared_bytes = args.scratch as usize;
            LaunchDecision::Run(plan)
        }
        LaunchDecision::Skip => LaunchDecision::Skip,
    })
}
#[clumsy_compute::kernel(launch = policy, work = Work)]
/// # Safety
/// Output covers len writable U32 elements without any conflicting access.
unsafe fn launch_attribute_example(args: Arguments) {
    for index in 0..args.len as usize {
        args.output.add(index).write(7);
    }
}

fn dispatch_checked(args: &Arguments) -> Result<u64, LaunchError> {
    if args.len > 1 {
        return Err(LaunchError::InvalidWork("one output at most"));
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(admit = dispatch_checked)]
/// # Safety
/// A nonempty packet owns one writable output, without conflicting access.
unsafe fn checked_attribute_example(args: Arguments) {
    args.output.write(args.scratch);
}

#[test]
fn checked_cpu_attribute_refuses_before_access_and_skips_empty_work() {
    for len in [0, 2] {
        let result = unsafe {
            checked_attribute_example::dispatch_checked(Arguments {
                output: core::ptr::null_mut(),
                len,
                scratch: 19,
            })
        };
        if len == 0 {
            result.unwrap();
        } else {
            assert!(matches!(result, Err(LaunchError::InvalidWork(_))));
        }
    }
    let mut value = 0;
    unsafe {
        checked_attribute_example::dispatch_checked(Arguments {
            output: &mut value,
            len: 1,
            scratch: 19,
        })
        .unwrap();
    }
    assert_eq!(value, 19);
}

const ADMISSION_LIMIT: u32 = 32;
mod nested_admission_scope {
    use clumsy_compute::launch::LaunchError;

    // Distinguish the annotation's parent from the generated module's parent.
    const ADMISSION_LIMIT: u32 = 64;
    fn admit<const MAX: u32>(args: &u32) -> Result<u64, LaunchError> {
        if *args > MAX {
            Err(LaunchError::InvalidWork("above enclosing parent limit"))
        } else {
            Ok(0)
        }
    }
    #[clumsy_compute::kernel(admit = admit::<{ super::ADMISSION_LIMIT }>)]
    /// # Safety
    /// The scalar packet owns no memory.
    unsafe fn scope_probe(args: u32) {
        let _ = args;
    }
    pub fn check() -> Result<(), LaunchError> {
        assert_eq!(ADMISSION_LIMIT, 64);
        unsafe { scope_probe::dispatch_checked(40) }
    }
}

#[test]
fn admission_generic_arguments_keep_the_annotation_scope() {
    assert_eq!(ADMISSION_LIMIT, 32);
    assert!(matches!(
        nested_admission_scope::check(),
        Err(LaunchError::InvalidWork(_))
    ));
}

#[test]
fn macro_preserves_typed_work_and_gpu_policy_and_cpu_dispatch_is_independent() {
    let kernel = launch_attribute_example::TYPED;
    fn traits<T: 'static + Send + Sync + Copy>() {}
    traits::<clumsy_compute::TypedKernel<Arguments, Work>>();
    assert_eq!(kernel.parameter_size(), size_of::<Arguments>());
    let mut values = [0u32; 17];
    let args = Arguments {
        output: values.as_mut_ptr(),
        len: 17,
        scratch: 2048,
    };
    let g = gpu();
    let f = resources();
    let expected = LaunchDecision::Run(LaunchPlan {
        work_items: 17,
        config: LaunchConfig {
            workgroup_count: [1, 1, 1],
            workgroup_size: [32, 1, 1],
            dynamic_shared_bytes: 2048,
            cooperative: false,
        },
    });
    assert_eq!(
        kernel
            .plan(
                &args,
                &Work {
                    preferred_workgroup_size: 256
                },
                &LaunchContext { gpu: &g, function: &f }
            )
            .unwrap(),
        expected
    );
    let bad = Arguments { scratch: 65536, ..args };
    assert!(
        kernel
            .plan(
                &bad,
                &Work {
                    preferred_workgroup_size: 256
                },
                &LaunchContext { gpu: &g, function: &f }
            )
            .is_err()
    );
    let count = POLICY_CALLS.load(std::sync::atomic::Ordering::Relaxed);
    unsafe {
        kernel.dispatch(args);
    }
    assert_eq!(values, [7; 17]);
    assert_eq!(POLICY_CALLS.load(std::sync::atomic::Ordering::Relaxed), count);
}

#[clumsy_compute::kernel]
/// # Safety
/// No pointees or side effects.
unsafe fn launch_without_policy(_: u32) {}

#[test]
fn absent_policy_is_explicit_instead_of_guessing_a_launch() {
    assert_eq!(
        launch_without_policy::TYPED.plan(
            &0,
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        ),
        Err(LaunchError::MissingPolicy)
    );
}

mod shader_form {
    use clumsy_compute::{
        launch::LaunchError,
        memory::{
            Global,
            ReadWrite,
        },
        shader_arg::ShaderArgSink,
    };

    #[repr(C)]
    #[derive(clumsy_compute::ShaderArg)]
    pub struct Packet {
        input: Global<f32>,
        output: Global<f32, ReadWrite>,
        len: u64,
    }
    fn jobs(args: &Packet) -> Result<u64, LaunchError> {
        Ok(args.len)
    }
    #[clumsy_compute::kernel(admit = jobs)]
    /// # Safety
    /// Descriptor fixture: the body touches no memory.
    pub unsafe fn shader_packet_example(args: Packet) {
        let _ = args;
    }

    /// Records each view instead of storing its address.
    struct Views {
        bytes: [u8; size_of::<Packet>()],
        views: Vec<(u32, u64)>,
    }
    impl ShaderArgSink for Views {
        fn write(&mut self, byte: u32, bytes: &[u8]) {
            self.bytes.as_mut_slice().write(byte, bytes);
        }
        fn view(&mut self, byte: u32, address: u64) {
            self.views.push((byte, address));
        }
    }

    #[test]
    fn descriptor_carries_the_admission_and_the_packets_shader_form() {
        // A raw pointer field has no shader argument form.
        assert!(super::checked_attribute_example::TYPED.shader_form().is_none());
        assert!(super::checked_attribute_example::TYPED.admission().is_some());
        assert!(super::launch_attribute_example::TYPED.admission().is_none());

        let kernel = shader_packet_example::TYPED;
        // These are the donor's byte positions, independent of the host pointer width.
        assert_eq!((size_of::<Packet>(), align_of::<Packet>()), (24, 8));
        let packet = Packet {
            input: Global::new(core::ptr::without_provenance(64)),
            output: Global::new_mut(core::ptr::without_provenance_mut(128)),
            len: 9,
        };
        assert_eq!(kernel.admission().unwrap()(&packet), Ok(9));
        let form = kernel.shader_form().unwrap();
        assert_eq!(form.views(), 2);
        let mut sink = Views {
            bytes: [0; size_of::<Packet>()],
            views: Vec::new(),
        };
        form.encode(&packet, &mut sink);
        // Views arrive in binding order with their handles' addresses.
        assert_eq!(sink.views, [(0, 64), (8, 128)]);
        assert_eq!(sink.bytes[16..24], 9u64.to_le_bytes());

        // An entry rebuilds the packet only from offsets and values it can represent.
        let mut bytes = sink.bytes;
        bytes[0..8].copy_from_slice(&64u64.to_le_bytes());
        bytes[8..16].copy_from_slice(&128u64.to_le_bytes());
        assert!(form.decodes(&bytes));
        assert!(!form.decodes(&bytes[..20]));
        bytes[0..8].copy_from_slice(&66u64.to_le_bytes());
        assert!(!form.decodes(&bytes), "a misaligned F32 view");
        bytes[0..8].copy_from_slice(&64u64.to_le_bytes());
        bytes[16..24].copy_from_slice(&(1u64 << 32).to_le_bytes());
        assert!(!form.decodes(&bytes), "a length outside the shader profile's range");
    }
}
