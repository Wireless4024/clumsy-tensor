#![cfg(feature = "alloc")]
use clumsy_compute::{
    DynLayout,
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
        LaunchError,
        LaunchPlan,
        PlanResult,
    },
    memory::Global,
};
use clumsy_kernels_conv::{
    self as conv,
    arguments::*,
    backward::ConvBackwardArgs,
    bicubic::BicubicArgs,
    columns::ColumnsArgs,
    pool::Pool2dArgs,
    pool_backward::PoolBackwardArgs,
    resize::Resize2dArgs,
    resize_backward::ResizeBackwardArgs,
};

#[derive(Clone, Copy)]
struct Pointers {
    source: *const f32,
    weight: *const f32,
    gradient: *const f32,
    output: *mut f32,
}
impl Pointers {
    const NULL: Self = Self {
        source: core::ptr::null(),
        weight: core::ptr::null(),
        gradient: core::ptr::null(),
        output: core::ptr::null_mut(),
    };
}
struct Entry<A> {
    admit: fn(&A) -> Result<u64, LaunchError>,
    plan: fn(&A, &(), &LaunchContext<'_>) -> PlanResult,
    dispatch: unsafe fn(A) -> Result<(), LaunchError>,
}
fn gpu() -> Gpu {
    Gpu {
        backend: Backend::Cuda,
        compute_capability: (8, 9),
        compute_unit_count: 16,
        multiprocessor_count: 16,
        subgroup_size: 32,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [2147483647, 65535, 65535],
        max_work_items_per_multiprocessor: 1536,
        max_workgroups_per_multiprocessor: 24,
        registers_per_workgroup: 65536,
        registers_per_multiprocessor: 65536,
        shared_bytes_per_multiprocessor: 102400,
        shared_bytes_per_workgroup: 49152,
        shared_bytes_per_workgroup_optin: 101376,
        l2_bytes: 0,
    }
}
const FUNCTION: KernelResources = KernelResources {
    max_work_items_per_workgroup: 1024,
    registers_per_work_item: 32,
    static_shared_bytes: 0,
    local_bytes: 0,
    max_dynamic_shared_bytes: 49152,
};

#[test]
fn weight_tile_plan_requires_complete_channel_groups_and_strips() {
    let device = gpu();
    let context = LaunchContext {
        gpu: &device,
        function: &FUNCTION,
    };
    let mut args = ConvBackwardArgs {
        input_channels: 16,
        output_channels: 16,
        groups: 2,
        len: 16 * 8,
        input_size: [1, 32],
        output_size: [1, 32],
        ..backward(Pointers::NULL)
    };
    let plan = |a: &ConvBackwardArgs<f32>| conv::backward::weight_plan(a, &(), &context);
    assert_eq!(
        plan(&args),
        LaunchPlan::fixed_workgroup(128, 2, 64, 2 * 8 * 33 * 4, &context)
    );
    args.input_size[1] = 31;
    args.output_size[1] = 31;
    assert_eq!(plan(&args), LaunchPlan::elementwise(args.len, &context));
    args.input_size[1] = 32;
    args.output_size[1] = 32;
    args.groups = 4;
    args.len = 16 * 4;
    assert_eq!(plan(&args), LaunchPlan::elementwise(args.len, &context));
}

#[test]
fn pointwise_plans_match_full_subgroups_and_shared_tile_extents() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    for (backend, width, units) in [
        (Backend::Cuda, 32, 1),
        (Backend::Hip, 32, 1),
        (Backend::Hip, 64, 1),
        (Backend::Cuda, 32, 16),
        (Backend::Hip, 32, 16),
    ] {
        let mut device = gpu();
        device.backend = backend;
        device.subgroup_size = width;
        device.compute_unit_count = units;
        let context = LaunchContext {
            gpu: &device,
            function: &FUNCTION,
        };
        for positions in [1, 3, 17] {
            let source = DynLayout::contiguous(&[1, 65, positions]).unwrap();
            let weight = DynLayout::contiguous(&[19, 65, 1]).unwrap();
            let prepared = conv::PreparedConv1d::new(&source, &weight, Default::default()).unwrap();
            let args: Conv1dArgs<BF16> = prepared.bind(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
            let LaunchDecision::Run(plan) = conv::reference::plan(&args, &(), &context).unwrap() else {
                panic!()
            };
            assert!(plan.config.workgroup_size[0].is_multiple_of(width));
            if fast && positions == 17 && width == 32 && units == 1 {
                assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
                assert_eq!(plan.config.workgroup_count, [2, 1, 1]);
                assert_eq!(plan.config.dynamic_shared_bytes, 6144);
                let resources = KernelResources {
                    max_dynamic_shared_bytes: 6143,
                    ..FUNCTION
                };
                assert!(
                    conv::reference::plan(
                        &args,
                        &(),
                        &LaunchContext {
                            gpu: &device,
                            function: &resources
                        }
                    )
                    .is_err()
                );
            } else if fast && positions <= 4 {
                assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
                assert_eq!(
                    plan.config.workgroup_count[0],
                    (args.len.div_ceil(128 / u64::from(width))).min(u64::from(units) * 4) as u32
                );
                assert_eq!(plan.config.dynamic_shared_bytes, 0);
            } else {
                assert_eq!(
                    LaunchDecision::Run(plan),
                    LaunchPlan::elementwise(args.len, &context).unwrap()
                );
                if fast && positions == 17 && width == 32 {
                    let resources = KernelResources {
                        max_work_items_per_workgroup: 128,
                        ..FUNCTION
                    };
                    let LaunchDecision::Run(limited) = conv::reference::plan(
                        &args,
                        &(),
                        &LaunchContext {
                            gpu: &device,
                            function: &resources,
                        },
                    )
                    .unwrap() else {
                        panic!()
                    };
                    assert_eq!(limited.config.workgroup_size, [64, 1, 1]);
                    assert_eq!(limited.config.dynamic_shared_bytes, 0);
                }
            }
        }
    }
}

fn refused<A>(entry: &Entry<A>, args: A, error: LaunchError) {
    let mut device = gpu();
    device.max_work_items_per_workgroup = 0;
    let context = LaunchContext {
        gpu: &device,
        function: &FUNCTION,
    };
    // Metadata refusal must precede unusable device resources, with no pointer reads.
    assert_eq!((entry.admit)(&args), Err(error));
    assert_eq!((entry.plan)(&args, &(), &context), Err(error));
    unsafe {
        assert_eq!((entry.dispatch)(args), Err(error));
    }
}

fn check<A>(
    entries: [Entry<A>; 2],
    build: fn(Pointers) -> A,
    bad: fn(&mut A),
    empty: fn(&mut A),
    expected: f32,
    error: LaunchError,
) {
    for entry in entries {
        check_entry(entry, build, bad, empty, expected, error);
    }
}

fn check_entry<A>(
    entry: Entry<A>,
    build: fn(Pointers) -> A,
    bad: fn(&mut A),
    empty: fn(&mut A),
    expected: f32,
    error: LaunchError,
) {
    let mut args = build(Pointers::NULL);
    bad(&mut args);
    refused(&entry, args, error);

    let mut args = build(Pointers::NULL);
    empty(&mut args);
    assert_eq!((entry.admit)(&args), Ok(0));
    let device = gpu();
    let context = LaunchContext {
        gpu: &device,
        function: &FUNCTION,
    };
    assert_eq!((entry.plan)(&args, &(), &context), Ok(LaunchDecision::Skip));
    // A successful empty admission must not read even the metadata pointees.
    unsafe {
        (entry.dispatch)(args).unwrap();
    }

    let source = [99., 2., 99.];
    let weight = [99., 3., 99.];
    let gradient = [99., 7., 99.];
    let mut output = [99.; 3];
    let args = build(Pointers {
        source: source.as_ptr().wrapping_add(1),
        weight: weight.as_ptr().wrapping_add(1),
        gradient: gradient.as_ptr().wrapping_add(1),
        output: output.as_mut_ptr().wrapping_add(1),
    });
    assert_eq!((entry.admit)(&args), Ok(1));
    assert_eq!((entry.plan)(&args, &(), &context), LaunchPlan::elementwise(1, &context));
    // The one-element fixture has live, disjoint buffers and valid scalar metadata.
    unsafe {
        (entry.dispatch)(args).unwrap();
    }
    assert_eq!(output.map(f32::to_bits), [99., expected, 99.].map(f32::to_bits));
    assert_eq!(source, [99., 2., 99.]);
    assert_eq!(weight, [99., 3., 99.]);
    assert_eq!(gradient, [99., 7., 99.]);
}

fn one(dims: usize) -> DynLayout {
    DynLayout::contiguous(&vec![1; dims]).unwrap()
}
fn conv1d(p: Pointers) -> Conv1dArgs<f32> {
    conv::PreparedConv1d::new(&one(3), &one(3), Default::default())
        .unwrap()
        .bind(p.source, p.weight, p.output)
}
fn conv2d(p: Pointers) -> Conv2dArgs<f32> {
    conv::PreparedConv2d::new(&one(4), &one(4), Default::default())
        .unwrap()
        .bind(p.source, p.weight, p.output)
}
fn transpose1d(p: Pointers) -> ConvTranspose1dArgs<f32> {
    conv::PreparedConvTranspose1d::new(&one(3), &one(3), Default::default())
        .unwrap()
        .bind(p.source, p.weight, p.output)
}
fn transpose2d(p: Pointers) -> ConvTranspose2dArgs<f32> {
    conv::PreparedConvTranspose2d::new(&one(4), &one(4), Default::default())
        .unwrap()
        .bind(p.source, p.weight, p.output)
}
fn pool(p: Pointers) -> Pool2dArgs<f32> {
    conv::PreparedPool2d::new(&one(4), conv::Pool2dConfig::new([1; 2]))
        .unwrap()
        .bind(p.source, p.output)
}
fn resize(p: Pointers) -> Resize2dArgs<f32> {
    conv::PreparedResize2d::new(&one(4), [1; 2], conv::Resize2dMode::Bilinear { align_corners: false })
        .unwrap()
        .bind(p.source, p.output)
}
fn columns(p: Pointers) -> ColumnsArgs<f32> {
    conv::PreparedColumns::unfold2d(&one(4), conv::Patch2dConfig::new([1; 2]))
        .unwrap()
        .bind(p.source, p.output)
}
fn backward(p: Pointers) -> ConvBackwardArgs<f32> {
    ConvBackwardArgs {
        source: Global::new(p.source),
        weight: Global::new(p.weight),
        gradient: Global::new(p.gradient),
        output: Global::new_mut(p.output),
        len: 1,
        batch: 1,
        input_channels: 1,
        output_channels: 1,
        groups: 1,
        input_size: [1; 2],
        output_size: [1; 2],
        kernel_size: [1; 2],
        stride: [1; 2],
        dilation: [1; 2],
        padding_before: [0; 2],
        source_strides: [1; 4],
        weight_strides: [1; 4],
        gradient_strides: [1; 4],
        transposed: 0,
        reserved: 0,
    }
}
fn pool_backward(p: Pointers) -> PoolBackwardArgs<f32> {
    PoolBackwardArgs {
        source: Global::new(p.source),
        gradient: Global::new(p.gradient),
        output: Global::new_mut(p.output),
        len: 1,
        input_size: [1; 2],
        output_size: [1; 2],
        channels: 1,
        kernel: [1; 2],
        stride: [1; 2],
        source_strides: [1; 4],
        gradient_strides: [1; 4],
    }
}
fn resize_backward(p: Pointers) -> ResizeBackwardArgs<f32> {
    ResizeBackwardArgs {
        gradient: Global::new(p.gradient),
        output: Global::new_mut(p.output),
        len: 1,
        input_size: [1; 2],
        output_size: [1; 2],
        channels: 1,
        gradient_strides: [1; 4],
        align_corners: 0,
        reserved: 0,
    }
}
static OFFSETS: [u64; 2] = [0, 1];
static INDICES: [u64; 1] = [0];
static COEFFICIENTS: [f32; 1] = [1.];
fn bicubic(p: Pointers) -> BicubicArgs<f32, f32> {
    BicubicArgs {
        source: Global::new(p.source),
        output: Global::new_mut(p.output),
        offsets: Global::new(if p.source.is_null() {
            core::ptr::null()
        } else {
            OFFSETS.as_ptr()
        }),
        indices: Global::new(if p.source.is_null() {
            core::ptr::null()
        } else {
            INDICES.as_ptr()
        }),
        coefficients: Global::new(if p.source.is_null() {
            core::ptr::null()
        } else {
            COEFFICIENTS.as_ptr()
        }),
        len: 1,
        dims: [1; 4],
        source_strides: [1; 4],
        axis: 2,
        precision: 0,
    }
}

macro_rules! entry {
    ($admit:path, $plan:path, $dispatch:path, $generated:path) => {
        [
            Entry {
                admit: $admit,
                plan: $plan,
                dispatch: $dispatch,
            },
            Entry {
                admit: $admit,
                plan: $plan,
                dispatch: $generated,
            },
        ]
    };
}

#[test]
fn checked_conv1d_0() {
    check(
        entry!(
            conv::reference::admit,
            conv::reference::plan,
            conv::reference::dispatch_checked,
            conv::exports::clumsy_conv1d_f32::dispatch_checked
        ),
        conv1d,
        |a| {
            a.stride = 0;
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.output_length = 0;
        },
        6.0,
        LaunchError::InvalidWork("Conv1D stride, dilation and kernel length must be positive"),
    );
}

#[test]
fn checked_conv2d_1() {
    check(
        entry!(
            conv::conv2d::admit,
            conv::conv2d::plan,
            conv::conv2d::dispatch_checked,
            conv::exports::clumsy_conv2d_f32::dispatch_checked
        ),
        conv2d,
        |a| {
            a.stride[1] = 0;
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.output_size = [0; 2];
        },
        6.0,
        LaunchError::InvalidWork("Conv2D strides, dilations and kernel dimensions must be positive"),
    );
}

#[test]
fn checked_transpose1d_2() {
    check(
        entry!(
            conv::transpose1d::admit,
            conv::transpose1d::plan,
            conv::transpose1d::dispatch_checked,
            conv::exports::clumsy_conv_transpose1d_f32::dispatch_checked
        ),
        transpose1d,
        |a| {
            a.dilation = 0;
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.output_channels = 0;
        },
        6.0,
        LaunchError::InvalidWork("ConvTranspose1D stride, dilation and kernel length must be positive"),
    );
}

#[test]
fn checked_transpose2d_3() {
    check(
        entry!(
            conv::transpose2d::admit,
            conv::transpose2d::plan,
            conv::transpose2d::dispatch_checked,
            conv::exports::clumsy_conv_transpose2d_f32::dispatch_checked
        ),
        transpose2d,
        |a| {
            a.kernel_size[0] = 0;
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.output_channels = 0;
        },
        6.0,
        LaunchError::InvalidWork("transpose strides, dilations and kernels must be positive"),
    );
}

#[test]
fn checked_pool_4() {
    check(
        entry!(
            conv::pool::admit,
            conv::pool::plan,
            conv::pool::dispatch_checked::<f32, false>,
            conv::pool::clumsy_avg_pool2d_f32::dispatch_checked
        ),
        pool,
        |a| {
            a.kernel = [0, u64::MAX];
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.channels = 0;
        },
        2.0,
        LaunchError::InvalidWork("pool windows and strides must be positive"),
    );
}

#[test]
fn checked_pool_5() {
    check(
        entry!(
            conv::pool::admit,
            conv::pool::plan,
            conv::pool::dispatch_checked::<f32, true>,
            conv::pool::clumsy_max_pool2d_f32::dispatch_checked
        ),
        pool,
        |a| {
            a.stride[0] = 0;
        },
        |a| {
            a.len = 0;
            a.output_size = [0; 2];
        },
        2.0,
        LaunchError::InvalidWork("pool windows and strides must be positive"),
    );
}

#[test]
fn checked_resize_6() {
    check(
        entry!(
            conv::resize::nearest_admit,
            conv::resize::nearest_plan,
            conv::resize::nearest_dispatch_checked,
            conv::resize::clumsy_upsample_nearest2d_f32::dispatch_checked
        ),
        resize,
        |a| {
            a.align_corners = 2;
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.output_size = [u64::MAX; 2];
        },
        2.0,
        LaunchError::InvalidWork("invalid corner-alignment flag"),
    );
}

#[test]
fn checked_resize_7() {
    check(
        entry!(
            conv::resize::bilinear_admit,
            conv::resize::bilinear_plan,
            conv::resize::bilinear_dispatch_checked,
            conv::resize::clumsy_upsample_bilinear2d_f32::dispatch_checked
        ),
        resize,
        |a| {
            a.align_corners = 2;
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.output_size = [u64::MAX; 2];
        },
        2.0,
        LaunchError::InvalidWork("invalid corner-alignment flag"),
    );
}

#[test]
fn checked_backward_8() {
    check(
        entry!(
            conv::backward::input_admit,
            conv::backward::input_plan,
            conv::backward::input_dispatch_checked,
            conv::backward::clumsy_conv_input_backward_f32::dispatch_checked
        ),
        backward,
        |a| {
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.batch = 0;
        },
        21.0,
        LaunchError::InvalidWork("convolution adjoint destination extent mismatch"),
    );
}

#[test]
fn checked_backward_9() {
    check(
        entry!(
            conv::backward::weight_admit,
            conv::backward::weight_plan,
            conv::backward::weight_dispatch_checked,
            conv::backward::clumsy_conv_weight_backward_f32::dispatch_checked
        ),
        backward,
        |a| {
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.input_channels = 0;
        },
        14.0,
        LaunchError::InvalidWork("convolution adjoint destination extent mismatch"),
    );
}

#[test]
fn checked_columns_10() {
    check(
        entry!(
            conv::columns::unfold_admit,
            conv::columns::unfold_plan,
            conv::columns::unfold_dispatch_checked,
            conv::columns::clumsy_im2col_f32::dispatch_checked
        ),
        columns,
        |a| {
            a.grid = [0; 2];
        },
        |a| {
            a.len = 0;
            a.channels = 0;
        },
        2.0,
        LaunchError::InvalidWork("nonempty columns need channels and windows"),
    );
}

#[test]
fn checked_columns_11() {
    check(
        entry!(
            conv::columns::fold_admit,
            conv::columns::fold_plan,
            conv::columns::fold_dispatch_checked,
            conv::columns::clumsy_col2im_f32::dispatch_checked
        ),
        columns,
        |a| {
            a.image_size = [0; 2];
        },
        |a| {
            a.len = 0;
            a.image_size = [0; 2];
        },
        2.0,
        LaunchError::InvalidWork("nonempty fold needs channels and image extents"),
    );
}

#[test]
fn checked_pool_backward_12() {
    check(
        entry!(
            conv::pool_backward::admit,
            conv::pool_backward::plan,
            conv::pool_backward::dispatch_checked::<f32, false>,
            conv::pool_backward::clumsy_avg_pool2d_backward_f32::dispatch_checked
        ),
        pool_backward,
        |a| {
            a.kernel[0] = 0;
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.input_size = [0; 2];
        },
        7.0,
        LaunchError::InvalidWork("pooling adjoint needs positive kernel and stride"),
    );
}

#[test]
fn checked_pool_backward_13() {
    check(
        entry!(
            conv::pool_backward::admit,
            conv::pool_backward::plan,
            conv::pool_backward::dispatch_checked::<f32, true>,
            conv::pool_backward::clumsy_max_pool2d_backward_f32::dispatch_checked
        ),
        pool_backward,
        |a| {
            a.channels = 0;
        },
        |a| {
            a.len = 0;
            a.input_size = [0; 2];
        },
        7.0,
        LaunchError::InvalidWork("pooling adjoint input shape"),
    );
}

#[test]
fn checked_pool_backward_14() {
    check(
        entry!(
            conv::pool_backward::tangent_admit,
            conv::pool_backward::tangent_plan,
            conv::pool_backward::tangent_dispatch_checked,
            conv::pool_backward::clumsy_max_pool2d_tangent_f32::dispatch_checked
        ),
        pool_backward,
        |a| {
            a.output_size = [0; 2];
            a.kernel = [0; 2];
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.output_size = [0; 2];
        },
        7.0,
        LaunchError::InvalidWork("max pooling tangent output shape"),
    );
}

#[test]
fn checked_resize_backward_15() {
    check(
        entry!(
            conv::resize_backward::admit,
            conv::resize_backward::plan,
            conv::resize_backward::dispatch_checked::<f32, false>,
            conv::resize_backward::clumsy_nearest2d_backward_f32::dispatch_checked
        ),
        resize_backward,
        |a| {
            a.align_corners = 2;
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.input_size = [0; 2];
        },
        7.0,
        LaunchError::InvalidWork("resize adjoint corner flag"),
    );
}

#[test]
fn checked_resize_backward_16() {
    check(
        entry!(
            conv::resize_backward::admit,
            conv::resize_backward::plan,
            conv::resize_backward::dispatch_checked::<f32, true>,
            conv::resize_backward::clumsy_bilinear2d_backward_f32::dispatch_checked
        ),
        resize_backward,
        |a| {
            a.input_size = [0; 2];
        },
        |a| {
            a.len = 0;
            a.input_size = [0; 2];
        },
        7.0,
        LaunchError::InvalidWork("resize adjoint input shape"),
    );
}

#[test]
fn checked_bicubic_17() {
    check(
        entry!(
            conv::bicubic::axis_admit,
            conv::bicubic::axis_plan,
            conv::bicubic::axis_dispatch_checked,
            conv::bicubic::clumsy_resize_bicubic_axis_f32::dispatch_checked
        ),
        bicubic,
        |a| {
            a.axis = 1;
            a.precision = 23;
            a.len = u64::MAX;
        },
        |a| {
            a.len = 0;
            a.dims = [0; 4];
        },
        2.0,
        LaunchError::InvalidWork("invalid bicubic axis or coefficient precision"),
    );
}

#[test]
fn resize_work_and_coordinate_domains_are_operation_specific() {
    let mut a = resize(Pointers::NULL);
    a.output_size = [2, 3];
    a.batches = 2;
    a.channels = 3;
    a.len = 36;
    assert_eq!(conv::resize::nearest_admit(&a), Ok(36));
    assert_eq!(conv::resize::bilinear_admit(&a), Ok(6));
    let device = gpu();
    let context = LaunchContext {
        gpu: &device,
        function: &FUNCTION,
    };
    assert_eq!(
        conv::resize::bilinear_plan(&a, &(), &context),
        LaunchPlan::elementwise(6, &context)
    );
    for entry in entry!(
        conv::resize::nearest_admit,
        conv::resize::nearest_plan,
        conv::resize::nearest_dispatch_checked,
        conv::resize::clumsy_upsample_nearest2d_f32::dispatch_checked
    ) {
        let mut a = resize(Pointers::NULL);
        a.batches = 2;
        a.channels = 3;
        a.input_size = [u64::MAX, 1];
        a.output_size = [3, 1];
        a.len = 1;
        refused(&entry, a, LaunchError::ArithmeticOverflow);
    }
    for entry in entry!(
        conv::resize::bilinear_admit,
        conv::resize::bilinear_plan,
        conv::resize::bilinear_dispatch_checked,
        conv::resize::clumsy_upsample_bilinear2d_f32::dispatch_checked
    ) {
        let mut a = resize(Pointers::NULL);
        a.input_size = [(1u64 << 53) + 1, 1];
        refused(
            &entry,
            a,
            LaunchError::InvalidWork("bilinear coordinates exceed F64 integer precision"),
        );
    }
}

#[test]
fn adjoint_products_keep_input_and_transposed_weight_domains() {
    let mut a = backward(Pointers::NULL);
    a.input_channels = 6;
    a.output_channels = 8;
    a.groups = 2;
    a.kernel_size = [2, 3];
    a.batch = 2;
    a.input_size = [3, 4];
    a.len = 144;
    assert_eq!(conv::backward::input_admit(&a), Ok(144));
    assert_eq!(conv::backward::weight_admit(&a), Ok(144));
    a.transposed = 1;
    a.len = 144;
    assert_eq!(conv::backward::weight_admit(&a), Ok(144));
    a.batch = 3;
    a.len = 216;
    assert_eq!(conv::backward::input_admit(&a), Ok(216));
    for entry in entry!(
        conv::backward::weight_admit,
        conv::backward::weight_plan,
        conv::backward::weight_dispatch_checked,
        conv::backward::clumsy_conv_weight_backward_f32::dispatch_checked
    ) {
        let mut a = backward(Pointers::NULL);
        a.input_channels = 6;
        a.output_channels = 8;
        a.groups = 2;
        a.kernel_size = [2, 3];
        a.batch = 3;
        a.input_size = [3, 4];
        a.transposed = 1;
        a.len = 216;
        refused(
            &entry,
            a,
            LaunchError::InvalidWork("convolution adjoint destination extent mismatch"),
        );
    }
}

#[test]
fn resize_adjoint_allows_an_empty_forward_output_and_writes_positive_zero() {
    for dispatch in [
        conv::resize_backward::dispatch_checked::<f32, false>,
        conv::resize_backward::dispatch_checked::<f32, true>,
        conv::resize_backward::clumsy_nearest2d_backward_f32::dispatch_checked,
        conv::resize_backward::clumsy_bilinear2d_backward_f32::dispatch_checked,
    ] {
        let mut output = [99.; 3];
        let mut a = resize_backward(Pointers {
            output: output.as_mut_ptr().wrapping_add(1),
            ..Pointers::NULL
        });
        a.output_size = [0; 2];
        unsafe {
            dispatch(a).unwrap();
        }
        assert_eq!(output.map(f32::to_bits), [99., 0., 99.].map(f32::to_bits));
    }
}
