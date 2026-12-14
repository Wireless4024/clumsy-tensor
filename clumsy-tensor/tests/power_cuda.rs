#![cfg(feature = "cuda")]
//! Actual default-only exports; no Tensor graph or backward implementation.
use clumsy_compute::{
    BF16,
    Cast,
    F8E4M3FN,
    F8E5M2,
    F16,
};
use clumsy_compute::{
    DynLayout,
    VectorElement,
    memory::MemoryValue,
    ops::{
        BinaryOp,
        Cube,
        Powf,
        Powi,
        Sqr,
        UPowf,
        UPowi,
        UnaryOp,
    },
};
use clumsy_kernels::Modules;
use clumsy_kernels::UNARY;
use clumsy_kernels::unary;
use clumsy_kernels::unary::UnaryKernel;
use clumsy_tensor::{
    CudaAllocation,
    CudaDevice,
};

fn bytes<T: MemoryValue>(values: &[T]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}
async fn execute<T, P, O>(
    device: &CudaDevice,
    modules: &mut Modules<clumsy_gpu_driver::Cuda>,
    op: &O,
    parameter: P,
    values: &[T],
    view: (&DynLayout, usize),
    guard: T,
) -> Vec<T>
where
    T: MemoryValue + VectorElement<16> + VectorElement<32> + VectorElement<64>,
    P: Copy,
    O: UnaryKernel<T, Parameter = P>,
{
    let (layout, offset) = view;
    let prepared = unary::prepare(layout).unwrap();
    let work = prepared.work::<T>().unwrap();
    let input = CudaAllocation::copy(bytes(values), device).unwrap();
    let metadata = CudaAllocation::copy(prepared.metadata(), device).unwrap();
    let mut output = CudaAllocation::copy(bytes(&vec![guard; layout.numel() + 32]), device).unwrap();
    {
        let (source, _read) = input.read();
        let (info, _info) = metadata.read();
        let (destination, _write) = output.write();
        let args = prepared
            .bind(
                (source as *const T).wrapping_add(offset),
                (destination as *mut T).wrapping_add(16),
                parameter,
            )
            .with_metadata(info as *const u8);
        let kernel = args
            .kernel_for(clumsy_compute::launch::Backend::Cuda, op, &work)
            .unwrap();
        assert!(kernel.name().starts_with("clumsy_"));
        assert_eq!(kernel.parameter_size(), if size_of::<P>() == 0 { 128 } else { 136 });
        unsafe {
            modules.launch(&UNARY, device.stream(), &kernel, &args, &work).unwrap();
        }
    }
    let host = unsafe { output.download().await.unwrap() };
    let all = unsafe { host.slice::<T>() };
    assert_eq!(bytes(&all[..16]), bytes(&[guard; 16]));
    assert_eq!(bytes(&all[16 + layout.numel()..]), bytes(&[guard; 16]));
    let original = unsafe { input.download().await.unwrap() };
    assert_eq!(original.num_bytes(), size_of_val(values));
    assert_eq!(bytes(unsafe { original.slice::<T>() }), bytes(values));
    all[16..16 + layout.numel()].to_vec()
}
fn source_offset(layout: &DynLayout, mut index: usize) -> usize {
    let mut offset = 0;
    for axis in (0..layout.rank()).rev() {
        offset += (index % layout.dim(axis)) * layout.stride(axis);
        index /= layout.dim(axis);
    }
    offset
}
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn polynomial_and_uniform_power_exports_cover_strides_metadata_tails_and_guards() {
    let device = CudaDevice::new(0).unwrap();
    let mut modules = Modules::new(device.context().clone()).unwrap();
    let mut launches = 0;
    let layouts = [
        (vec![0], vec![1]),
        (vec![], vec![]),
        (vec![17], vec![1]),
        (vec![257], vec![1]),
        (vec![3, 17], vec![24, 1]),
        (vec![17, 3], vec![1, 24]),
        (vec![3, 17], vec![0, 1]),
        (vec![2; 6], vec![364, 121, 59, 28, 13, 5]),
        (vec![2; 7], vec![1093, 364, 121, 59, 28, 13, 5]),
    ];
    macro_rules! polynomial {
        ($ty:ty) => {
            polynomial!($ty, |i: usize| [-2.0f32, -1.5, -0.0, 0.0, 0.25, 1.0, 2.5][i % 7]
                .conv::<$ty>());
        };
        ($ty:ty,$sample:expr) => {{
            for (dims, strides) in &layouts {
                for offset in [0usize, 1] {
                    let layout = DynLayout::strided(dims, strides).unwrap();
                    let values: Vec<$ty> = (0..layout.span_elements() + offset).map($sample).collect();
                    for kind in 0..2 {
                        let result = if kind == 0 {
                            execute(&device, &mut modules, &Sqr, (), &values, (&layout, offset), 9f32.conv()).await
                        } else {
                            execute(
                                &device,
                                &mut modules,
                                &Cube,
                                (),
                                &values,
                                (&layout, offset),
                                9f32.conv(),
                            )
                            .await
                        };
                        for (i, value) in result.into_iter().enumerate() {
                            let x = values[offset + source_offset(&layout, i)];
                            let expected = if kind == 0 { Sqr.scalar(x) } else { Cube.scalar(x) };
                            assert_eq!(bytes(&[value]), bytes(&[expected]));
                        }
                        launches += 1;
                    }
                }
            }
        }};
    }
    macro_rules! integer {
        ($ty:ty) => {
            polynomial!($ty, |i: usize| [0, 1, 2, <$ty>::MIN, <$ty>::MAX, <$ty>::MAX / 2]
                [i % 6]);
        };
    }
    integer!(u8);
    integer!(i8);
    integer!(u16);
    integer!(i16);
    integer!(u32);
    integer!(i32);
    integer!(u64);
    integer!(i64);
    polynomial!(f32);
    polynomial!(f64);
    polynomial!(F16);
    polynomial!(BF16);
    polynomial!(F8E4M3FN);
    polynomial!(F8E5M2);
    macro_rules! power {
        ($ty:ty,$exponent:ty) => {{
            for (dims, strides) in &layouts {
                for offset in [0usize, 1] {
                    let layout = DynLayout::strided(dims, strides).unwrap();
                    let values: Vec<$ty> = (0..layout.span_elements() + offset)
                        .map(|i| ((i % 7 + 1) as f32 * 0.25).conv())
                        .collect();
                    let result = execute(
                        &device,
                        &mut modules,
                        &UPowf(3.25 as $exponent),
                        3.25 as $exponent,
                        &values,
                        (&layout, offset),
                        9f32.conv(),
                    )
                    .await;
                    for (i, value) in result.into_iter().enumerate() {
                        let expected = Powf.scalar(values[offset + source_offset(&layout, i)], 3.25 as $exponent);
                        assert!(
                            value.to_bits().abs_diff(expected.to_bits()) <= 1,
                            "{} Powf",
                            stringify!($ty)
                        );
                    }
                    let result = execute(
                        &device,
                        &mut modules,
                        &UPowi(3),
                        3u32,
                        &values,
                        (&layout, offset),
                        9f32.conv(),
                    )
                    .await;
                    for (i, value) in result.into_iter().enumerate() {
                        assert_eq!(
                            value.to_bits(),
                            Powi.scalar(values[offset + source_offset(&layout, i)], 3u32).to_bits()
                        );
                    }
                    launches += 2;
                }
            }
        }};
    }
    power!(f32, f32);
    power!(f64, f64);
    power!(F16, f32);
    power!(BF16, f32);
    power!(F8E4M3FN, f32);
    power!(F8E5M2, f32);
    println!("FORWARD_LAYOUT_PASS launches={launches} signatures=40 guards=true inputs_unchanged=true");
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn native_power_preserves_u32_parity_and_narrow_full_default() {
    let device = CudaDevice::new(0).unwrap();
    let mut modules = Modules::new(device.context().clone()).unwrap();
    let mut comparisons = 0usize;
    let mut launches = 0;
    macro_rules! narrow {
        ($ty:ty,$encodings:expr) => {{
            let values: Vec<$ty> = (0u32..$encodings).map(|i| <$ty>::from_bits(i as _)).collect();
            let layout = DynLayout::contiguous(&[values.len()]).unwrap();
            for exponent in [-3.0f32, 0.5, 3.25] {
                let result = execute(
                    &device,
                    &mut modules,
                    &UPowf(exponent),
                    exponent,
                    &values,
                    (&layout, 0),
                    9f32.conv(),
                )
                .await;
                launches += 1;
                for (x, actual) in values.iter().zip(&result) {
                    let expected = Powf.scalar(*x, exponent);
                    if expected.to_f32().is_nan() {
                        assert!(actual.to_f32().is_nan());
                    } else if expected.to_f32() == 0.0 || expected.to_f32().is_infinite() {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    } else {
                        assert!(
                            actual.to_bits().abs_diff(expected.to_bits()) <= 1,
                            "{} {x:?}^{exponent}: {actual:?} != {expected:?}",
                            stringify!($ty)
                        );
                    }
                    comparisons += 1;
                }
            }
            let signed = [(-1f32).conv::<$ty>(), (-0f32).conv(), 0f32.conv(), 1f32.conv()];
            let layout = DynLayout::contiguous(&[4]).unwrap();
            for n in [0u32, 1, 2, 3, 16_777_217, 2_147_483_649, u32::MAX] {
                let result = execute(&device, &mut modules, &UPowi(n), n, &signed, (&layout, 0), 9f32.conv()).await;
                launches += 1;
                for (x, actual) in signed.into_iter().zip(result) {
                    assert_eq!(actual.to_bits(), Powi.scalar(x, n).to_bits());
                    comparisons += 1;
                }
            }
        }};
    }
    narrow!(F16, 65536);
    narrow!(BF16, 65536);
    narrow!(F8E4M3FN, 256);
    narrow!(F8E5M2, 256);
    for n in [0u32, 1, 2, 3, 16_777_217, 2_147_483_649, u32::MAX] {
        let values = [-1.0f32, -0.0, 0.0, 1.0];
        let layout = DynLayout::contiguous(&[4]).unwrap();
        let result = execute(&device, &mut modules, &UPowi(n), n, &values, (&layout, 0), 9.0).await;
        for (x, actual) in values.into_iter().zip(result) {
            assert_eq!(actual.to_bits(), Powi.scalar(x, n).to_bits());
            comparisons += 1;
        }
        let values = [-1.0f64, -0.0, 0.0, 1.0];
        let result = execute(&device, &mut modules, &UPowi(n), n, &values, (&layout, 0), 9.0).await;
        for (x, actual) in values.into_iter().zip(result) {
            assert_eq!(actual.to_bits(), Powi.scalar(x, n).to_bits());
            comparisons += 1;
        }
        launches += 2;
    }
    println!("FORWARD_POWER_PASS launches={launches} comparisons={comparisons} unsigned_exponent=true");
}
