#![cfg(feature = "hip")]
//! Public Tensor operations through native Rust AMD code objects and HIP.
use clumsy_compute::{
    Cast,
    CastImpl,
    ops::{
        Policy,
        UAdd,
        UDiv,
        UMul,
        UPowf,
        UPowi,
        USub,
        UnaryOp,
    },
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DeviceRef,
    DynLayout,
    F16,
    HipDevice,
    Tensor,
    TensorElement,
    TensorError,
    TensorMut,
    TensorPool,
};

#[test]
#[ignore = "requires a HIP device"]
fn hip_planning_and_occupancy_units() {
    let device = HipDevice::new(0).unwrap();
    let gpu = device.gpu();
    let modules = clumsy_kernels::Modules::<clumsy_gpu_driver::Hip>::lazy(device.context().clone()).unwrap();
    assert!(core::ptr::eq(modules.gpu(), device.context().gpu()));
    assert!(core::ptr::eq(gpu, modules.gpu()));
    let raw = device
        .context()
        .attribute(clumsy_kernels::hip::sys::hipDeviceAttribute_t_hipDeviceAttributeMultiprocessorCount)
        .unwrap() as u32;
    assert_eq!(gpu.multiprocessor_count, raw);
    assert!(gpu.compute_unit_count > 0);
    eprintln!(
        "HIP planner CUs: {}, driver multiprocessors: {raw}",
        gpu.compute_unit_count
    );
}

fn bytes<T: TensorElement>(values: &[T]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}
async fn compare<T: TensorElement>(expected: &Tensor, actual: &Tensor) {
    let actual = actual.to_device(&Device::Cpu).await.unwrap();
    assert_eq!(actual.dtype(), expected.dtype());
    assert!(actual.layout().dims().eq(expected.layout().dims()));
    assert_eq!(actual.start_offset(), 0);
    assert!(actual.layout().is_contiguous());
    assert_eq!(
        bytes(&actual.as_slice::<T>().unwrap()),
        bytes(&expected.as_slice::<T>().unwrap())
    );
}
async fn arithmetic<T: TensorElement>(device: &Device)
where
    f32: CastImpl<T>,
{
    let layouts = [
        (vec![0], vec![1], vec![1]),
        (vec![], vec![], vec![]),
        (vec![17], vec![1], vec![1]),
        (vec![257], vec![1], vec![1]),
        (vec![4099], vec![1], vec![1]),
        (vec![3, 16], vec![24, 1], vec![32, 1]),
        (vec![3, 17], vec![24, 1], vec![32, 1]),
        (vec![3, 17], vec![24, 1], vec![0, 1]),
        (vec![17, 3], vec![1, 24], vec![1, 0]),
        (
            vec![2; 7],
            vec![1093, 364, 121, 59, 28, 13, 5],
            vec![729, 243, 81, 27, 9, 3, 1],
        ),
    ];
    for (dims, sa, sb) in &layouts {
        for offset in [0, 1] {
            let al = DynLayout::strided(dims, sa).unwrap();
            let bl = DynLayout::strided(dims, sb).unwrap();
            let av: Vec<T> = (0..al.span_elements() + offset + 1)
                .map(|i| ((i % 13 + 1) as f32 * 0.25).conv())
                .collect();
            let bv: Vec<T> = (0..bl.span_elements() + offset + 1)
                .map(|i| ((1u32 << (i % 3)) as f32).conv())
                .collect();
            let a = Tensor::from_slice(&av, &[av.len()])
                .unwrap()
                .view(al.clone(), offset)
                .unwrap();
            let b = Tensor::from_slice(&bv, &[bv.len()])
                .unwrap()
                .view(bl.clone(), offset)
                .unwrap();
            let da = Tensor::from_slice_on(&av, &[av.len()], device)
                .await
                .unwrap()
                .view(al, offset)
                .unwrap();
            let db = Tensor::from_slice_on(&bv, &[bv.len()], device)
                .await
                .unwrap()
                .view(bl, offset)
                .unwrap();
            for (host, gpu) in [
                (a.add(&b).await, da.add(&db).await),
                (a.sub(&b).await, da.sub(&db).await),
                (a.mul(&b).await, da.mul(&db).await),
                (a.div(&b).await, da.div(&db).await),
            ] {
                let gpu = gpu.unwrap();
                assert_eq!(gpu.storage().num_bytes(), a.numel() * size_of::<T>());
                compare::<T>(&host.unwrap(), &gpu).await;
            }
            compare::<T>(&a.identity().await.unwrap(), &da.identity().await.unwrap()).await;
            // Approx has no separate leaf on this backend, so it must match Full.
            compare::<T>(
                &a.div(&b).await.unwrap(),
                &da.div_custom(&db, Policy::Approx).await.unwrap(),
            )
            .await;
        }
    }
    let values: Vec<T> = (1..=6).map(|i| (i as f32).conv()).collect();
    let scalar: T = 2f32.conv();
    let a = Tensor::from_slice(&values, &[2, 3]).unwrap();
    let b = Tensor::from_slice(&[scalar], &[]).unwrap();
    compare::<T>(
        &a.add(&b).await.unwrap(),
        &a.to_device(device)
            .await
            .unwrap()
            .add(&b.to_device(device).await.unwrap())
            .await
            .unwrap(),
    )
    .await;
}

#[clumsy_compute_macros::test]
#[ignore = "requires a HIP device and native pointwise artifacts"]
async fn hip_binary_layouts_match_cpu() {
    let device = Device::hip(0).unwrap();
    arithmetic::<f32>(&device).await;
    arithmetic::<f64>(&device).await;
    arithmetic::<F16>(&device).await;
    arithmetic::<BF16>(&device).await;
    println!("HIP_BINARY_PASS 324 arithmetic, 80 Approx-policy division and 80 identity cases");
}

async fn unary<T, O>(device: &Device, layout: &DynLayout, offset: usize, op: O)
where
    T: TensorElement + CastImpl<f64>,
    f32: CastImpl<T>,
    O: UnaryOp<T, Output = T> + Copy + 'static,
{
    let values: Vec<T> = (0..layout.span_elements() + offset + 1)
        .map(|i| ((i % 13 + 1) as f32 * 0.25).conv())
        .collect();
    let base = Tensor::from_slice(&values, &[values.len()]).unwrap();
    let input = base.view(layout.clone(), offset).unwrap();
    let gpu = input.to_device(device).await.unwrap();
    let actual = gpu.apply(op).await.unwrap().to_device(&Device::Cpu).await.unwrap();
    let expected = input.apply(op).await.unwrap();
    assert!(actual.layout().dims().eq(expected.layout().dims()));
    let (actual, expected) = (actual.as_slice::<T>().unwrap(), expected.as_slice::<T>().unwrap());
    let tolerance = if size_of::<T>() < 4 {
        0.02
    } else if size_of::<T>() == 4 {
        0.00002
    } else {
        1e-12
    };
    for (a, b) in actual.iter().zip(expected.iter()) {
        let (a, b) = ((*a).conv::<f64>(), (*b).conv::<f64>());
        assert!(
            (a - b).abs() <= tolerance * b.abs().max(1.0),
            "{}: got {a}, expected {b}",
            core::any::type_name::<O>()
        );
    }
    assert_eq!(
        gpu.to_device(&Device::Cpu).await.unwrap().to_le_bytes().await.unwrap(),
        input.to_le_bytes().await.unwrap()
    );
}
#[clumsy_compute_macros::test]
#[ignore = "requires a HIP device and native pointwise artifacts"]
async fn hip_unary_parameters_and_strides() {
    let device = Device::hip(0).unwrap();
    let layouts = [
        (vec![0], vec![1]),
        (vec![], vec![]),
        (vec![17], vec![1]),
        (vec![257], vec![1]),
        (vec![3, 16], vec![24, 1]),
        (vec![17, 3], vec![1, 24]),
        (vec![3, 17], vec![0, 1]),
        (vec![2; 7], vec![1093, 364, 121, 59, 28, 13, 5]),
    ];
    macro_rules! dtype {
        ($ty:ty,$exponent:ty) => {{
            for (dims, strides) in &layouts {
                for offset in [0, 1] {
                    let layout = DynLayout::strided(dims, strides).unwrap();
                    let rhs = 0.75f32.conv::<$ty>();
                    unary::<$ty, _>(&device, &layout, offset, UAdd(rhs)).await;
                    unary::<$ty, _>(&device, &layout, offset, USub(rhs)).await;
                    unary::<$ty, _>(&device, &layout, offset, UMul(rhs)).await;
                    unary::<$ty, _>(&device, &layout, offset, UDiv(rhs)).await;
                    unary::<$ty, _>(&device, &layout, offset, UPowf(3.25 as $exponent)).await;
                    unary::<$ty, _>(&device, &layout, offset, UPowi(3)).await;
                    unary::<$ty, _>(&device, &layout, offset, clumsy_compute::ops::Sqr).await;
                    unary::<$ty, _>(&device, &layout, offset, clumsy_compute::ops::Neg).await;
                    unary::<$ty, _>(
                        &device,
                        &layout,
                        offset,
                        clumsy_compute::ops::Sqrt(clumsy_compute::ops::Policy::Full),
                    )
                    .await;
                    unary::<$ty, _>(&device, &layout, offset, clumsy_compute::ops::Exp).await;
                }
            }
        }};
    }
    dtype!(f32, f32);
    dtype!(f64, f64);
    dtype!(F16, f32);
    dtype!(BF16, f32);
    let x = Tensor::from_slice_on(&[-1f64], &[], &device).await.unwrap();
    assert_eq!(
        x.apply(UPowi(u32::MAX))
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
        [-1.]
    );
    let x = Tensor::from_slice_on(&[0f64], &[], &device).await.unwrap();
    let rhs = f64::from_bits(0x3ff0000000000001);
    assert_eq!(
        x.apply(UAdd(rhs))
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f64>()
            .unwrap()[0]
            .to_bits(),
        rhs.to_bits()
    );
    let x = Tensor::from_slice_on(&[f32::MAX], &[], &device).await.unwrap();
    assert_eq!(
        x.apply(UDiv(f32::MAX))
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        [1.]
    );
    println!("HIP_UNARY_PASS 640 layout/parameter cases and full-width parameter checks");
}

#[clumsy_compute_macros::test]
#[ignore = "requires a HIP device and native pointwise artifacts"]
async fn hip_storage_owners_and_lifetimes() {
    let device = Device::hip(0).unwrap();
    macro_rules! roundtrip {($($ty:ty=>$values:expr),+$(,)?)=>{$({
        let values:&[$ty]=&$values;let t=Tensor::from_slice_on(values,&[values.len()],&device).await.unwrap();
        assert_eq!(t.storage().num_bytes(),size_of_val(values));
        assert_eq!(t.as_slice::<$ty>().unwrap_err().downcast_ref::<TensorError>(),Some(&TensorError::HostAccess));
        assert_eq!(bytes(&*t.to_device(&Device::Cpu).await.unwrap().as_slice::<$ty>().unwrap()),bytes(values));
        assert!(t.to_device(&device).await.unwrap().shares_storage(&t));
    })+};}
    roundtrip!(u8=>[0,255],i8=>[-128,127],u16=>[0,u16::MAX],i16=>[i16::MIN,i16::MAX],
        u32=>[0,u32::MAX],i32=>[i32::MIN,i32::MAX],u64=>[0,u64::MAX],i64=>[i64::MIN,i64::MAX],
        f32=>[f32::from_bits(0x7fc12345),-0.0],f64=>[f64::from_bits(0x7ff8123456789abc),-0.0],
        F16=>[F16::from_bits(0x7e01),F16::from_bits(0x8000)],BF16=>[BF16::from_bits(0x7fc1),BF16::from_bits(0x8000)],
        clumsy_tensor::F8E4M3FN=>[clumsy_tensor::F8E4M3FN::from_bits(255)],
        clumsy_tensor::F8E5M2=>[clumsy_tensor::F8E5M2::from_bits(255)],
        clumsy_tensor::F8E8M0FNU=>[clumsy_tensor::F8E8M0FNU::from_bits(255)],
        clumsy_tensor::F4E2M1FN=>[clumsy_tensor::F4E2M1FN::from_bits(1);3]);
    let empty = Tensor::from_slice_on(&[] as &[f32], &[0], &device).await.unwrap();
    assert_eq!(empty.identity().await.unwrap().storage().num_bytes(), 0);
    let other = Device::hip(0).unwrap();
    assert!(!device.same_device(&other));
    let x = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[2, 3], &device)
        .await
        .unwrap();
    let y = x.to_device(&other).await.unwrap();
    assert_eq!(
        x.add(&y).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(&TensorError::BackendMismatch)
    );
    let view = x.permute(&[1, 0]).unwrap();
    let host = view.to_device(&Device::Cpu).await.unwrap();
    assert_eq!(host.layout(), view.layout());
    assert_eq!(host.start_offset(), view.start_offset());
    assert_eq!(host.to_le_bytes().await.unwrap(), view.to_le_bytes().await.unwrap());
    assert!(format!("{x}").contains("Hip"));
    let (expected, output) = {
        let layout = DynLayout::strided(&[2; 7], &[1093, 364, 121, 59, 28, 13, 5]).unwrap();
        let values: Vec<_> = (0..layout.span_elements() + 1).map(|i| i as f32 * 0.25).collect();
        let a = Tensor::from_slice(&values, &[values.len()])
            .unwrap()
            .view(layout, 1)
            .unwrap();
        let expected = a.add(&a).await.unwrap().neg().await.unwrap();
        let da = a.to_device(&device).await.unwrap();
        let output = da.add(&da).await.unwrap().neg().await.unwrap();
        (expected, output)
    };
    drop(x);
    drop(y);
    drop(view);
    drop(device);
    drop(other);
    compare::<f32>(&expected, &output).await;
}

#[clumsy_compute_macros::test]
#[ignore = "requires a HIP device and native pointwise artifacts"]
async fn hip_native_families_and_unsupported_boundaries() {
    let device = Device::hip(0).unwrap();
    let cpu = Tensor::from_slice(&[1f32, 2., 3., 4.], &[2, 2]).unwrap();
    let x = cpu.to_device(&device).await.unwrap();
    assert_eq!(
        cpu.add(&x).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(&TensorError::BackendMismatch)
    );
    assert!(matches!(
        x.apply(UAdd(1f64)).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedOperation { .. })
    ));
    let y = Tensor::from_slice_on(&[1f64, 2., 3., 4.], &[2, 2], &device)
        .await
        .unwrap();
    assert!(matches!(
        x.add(&y).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(TensorError::DType { .. })
    ));
    assert_eq!(
        x.matmul(&x, None)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        [7., 10., 15., 22.]
    );
    assert_eq!(
        TensorMut::full(0f32, &[4], &device)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        [0.; 4]
    );
    let mut p = TensorMut::from_slice_on(&[1f32; 4], &[2, 2], &device).await.unwrap();
    let mut m = TensorMut::from_slice_on(&[0f32; 4], &[2, 2], &device).await.unwrap();
    let mut v = TensorMut::from_slice_on(&[0f32; 4], &[2, 2], &device).await.unwrap();
    let update = clumsy_tensor::optim::AdamWUpdate::new(&Default::default(), 1).unwrap();
    update.apply(&mut p, &mut m, &mut v, &x).await.unwrap();
    p.fill(1f32).await.unwrap();
    p.set(&x).await.unwrap();
    assert_eq!(p.to_le_bytes().await.unwrap(), x.to_le_bytes().await.unwrap());
    let rng = clumsy_tensor::Rng::new(17);
    assert_eq!(rng.uniform(&[4], DType::F32, &device, 0., 1.).await.unwrap().numel(), 4);
    assert_eq!(rng.position(), 1);
    assert_eq!(
        TensorPool::new(4096).acquire(16, device.as_ref()).unwrap().alignment(),
        8
    );
}

fn pooled_fill<T: TensorElement + clumsy_kernels::data::arguments::StoredWord>(
    pool: &TensorPool,
    device: &HipDevice,
    modules: &mut clumsy_kernels::Modules<clumsy_gpu_driver::Hip>,
    n: usize,
    value: T,
) -> clumsy_tensor::Result<(Tensor, u64)> {
    let mut block = pool.acquire(n * size_of::<T>(), DeviceRef::Hip(device))?;
    let pointer;
    {
        let (address, _guard) = block.hip_mut()?.write();
        pointer = address;
        let args = clumsy_kernels::data::arguments::FillArgs::new(address as *mut T, n, value);
        unsafe {
            modules.launch(&clumsy_kernels::DATA, device.stream(), &args.kernel(), &args, &())?;
        }
    }
    let storage = unsafe { block.into_storage::<T>()? };
    Ok((Tensor::from_storage(storage, DynLayout::contiguous(&[n])?, 0)?, pointer))
}

#[clumsy_compute_macros::test]
#[ignore = "requires a HIP device and native data artifact"]
async fn hip_pool_same_stream_reuse_preserves_ordering_across_dtypes() {
    let device = HipDevice::new(0).unwrap();
    let mut modules = clumsy_kernels::Modules::<clumsy_gpu_driver::Hip>::new(device.context().clone()).unwrap();
    let pool = TensorPool::new(1 << 20);
    let n = 65_536;
    let mut original = None;
    for i in 0..30 {
        // The independent copy is enqueued before source drop. Reusing its source
        // for the next fill must not change the already-enqueued read.
        let (tensor, address) = pooled_fill(&pool, &device, &mut modules, n, i as f32 + 0.25).unwrap();
        if let Some(expected) = original {
            assert_eq!(address, expected);
        } else {
            original = Some(address);
        }
        let snapshot = tensor.copy().await.unwrap();
        drop(tensor);
        let (integers, next) = pooled_fill(&pool, &device, &mut modules, n, 0x12345678u32).unwrap();
        assert_eq!(address, next);
        drop(integers);
        let values = snapshot.to_device(&Device::Cpu).await.unwrap();
        assert!(values.as_slice::<f32>().unwrap().iter().all(|&x| x == i as f32 + 0.25));
    }
    assert_eq!(pool.stats().misses, 1);
    assert_eq!(pool.stats().hits, 59);
    assert_eq!(pool.stats().cached_blocks, 1);
    pool.clear();
    device.synchronize().await.unwrap();
    println!("HIP_POOL_ORDERING_PASS fills=60 copies=30 comparisons={}", n * 30);
}

#[clumsy_compute_macros::test]
#[ignore = "requires a HIP device and native data artifact"]
async fn hip_pool_owners_aliases_and_alignment_have_explicit_boundaries() {
    let device = HipDevice::new(0).unwrap();
    let other = HipDevice::new(0).unwrap();
    let mut modules = clumsy_kernels::Modules::<clumsy_gpu_driver::Hip>::new(device.context().clone()).unwrap();
    let pool = TensorPool::new(4096);
    let (first, address) = pooled_fill(&pool, &device, &mut modules, 64, 3f64).unwrap();
    let view = first.reshape(&[8, 8]).unwrap();
    drop(first);
    assert_eq!(pool.stats().cached_blocks, 0);
    let second = pool.acquire(512, DeviceRef::Hip(&device)).unwrap();
    assert_ne!(second.hip().unwrap().read().0, address);
    drop(second);
    let before = pool.stats();
    let alien = pool.acquire(512, DeviceRef::Hip(&other)).unwrap();
    assert_eq!(
        pool.stats().hits,
        before.hits,
        "same ordinal is not the same execution owner"
    );
    assert!(alien.device().same_device(&DeviceRef::Hip(&other)));
    drop(alien);
    let cpu = pool.acquire(512, DeviceRef::Cpu).unwrap();
    drop(cpu);
    let warm = pool.stats();
    for _ in 0..16 {
        let a = pool.acquire(512, DeviceRef::Hip(&device)).unwrap();
        let b = pool.acquire(512, DeviceRef::Hip(&other)).unwrap();
        let c = pool.acquire(512, DeviceRef::Cpu).unwrap();
        assert!(a.device().same_device(&DeviceRef::Hip(&device)));
        assert!(b.device().same_device(&DeviceRef::Hip(&other)));
        assert!(c.device().same_device(&DeviceRef::Cpu));
    }
    assert_eq!(pool.stats().misses, warm.misses);
    assert_eq!(pool.stats().hits, warm.hits + 48);
    let block = pool.acquire(512, DeviceRef::Hip(&device)).unwrap();
    assert_eq!(block.alignment(), 8);
    drop(block);
    let empty = pool.acquire(0, DeviceRef::Hip(&device)).unwrap();
    assert_eq!(empty.hip().unwrap().read().0, 0);
    drop(empty);
    pool.clear();
    assert_eq!(pool.stats().cached_blocks, 0);
    assert!(
        view.to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .all(|&v| v == 3.)
    );
    drop(view);
    assert_eq!(pool.stats().cached_blocks, 1);
    let (live, _) = pooled_fill(&pool, &device, &mut modules, 128, 7u32).unwrap();
    drop(pool);
    assert!(
        live.to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<u32>()
            .unwrap()
            .iter()
            .all(|&v| v == 7)
    );
    drop(live);
    device.synchronize().await.unwrap();
    other.synchronize().await.unwrap();
}

#[clumsy_compute_macros::test]
#[ignore = "requires a HIP device and native pointwise artifacts"]
async fn hip_idle_after_launch_keeps_trailing_writes() {
    let device = Device::hip(0).unwrap();
    let n = 65536usize;
    let idle = || std::thread::sleep(std::time::Duration::from_millis(2));
    for round in 0..3u32 {
        let k = round as f32 * 100.;
        let av: Vec<f32> = (0..n).map(|i| k + ((i % 13 + 1) as f32) * 0.25).collect();
        let bv: Vec<f32> = (0..n).map(|i| (1u32 << (i % 3)) as f32).collect();
        let a = Tensor::from_slice(&av, &[n]).unwrap();
        let b = Tensor::from_slice(&bv, &[n]).unwrap();
        let da = Tensor::from_slice_on(&av, &[n], &device).await.unwrap();
        let db = Tensor::from_slice_on(&bv, &[n], &device).await.unwrap();
        // The host goes idle after each launch, so only the submission itself can
        // publish a kernel's final cache lines before the next command arrives.
        let sum = da.add(&db).await.unwrap();
        idle();
        let difference = da.sub(&db).await.unwrap();
        idle();
        let product = da.mul(&db).await.unwrap();
        idle();
        compare::<f32>(&a.add(&b).await.unwrap(), &sum).await;
        compare::<f32>(&a.sub(&b).await.unwrap(), &difference).await;
        compare::<f32>(&a.mul(&b).await.unwrap(), &product).await;
    }
    println!("HIP_IDLE_LAUNCH_PASS 9 launches of 65536 elements");
}

#[clumsy_compute_macros::test]
#[ignore = "requires a HIP device and native pointwise artifacts"]
async fn hip_prepared_graph_replay_keeps_large_buffers_and_indirect_metadata() {
    use clumsy_gpu_driver::GpuBackend;
    use clumsy_tensor::{
        Module,
        operation::kernel::Kernel,
    };
    let owner = Device::hip(0).unwrap();
    let Device::Hip(hip) = &owner else { unreachable!() };
    assert_eq!(
        hip.context().capabilities().allocation,
        clumsy_gpu_driver::AllocationKind::Synchronous
    );
    let module = clumsy_kernels::catalogue::with_variant(
        &clumsy_kernels::BINARY,
        clumsy_kernels::BackendKey::HIP,
        |_, variant| {
            let variant = variant.expect("binary has a HIP implementation");
            Module::new("hip-prepared-extension").with_variant(
                clumsy_kernels::Variant::new(clumsy_kernels::BackendKey::HIP)
                    .with_hsaco(variant.hsaco())
                    .with_symbols(variant.symbols()),
            )
        },
    );
    owner.preload(&module).unwrap();
    // First case has three 64 MiB buffers. The second needs seven nonmergeable
    // axes, forcing retained device metadata rather than an inline packet.
    for (dims, strides) in [
        (vec![16 * 1024 * 1024], vec![1]),
        (vec![2; 7], vec![729, 243, 81, 27, 9, 3, 1]),
    ] {
        let n = dims.iter().product::<usize>();
        let rhs_layout = DynLayout::strided(&dims, &strides).unwrap();
        let av: Vec<f32> = (0..n).map(|i| (i % 1024) as f32 * 0.25).collect();
        let bv: Vec<f32> = (0..rhs_layout.span_elements()).map(|i| (i % 31) as f32 * 0.5).collect();
        let x = Tensor::from_slice_on(&av, &dims, &owner).await.unwrap();
        let y = Tensor::from_slice_on(&bv, &[bv.len()], &owner)
            .await
            .unwrap()
            .view(rhs_layout, 0)
            .unwrap();
        // Upload initialization without a kernel: first capture must also work
        // before an ordinary dispatch has created the HIP publication marker.
        let mut output = TensorMut::from_slice_on(&vec![f32::NAN; n], &dims, &owner)
            .await
            .unwrap();
        let observed = output.to_tensor();
        let layout = clumsy_kernels::binary::prepare(x.layout(), y.layout()).unwrap();
        let work = layout.work::<f32>().unwrap();
        let indirect = dims.len() == 7;
        assert_eq!(!layout.metadata().is_empty(), indirect);
        let metadata = if indirect {
            Some(
                Tensor::from_slice_on(layout.metadata(), &[layout.metadata().len()], &owner)
                    .await
                    .unwrap(),
            )
        } else {
            None
        };
        let entry = if indirect {
            clumsy_kernels::binary::exports::clumsy_add_f32_strided::TYPED
        } else {
            clumsy_kernels::binary::exports::clumsy_add_f32_contiguous::TYPED
        };
        let kernel = Kernel::new(&owner, &module, &entry);
        let mut inputs = vec![&x, &y];
        if let Some(metadata) = &metadata {
            inputs.push(metadata);
        }
        let mut destinations = [&mut output];
        let mut prepared = unsafe {
            kernel
                .prepare_into(&inputs, &mut destinations, &[], &work, |a, b, _| {
                    let mut args = layout.bind(a[0].dense::<f32>()?, a[1].dense::<f32>()?, b[0].dense::<f32>()?);
                    if indirect {
                        args = args.with_metadata(a[2].dense::<u8>()?);
                    }
                    Ok(args.with_parameter(clumsy_compute::ops::Add))
                })
                .await
        }
        .unwrap();
        #[cfg(feature = "fastrace")]
        let discovery = clumsy_kernels::profiling::discovery_counters();
        assert!(prepared.time(0).is_err());
        hip.stream()
            .begin_capture(clumsy_gpu_driver::Hip::CAPTURE_THREAD_LOCAL)
            .unwrap();
        assert!(prepared.time(1).is_err(), "timing must reject nested capture");
        drop(hip.stream().end_capture().unwrap());
        for repetitions in [32, 32, 64] {
            for _ in 0..8 {
                let timing = prepared.time(repetitions).unwrap();
                assert_eq!(timing.method, "hip_graph_device_time");
                assert_eq!(timing.repetitions, repetitions);
                assert!(timing.mean_us().is_finite() && timing.mean_us() > 0.);
            }
        }
        #[cfg(feature = "fastrace")]
        assert_eq!(clumsy_kernels::profiling::discovery_counters(), discovery);
        assert!(!hip.stream().is_capturing().unwrap());
        assert!(observed.to_device(&Device::Cpu).await.is_err());
        std::thread::sleep(std::time::Duration::from_millis(2));
        drop(prepared);
        let actual = observed.to_device(&Device::Cpu).await.unwrap();
        for (i, &value) in actual.as_slice::<f32>().unwrap().iter().enumerate() {
            let j = if indirect {
                (0..7).map(|axis| ((i >> (6 - axis)) & 1) * strides[axis]).sum()
            } else {
                i
            };
            assert_eq!(
                value.to_bits(),
                (av[i] + bv[j]).to_bits(),
                "index {i}, indirect={indirect}"
            );
        }
        // Ordinary dispatch still publishes results after graph teardown.
        output.fill(7f32).await.unwrap();
        assert!(
            output
                .as_tensor()
                .to_device(&Device::Cpu)
                .await
                .unwrap()
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .all(|&v| v == 7.)
        );
        println!("HIP_GRAPH_PASS elements={n} indirect={indirect} launches=1024 synchronous_allocation=true");
    }
    owner.synchronize().await.unwrap();
}

#[clumsy_compute_macros::test]
#[ignore = "requires a HIP device; no kernel artifact needed"]
async fn hip_allocation_cleanup_preserves_pending_errors() {
    use clumsy_kernels::hip::{
        HipError,
        sys,
    };
    let device = clumsy_tensor::HipDevice::new(0).unwrap();
    let context = device.context().clone();
    let first = clumsy_tensor::HipAllocation::copy(&[1, 2, 3, 4], &device).unwrap();
    let second = clumsy_tensor::HipAllocation::copy(&[5, 6, 7, 8], &device).unwrap();
    let empty = clumsy_tensor::HipAllocation::new(0, &device).unwrap();
    context.check_err().unwrap();
    context.record_err::<()>(Err(HipError::Native {
        api: clumsy_gpu_driver::NativeApi::Driver(clumsy_compute::launch::Backend::Hip),
        code: sys::hipError_t_hipErrorInvalidValue,
    }));
    drop(first);
    drop(empty);
    drop(second);
    assert_eq!(
        context.check_err().unwrap_err().code(),
        Some(sys::hipError_t_hipErrorInvalidValue)
    );
    context.check_err().unwrap();
    let fresh = clumsy_tensor::HipAllocation::copy(&[9, 10, 11, 12], &device).unwrap();
    let host = unsafe { fresh.download().await.unwrap() };
    assert_eq!(unsafe { host.slice::<u8>() }, [9, 10, 11, 12]);
    device.synchronize().await.unwrap();
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires both CUDA and HIP devices"]
async fn hip_cuda_transfers_preserve_pending_views_and_destination_ownership() {
    let cuda = Device::cuda(0).unwrap();
    let hip = Device::hip(0).unwrap();
    let values: Vec<_> = (0..64).map(|i| i as f32 * 0.25).collect();
    let cpu = Tensor::from_slice(&values, &[64]).unwrap();
    let expected = cpu.add(&cpu).await.unwrap();
    let layout = DynLayout::strided(&[2, 3], &[7, 2]).unwrap();
    for (source, destination) in [(&cuda, &hip), (&hip, &cuda)] {
        let input = cpu.to_device(source).await.unwrap();
        let result = input.add(&input).await.unwrap();
        let view = result.view(layout.clone(), 3).unwrap();
        let transferred = view.to_device(destination).await.unwrap();
        assert_eq!(transferred.device(), destination.as_ref());
        assert_eq!(transferred.dtype(), view.dtype());
        assert_eq!(transferred.layout(), view.layout());
        assert_eq!(transferred.start_offset(), 3);
        assert_eq!(transferred.storage().num_bytes(), 64 * size_of::<f32>());
        assert!(
            transferred
                .to_device(destination)
                .await
                .unwrap()
                .shares_storage(&transferred)
        );
        assert_eq!(
            view.add(&transferred).await.unwrap_err().downcast_ref::<TensorError>(),
            Some(&TensorError::BackendMismatch)
        );
        let output = transferred.neg().await.unwrap();
        drop(input);
        drop(view);
        drop(result);
        let host = expected.view(layout.clone(), 3).unwrap();
        assert_eq!(
            transferred.to_le_bytes().await.unwrap(),
            host.to_le_bytes().await.unwrap()
        );
        assert_eq!(
            transferred
                .view(DynLayout::contiguous(&[64]).unwrap(), 0)
                .unwrap()
                .to_le_bytes()
                .await
                .unwrap(),
            expected.to_le_bytes().await.unwrap()
        );
        compare::<f32>(&host.neg().await.unwrap(), &output).await;
    }
}
