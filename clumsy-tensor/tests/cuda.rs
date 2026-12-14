#![cfg(feature = "cuda")]
//! End-to-end storage + prepared ABI + embedded module tests, not a second kernel.
use clumsy_compute::memory::MemoryValue;
use clumsy_tensor::{
    BF16,
    Cast,
    Device,
    DynLayout,
    F16,
    Tensor,
    TensorElement,
    TensorError,
};

fn host_bytes<T: MemoryValue>(values: &[T]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}
async fn compare<T: TensorElement>(a: &Tensor, b: &Tensor) {
    let a = a.to_device(&Device::Cpu).await.unwrap();
    let b = b.to_device(&Device::Cpu).await.unwrap();
    assert_eq!(a.dtype(), b.dtype());
    assert_eq!(
        a.layout().dims().collect::<Vec<_>>(),
        b.layout().dims().collect::<Vec<_>>()
    );
    assert_eq!(
        host_bytes(&a.as_slice::<T>().unwrap()),
        host_bytes(&b.as_slice::<T>().unwrap())
    );
}
async fn arithmetic<T: TensorElement + Cast>(device: &Device)
where
    f32: clumsy_compute::CastImpl<T>,
{
    for n in [0, 1, 3, 4, 5, 17, 31, 32, 33, 257, 4099] {
        let av: Vec<T> = (0..n).map(|i| ((i % 13 + 1) as f32).conv()).collect();
        let bv: Vec<T> = (0..n).map(|i| ((i % 4 + 1) as f32).conv()).collect();
        let a = Tensor::from_slice(&av, &[n]).unwrap();
        let b = Tensor::from_slice(&bv, &[n]).unwrap();
        let da = a.to_device(device).await.unwrap();
        let db = b.to_device(device).await.unwrap();
        for (host, gpu) in [
            (a.add(&b).await, da.add(&db).await),
            (a.sub(&b).await, da.sub(&db).await),
            (a.mul(&b).await, da.mul(&db).await),
        ] {
            let gpu = gpu.unwrap();
            assert_eq!(gpu.storage().num_bytes(), n * size_of::<T>());
            compare::<T>(&host.unwrap(), &gpu).await;
        }
        // Division is the Full leaf on every backend, so its bytes match too.
        compare::<T>(&a.div(&b).await.unwrap(), &da.div(&db).await.unwrap()).await;
    }
    // Pitched, non-last-axis unit stride, broadcasts, offsets and vector tails.
    for (dims, sa, sb) in [
        (vec![5, 17], vec![24, 1], vec![0, 1]),
        (vec![17, 5], vec![1, 24], vec![1, 0]),
        (vec![2, 3, 4], vec![40, 1, 7], vec![0, 6, 1]),
        (vec![2, 2, 2, 2, 3], vec![81, 39, 18, 7, 1], vec![0, 0, 0, 0, 1]),
    ] {
        let al = DynLayout::strided(&dims, &sa).unwrap();
        let bl = DynLayout::strided(&dims, &sb).unwrap();
        let av: Vec<T> = (0..al.span_elements() + 3)
            .map(|i| ((i % 13 + 1) as f32).conv())
            .collect();
        let bv: Vec<T> = (0..bl.span_elements() + 2)
            .map(|i| ((i % 4 + 1) as f32).conv())
            .collect();
        let a = Tensor::from_slice(&av, &[av.len()]).unwrap().view(al, 3).unwrap();
        let b = Tensor::from_slice(&bv, &[bv.len()]).unwrap().view(bl, 2).unwrap();
        let da = a.to_device(device).await.unwrap();
        let db = b.to_device(device).await.unwrap();
        for (host, gpu) in [
            (a.add(&b).await, da.add(&db).await),
            (a.sub(&b).await, da.sub(&db).await),
            (a.mul(&b).await, da.mul(&db).await),
        ] {
            compare::<T>(&host.unwrap(), &gpu.unwrap()).await;
        }
        compare::<T>(&a.div(&b).await.unwrap(), &da.div(&db).await.unwrap()).await;
        // Ordered free after enqueue, including the temporary external metadata.
        let expected = a.add(&b).await.unwrap();
        let output = da.add(&db).await.unwrap();
        drop(da);
        drop(db);
        compare::<T>(&expected, &output).await;
    }
    let scalar: T = 2f32.conv();
    let a = Tensor::from_slice_on(&[scalar], &[], device).await.unwrap();
    compare::<T>(
        &Tensor::from_slice(&[scalar], &[])
            .unwrap()
            .add(&Tensor::from_slice(&[scalar], &[]).unwrap())
            .await
            .unwrap(),
        &a.add(&a).await.unwrap(),
    )
    .await;
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn unified_cuda_storage_and_binary_dispatch() {
    let device = Device::cuda(0).unwrap();
    arithmetic::<f32>(&device).await;
    arithmetic::<f64>(&device).await;
    arithmetic::<F16>(&device).await;
    arithmetic::<BF16>(&device).await;
    macro_rules! roundtrip { ($($ty:ty => $values:expr),+ $(,)?) => { $( {
        let values: &[$ty] = &$values;
        let t = Tensor::from_slice_on(values,&[values.len()],&device).await.unwrap();
        assert_eq!(t.storage().num_bytes(), size_of_val(values));
        assert_eq!(t.as_slice::<$ty>().unwrap_err().downcast_ref::<TensorError>(), Some(&TensorError::HostAccess));
        assert_eq!(host_bytes(&t.to_device(&Device::Cpu).await.unwrap().as_slice::<$ty>().unwrap()),host_bytes(values));
    } )+ }; }
    roundtrip!(u8 => [0,255], i8 => [-128,127], u16 => [0,65535], i16 => [i16::MIN,i16::MAX],
        u32 => [0,u32::MAX], i32 => [i32::MIN,i32::MAX], u64 => [0,u64::MAX], i64 => [i64::MIN,i64::MAX],
        f32 => [f32::from_bits(0x7fc12345),-0.0], f64 => [f64::from_bits(0x7ff8123456789abc),-0.0],
        F16 => [F16::from_bits(0x7e01),F16::from_bits(0x8000)], BF16 => [BF16::from_bits(0x7fc1),BF16::from_bits(0x8000)],
        clumsy_tensor::F8E4M3FN => [clumsy_tensor::F8E4M3FN::from_bits(255)],
        clumsy_tensor::F8E5M2 => [clumsy_tensor::F8E5M2::from_bits(255)],
        clumsy_tensor::F8E8M0FNU => [clumsy_tensor::F8E8M0FNU::from_bits(255)],
        clumsy_tensor::F4E2M1FN => [clumsy_tensor::F4E2M1FN::from_bits(1);3]);
    let cpu = Tensor::from_slice(&[1f32, 2., 3.], &[3]).unwrap();
    let gpu = cpu.to_device(&device).await.unwrap();
    assert!(gpu.shares_storage(&gpu.to_device(&device).await.unwrap()));
    assert_eq!(
        cpu.add(&gpu).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(&TensorError::BackendMismatch)
    );
    let other = Device::cuda(0).unwrap();
    assert!(!device.same_device(&other));
    let second = gpu.to_device(&other).await.unwrap();
    compare::<f32>(&cpu, &second).await;
    assert_eq!(
        gpu.add(&second).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(&TensorError::BackendMismatch)
    );
    let ints = Tensor::from_slice_on(&[1u32, 2, 3], &[3], &device).await.unwrap();
    assert!(matches!(
        ints.add(&ints).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedOperation { .. })
    ));
    assert!(matches!(
        gpu.add(&ints).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(TensorError::DType { .. })
    ));
    assert!(format!("{gpu}").contains("Cuda"));
    assert_eq!(
        format!("{}", gpu.to_device(&Device::Cpu).await.unwrap()),
        format!("{cpu}")
    );
    // Output retains execution/module ownership after all user device handles drop.
    let output = gpu.add(&gpu).await.unwrap();
    drop(gpu);
    drop(device);
    drop(ints);
    compare::<f32>(&cpu.add(&cpu).await.unwrap(), &output).await;
    output.device().synchronize().await.unwrap();
    println!(
        "CUDA_STORAGE_PASS float_ops=4x4 flat_tails=true pitched=true scatter=true external_axes=true drops=true dtypes=16"
    );
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn public_allocations_can_bind_external_kernels_and_keep_ordered_lifetimes() {
    use clumsy_kernels::Modules;
    use clumsy_kernels::binary::arguments::BinaryArgs;
    use clumsy_tensor::{
        CudaAllocation,
        CudaDevice,
    };
    let device = CudaDevice::new(0).unwrap();
    let mut modules = Modules::new(device.context().clone()).unwrap();
    let input = CudaAllocation::copy(host_bytes(&[2f32; 17]), &device).unwrap();
    let mut output = CudaAllocation::new(68, &device).unwrap();
    {
        let (source, _read) = input.read();
        let (destination, _write) = output.write();
        assert!(!_write.is_empty());
        let args = BinaryArgs::new(source as *const f32, source as *const f32, destination as *mut f32, 17)
            .with_parameter(clumsy_compute::ops::Add);
        let work = clumsy_compute::raw_tensor::MapWork::scalar(args.len);
        unsafe {
            modules
                .launch(&clumsy_kernels::BINARY, device.stream(), &args.kernel(), &args, &work)
                .unwrap();
        }
    }
    drop(input);
    let host = unsafe { output.download().await.unwrap() };
    assert_eq!(host.num_bytes(), 68);
    assert_eq!(unsafe { host.slice::<f32>() }, &[4f32; 17]);
    let mut empty = CudaAllocation::new(0, &device).unwrap();
    assert_eq!(empty.write().0, 0);
    assert_eq!(empty.num_bytes(), 0);
    device.synchronize().await.unwrap();
}

#[clumsy_compute_macros::test]
#[ignore = "requires CUDA, and ptxas without a bundled image; run explicitly with --ignored"]
async fn custom_cubin_device_uses_borrowed_images_only_during_construction() {
    let ordinary = clumsy_tensor::CudaDevice::new(0).unwrap();
    let (major, minor) = ordinary.gpu().compute_capability;
    let sm = major * 10 + minor;
    let (cubins, source) = clumsy_kernels::catalogue::with_variant(
        &clumsy_kernels::BINARY,
        clumsy_kernels::BackendKey::CUDA,
        |_, variant| {
            let variant = variant.expect("binary has a CUDA implementation");
            (variant.cubins(), variant.ptx())
        },
    );
    // The build bundles an image assembled from the embedded PTX when it knows
    // the SM; otherwise assemble one here.
    let image = match cubins.iter().find(|bundled| bundled.sm == sm) {
        Some(bundled) => bundled.image.to_vec(),
        None => {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let directory = std::env::temp_dir().join(format!("clumsy-cubin-public-{}-{stamp}", std::process::id()));
            std::fs::create_dir(&directory).unwrap();
            let ptx = directory.join("arity.ptx");
            let cubin = directory.join("arity.cubin");
            std::fs::write(&ptx, source.unwrap().trim_end_matches('\0')).unwrap();
            let result = std::process::Command::new(std::env::var_os("PTXAS").unwrap_or_else(|| "ptxas".into()))
                .arg("-O3")
                .arg(format!("-arch=sm_{sm}"))
                .arg(&ptx)
                .arg("-o")
                .arg(&cubin)
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}",
                clumsy_simd::utf8::from_utf8_lossy(&result.stderr)
            );
            let image = std::fs::read(&cubin).unwrap();
            std::fs::remove_dir_all(directory).unwrap();
            image
        }
    };
    // The image was compiled from the exact embedded module/ABI for this SM.
    let descriptor = clumsy_kernels::Image::Raw {
        module: clumsy_kernels::BINARY.name().into(),
        target: clumsy_kernels::Target::Sm(sm),
        bytes: image.into(),
    };
    let device = Device::cuda_with_images(0, vec![descriptor]).unwrap();
    drop(ordinary);
    arithmetic::<f32>(&device).await;
    device.synchronize().await.unwrap();
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device; run explicitly with --ignored"]
async fn lazy_device_loads_families_on_first_use_and_configures_entries() {
    let device = Device::cuda(0).unwrap();
    let clumsy_tensor::DeviceRef::Cuda(cuda) = device.as_ref() else {
        panic!("expected a CUDA owner")
    };
    arithmetic::<f32>(&device).await;
    let add = &clumsy_kernels::binary::exports::clumsy_add_f32_contiguous::TYPED;
    let bytes = (64 << 10).min(cuda.gpu().shared_bytes_per_workgroup_optin / 2);
    let resources = cuda
        .set_max_dynamic_shared_bytes(&clumsy_kernels::BINARY, add, bytes)
        .unwrap();
    assert_eq!(resources.max_dynamic_shared_bytes, bytes);
    assert!(
        cuda.set_max_dynamic_shared_bytes(
            &clumsy_kernels::BINARY,
            add,
            cuda.gpu().shared_bytes_per_workgroup_optin + 1
        )
        .is_err()
    );
    device.synchronize().await.unwrap();
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device; run explicitly with --ignored"]
async fn prepared_extension_uses_tensor_loading_binding_and_device_timing() {
    use clumsy_tensor::{
        Module,
        TensorMut,
        operation::kernel::Kernel,
    };
    let owner = Device::cuda(0).unwrap();
    // An external descriptor, not a catalogue slot; reuse known executable code.
    let module = clumsy_kernels::catalogue::with_variant(
        &clumsy_kernels::BINARY,
        clumsy_kernels::BackendKey::CUDA,
        |_, variant| {
            let variant = variant.expect("binary has a CUDA implementation");
            Module::new("prepared-extension").with_variant(
                clumsy_kernels::Variant::new(clumsy_kernels::BackendKey::CUDA)
                    .with_ptx(variant.ptx().unwrap())
                    .with_symbols(variant.symbols()),
            )
        },
    );
    owner.preload(&module).unwrap();
    let x = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[4], &owner).await.unwrap();
    let y = Tensor::from_slice_on(&[0.5f32, 1., 1.5, 2.], &[4], &owner)
        .await
        .unwrap();
    let mut output = TensorMut::full(f32::NAN, &[4], &owner).await.unwrap();
    let observed = output.to_tensor();
    let layout = clumsy_kernels::binary::prepare(x.layout(), y.layout()).unwrap();
    let work = layout.work::<f32>().unwrap();
    let entry = clumsy_kernels::binary::exports::clumsy_add_f32_contiguous::TYPED;
    let kernel = Kernel::new(&owner, &module, &entry);
    let mut destinations = [&mut output];
    let mut prepared = unsafe {
        kernel
            .prepare_into(&[&x, &y], &mut destinations, &[], &work, |a, b, _| {
                Ok(layout
                    .bind(a[0].dense::<f32>()?, a[1].dense::<f32>()?, b[0].dense::<f32>()?)
                    .with_parameter(clumsy_compute::ops::Add))
            })
            .await
    }
    .unwrap();
    #[cfg(feature = "fastrace")]
    let discovery = clumsy_kernels::profiling::discovery_counters();
    prepared.run().unwrap();
    for repetitions in [3, 3, 5] {
        let timing = prepared.time(repetitions).unwrap();
        assert_eq!(timing.method, "cuda_graph_device_time");
        assert_eq!(timing.repetitions, repetitions);
        assert!(timing.mean_us().is_finite() && timing.mean_us() > 0.);
    }
    #[cfg(feature = "fastrace")]
    assert_eq!(clumsy_kernels::profiling::discovery_counters(), discovery);
    assert!(observed.to_device(&Device::Cpu).await.is_err());
    drop(prepared);
    let actual = observed.to_device(&Device::Cpu).await.unwrap();
    assert_eq!(actual.as_slice::<f32>().unwrap(), [1.5, 3., 4.5, 6.]);
}
