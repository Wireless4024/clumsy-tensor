#![cfg(feature = "ggml")]
//! Native runs require CLUMSY_GGML_CUDA_IMAGE / CLUMSY_GGML_HIP_IMAGE for the
//! enabled backends and CLUMSY_DEVICE_LOCK=wait. Optional matching *_DEVICE
//! variables select native ordinals (default 0). No image catalogue is embedded.
use clumsy_compute::{
    DType,
    F16,
    encoding::{
        QuantizedFormat,
        ggml::{
            Q8_0,
            activation::Q8Block,
        },
    },
    launch::Gpu,
    memory::Global,
    nn::quantized::QuantizedMatmulArgs,
};
use clumsy_kernels_ggml::{
    PackedProduct,
    PackedRecipe,
    ProductArgs,
    clumsy_ggml_mmvq_q8_0_1x1::TYPED,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;
const BLOCKS: usize = 32;
const K: u64 = (BLOCKS * 32) as u64;
const OUTPUT: [f32; 3] = [
    f32::from_bits(0x7fc0_0001),
    f32::from_bits(0x7fc0_0002),
    f32::from_bits(0x7fc0_0003),
];

#[repr(align(16))]
struct Activations([Q8Block; BLOCKS]);
struct Fixture {
    name: &'static str,
    weights: [Q8_0; BLOCKS],
    activations: Activations,
    expected: f32,
}
fn fixtures() -> [Fixture; 2] {
    let codes = core::array::from_fn(|i| {
        let value = (i + 1) as i8;
        if i % 2 == 0 { value } else { -value }
    });
    [
        Fixture {
            name: "dense",
            weights: core::array::from_fn(|b| Q8_0 {
                scale: F16::from_f32((b + 1) as f32 / 32.),
                codes,
            }),
            activations: Activations(
                [Q8Block {
                    d: F16::from_f32(0.25),
                    s: F16::from_f32(-4.),
                    codes,
                }; BLOCKS],
            ),
            // sum(j*j, j=1..32) * sum(b, b=1..32) / 128.
            expected: 47_190.,
        },
        Fixture {
            name: "signed minimum",
            weights: [Q8_0 {
                scale: F16::from_f32(0.5),
                codes: [-128; 32],
            }; BLOCKS],
            activations: Activations(
                [Q8Block {
                    d: F16::from_f32(0.25),
                    s: F16::from_f32(-1024.),
                    codes: [-128; 32],
                }; BLOCKS],
            ),
            // 1024 * (-128) * (-128) * 0.5 * 0.25.
            expected: 2_097_152.,
        },
    ]
}

fn multiply_packet(
    weights: *const u8,
    packed: *mut u8,
    output: *mut f32,
    gpu: Option<&Gpu>,
) -> TestResult<ProductArgs> {
    // MMVQ reads the already prepared vector, not lhs. One batch and one tile
    // column take the worker's direct path, so no axes allocation is read.
    let args = QuantizedMatmulArgs::<f32> {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(weights),
        output: Global::new_mut(output),
        len: 1,
        m: 1,
        n: 1,
        k: K,
        lhs_strides: [K, 1],
        rhs_strides: [1, K],
        axes: Global::new(core::ptr::null()),
        batch_rank: 0,
        rhs_offset: 0,
    };
    let product = PackedProduct::prepare_recipe(
        QuantizedFormat::Q8_0,
        DType::F32,
        &args,
        &[],
        gpu,
        PackedRecipe::Mmvq { columns: 1, rows: 1 },
    )?
    .expect("Q8_0 MMVQ recipe must be available");
    // The normal pack maps an extremum to +/-127 and would erase the -128
    // fixture. Execute only the production multiply with prepared Q8Block bytes.
    let (entry, packet) = product.stages(&args, packed).nth(1).unwrap();
    assert_eq!(entry.name(), TYPED.name());
    assert_eq!(
        (
            packet.extent,
            packet.workgroup_count,
            packet.workgroup_size,
            packet.shared
        ),
        (K, 1, 128, 384)
    );
    Ok(packet)
}

fn check_output(who: &str, fixture: &Fixture, output: &[f32]) -> f32 {
    assert_eq!(output.len(), 3);
    eprintln!(
        "{who}: {} = {} (0x{:08x}), expected {}",
        fixture.name,
        output[1],
        output[1].to_bits(),
        fixture.expected
    );
    assert_eq!(output[0].to_bits(), OUTPUT[0].to_bits(), "{who}: leading guard");
    assert_eq!(output[2].to_bits(), OUTPUT[2].to_bits(), "{who}: trailing guard");
    assert_eq!(
        output[1].to_bits(),
        fixture.expected.to_bits(),
        "{who}: {}",
        fixture.name
    );
    output[1]
}

#[test]
#[cfg_attr(
    any(feature = "cuda", feature = "hip"),
    ignore = "requires explicit GGML images and native devices"
)]
fn q8_0_mmvq_dense_and_signed_min() -> TestResult {
    // 32 blocks * four lanes per block fill all 128 work items across four subgroups.
    // All scales and intermediate sums are exact in F32; no tolerance is needed.
    let mut fixtures = fixtures();
    let mut cpu = [0.; 2];
    for (fixture, expected) in fixtures.iter_mut().zip(&mut cpu) {
        let mut output = OUTPUT;
        let packet = multiply_packet(
            fixture.weights.as_ptr().cast(),
            fixture.activations.0.as_mut_ptr().cast(),
            output.as_mut_ptr().wrapping_add(1),
            None,
        )?;
        // SAFETY: complete initialized blocks, aligned prepared activations,
        // disjoint live output, and the packet/geometry from the production recipe.
        unsafe { TYPED.dispatch(packet) };
        *expected = check_output("CPU", fixture, &output);
    }
    #[cfg(feature = "cuda")]
    native::run::<clumsy_gpu_driver::Cuda>(&fixtures, cpu)?;
    #[cfg(feature = "hip")]
    native::run::<clumsy_gpu_driver::Hip>(&fixtures, cpu)?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
mod native {
    use super::*;
    use clumsy_compute::launch::{
        Backend,
        KernelResources,
        LaunchConfig,
        LaunchContext,
        LaunchDecision,
    };
    use clumsy_gpu_driver::{
        Device,
        GpuBackend,
        Module,
        Stream,
    };
    use std::ffi::{
        CString,
        c_void,
    };

    pub(super) trait Native: GpuBackend + Sized {
        const IMAGE: &'static str;
        const DEVICE: &'static str;
        fn image_gpu(device: &Device<Self>, image: &[u8]) -> TestResult<Gpu>;
        fn resources(device: &Device<Self>, function: Self::RawFunction) -> TestResult<KernelResources>;
        /// The function, packet pointers and stream must remain live through completion.
        unsafe fn launch(
            stream: &Stream<Self>,
            function: Self::RawFunction,
            config: &LaunchConfig,
            params: *mut *mut c_void,
        ) -> TestResult;
    }

    pub(super) fn run<B: Native>(fixtures: &[Fixture; 2], cpu: [f32; 2]) -> TestResult {
        let path = std::env::var(B::IMAGE)?;
        let ordinal = std::env::var(B::DEVICE).map_or(Ok(0usize), |s| s.parse())?;
        let devices = Device::<B>::list()?;
        let info = devices
            .iter()
            .find(|info| info.selector == ordinal)
            .ok_or("requested native device is absent")?;
        eprintln!("{} devices: {devices:?}", B::BACKEND.name());
        let device = Device::<B>::new(ordinal)?;
        let image = std::fs::read(&path)?;
        let gpu = B::image_gpu(&device, &image)?;
        // SAFETY: the test requires an explicitly supplied trusted GGML image
        // for this card; the module owner stays live through all native work.
        let module = unsafe { Module::<B>::load(&device, image)? };
        let function = module.function(&CString::new(TYPED.name())?)?;
        let resources = B::resources(&device, function)?;
        let stream = device.new_stream()?;
        eprintln!(
            "{} device={ordinal} name={} target={:?} image={path} entry={} lanes={:?}",
            B::BACKEND.name(),
            info.name,
            info.target,
            TYPED.name(),
            gpu.lanes()?
        );
        for (fixture, reference) in fixtures.iter().zip(cpu) {
            let weights = stream.clone_htod(&fixture.weights)?;
            let packed = stream.clone_htod(&fixture.activations.0)?;
            let mut output = stream.clone_htod(&OUTPUT)?;
            {
                let (weights_ptr, _weights) = weights.device_ptr(&stream)?;
                let (packed_ptr, _packed) = packed.device_ptr(&stream)?;
                let (output_ptr, _output) = output.device_ptr_mut(&stream)?;
                assert!(packed_ptr.is_multiple_of(16));
                let packet = multiply_packet(
                    weights_ptr as *const u8,
                    packed_ptr as *mut u8,
                    (output_ptr as *mut f32).wrapping_add(1),
                    Some(&gpu),
                )?;
                let LaunchDecision::Run(plan) = TYPED.plan(
                    &packet,
                    &(),
                    &LaunchContext {
                        gpu: &gpu,
                        function: &resources,
                    },
                )?
                else {
                    panic!("nonempty MMVQ must run");
                };
                assert_eq!(
                    (
                        plan.config.workgroup_count,
                        plan.config.workgroup_size,
                        plan.config.dynamic_shared_bytes
                    ),
                    ([1, 1, 1], [128, 1, 1], 384)
                );
                assert!(!plan.config.cooperative);
                eprintln!("{}: {} {:?}", B::BACKEND.name(), fixture.name, plan.config);
                let mut params = clumsy_compute::kernel_params(&packet);
                // SAFETY: checked production geometry and aggregate ABI; all
                // allocation guards, the packet, module and stream remain live.
                unsafe { B::launch(&stream, function, &plan.config, params.as_mut_ptr())? };
                // Match the ordinary HIP enqueue publication used by the runtime.
                // This is a completion marker, not a timing event.
                let _publication = if B::BACKEND == Backend::Hip {
                    Some(stream.record_event()?)
                } else {
                    None
                };
                stream.synchronize()?;
            }
            let actual = check_output(B::BACKEND.name(), fixture, &stream.clone_dtoh(&output)?);
            assert_eq!(
                actual.to_bits(),
                reference.to_bits(),
                "{} shared CPU algorithm",
                fixture.name
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    impl Native for clumsy_gpu_driver::Cuda {
        const IMAGE: &'static str = "CLUMSY_GGML_CUDA_IMAGE";
        const DEVICE: &'static str = "CLUMSY_GGML_CUDA_DEVICE";
        fn image_gpu(device: &Device<Self>, _: &[u8]) -> TestResult<Gpu> {
            Ok(*device.gpu())
        }
        fn resources(device: &Device<Self>, function: Self::RawFunction) -> TestResult<KernelResources> {
            use clumsy_gpu_driver::{
                cuda::check,
                sys::cuda as sys,
            };
            let api = device.api();
            let abi = TYPED.abi();
            let param_info = api
                .param_info()
                .ok_or("this CUDA driver does not export cuFuncGetParamInfo")?;
            for (index, param) in abi.params.iter().enumerate() {
                let (mut offset, mut bytes) = (0, 0);
                // SAFETY: live function in the bound context; writable driver-sized outputs.
                unsafe { check(param_info(function, index, &mut offset, &mut bytes))? };
                assert_eq!((offset, bytes), (param.offset, param.layout.size()));
            }
            let (mut offset, mut bytes) = (0, 0);
            // SAFETY: as above; the index past the parameters only makes the driver return an error.
            let past = unsafe { param_info(function, abi.params.len(), &mut offset, &mut bytes) };
            assert_eq!(past, sys::cudaError_enum_CUDA_ERROR_INVALID_VALUE);
            let get = |attribute| -> TestResult<u32> {
                let mut value = 0;
                unsafe { check(api.cuFuncGetAttribute(&mut value, attribute, function))? };
                Ok(u32::try_from(value)?)
            };
            Ok(KernelResources {
                max_work_items_per_workgroup: get(
                    sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                )?,
                registers_per_work_item: get(sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_NUM_REGS)?,
                static_shared_bytes: get(sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as usize,
                local_bytes: get(sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? as usize,
                max_dynamic_shared_bytes: get(
                    sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                )? as usize,
            })
        }
        unsafe fn launch(
            stream: &Stream<Self>,
            function: Self::RawFunction,
            config: &LaunchConfig,
            params: *mut *mut c_void,
        ) -> TestResult {
            unsafe {
                clumsy_gpu_driver::cuda::check(stream.context().api().cuLaunchKernel(
                    function,
                    config.workgroup_count[0],
                    config.workgroup_count[1],
                    config.workgroup_count[2],
                    config.workgroup_size[0],
                    config.workgroup_size[1],
                    config.workgroup_size[2],
                    config.dynamic_shared_bytes as u32,
                    stream.raw(),
                    params,
                    core::ptr::null_mut(),
                ))?
            };
            Ok(())
        }
    }

    #[cfg(feature = "hip")]
    impl Native for clumsy_gpu_driver::Hip {
        const IMAGE: &'static str = "CLUMSY_GGML_HIP_IMAGE";
        const DEVICE: &'static str = "CLUMSY_GGML_HIP_DEVICE";
        fn image_gpu(device: &Device<Self>, image: &[u8]) -> TestResult<Gpu> {
            use clumsy_kernels_artifact::hsaco;
            let (target, entries) = hsaco::entries(image)?;
            assert_eq!(hsaco::gfx(&target), device.gfx_arch()?);
            let entry = entries
                .iter()
                .find(|entry| entry.name == TYPED.name())
                .expect("production MMVQ entry in HSACO");
            assert_eq!(entry.parameter_bytes, TYPED.parameter_size());
            assert!(entry.parameter_align >= TYPED.parameter_align());
            let wave = hsaco::wavefront_size(image)?;
            assert_eq!(wave, 32, "MMVQ requires a wave32 image");
            Ok(Gpu {
                subgroup_size: wave,
                ..*device.gpu()
            })
        }
        fn resources(device: &Device<Self>, function: Self::RawFunction) -> TestResult<KernelResources> {
            use clumsy_gpu_driver::{
                hip::check,
                sys::hip as sys,
            };
            let api = device.api();
            let get = |attribute| -> TestResult<u32> {
                let mut value = 0;
                // SAFETY: live function in the bound device and a writable output.
                unsafe { check(api.hipFuncGetAttribute(&mut value, attribute, function))? };
                Ok(u32::try_from(value)?)
            };
            Ok(KernelResources {
                max_work_items_per_workgroup: get(sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
                registers_per_work_item: get(sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_NUM_REGS)?,
                static_shared_bytes: get(sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as usize,
                local_bytes: get(sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? as usize,
                max_dynamic_shared_bytes: get(
                    sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                )? as usize,
            })
        }
        unsafe fn launch(
            stream: &Stream<Self>,
            function: Self::RawFunction,
            config: &LaunchConfig,
            params: *mut *mut c_void,
        ) -> TestResult {
            unsafe {
                clumsy_gpu_driver::hip::check(stream.context().api().hipModuleLaunchKernel(
                    function,
                    config.workgroup_count[0],
                    config.workgroup_count[1],
                    config.workgroup_count[2],
                    config.workgroup_size[0],
                    config.workgroup_size[1],
                    config.workgroup_size[2],
                    config.dynamic_shared_bytes as u32,
                    stream.raw(),
                    params,
                    core::ptr::null_mut(),
                ))?
            };
            Ok(())
        }
    }
}
