use clumsy_kernels::{
    BackendKey,
    Module,
    Variant,
    catalogue::{
        with_catalogue,
        with_module,
        with_variant,
    },
};

// Don't register a second default for the real WGPU variant in shader builds.
const MOCK: BackendKey = BackendKey::new("mock");

#[derive(Debug, PartialEq, Eq)]
struct Shader {
    code: u32,
    entries: &'static [&'static str],
}

#[clumsy_kernels::module(default)]
fn mock_nn() -> Module {
    Module::new("nn").with_variant(Variant::new(MOCK).with_artifact(Shader {
        code: 1,
        entries: &["matmul", "norm"],
    }))
}

#[clumsy_kernels::module(override)]
fn replace_mock_nn() -> Module {
    Module::new("nn").with_variant(Variant::new(MOCK).with_artifact(Shader {
        code: 42,
        entries: &["matmul"],
    }))
}

#[clumsy_kernels::module(default)]
fn earlier_logical_name() -> Module {
    Module::new("aaa_fixture").with_variant(Variant::new(MOCK).with_artifact(Shader { code: 7, entries: &[] }))
}

#[test]
fn downstream_override_is_scoped_to_one_backend() {
    let id = with_module("nn", |id, module| {
        with_variant(module, MOCK, |resolved, variant| {
            assert_eq!(resolved, Some(id));
            assert_eq!(
                variant.unwrap().get_artifact::<Shader>(),
                Some(&Shader {
                    code: 42,
                    entries: &["matmul"]
                })
            );
        });
        for (backend, enabled) in [
            (BackendKey::CUDA, cfg!(feature = "cuda")),
            (BackendKey::HIP, cfg!(feature = "hip") && cfg!(clumsy_hip_embedded)),
        ] {
            with_variant(module, backend, |resolved, variant| {
                assert_eq!(resolved, Some(id));
                if cfg!(feature = "built-in") || !enabled {
                    assert_eq!(variant.is_some(), enabled);
                }
                if let Some(variant) = variant {
                    assert!(variant.get_artifact::<Shader>().is_none());
                    if let Some(archive) = variant.archive() {
                        assert!(!archive.is_empty());
                    } else if backend == BackendKey::CUDA {
                        assert!(variant.ptx().is_some());
                    } else {
                        assert!(!variant.hsaco().is_empty());
                    }
                } else if backend == BackendKey::HIP {
                    assert!(!cfg!(feature = "built-in") || !enabled);
                }
            });
        }
        id
    })
    .unwrap();
    id.with(|module| assert_eq!(module.name(), "nn"));
    with_catalogue(|catalogue| {
        assert!(
            catalogue
                .modules()
                .windows(2)
                .all(|pair| pair[0].name() < pair[1].name())
        );
        for family in clumsy_kernels::MODULES {
            let id = catalogue.module_id(family.name()).expect("builtin logical name");
            assert_eq!(catalogue.module(id).name(), family.name());
        }
    });
}

#[test]
fn direct_namesake_is_independent_of_the_registered_override() {
    let direct = Module::new("nn").with_variant(Variant::new(MOCK).with_artifact(Shader {
        code: 99,
        entries: &["norm"],
    }));
    with_variant(&direct, MOCK, |id, variant| {
        assert_eq!(id, None);
        assert_eq!(
            variant.unwrap().get_artifact::<Shader>(),
            Some(&Shader {
                code: 99,
                entries: &["norm"]
            })
        );
    });
}

#[cfg(feature = "cuda")]
const CUDA_REPLACEMENT: &str = concat!(
    ".version 7.0\n.target sm_75\n.address_size 64\n",
    ".visible .entry replacement(.param .align 8 .b8 args[8]) {\n",
    "  .reg .b64 %rd; ld.param.u64 %rd, [args]; st.global.u32 [%rd], 42; ret; }\n\0"
);

#[cfg(feature = "cuda")]
#[clumsy_kernels::module(override)]
fn replace_cuda_binary() -> Module {
    Module::new("binary").with_variant(Variant::new(BackendKey::CUDA).with_ptx(CUDA_REPLACEMENT))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA; select cuda,kernel-add,dtype-f32"]
fn cuda_uses_registered_variant_and_direct_namesake_in_eager_and_lazy_owners() {
    use clumsy_compute::{
        Kernel,
        TypedKernel,
        launch::{
            LaunchConfig,
            LaunchContext,
            LaunchDecision,
            LaunchPlan,
            PlanResult,
        },
    };
    use clumsy_kernels::{
        BINARY,
        ModuleRuntime,
        Modules,
        SymbolError,
        cuda::CudaContext,
    };

    unsafe extern "C" fn host() {}
    fn one_thread(_: &u64, _: &(), _: &LaunchContext<'_>) -> PlanResult {
        Ok(LaunchDecision::Run(LaunchPlan {
            work_items: 1,
            config: LaunchConfig {
                workgroup_count: [1, 1, 1],
                workgroup_size: [1, 1, 1],
                dynamic_shared_bytes: 0,
                cooperative: false,
            },
        }))
    }
    // Both PTX fixtures take one by-value eight-byte pointer parameter.
    let kernel: TypedKernel<u64> = unsafe { TypedKernel::from_raw(Kernel::new("replacement", host), Some(one_thread)) };
    let direct = Module::new("binary").with_variant(Variant::new(BackendKey::CUDA).with_ptx(concat!(
        ".version 7.0\n.target sm_75\n.address_size 64\n",
        ".visible .entry replacement(.param .align 8 .b8 args[8]) {\n",
        "  .reg .b64 %rd; ld.param.u64 %rd, [args]; st.global.u32 [%rd], 99; ret; }\n\0"
    )));
    let context = CudaContext::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    let mut eager = Modules::new(context.clone()).unwrap();
    let mut lazy = Modules::lazy(context).unwrap();
    assert!(eager.source(&BINARY).is_some());
    assert!(lazy.source(&BINARY).is_none());
    for modules in [&mut eager, &mut lazy] {
        let add = &clumsy_kernels::binary::exports::clumsy_add_f32_contiguous::TYPED;
        let error = modules.resources(&BINARY, add).unwrap_err();
        assert!(
            matches!(error.downcast_ref::<SymbolError>(), Some(SymbolError::Missing { .. })),
            "{error:#}"
        );
        assert!(modules.source(&direct).is_none());
        for (module, expected) in [(&BINARY, 42_u32), (&direct, 99)] {
            let mut output = stream.clone_htod(&[0_u32]).unwrap();
            let (address, guard) = output.device_ptr_mut(&stream).unwrap();
            let mut runtime = ModuleRuntime::cuda(module, modules, &stream);
            // The live buffer and its write guard cover submission; readback waits.
            unsafe { runtime.launch(&kernel, &address, &()) }.unwrap();
            drop(guard);
            assert_eq!(stream.clone_dtoh(&output).unwrap(), [expected]);
        }
        with_module("binary", |_, resolved| {
            assert_eq!(modules.source(resolved), modules.source(&BINARY))
        })
        .unwrap();
    }
}
