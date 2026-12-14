#![cfg(feature = "hip")]

use clumsy_compute::ops::Add;
use clumsy_compute::raw_tensor::MapWork;
use clumsy_kernels::{
    BINARY,
    BackendKey,
    Hsaco,
    Module,
    ModuleRuntime,
    Modules,
    Symbol,
    SymbolError,
    Variant,
    binary::{
        arguments::BinaryArgs,
        exports::{
            clumsy_add_f32_contiguous,
            clumsy_add_f32_strided,
        },
    },
    hip::HipContext,
};
use clumsy_kernels_artifact::hsaco;
use std::sync::OnceLock;

struct Fixture {
    gfx: &'static str,
    images: &'static [Hsaco],
    full: &'static [Symbol],
    partial: &'static [Symbol],
}

fn fixture() -> Option<&'static Fixture> {
    static FIXTURE: OnceLock<Option<Fixture>> = OnceLock::new();
    FIXTURE
        .get_or_init(|| {
            let path = std::env::var_os("CLUMSY_CATALOGUE_HIP_IMAGE")?;
            let gfx = std::env::var("CLUMSY_CATALOGUE_HIP_GFX")
                .expect("CLUMSY_CATALOGUE_HIP_GFX must accompany CLUMSY_CATALOGUE_HIP_IMAGE");
            let bytes = std::fs::read(path).expect("read the catalogue HIP fixture");
            let (target, entries) = hsaco::entries(&bytes).expect("parse the catalogue HIP fixture");
            assert_eq!(hsaco::gfx(&target), gfx);
            let full: &'static [Symbol] = entries
                .into_iter()
                .map(|entry| Symbol {
                    name: Box::leak(entry.name.into_boxed_str()),
                    parameter_bytes: entry.parameter_bytes,
                    parameter_align: entry.parameter_align,
                    cuda_params: &[],
                })
                .collect::<Vec<_>>()
                .leak();
            let add = *full
                .iter()
                .find(|entry| entry.name == clumsy_add_f32_contiguous::TYPED.name())
                .expect("fixture must contain contiguous F32 Add");
            assert!(
                full.iter()
                    .any(|entry| entry.name == clumsy_add_f32_strided::TYPED.name()),
                "fixture must also contain strided F32 Add to check manifest omission"
            );
            let gfx: &'static str = Box::leak(gfx.into_boxed_str());
            Some(Fixture {
                gfx,
                images: Box::leak(Box::new([Hsaco {
                    gfx,
                    image: bytes.leak(),
                }])),
                full,
                partial: Box::leak(Box::new([add])),
            })
        })
        .as_ref()
}

#[clumsy_kernels::module(override)]
fn replace_binary_hip() -> Module {
    // Discovery stays valid without a device or fixture. The ignored native test
    // explicitly requires the image; the backend key is stable in either case.
    let variant = match fixture() {
        Some(fixture) => Variant::new(BackendKey::HIP)
            .with_hsaco(fixture.images)
            .with_symbols(fixture.partial),
        None => Variant::new(BackendKey::HIP),
    };
    Module::new("binary").with_variant(variant)
}

#[test]
#[ignore = "requires HIP and CLUMSY_CATALOGUE_HIP_IMAGE/CLUMSY_CATALOGUE_HIP_GFX"]
fn hip_uses_registered_variant_and_direct_namesake_with_its_own_manifest() {
    let fixture = fixture().expect("set CLUMSY_CATALOGUE_HIP_IMAGE and CLUMSY_CATALOGUE_HIP_GFX");
    let context = HipContext::new(0).unwrap();
    assert_eq!(context.gfx_arch().unwrap(), fixture.gfx);
    let stream = context.new_stream().unwrap();
    let direct = Module::new("binary").with_variant(
        Variant::new(BackendKey::HIP)
            .with_hsaco(fixture.images)
            .with_symbols(fixture.full),
    );
    let mut eager = Modules::new(context.clone()).unwrap();
    let mut lazy = Modules::lazy(context).unwrap();
    let add = &clumsy_add_f32_contiguous::TYPED;
    let omitted = &clumsy_add_f32_strided::TYPED;
    let lhs = stream.clone_htod(&[1.0_f32, 2.0, -3.0, 0.5, 9.0]).unwrap();
    let rhs = stream.clone_htod(&[4.0_f32, -2.0, 7.0, 1.5, -6.0]).unwrap();
    for modules in [&mut eager, &mut lazy] {
        // The code contains this entry, but the selected variant does not expose
        // it. Its omission must not consult the builtin or a direct namesake.
        let error = modules.resources(&BINARY, omitted).unwrap_err();
        assert!(
            matches!(error.downcast_ref::<SymbolError>(), Some(SymbolError::Missing { name, .. }) if *name == omitted.name()),
            "{error:#}"
        );
        modules.resources(&direct, omitted).unwrap();
        for module in [&BINARY, &direct] {
            let mut output = stream.clone_htod(&[0.0_f32; 5]).unwrap();
            let (lhs_address, lhs_guard) = lhs.device_ptr(&stream).unwrap();
            let (rhs_address, rhs_guard) = rhs.device_ptr(&stream).unwrap();
            let (output_address, output_guard) = output.device_ptr_mut(&stream).unwrap();
            let args = BinaryArgs::<f32>::new(
                lhs_address as *const f32,
                rhs_address as *const f32,
                output_address as *mut f32,
                5,
            )
            .with_parameter(Add);
            let work = MapWork::scalar(5);
            let mut runtime = ModuleRuntime::hip(module, modules, &stream);
            // The initialized inputs, disjoint output and their guards remain
            // live through enqueue; readback waits for completion.
            unsafe { runtime.launch(add, &args, &work) }.unwrap();
            drop((lhs_guard, rhs_guard, output_guard));
            assert_eq!(stream.clone_dtoh(&output).unwrap(), [5.0, 0.0, 4.0, 2.0, 3.0]);
        }
        assert!(matches!(
            modules
                .resources(&BINARY, omitted)
                .unwrap_err()
                .downcast_ref::<SymbolError>(),
            Some(SymbolError::Missing { .. })
        ));
    }
}
