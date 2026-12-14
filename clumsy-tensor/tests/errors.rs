use clumsy_tensor::{
    LayoutError,
    Tensor,
    TensorError,
};
use std::backtrace::BacktraceStatus;

#[clumsy_compute_macros::test]
async fn error_context_preserves_structured_causes() {
    let a = Tensor::from_vec(vec![1f32; 6], &[2, 3]).unwrap();
    let b = Tensor::from_vec(vec![1f32; 4], &[4]).unwrap();
    let error = a.sub(&b).await.unwrap_err().context("inference step");
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::Broadcast {
            axis: 1,
            lhs: 3,
            rhs: 4
        })
    ));
    let report = format!("{error:#}");
    assert!(report.contains("inference step: sub: cannot broadcast axis 1: 3 against 4"));
    let error = a.permute(&[0, 0]).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::Layout(LayoutError::InvalidPermutation))
    ));
    assert_eq!(
        error.root_cause().downcast_ref::<LayoutError>(),
        Some(&LayoutError::InvalidPermutation)
    );
    let error = Tensor::from_vec(vec![1u8], &[2]).unwrap_err();
    assert_eq!(
        error.downcast::<TensorError>().unwrap(),
        TensorError::ElementCount { expected: 2, actual: 1 }
    );
}

#[test]
fn derived_error_preserves_display_conversion_and_source_chain() {
    use clumsy_tensor::DType;
    use std::error::Error as _;
    let layout = TensorError::from(LayoutError::InvalidPermutation);
    assert_eq!(layout.to_string(), LayoutError::InvalidPermutation.to_string());
    // error("{0}") with #[from] retains LayoutError itself as the source.
    // A transparent variant would instead forward LayoutError::source().
    assert_eq!(
        layout.source().unwrap().downcast_ref::<LayoutError>(),
        Some(&LayoutError::InvalidPermutation)
    );
    for (error, message) in [
        (
            TensorError::ElementCount { expected: 2, actual: 1 },
            "shape requires 2 elements, storage contains 1",
        ),
        (
            TensorError::StorageBounds,
            "view addresses outside its backing allocation",
        ),
        (
            TensorError::NonContiguous,
            "typed slice access requires a contiguous view",
        ),
        (
            TensorError::BackendMismatch,
            "binary inputs must share the same execution device; transfer explicitly",
        ),
        (
            TensorError::HostAccess,
            "typed host access requires CPU storage; transfer to Device::Cpu first",
        ),
        (
            TensorError::AllocationLayout {
                bytes: 12,
                alignment: 3,
            },
            "invalid allocation layout: 12 bytes aligned to 3",
        ),
        (
            TensorError::DType {
                expected: DType::F32,
                actual: DType::U8,
            },
            "requested F32, storage contains U8",
        ),
        (
            TensorError::Broadcast {
                axis: 1,
                lhs: 3,
                rhs: 4,
            },
            "cannot broadcast axis 1: 3 against 4",
        ),
        (
            TensorError::UnsupportedOperation {
                operation: "bitand",
                dtype: DType::F32,
            },
            "bitand is not implemented for F32",
        ),
        (
            TensorError::StorageBorrow,
            "storage is already borrowed; release the active slice before writing",
        ),
        (
            TensorError::AliasedMutation,
            "overlapping update layouts require an explicit independent copy",
        ),
        (TensorError::ShapeMismatch, "tensor shapes must match"),
        (
            TensorError::UnsupportedBackend { operation: "fill" },
            "fill is not implemented on this backend",
        ),
        (
            TensorError::BackwardNotSupported { operation: "custom" },
            "backward is not implemented for custom; detach explicitly for forward-only use",
        ),
        (TensorError::NoGradient, "backward requires a tracked value"),
    ] {
        assert_eq!(error.to_string(), message);
        assert!(error.source().is_none());
    }
}

#[inline(never)]
async fn failing_add() -> clumsy_tensor::Result<Tensor> {
    let a = Tensor::from_vec(vec![1f32; 2], &[2])?;
    let b = Tensor::from_vec(vec![1u32; 2], &[2])?;
    a.add(&b).await
}

#[clumsy_compute_macros::test]
async fn backtrace_child() {
    let Ok(mode) = std::env::var("CLUMSY_BACKTRACE_CHILD") else {
        return;
    };
    let error = failing_add().await.unwrap_err();
    assert!(error.is::<TensorError>());
    if mode == "1" {
        assert_eq!(error.backtrace().status(), BacktraceStatus::Captured);
        let trace = format!("{error:?}");
        assert!(trace.contains("failing_add"), "missing source caller: {trace}");
        println!("CAPTURED_AT_FAILING_ADD\n{trace}");
    } else {
        assert_eq!(error.backtrace().status(), BacktraceStatus::Disabled);
    }
}

#[test]
fn backtrace_configuration_is_verified_in_fresh_processes() {
    // Backtrace enablement is cached. Do not mutate the environment of parallel
    // tests (unsafe in edition 2024); launch separate processes instead.
    for mode in ["0", "1"] {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "backtrace_child", "--nocapture"])
            .env("CLUMSY_BACKTRACE_CHILD", mode)
            .env("RUST_LIB_BACKTRACE", mode)
            .env_remove("RUST_BACKTRACE")
            .output()
            .unwrap();
        assert!(
            child.status.success(),
            "{}\n{}",
            clumsy_simd::utf8::from_utf8_lossy(&child.stdout),
            clumsy_simd::utf8::from_utf8_lossy(&child.stderr)
        );
        if mode == "1" {
            assert!(clumsy_simd::utf8::from_utf8_lossy(&child.stdout).contains("CAPTURED_AT_FAILING_ADD"));
        }
    }
}
