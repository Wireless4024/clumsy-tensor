//! A separately linked provider exercises Tensor through its public interfaces.
//! No concrete device, buffer, module or dispatch implementation is visible here.
#![cfg(feature = "dynamic")]

use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation::from_slice_aligned;
use clumsy_tensor::operation::{
    creation,
    shape,
};
extern crate clumsy_backend_example as _;

use clumsy_backend_example::diagnostics::counts;
use clumsy_compute::{
    launch::LaunchError,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
};
use clumsy_kernels::backend::UnsupportedOperation;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::sorting;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Module,
    Result,
    Sort,
    StorageFormat,
    Tensor,
    TensorError,
    TensorMut,
    ValueSpec,
    operation::kernel::{
        Input,
        Kernel,
        Output,
        Scratch,
    },
    operation::normalization::{
        layer_norm,
        rms_norm,
    },
    transfer::auto_transfer_scope,
};
use std::{
    cell::Cell,
    future::Future,
    task::{
        Context,
        Poll,
        Waker,
    },
};

fn device() -> Result<Device> {
    "example-dynamic".parse()
}

#[clumsy_compute_macros::test]
async fn provider_without_cleanup_support_rejects_blocking_and_retained_completion() -> Result<()> {
    let owner = device()?;
    assert!(!owner.supports_blocking_drain());
    assert!(owner.drain().is_err());
    assert!(!owner.supports_retained_completion());
    assert!(owner.retain_until_complete(()).await.is_err());
    owner.synchronize().await
}

async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}

#[clumsy_compute_macros::test]
async fn indexing_retries_reads_and_updates_on_cpu() -> Result<()> {
    let owner: Device = "example-matmul".parse()?;
    let base = Tensor::from_slice_on(&[3f32, 7.], &[2], &owner).await?;
    let ids = Tensor::from_slice_on(&[1u32], &[1], &owner).await?;
    let _permit = auto_transfer_scope(true);
    let selected = base.index_select(&ids, 0).await?;
    assert!(selected.device().same_device(&owner.as_ref()));
    assert_eq!(values(&selected).await?, [7.]);
    let updated = base.index_add(&ids, &selected, 0).await?;
    assert!(updated.device().same_device(&owner.as_ref()));
    assert_eq!(values(&updated).await?, [3., 14.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn async_uploads_hold_all_grants_and_recover_after_cancellation() -> Result<()> {
    use clumsy_tensor::{
        Upload,
        upload_many,
    };
    let owner = device()?;
    let mut first = TensorMut::from_slice_on(&[1f32, 2., 3.], &[3], &owner).await?;
    let mut second = TensorMut::from_slice_on(&[4f32, 5.], &[2], &owner).await?;
    let aliases = [first.to_tensor(), second.to_tensor()];
    {
        let mut uploads = [
            Upload::new(&mut first, &[9f32, 8., 7.])?,
            Upload::new(&mut second, &[6f32, 5.])?,
        ];
        let mut pending = Box::pin(upload_many(&mut uploads));
        assert!(
            pending
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        for alias in &aliases {
            let error = alias.to_device(&Device::Cpu).await.unwrap_err();
            assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
        }
        drop(pending);
    }
    // This provider suspends before its copy. Native post-submission cancellation
    // has a separate fixture; this check establishes provider grant recovery.
    assert_eq!(values(&aliases[0]).await?, [1., 2., 3.]);
    assert_eq!(values(&aliases[1]).await?, [4., 5.]);
    upload_many(&mut [
        Upload::new(&mut first, &[9f32, 8., 7.])?,
        Upload::new(&mut second, &[6f32, 5.])?,
    ])
    .await?;
    assert_eq!(values(&aliases[0]).await?, [9., 8., 7.]);
    assert_eq!(values(&aliases[1]).await?, [6., 5.]);
    futures_util::future::try_join(first.set_slice(&[11f32; 3]), second.set_slice(&[12f32; 2])).await?;
    assert_eq!(values(&aliases[0]).await?, [11.; 3]);
    assert_eq!(values(&aliases[1]).await?, [12.; 2]);
    Ok(())
}

#[test]
fn builtin_selection_skips_dynamic_discovery_and_opaque_init_keeps_owners_distinct() -> Result<()> {
    assert_eq!(counts().factories, 0);
    assert!("cpu".parse::<Device>()?.same_device(&Device::Cpu));
    assert!("cuda(invalid)".parse::<Device>().is_err());
    assert_eq!(counts().factories, 0, "builtin parsing must not enumerate providers");
    let opaque = "adapter=0, opaque=(keep spaces), utf8=\u{2713}\n";
    let owner: Device = format!("example-dynamic({opaque})").parse()?;
    assert!(counts().factories >= 2);
    let discovered = counts().factories;
    let second = device()?;
    assert_eq!(counts().factories, discovered, "registry is frozen once per thread");
    assert!(owner.same_device(&owner.clone()));
    assert!(!owner.same_device(&second));
    assert!(owner.selector().is_err());
    assert!(owner.memory_info()?.is_none());
    assert_eq!(owner.memory_domain(), owner.clone().memory_domain());
    assert_ne!(owner.memory_domain(), second.memory_domain());
    let mut demand = clumsy_tensor::memory::MemoryRequirements::default();
    demand.add(&owner, 16)?;
    demand.add(&second, 32)?;
    let report = demand.preflight()?;
    assert_eq!(report.devices.len(), 2);
    assert!(!report.verified_fit());
    assert!(report.devices.iter().all(|d| d.shortfall_bytes.is_none()));
    let error = demand
        .preflight_with::<clumsy_tensor::memory::Capacity>(|_| anyhow::bail!("query failed"))
        .unwrap_err();
    assert!(!error.is::<clumsy_tensor::memory::MemoryShortfall>());
    assert!(!error.is::<clumsy_tensor::memory::AllocationPressure>());
    assert_eq!(error.to_string(), "query failed");
    assert!(format!("example-dynamic({})", opaque.trim()).parse::<Device>().is_err());
    assert!("example-dynamic(adapter=99)".parse::<Device>().is_err());
    assert!("not-a-linked-backend()".parse::<Device>().is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn fp8_import_keeps_validated_scales_until_copy_or_cancellation() -> Result<()> {
    let owner = device()?;
    let codes = Tensor::from_slice_on(&[clumsy_tensor::F8E4M3FN::from_bits(1)], &[1, 1], &owner).await?;
    let mut scales = TensorMut::from_slice_on(&[1f32], &[1, 1], &owner).await?;
    let alias = scales.to_tensor();
    let before = counts();
    let mut pending = Box::pin(clumsy_tensor::quantized::with_fp8_block_scales(&codes, &alias));
    // This provider suspends on allocation after scale readback, before the
    // validated values have been copied to the private output.
    for _ in 0..4 {
        assert!(
            pending
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        if counts().allocations > before.allocations {
            break;
        }
    }
    assert_eq!(counts().reads, before.reads + 1);
    assert_eq!(counts().allocations, before.allocations + 1);
    let error = scales.set_slice(&[0f32]).await.unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
    drop(pending);
    scales.set_slice(&[0f32]).await?;
    assert!(
        clumsy_tensor::quantized::with_fp8_block_scales(&codes, &alias)
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn refused_encoders_do_not_pack_fit_or_allocate() -> Result<()> {
    use clumsy_compute::encoding::ScaledF8E4M3FN;
    use clumsy_tensor::Fp8Scale;
    let owner = device()?;
    let source = Tensor::from_slice_on(&[1f32; 64], &[32, 2], &owner)
        .await?
        .permute(&[1, 0])?;
    for permission in [false, true] {
        let _scope = auto_transfer_scope(permission);
        let before = counts();
        for error in [
            clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&source, Fp8Scale::AbsMax)
                .await
                .unwrap_err(),
            clumsy_tensor::quantized::quantize_fp8_blockwise(&source)
                .await
                .unwrap_err(),
            #[cfg(feature = "ggml")]
            clumsy_tensor::quantized::quantize::<clumsy_compute::encoding::Q8_0>(&source)
                .await
                .unwrap_err(),
        ] {
            assert!(error.is::<UnsupportedOperation>(), "{error:#}");
        }
        assert_eq!(counts(), before);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn transfers_preserve_views_byte_regions_encoded_storage_and_empty_values() -> Result<()> {
    let owner = device()?;
    let host = Tensor::from_slice(&[99f32, 1., 4., 2., 5., 3., 6., 88.], &[8])?;
    let view = host.view(DynLayout::strided(&[2, 3], &[1, 2])?, 1)?;
    let moved = view.to_device(&owner).await?;
    assert_eq!(moved.layout(), view.layout());
    assert_eq!(moved.start_offset(), 1);
    assert!(moved.to_device(&owner).await?.shares_storage(&moved));
    let back = moved.to_device(&Device::Cpu).await?;
    assert_eq!(back.layout(), view.layout());
    assert_eq!(back.start_offset(), 1);
    assert_eq!(back.storage().num_bytes(), host.storage().num_bytes());
    assert_eq!(to_le_bytes(&back).await?, to_le_bytes(&view).await?);

    let bytes = Tensor::from_slice_on(&[9u8, 1, 2, 3, 4, 8], &[6], &owner).await?;
    // SAFETY: any U8 byte is valid; the checked interior range is initialized.
    let region = unsafe { bytes.storage_region(1..5, StorageFormat::Dense(DType::U8), &[4])? };
    drop(bytes);
    assert_eq!(region.storage().num_bytes(), 4);
    assert_eq!(region.to_device(&Device::Cpu).await?.as_slice::<u8>()?, [1, 2, 3, 4]);

    let encoded = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 64], &[2, 32])?,
        0.5,
    )
    .await?
    .with_dequant_dtype(DType::BF16)?;
    let encoded_view = encoded.permute(&[1, 0])?;
    let encoded_copy = encoded_view.to_device(&owner).await?.to_device(&Device::Cpu).await?;
    assert_eq!(encoded_copy.format(), encoded_view.format());
    assert_eq!(encoded_copy.dtype(), DType::BF16);
    assert_eq!(encoded_copy.layout(), encoded_view.layout());
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&encoded_copy.permute(&[1, 0])?).await?,
        clumsy_tensor::quantized::encoded_bytes(&encoded).await?
    );
    let empty = Tensor::from_slice_on::<f32>(&[], &[0, 3], &owner).await?;
    assert!(empty.to_device(&Device::Cpu).await?.is_empty());
    owner.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn transfers_request_alignment_for_reinterpreted_byte_storage() -> Result<()> {
    let owner = device()?;
    let second = device()?;
    let bytes: Vec<u8> = [1f32, 2., 3., 4.].into_iter().flat_map(f32::to_ne_bytes).collect();
    let host = from_slice_aligned(&bytes, &[bytes.len()], 64)?;
    for (dtype, alignment, len) in [(DType::F32, 4, 3), (DType::U64, 8, 1)] {
        let view = host.reinterpret(dtype)?.view(DynLayout::contiguous(&[len])?, 1)?;
        let expected = to_le_bytes(&view).await?;
        let moved = view.to_device(&owner).await?;
        assert_eq!(moved.storage().format(), StorageFormat::Dense(DType::U8));
        assert_eq!(moved.storage().alignment(), alignment);
        assert_eq!(moved.layout(), view.layout());
        assert_eq!(moved.start_offset(), view.start_offset());
        assert_eq!(to_le_bytes(&moved).await?, expected);
        let copied = moved.to_device(&second).await?;
        assert_eq!(copied.storage().format(), StorageFormat::Dense(DType::U8));
        assert_eq!(copied.storage().alignment(), alignment);
        assert_eq!(to_le_bytes(&copied).await?, expected);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn encoded_matmul_admission_does_not_require_native_kernel_exports() -> Result<()> {
    let owner = device()?;
    let lhs = Tensor::from_slice_on(&[1f32; 32], &[1, 32], &owner).await?;
    let rhs = clumsy_tensor::quantized::from_encoded::<clumsy_compute::encoding::Q8_0>(&[0; 34], &Device::Cpu)
        .await?
        .reshape(&[32, 1])?;
    // Without leave to move values the device's refusal stands, before any
    // transfer or allocation, and names the switch that lets the CPU take it.
    let resident = rhs.to_device(&owner).await?;
    let mut expected = counts();
    let error = lhs.matmul(&resident, None).await.unwrap_err();
    assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
    // The switch is named where the CPU of this build could take the product.
    assert_eq!(
        format!("{error:#}").contains("set_auto_transfer(true)"),
        cfg!(feature = "ggml"),
        "{error:#}"
    );
    expected.encoded_matmul_admissions += 1;
    assert_eq!(
        counts(),
        expected,
        "provider admission precedes transfer and allocation"
    );
    // With it, the CPU computes what the device declines and the result
    // lands on the device: an F32 activation, and a BF16 one against this
    // weight, which reconstructs as F32. The CPU multiplies a Q8_0 weight
    // where the GGML decoders are built.
    #[cfg(feature = "ggml")]
    {
        let _permit = auto_transfer_scope(true);
        let half = Tensor::from_slice_on(&[clumsy_compute::BF16::from_f32(1.); 32], &[1, 32], &owner).await?;
        for activation in [&lhs, &half] {
            let host = activation.to_device(&Device::Cpu).await?;
            let wanted = host.matmul(&rhs, None).await?;
            let product = activation.matmul(&rhs, None).await?;
            assert!(product.device().same_device(&owner.as_ref()));
            assert_eq!(product.dtype(), activation.dtype());
            assert_eq!(
                to_le_bytes(&product.to_device(&Device::Cpu).await?).await?,
                to_le_bytes(&wanted).await?
            );
        }
    }
    // Without the GGML decoders the CPU could not take it either: the refusal
    // stands under the permission too, and nothing moves.
    #[cfg(not(feature = "ggml"))]
    {
        let _permit = auto_transfer_scope(true);
        let mut expected = counts();
        let error = lhs.matmul(&rhs, None).await.unwrap_err();
        assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
        expected.encoded_matmul_admissions += 1;
        assert_eq!(counts(), expected, "a refusal the CPU shares moves nothing");
    }
    // Captured forwards require inputs on their selected owner beforehand,
    // and keep the refusal under the permission as well.
    let rhs = rhs.to_device(&owner).await?;
    let _permit = auto_transfer_scope(true);
    let mut expected = counts();
    let capture = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("activation", &lhs)?;
        clumsy_tensor::capture::state("weight", &rhs)?;
        let error = lhs.matmul(&rhs, None).await.unwrap_err();
        assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
        // Catching the operation error must not publish a partial capture.
        Ok(lhs.clone())
    })
    .await;
    assert!(capture.unwrap_err().to_string().contains("capture invalid"));
    expected.encoded_matmul_admissions += 1;
    assert_eq!(
        counts(),
        expected,
        "captured unsupported matmul must not prepare or allocate"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=cuda or hip and its native device"]
async fn native_dynamic_transfer_interop_preserves_views_and_results() -> Result<()> {
    let native = Device::from_env()?;
    assert!(
        match &native {
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => true,
            #[cfg(feature = "hip")]
            Device::Hip(_) => true,
            _ => false,
        },
        "select a CUDA or HIP owner with CLUMSY_DEVICE"
    );
    let dynamic = device()?;
    let host = Tensor::from_slice(&[99f32, 1., 4., 2., 5., 3., 6., 88.], &[8])?;
    let view = host.view(DynLayout::strided(&[2, 3], &[1, 2])?, 1)?;
    let expected = to_le_bytes(&view).await?;
    let uploaded = view.to_device(&native).await?;
    let moved = uploaded.to_device(&dynamic).await?;
    assert!(moved.device().same_device(&dynamic.as_ref()));
    assert_eq!(moved.layout(), view.layout());
    assert_eq!(moved.start_offset(), view.start_offset());
    assert_eq!(moved.storage().num_bytes(), host.storage().num_bytes());
    let returned = moved.to_device(&native).await?;
    assert!(returned.device().same_device(&native.as_ref()));
    let readback = returned.to_device(&Device::Cpu).await?;
    assert_eq!(readback.layout(), view.layout());
    assert_eq!(readback.start_offset(), view.start_offset());
    assert_eq!(to_le_bytes(&readback).await?, expected);

    let bytes: Vec<u8> = [99f32, 1., 2., 3.].into_iter().flat_map(f32::to_ne_bytes).collect();
    let byte_view = from_slice_aligned(&bytes, &[bytes.len()], 64)?
        .reinterpret(DType::F32)?
        .view(DynLayout::contiguous(&[3])?, 1)?;
    let native_view = byte_view.to_device(&native).await?;
    let dynamic_view = native_view.to_device(&dynamic).await?;
    assert_eq!(dynamic_view.storage().format(), StorageFormat::Dense(DType::U8));
    assert_eq!(dynamic_view.storage().alignment(), 4);
    assert_eq!(dynamic_view.start_offset(), 1);
    assert_eq!(values(&dynamic_view).await?, [1., 2., 3.]);

    let right = Tensor::from_slice_on(&[10f32, 20., 30.], &[3], &dynamic).await?;
    let sum = moved.add(&right).await?;
    let native_sum = sum.to_device(&native).await?;
    assert!(native_sum.device().same_device(&native.as_ref()));
    assert_eq!(values(&native_sum).await?, [11., 22., 33., 14., 25., 36.]);
    native.synchronize().await?;
    dynamic.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn readback_cancellation_holds_then_releases_the_source_storage_guard() -> Result<()> {
    let owner = device()?;
    let mut source = TensorMut::from_slice_on(&[1f32, 2., 3.], &[3], &owner).await?;
    let alias = source.to_tensor();
    let before = counts().reads;
    let mut pending = Box::pin(alias.to_device(&Device::Cpu));
    for _ in 0..4 {
        assert!(matches!(
            pending.as_mut().poll(&mut Context::from_waker(Waker::noop())),
            Poll::Pending
        ));
        if counts().reads > before {
            break;
        }
    }
    assert_eq!(counts().reads, before + 1, "must reach the provider's pending copy");
    let error = source.set_slice(&[7f32; 3]).await.unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
    drop(pending);
    assert_eq!(values(&source).await?, [1., 2., 3.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn semantic_add_and_matmul_use_strides_offsets_and_selected_owner() -> Result<()> {
    let owner = device()?;
    let source = Tensor::from_slice_on(&[99f32, 1., 4., 2., 5., 3., 6., 88.], &[8], &owner).await?;
    let left = source.view(DynLayout::strided(&[2, 3], &[1, 2])?, 1)?;
    let right = Tensor::from_slice_on(&[10f32, 20., 30.], &[3], &owner).await?;
    let output = left.add(&right).await?;
    assert!(output.device().same_device(&owner.as_ref()));
    assert_eq!(values(&output).await?, [11., 22., 33., 14., 25., 36.]);
    let matrix = Tensor::from_slice(
        &[1f32, 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15.],
        &[3, 5],
    )?;
    assert_eq!(
        left.matmul(&matrix, None)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::BackendMismatch)
    );
    let _permit = auto_transfer_scope(true);
    #[cfg(feature = "fastrace")]
    let before_tuning = clumsy_kernels::profiling::discovery_counters();
    let output = clumsy_tensor::without_tuning(|| left.matmul(&matrix, None)).await?;
    #[cfg(feature = "fastrace")]
    {
        let after = clumsy_kernels::profiling::discovery_counters();
        let tuning = |c: clumsy_kernels::profiling::DiscoveryCounters| {
            [
                c.tuning_module_lookups,
                c.tuning_family_lookups,
                c.tuning_keys,
                c.tuning_candidates,
                c.tuning_fingerprints,
                c.tuning_disk_setups,
                c.tuning_disk_reads,
                c.tuning_disk_writes,
                c.tuning_timers,
                c.tuning_measurements,
            ]
        };
        assert_eq!(
            tuning(after),
            tuning(before_tuning),
            "Tensor bypass must avoid tuning machinery"
        );
    }
    assert_eq!(
        values(&output).await?,
        [46., 52., 58., 64., 70., 100., 115., 130., 145., 160.]
    );
    assert!(output.device().same_device(&owner.as_ref()));
    let matrix = matrix.to_device(&owner).await?;
    let configured = clumsy_tensor::do_tuning(clumsy_tensor::TuningLevel::Plans, || {
        clumsy_tensor::operation::linalg::gemm(&left, &matrix, clumsy_compute::nn::Gemm::default())
    })
    .await?;
    assert_eq!(values(&configured).await?, values(&output).await?);
    assert_eq!(values(&source).await?, [99., 1., 4., 2., 5., 3., 6., 88.]);
    let bits = Tensor::from_slice_on(&[1f32.to_bits(), 2f32.to_bits(), 3f32.to_bits()], &[3], &owner).await?;
    let reinterpreted = bits.reinterpret(DType::F32)?;
    assert_eq!(reinterpreted.storage().format(), StorageFormat::Dense(DType::U32));
    assert_eq!(values(&reinterpreted.add(&right).await?).await?, [11., 22., 33.]);
    let zero_left = Tensor::from_slice_on::<f32>(&[], &[2, 0], &owner).await?;
    let zero_right = Tensor::from_slice_on::<f32>(&[], &[0, 3], &owner).await?;
    assert_eq!(values(&zero_left.matmul(&zero_right, None).await?).await?, [0.; 6]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn mixed_matmul_rejects_oversized_host_output_before_transfer() -> Result<()> {
    let owner = device()?;
    let rows = isize::MAX as usize / size_of::<f32>() + 1;
    let lhs = Tensor::from_slice(&[1f32], &[1, 1])?.broadcast_as(&[rows, 1])?;
    let rhs = Tensor::from_slice_on(&[1f32], &[1, 1], &owner).await?;
    let _permit = auto_transfer_scope(true);
    let before = counts();
    let error = lhs.matmul(&rhs, None).await.unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBounds));
    assert_eq!(counts(), before);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn empty_matmul_checks_tracking_before_moving_the_weight() -> Result<()> {
    use clumsy_kernels::nn::gemm::clumsy_gemm_f32_32x32;

    // The example provider declines batched products and has no family entries.
    // A zero-row forward launches nothing. dW needs a contraction, while dX
    // is empty. Neither case makes this provider a batched matmul backend.
    let owner: Device = "example-matmul".parse()?;
    let x = Tensor::from_slice_on::<f32>(&[], &[2, 0, 1], &owner).await?;
    let w = Tensor::from_slice(&[1f32], &[1, 1])?.with_grad()?;
    let _permit = auto_transfer_scope(true);
    let before = counts();
    for error in [
        x.matmul(&w, None).await.unwrap_err(),
        x.with_grad()?.matmul(&w.detach(), None).await.unwrap_err(),
    ] {
        assert_eq!(
            error.downcast_ref::<UnsupportedOperation>().unwrap().operation,
            clumsy_gemm_f32_32x32::TYPED.name()
        );
    }
    assert_eq!(counts(), before);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_standing_refusal_moves_nothing_and_a_permitted_one_goes_to_the_cpu() -> Result<()> {
    let owner: Device = "example-matmul".parse()?;
    let left = Tensor::from_slice_on(&[1f32, 2.], &[1, 2], &owner).await?;
    let tracked = Tensor::from_slice_on(&[1f32, 2.], &[1, 2], &owner).await?.with_grad()?;
    let right = Tensor::from_slice(&[3f32, 4.], &[1, 2])?;
    let _permit = auto_transfer_scope(true);
    // A tracked input keeps the refusal, which precedes every transfer.
    let before = counts();
    let error = tracked.add(&right).await.unwrap_err();
    assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
    assert_eq!(counts(), before, "unsupported Add must not transfer or allocate");
    let error = tracked.silu().await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<UnsupportedOperation>().unwrap().operation,
        "clumsy_silu_f32_backward"
    );
    assert_eq!(counts(), before, "a missing unary VJP must precede the forward launch");
    // Otherwise the CPU computes what the provider declines, and the result
    // returns to the provider's device.
    let sum = left.add(&right).await?;
    assert!(sum.device().same_device(&owner.as_ref()));
    assert_eq!(values(&sum).await?, [4., 6.]);
    let owner = device()?;
    let left = Tensor::from_slice_on(&[1f32, 2.], &[1, 2], &owner).await?;
    let product = left.mul(&right).await?;
    assert!(product.device().same_device(&owner.as_ref()));
    assert_eq!(values(&product).await?, [3., 8.]);
    assert_eq!(values(&left.div(&right).await?).await?, [1. / 3., 0.5]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn wide_inputs_check_grants_and_signatures_before_packing() -> Result<()> {
    let owner = device()?;
    let axes = [6, 5, 4, 3, 2, 1, 0];
    let mut bits = TensorMut::from_slice_on(&[1u8; 128], &[2; 7], &owner).await?;
    let mask = bits.to_tensor().permute(&axes)?;
    let wide = Tensor::from_slice_on(&[1f32; 128], &[2; 7], &owner)
        .await?
        .permute(&axes)?;
    let _permit = auto_transfer_scope(true);
    {
        let mut write = std::pin::pin!(bits.set_slice(&[0u8; 128]));
        assert!(
            write
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        let error = mask.where_cond(&wide, &wide).await.unwrap_err();
        assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
    }
    let before = counts();
    let error = wide.to_dtype(DType::U24).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<TensorError>(),
        Some(&TensorError::UnsupportedCast {
            from: DType::F32,
            to: DType::U24
        })
    );
    assert_eq!(counts(), before, "an invalid signature must not launch a copy");
    let tracked = wide.with_grad()?;
    let row = Tensor::from_slice(&[2f32, 3.], &[2])?;
    // Neither a CPU round trip nor an upload to the destination is allowed
    // when the provider declines a required packing entry for tracked work.
    for (error, copy) in [
        (tracked.mul(&row).await.unwrap_err(), "clumsy_copy_u32_strided64"),
        (
            mask.where_cond(&tracked, &row).await.unwrap_err(),
            "clumsy_copy_u8_strided64",
        ),
    ] {
        assert_eq!(
            error.downcast_ref::<UnsupportedOperation>().map(|e| e.operation),
            Some(copy),
            "{error:#}"
        );
        assert_eq!(counts(), before);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn wide_decimal_selection_only_falls_back_with_permission() -> Result<()> {
    type Decimal = clumsy_compute::BigDecimal<3>;
    let owner = device()?;
    let mask = Tensor::from_slice_on(&[1u8; 128], &[2; 7], &owner).await?;
    let yes = Tensor::from_slice_on(&[Decimal::ONE], &[], &owner).await?;
    let no = Tensor::from_slice(&[Decimal::ZERO], &[])?;
    let local = no.to_device(&owner).await?;
    // One readable scalar, but one element more than a dense copy can hold.
    let oversized = yes.broadcast_as(&[isize::MAX as usize / size_of::<Decimal>() + 1])?;
    for enabled in [false, true] {
        let _scope = auto_transfer_scope(enabled);
        let before = counts();
        let error = oversized.copy().await.unwrap_err();
        assert_eq!(
            error.downcast_ref::<TensorError>(),
            Some(&TensorError::Layout(clumsy_tensor::LayoutError::ArithmeticOverflow))
        );
        assert_eq!(counts(), before);
    }
    {
        let _deny = auto_transfer_scope(false);
        let before = counts();
        let error = mask.where_cond(&yes, &local).await.unwrap_err();
        assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
        assert_eq!(counts(), before);
    }
    let _permit = auto_transfer_scope(true);
    for other in [&local, &no] {
        let output = mask.where_cond(&yes, other).await?;
        assert!(output.device().same_device(&owner.as_ref()));
        assert_eq!(
            output.to_device(&Device::Cpu).await?.as_slice::<Decimal>()?,
            [Decimal::ONE; 128]
        );
    }
    let empty = Tensor::from_slice_on::<Decimal>(&[], &[0, 2, 2, 2, 2, 2, 2], &owner).await?;
    let _deny = auto_transfer_scope(false);
    let copy = empty.copy().await?;
    assert!(copy.device().same_device(&empty.device()));
    assert_eq!(copy.format(), empty.format());
    assert_eq!(copy.layout(), empty.layout());
    assert!(!copy.shares_storage(&empty));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn declined_random_kernels_neither_allocate_nor_advance_the_generator() -> Result<()> {
    let owner = device()?;
    let rng = clumsy_tensor::Rng::new(81);
    let input = Tensor::from_slice_on(&[1f32; 3], &[3], &owner).await?;
    for enabled in [false, true] {
        let _permit = auto_transfer_scope(enabled);
        let before = counts();
        for error in [
            rng.uniform(&[3], DType::BF16, &owner, -1., 1.).await.unwrap_err(),
            rng.normal(&[3], DType::F32, &owner, 1., 2.).await.unwrap_err(),
            rng.dropout(&input, 0.5).await.unwrap_err(),
            rng.dropout(&input.with_grad()?, 0.5).await.unwrap_err(),
        ] {
            assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
        }
        assert_eq!(rng.position(), 0);
        assert_eq!(counts(), before);
    }
    let empty = rng.uniform(&[0, 3], DType::F32, &owner, -1., 1.).await?;
    let (result, replay) = rng.dropout(empty.as_tensor(), 0.5).await?;
    assert_eq!(result.shape(), [0, 3]);
    assert!(result.device().same_device(&owner.as_ref()));
    assert!(replay.is_empty());
    assert_eq!(rng.position(), 0);
    Ok(())
}

/// One operation of each family the provider declines: refused while implicit
/// transfers are not permitted, and computed by the CPU once they are.
#[clumsy_compute_macros::test]
async fn declined_operations_are_computed_by_the_cpu_when_transfers_are_permitted() -> Result<()> {
    use clumsy_tensor::operation::spatial;

    let owner = device()?;
    let host = Tensor::from_slice(&[4f32, -1., 2.5, 0.5, -3., 6.], &[2, 3])?;
    let host_rows = Tensor::from_slice(&[1u32, 0], &[2])?;
    let host_weight = Tensor::from_slice(&[0.5f32, 2., -1.], &[3])?;
    let moved = host.to_device(&owner).await?;
    let moved_rows = host_rows.to_device(&owner).await?;
    let moved_weight = host_weight.to_device(&owner).await?;
    macro_rules! falls_back {
        ($name:literal, |$x:ident, $rows:ident, $weight:ident| $operation:expr) => {{
            let expected: Tensor = {
                let ($x, $rows, $weight) = (&host, &host_rows, &host_weight);
                $operation.await?
            };
            let refusal = {
                let ($x, $rows, $weight) = (&moved, &moved_rows, &moved_weight);
                $operation.await.unwrap_err()
            };
            assert!(
                refusal.downcast_ref::<UnsupportedOperation>().is_some(),
                "{}: {refusal:#}",
                $name
            );
            assert!(
                format!("{refusal:#}").contains("set_auto_transfer(true)"),
                "{}: {refusal:#}",
                $name
            );
            let computed: Tensor = {
                let _permit = auto_transfer_scope(true);
                let ($x, $rows, $weight) = (&moved, &moved_rows, &moved_weight);
                $operation.await?
            };
            assert!(computed.device().same_device(&owner.as_ref()), "{}", $name);
            assert_eq!(computed.shape(), expected.shape(), "{}", $name);
            assert_eq!(
                to_le_bytes(&computed).await?,
                to_le_bytes(&expected).await?,
                "{}",
                $name
            );
        }};
    }
    falls_back!("unary", |x, _rows, _weight| x.silu());
    falls_back!("binary", |x, _rows, weight| x.mul(weight));
    falls_back!("cast", |x, _rows, _weight| x.to_dtype(DType::F64));
    falls_back!("copy", |x, _rows, _weight| x.transpose(-2, -1)?.contiguous());
    falls_back!("cat", |x, _rows, _weight| shape::cat(&[x, x], 0));
    falls_back!("gather_rows", |x, _rows, _weight| shape::gather_rows(x, &[1, 0]));
    falls_back!("conv1d", |x, _rows, weight| spatial::conv1d(
        &x.reshape(&[1, 1, 6])?,
        &weight.reshape(&[1, 1, 3])?,
        Default::default()
    ));
    falls_back!("unfold2d", |x, _rows, _weight| spatial::unfold2d(
        &x.reshape(&[1, 1, 2, 3])?,
        clumsy_tensor::Patch2dConfig::new([2, 2])
    ));
    let before = counts();
    for refusal in [
        moved.sum(1, false).await.unwrap_err(),
        moved.max(1, false).await.unwrap_err(),
        moved.argmin(1).await.unwrap_err(),
        cross_entropy(&moved, &moved_rows, -1, Reduction::None)
            .await
            .unwrap_err(),
    ] {
        assert!(refusal.downcast_ref::<UnsupportedOperation>().is_some(), "{refusal:#}");
    }
    assert_eq!(
        counts(),
        before,
        "a refused reduction must not upload axes or allocate output or label status"
    );
    falls_back!("sum", |x, _rows, _weight| x.sum(1, false));
    falls_back!("max", |x, _rows, _weight| x.max(1, false));
    falls_back!("argmax", |x, _rows, _weight| x.argmax(1));
    falls_back!("softmax", |x, _rows, _weight| x.softmax(-1));
    falls_back!("index_select", |x, rows, _weight| x.index_select(rows, 0));
    falls_back!("rms_norm", |x, _rows, weight| rms_norm(x, weight, 1e-5));
    falls_back!("cumsum", |x, _rows, _weight| x.cumsum(1));
    falls_back!("argmin", |x, _rows, _weight| x.argmin(1));
    falls_back!("clamp", |x, _rows, weight| x.clamp(weight, weight));
    let before = counts();
    let refusal = layer_norm(&moved, &moved_weight, &moved_weight, 1e-5)
        .await
        .unwrap_err();
    assert!(refusal.downcast_ref::<UnsupportedOperation>().is_some(), "{refusal:#}");
    assert_eq!(
        counts(),
        before,
        "refused LayerNorm must not allocate output or statistics"
    );
    falls_back!("layer_norm", |x, _rows, weight| layer_norm(x, weight, weight, 1e-5));
    falls_back!("argsort", |x, _rows, _weight| sorting::argsort(x, -1, Sort::default()));
    falls_back!("sort_values", |x, _rows, _weight| sorting::sort_values(
        x,
        -1,
        Sort::default()
    ));
    falls_back!("cross_entropy", |x, rows, _weight| cross_entropy(
        x,
        rows,
        -1,
        Reduction::Sum
    ));
    // These BF16 rows are wide enough for the reduce family's workgroup
    // entry. This provider declines it, so permitted transfers fall back
    // to the CPU. A tracked input keeps its refusal.
    let narrow = Tensor::from_slice(&[0.75f32; 256], &[2, 128])?
        .to_dtype(DType::BF16)
        .await?;
    let narrow_weight = Tensor::from_slice(&[1.5f32; 128], &[128])?
        .to_dtype(DType::BF16)
        .await?;
    let moved_narrow = narrow.to_device(&owner).await?;
    let moved_narrow_weight = narrow_weight.to_device(&owner).await?;
    let refusal = rms_norm(&moved_narrow, &moved_narrow_weight, 1e-5).await.unwrap_err();
    assert!(refusal.downcast_ref::<UnsupportedOperation>().is_some(), "{refusal:#}");
    {
        let _permit = auto_transfer_scope(true);
        let computed = rms_norm(&moved_narrow, &moved_narrow_weight, 1e-5).await?;
        assert!(computed.device().same_device(&owner.as_ref()));
        assert_eq!(
            to_le_bytes(&computed).await?,
            to_le_bytes(&rms_norm(&narrow, &narrow_weight, 1e-5).await?).await?
        );
        let tracked = moved_narrow.clone().with_grad()?;
        let before = counts();
        let refusal = rms_norm(&tracked, &moved_narrow_weight, 1e-5).await.unwrap_err();
        assert_eq!(
            refusal.downcast_ref::<UnsupportedOperation>().unwrap().operation,
            "clumsy_rmsnorm_stats_bf16"
        );
        assert_eq!(
            counts(),
            before,
            "a missing RMSNorm VJP must precede transfers and allocations"
        );
    }
    // A fill has no input to move: the CPU fills and the values move to the device.
    let refusal = creation::full(7f32, &[2, 2], &owner).await.unwrap_err();
    assert!(refusal.downcast_ref::<UnsupportedOperation>().is_some(), "{refusal:#}");
    let _permit = auto_transfer_scope(true);
    let filled = creation::full(7f32, &[2, 2], &owner).await?;
    assert!(filled.device().same_device(&owner.as_ref()));
    assert_eq!(values(&filled).await?, [7.; 4]);
    Ok(())
}

/// Dense attention is declined before the batch that describes it uploads, and
/// is the CPU's once implicit transfers are permitted. Its FP8 form has no last
/// resort.
#[clumsy_compute_macros::test]
async fn declined_dense_attention_is_computed_by_the_cpu_when_transfers_are_permitted() -> Result<()> {
    use clumsy_tensor::paged::{
        sdpa,
        sdpa_fp8,
        sdpa_masked_noncausal,
        sdpa_masked_window,
        sdpa_noncausal,
    };
    let owner = device()?;
    let rows = async |tokens: usize, phase: f32| -> Result<Tensor> {
        let values = (0..tokens * 16)
            .map(|index| (index as f32 * 0.37 + phase).sin())
            .collect::<Vec<_>>();
        Tensor::from_slice(&values, &[tokens, 2, 8])?
            .to_dtype(DType::BF16)
            .await
    };
    let host = [rows(3, 0.1).await?, rows(5, 0.7).await?, rows(5, 1.3).await?];
    let mut moved = Vec::new();
    for tensor in &host {
        moved.push(tensor.to_device(&owner).await?);
    }
    let before = counts();
    let refusal = sdpa(&moved[0], &moved[1], &moved[2], 2, 0.25, None).await.unwrap_err();
    assert!(refusal.downcast_ref::<UnsupportedOperation>().is_some(), "{refusal:#}");
    assert!(
        format!("{refusal:#}").contains("set_auto_transfer(true)"),
        "{refusal:#}"
    );
    assert_eq!(counts(), before, "declined attention must not transfer or allocate");
    let _permit = auto_transfer_scope(true);
    for (name, expected, computed) in [
        (
            "causal",
            sdpa(&host[0], &host[1], &host[2], 2, 0.25, None).await?,
            sdpa(&moved[0], &moved[1], &moved[2], 2, 0.25, None).await?,
        ),
        (
            "windowed",
            sdpa(&host[0], &host[1], &host[2], 2, 0.25, Some(2)).await?,
            sdpa(&moved[0], &moved[1], &moved[2], 2, 0.25, Some(2)).await?,
        ),
        (
            "masked window",
            sdpa_masked_window(&host[0], &host[1], &host[2], 0.25, 2).await?,
            sdpa_masked_window(&moved[0], &moved[1], &moved[2], 0.25, 2).await?,
        ),
        (
            "noncausal",
            sdpa_noncausal(&host[0], &host[1], &host[2], 0.25).await?,
            sdpa_noncausal(&moved[0], &moved[1], &moved[2], 0.25).await?,
        ),
        (
            "masked noncausal",
            sdpa_masked_noncausal(&host[0], &host[1], &host[2], 0.25).await?,
            sdpa_masked_noncausal(&moved[0], &moved[1], &moved[2], 0.25).await?,
        ),
    ] {
        assert!(computed.device().same_device(&owner.as_ref()), "{name}");
        assert_eq!(computed.dtype(), DType::BF16, "{name}");
        assert_eq!(computed.shape(), expected.shape(), "{name}");
        assert_eq!(to_le_bytes(&computed).await?, to_le_bytes(&expected).await?, "{name}");
    }
    // A tracked query keeps the refusal: its backward would run on the device.
    let tracked = moved[0].clone().with_grad_dtype(DType::BF16)?;
    let refusal = sdpa(&tracked, &moved[1], &moved[2], 2, 0.25, None).await.unwrap_err();
    assert!(refusal.downcast_ref::<UnsupportedOperation>().is_some(), "{refusal:#}");
    // The FP8 form takes these inputs, as the CPU shows, and has no last resort.
    sdpa_fp8(&host[0], &host[1], &host[2], 2, 0.25, None).await?;
    assert!(sdpa_fp8(&moved[0], &moved[1], &moved[2], 2, 0.25, None).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn semantic_publication_preserves_forward_capture_and_gradient_metadata() -> Result<()> {
    let owner = device()?;
    let left = Tensor::from_slice_on(&[1f32, 2., 3.], &[3], &owner)
        .await?
        .with_grad()?;
    let right = Tensor::from_slice_on(&[4f32, 5., 6.], &[3], &owner).await?;
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("left", &left)?;
        clumsy_tensor::capture::input("right", &right)?;
        left.add(&right).await
    })
    .await?;
    assert!(captured.output.requires_grad());
    assert_eq!(captured.trace.nodes.len(), 1);
    assert_eq!(captured.trace.nodes[0].operation.kind, "clumsy.math.add");
    assert_eq!(values(&captured.output).await?, [5., 7., 9.]);
    let detached = clumsy_tensor::no_grad(async { left.add(&right).await }).await?;
    assert!(!detached.requires_grad());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn semantic_matmul_capture_retains_profile_and_input_axis_flow() -> Result<()> {
    use clumsy_tensor::capture::{
        self,
        ShapeRule,
        shapes::InputAxis,
    };

    let owner = device()?;
    let lhs = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[2, 3], &owner).await?;
    let rhs = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[3, 2], &owner).await?;
    let profile = clumsy_tensor::tuning::ModelProfile::new();
    let context = profile.context().child("projection");
    let captured = context
        .scope(|| {
            capture::with_capture(async {
                capture::input("activation", &lhs)?;
                capture::state("weight", &rhs)?;
                lhs.matmul(&rhs, None).await
            })
        })
        .await?;
    assert_eq!(captured.trace.nodes.len(), 1);
    let node = &captured.trace.nodes[0];
    assert_eq!(node.operation.kind, "clumsy.nn.matmul");
    assert_eq!(node.operation.shape, ShapeRule::Matmul);
    assert_eq!(node.profile_site, Some(context.site()));
    assert!(captured.output.device().same_device(&owner.as_ref()));
    assert_eq!(values(&captured.output).await?, [22., 28., 49., 64.]);
    let inferred = captured.trace.infer_shapes(&[InputAxis {
        input: "activation".into(),
        axis: 0,
        name: "tokens".into(),
    }])?;
    let specialized = inferred.specialize(&[("tokens", 5)])?;
    assert_eq!(specialized.value(captured.trace.outputs[0].value)?.shape, [5, 2]);
    Ok(())
}

/// This consumer's packet for the provider's `example_scale` entry, in the
/// layout the provider documents.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::ShaderArg)]
struct ScaleArgs {
    input: Global<f32>,
    output: Global<f32, ReadWrite>,
    len: u64,
    stride: u64,
    factor: f32,
}
fn scale_jobs(args: &ScaleArgs) -> core::result::Result<u64, LaunchError> {
    Ok(args.len)
}
#[clumsy_compute::kernel(admit = scale_jobs)]
/// # Safety
/// `input` holds `len` initialized F32 values `stride` elements apart, and
/// `output` holds `len` writable values disjoint from them.
unsafe fn example_scale(args: ScaleArgs) {
    for index in 0..args.len as usize {
        unsafe {
            let value = args.input.as_ptr().add(index * args.stride as usize).read();
            args.output.as_ptr().cast_mut().add(index).write(value * args.factor);
        }
    }
}

/// Builds the one packet every owner launches and records what it was bound to.
struct ScaleWork {
    factor: f32,
    bindings: Cell<usize>,
    initialized: Cell<bool>,
}
impl ScaleWork {
    fn new(factor: f32) -> Self {
        Self {
            factor,
            bindings: Cell::new(0),
            initialized: Cell::new(false),
        }
    }
    fn bind(&self, inputs: &[Input<'_>], outputs: &[Output<'_>], scratch: &[Scratch]) -> Result<ScaleArgs> {
        assert_eq!(inputs.len(), 1);
        assert_eq!(outputs.len(), 1);
        assert!(scratch.is_empty());
        assert_eq!(inputs[0].format(), StorageFormat::Dense(DType::F32));
        assert_eq!(inputs[0].dtype(), DType::F32);
        self.bindings.set(self.bindings.get() + 1);
        self.initialized.set(outputs[0].is_initialized());
        Ok(ScaleArgs {
            input: Global::new(inputs[0].dense()?),
            output: Global::new_mut(outputs[0].dense()?),
            len: outputs[0].layout().numel() as u64,
            stride: inputs[0].layout().stride(0) as u64,
            factor: self.factor,
        })
    }
}

#[clumsy_compute_macros::test]
async fn kernel_invocation_binds_regions_through_the_packet_every_owner_uses() -> Result<()> {
    let owner = device()?;
    let root = Tensor::from_slice_on(&[99f32, 1., 2., 3., 4., 5., 6., 88.], &[8], &owner).await?;
    // SAFETY: the selected range contains six initialized F32 values.
    let region = unsafe { root.storage_region(4..28, StorageFormat::Dense(DType::F32), &[6])? };
    let input = region.view(DynLayout::strided(&[3], &[2])?, 1)?;
    drop(root);
    drop(region);
    let entry = example_scale::TYPED;
    let module = Module::registered("example-custom");
    let kernel = Kernel::new(&owner, &module, &entry);
    let work = ScaleWork::new(2.);
    // SAFETY: the packet names the complete three-element strided input and
    // the fresh disjoint output; example_scale initializes all output values.
    let [output] = unsafe {
        kernel
            .allocate(
                &[&input],
                [ValueSpec::dense::<f32>(&[3], owner.clone())?],
                &[],
                &(),
                |inputs, outputs, scratch| work.bind(inputs, outputs, scratch),
            )
            .await?
    };
    assert_eq!(work.bindings.get(), 1);
    assert!(!work.initialized.get());
    assert_eq!(values(&output).await?, [4., 8., 12.]);
    // SAFETY: the same complete resource schema initializes the fresh mutable
    // output; the following write reuses it under the ordinary destination lease.
    let [mut mutable] = unsafe {
        kernel
            .allocate_mut(
                &[&input],
                [ValueSpec::dense::<f32>(&[3], owner.clone())?],
                &[],
                &(),
                |inputs, outputs, scratch| work.bind(inputs, outputs, scratch),
            )
            .await?
    };
    assert!(!work.initialized.get());
    assert_eq!(values(&mutable).await?, [4., 8., 12.]);
    let retained = mutable.to_tensor();
    unsafe {
        kernel
            .write_into(&[&input], &mut [&mut mutable], &[], &(), |inputs, outputs, scratch| {
                work.bind(inputs, outputs, scratch)
            })
            .await?;
    }
    assert!(work.initialized.get());
    assert!(retained.shares_storage(&mutable));
    assert_eq!(values(&retained).await?, [4., 8., 12.]);
    let other = device()?;
    let foreign = Tensor::from_slice_on(&[1f32; 3], &[3], &other).await?;
    let before = counts();
    // SAFETY: the inputs are valid, but the bridge rejects their foreign owner
    // before calling either the binding callback or the provider.
    let rejected = unsafe {
        kernel
            .allocate(
                &[&foreign],
                [ValueSpec::dense::<f32>(&[3], owner.clone())?],
                &[],
                &(),
                |_, _, _| anyhow::bail!("foreign owner reached binding"),
            )
            .await
    };
    assert!(rejected.is_err());
    assert_eq!(counts(), before);
    let rejected_module = Module::registered("example-rejected");
    let rejected_kernel = Kernel::new(&owner, &rejected_module, &entry);
    let before = counts().runs;
    // SAFETY: the same valid packet is bound, but module loading fails before
    // the provider can execute or publish the fresh destination.
    let error = unsafe {
        rejected_kernel
            .allocate(
                &[&input],
                [ValueSpec::dense::<f32>(&[3], owner.clone())?],
                &[],
                &(),
                |inputs, outputs, scratch| work.bind(inputs, outputs, scratch),
            )
            .await
    }
    .unwrap_err();
    assert_eq!(
        error.root_cause().to_string(),
        "example program loader rejected its artifact"
    );
    assert!(!rejected_kernel.unavailable(&error));
    let refusal = UnsupportedOperation {
        backend: clumsy_kernels::catalogue::BackendKey::new("example-dynamic"),
        operation: entry.name(),
    };
    assert!(kernel.unavailable(&anyhow::Error::new(refusal).context("entry exceeds device limits")));
    assert!(
        !kernel.unavailable(
            &UnsupportedOperation {
                operation: "other",
                ..refusal
            }
            .into()
        )
    );
    assert_eq!(counts().runs, before);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn one_binding_callback_launches_the_entry_on_cpu_and_dynamic_owners() -> Result<()> {
    let entry = example_scale::TYPED;
    let module = Module::registered("example-custom");
    for owner in [Device::Cpu, device()?] {
        let input = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[6], &owner)
            .await?
            .view(DynLayout::strided(&[3], &[2])?, 1)?;
        let work = ScaleWork::new(0.5);
        // SAFETY: the packet names three initialized strided input values and
        // the fresh disjoint output, which example_scale initializes fully.
        let [output] = unsafe {
            Kernel::new(&owner, &module, &entry)
                .allocate(
                    &[&input],
                    [ValueSpec::dense::<f32>(&[3], owner.clone())?],
                    &[],
                    &(),
                    |inputs, outputs, scratch| work.bind(inputs, outputs, scratch),
                )
                .await?
        };
        assert_eq!(work.bindings.get(), 1);
        assert_eq!(values(&output).await?, [1., 2., 3.], "{owner:?}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn allocation_and_preparation_yield_and_cancel_with_storage_grants() -> Result<()> {
    let owner = device()?;
    let Device::Dynamic(dynamic) = &owner else {
        unreachable!()
    };
    let before = counts();
    let spec = clumsy_kernels::backend::BufferSpec::new(clumsy_kernels::backend::Format::Dense(DType::F32), 12, 4)?;
    let mut allocation = dynamic.erased().allocate(spec);
    assert_eq!(counts().allocations, before.allocations, "allocation is lazy");
    let mut cx = Context::from_waker(Waker::noop());
    assert!(allocation.as_mut().poll(&mut cx).is_pending());
    drop(allocation);
    let progressed = std::rc::Rc::new(Cell::new(false));
    let flag = progressed.clone();
    let peer = clumsy_runtime::spawn(async move { flag.set(true) });
    let buffer = dynamic.erased().allocate(spec).await?;
    assert!(progressed.get(), "provider allocation yielded to the ready peer");
    peer.await?;
    drop(buffer);
    let mut loading = dynamic.erased().load_module(&Module::registered("example-custom"));
    assert!(loading.as_mut().poll(&mut cx).is_pending());
    // Neither registry nor catalogue callback borrows remain held during a wait.
    clumsy_kernels::backend::with_providers(|providers| assert!(!providers.is_empty()))?;
    let second = device()?;
    assert!(!owner.same_device(&second));
    drop(loading);

    let mut source = TensorMut::from_slice_on(&[1f32, 2., 3.], &[3], &owner).await?;
    let input = source.to_tensor();
    let mut destination = TensorMut::from_slice_on(&[7f32; 3], &[3], &owner).await?;
    let output = destination.to_tensor();
    let entry = example_scale::TYPED;
    let module = Module::registered("example-custom");
    let kernel = Kernel::new(&owner, &module, &entry);
    let work = ScaleWork::new(3.);
    let inputs = [&input];
    for polls in 1..=2 {
        let before = counts().runs;
        let mut outputs = [&mut destination];
        // SAFETY: the packet covers initialized input and exclusive output;
        // cancellation drops preparation before any retained replay.
        let mut preparing = Box::pin(unsafe {
            kernel.prepare_into(&inputs, &mut outputs, &[], &(), |inputs, outputs, scratch| {
                work.bind(inputs, outputs, scratch)
            })
        });
        // First suspend in module loading; then suspend in typed preparation.
        for _ in 0..polls {
            assert!(preparing.as_mut().poll(&mut cx).is_pending());
        }
        let error = source.set_slice(&[8f32; 3]).await.unwrap_err();
        assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
        let error = output.to_device(&Device::Cpu).await.unwrap_err();
        assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
        drop(preparing);
        assert_eq!(counts().runs, before, "cancelled preparation never runs");
        assert_eq!(values(&output).await?, [7.; 3]);
        source.set_slice(&[4f32, 5., 6.]).await?;
        assert_eq!(values(&input).await?, [4., 5., 6.]);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn prepared_dynamic_execution_rejects_detached_range_contracts() -> Result<()> {
    let owner = device()?;
    let input = Tensor::from_slice_on(&[1f32, 2., 3.], &[3], &owner).await?;
    let mut destination = TensorMut::from_slice_on(&[0f32; 3], &[3], &owner).await?;
    let entry = example_scale::TYPED;
    let module = Module::registered("example-custom");
    let range = 0..12;
    let ranges = [(0, vec![range.clone()])];
    let footprints = || Ok(ranges.to_vec());
    let work = ScaleWork::new(2.);
    for annotation in 0..3 {
        let kernel = Kernel::new(&owner, &module, &entry);
        let kernel = match annotation {
            0 => kernel.read_ranges(&ranges),
            1 => kernel.write_ranges(&ranges),
            _ => kernel.read_ranges_with(&footprints),
        };
        let before = counts();
        let inputs = [&input];
        let mut outputs = [&mut destination];
        // SAFETY: the declared ranges cover the complete valid invocation;
        // preparation must reject range annotations before binding resources.
        let result = unsafe {
            kernel
                .prepare_into(&inputs, &mut outputs, &[], &(), |inputs, outputs, scratch| {
                    work.bind(inputs, outputs, scratch)
                })
                .await
        };
        let error = result.err().expect("prepared range annotations must be rejected");
        assert!(error.to_string().contains("full-storage bindings"));
        assert_eq!(counts(), before, "rejection must precede provider work");
        assert_eq!(work.bindings.get(), 0);
    }
    assert!(matches!(
        input
            .lease_read_bytes(std::slice::from_ref(&range))
            .err()
            .unwrap()
            .downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedBackend { .. })
    ));
    // SAFETY: the requested range is the full initialized F32 destination.
    assert!(matches!(
        unsafe { destination.lease_write_bytes(0..12) }
            .err()
            .unwrap()
            .downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedBackend { .. })
    ));
    assert_eq!(values(&destination).await?, [0.; 3]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn prepared_kernel_execution_holds_guards_and_replays_without_discovery() -> Result<()> {
    let owner = device()?;
    let mut source = TensorMut::from_slice_on(&[1f32, 2., 3.], &[3], &owner).await?;
    let input = source.to_tensor();
    let mut destination = TensorMut::from_slice_on(&[0f32; 3], &[3], &owner).await?;
    let output = destination.to_tensor();
    let entry = example_scale::TYPED;
    let module = Module::registered("example-custom");
    let kernel = Kernel::new(&owner, &module, &entry);
    let write_work = ScaleWork::new(2.);
    // SAFETY: the packet names three initialized input values and the
    // existing, exclusively borrowed destination, which scale overwrites fully.
    unsafe {
        kernel
            .write_into(
                &[&input],
                &mut [&mut destination],
                &[],
                &(),
                |inputs, outputs, scratch| write_work.bind(inputs, outputs, scratch),
            )
            .await?;
    }
    assert_eq!(write_work.bindings.get(), 1);
    assert!(write_work.initialized.get());
    assert_eq!(values(&output).await?, [2., 4., 6.]);
    let work = ScaleWork::new(3.);
    let mut outputs = [&mut destination];
    // SAFETY: the packet binds the initialized input and exclusively borrowed
    // initialized output; the same ranges remain valid for every replay.
    let mut prepared = unsafe {
        kernel
            .prepare_into(&[&input], &mut outputs, &[], &(), |inputs, outputs, scratch| {
                work.bind(inputs, outputs, scratch)
            })
            .await?
    };
    assert!(work.initialized.get());
    assert_eq!(work.bindings.get(), 1);
    let error = source.set_slice(&[8f32; 3]).await.unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
    let error = output.to_device(&Device::Cpu).await.unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
    let before = counts();
    #[cfg(feature = "fastrace")]
    let discovery = clumsy_kernels::profiling::discovery_counters();
    prepared.run()?;
    prepared.run()?;
    assert_eq!(counts().runs, before.runs + 2);
    assert_eq!(counts().preparations, before.preparations);
    assert_eq!(counts().module_loads, before.module_loads);
    assert_eq!(counts().allocations, before.allocations);
    assert_eq!(work.bindings.get(), 1);
    #[cfg(feature = "fastrace")]
    assert_eq!(clumsy_kernels::profiling::discovery_counters(), discovery);
    assert!(
        prepared.time(1).is_err(),
        "a provider without a timer must report unsupported"
    );
    drop(prepared);
    assert_eq!(values(&output).await?, [3., 6., 9.]);
    Ok(())
}
