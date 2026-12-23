//! Public reduction paths and the shader alternatives owned by native planners.
use super::*;
use clumsy_kernels::reduce::{
    arguments::{
        ExtremeEntry,
        ExtremeKernel,
        ExtremeWidth,
        ReduceKernel,
        RowKernel,
        SumSquaresF64Kernel,
    },
    backward::{
        RowBackwardKernel,
        bf16,
        extrema::clumsy_extreme_mask_rows_f32,
    },
    cross_entropy::{
        ClassKernel,
        CrossEntropyKernel,
    },
    exports,
    scan::{
        self,
        ScanDirection,
    },
};
use clumsy_tensor::GradStore;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::normalization::{
    layer_norm,
    rms_norm,
};
use coverage::{
    Routes,
    compare,
};

fn extrema<T: TensorElement + ExtremeKernel>(routes: &mut Routes) {
    let alternative = "native ExtremePlan: vector tiles or simple index";
    for maximum in [false, true] {
        for width in [ExtremeWidth::V1, ExtremeWidth::V2, ExtremeWidth::V4] {
            let scalar = matches!(width, ExtremeWidth::V1);
            let value = ExtremeEntry::Value { maximum, width };
            let route = if T::DTYPE == DType::BF16 {
                "blocked: Tensor min/max values require F32 or F64"
            } else if scalar {
                "min/max"
            } else {
                alternative
            };
            routes.insert(value.kernel::<T>().name(), route);
            for strict in [false, true] {
                let index = ExtremeEntry::Index { maximum, strict, width };
                routes.insert(
                    index.kernel::<T>().name(),
                    if scalar { "argmin/argmax" } else { alternative },
                );
            }
        }
        for strict in [false, true] {
            let simple = ExtremeEntry::SimpleIndex { maximum, strict };
            routes.insert(simple.kernel::<T>().name(), alternative);
        }
    }
}

fn floating<T: ReduceKernel + RowKernel + RowBackwardKernel>(routes: &mut Routes, subgroup: usize, registers: usize) {
    routes.insert(T::KERNEL.name(), "axis sum/mean");
    routes.insert(T::FULL_SUM_INLINE.name(), "full sum/mean");
    routes.insert(T::FULL_SUM.name(), "native FullSumPlan: indirect axes");
    routes.insert(T::COLUMN_SUM.name(), "native ColumnSumPlan: batched columns");
    assert_eq!(T::SOFTMAX_SUBGROUP.len(), subgroup);
    assert_eq!(T::SOFTMAX_REG.len(), registers);
    for entry in T::SOFTMAX_SUBGROUP.iter().chain(T::SOFTMAX_REG) {
        routes.insert(entry.name(), "softmax: persistent and register widths");
    }
    routes.insert(T::SOFTMAX.name(), "softmax: streaming rows");
    routes.insert(T::SOFTMAX_BACKWARD.name(), "softmax VJP from stored probabilities");
    for name in [
        T::LAYERNORM_MOMENTS.name(),
        T::LAYERNORM_AFFINE.name(),
        T::RMSNORM.name(),
    ] {
        routes.insert(name, "LayerNorm statistics and affine or regular RMSNorm");
    }
    for name in [
        T::RMS_STATS.name(),
        T::RMS_INPUT.name(),
        T::LAYER_INPUT.name(),
        T::NORM_WEIGHT.name(),
    ] {
        routes.insert(name, "RMSNorm statistics and normalization VJPs");
    }
}

fn narrow<T: bf16::BackwardKernel>(routes: &mut Routes) {
    routes.insert(
        T::WEIGHT_SUM.name(),
        "native ColumnSumPlan: fused BF16 RMSNorm weight VJP",
    );
    routes.insert(
        T::INPUT_F32.name(),
        if T::DTYPE == DType::BF16 {
            "blocked: requesting F32 dx selects an F32 seed, never BF16"
        } else {
            "BF16 RMSNorm VJP: F32 seed and input gradient"
        },
    );
    for name in [T::WEIGHT_TERMS.name(), T::PROJECTION_TERMS.name(), T::INPUT_BF16.name()] {
        routes.insert(name, "BF16 RMSNorm VJP: terms and BF16 input gradient");
    }
}

fn classes<I: ClassKernel>(routes: &mut Routes)
where
    f32: CrossEntropyKernel<I>,
    f64: CrossEntropyKernel<I>,
{
    routes.insert(I::VALIDATE.name(), "cross-entropy label validation");
    for name in [
        <f32 as CrossEntropyKernel<I>>::FORWARD.name(),
        <f64 as CrossEntropyKernel<I>>::FORWARD.name(),
    ] {
        routes.insert(name, "cross-entropy");
    }
    for name in [
        <f32 as CrossEntropyKernel<I>>::BACKWARD.name(),
        <f64 as CrossEntropyKernel<I>>::BACKWARD.name(),
    ] {
        routes.insert(name, "cross-entropy logits VJP");
    }
}

#[test]
#[ignore = "requires the all-generated reduce inventory and embedded bundle"]
fn inventory() -> Result<()> {
    let mut routes = Routes::new();
    floating::<f32>(&mut routes, 12, 7);
    floating::<f64>(&mut routes, 11, 8);
    for name in [f32::SUM_SQUARES_F64.name(), BF16::SUM_SQUARES_F64.name()] {
        routes.insert(name, "native SumSquaresF64Plan: fuse widening and squaring");
    }
    extrema::<f32>(&mut routes);
    extrema::<f64>(&mut routes);
    extrema::<BF16>(&mut routes);
    routes.insert(clumsy_extreme_mask_rows_f32::TYPED.name(), "row min/max VJP mask");
    routes.insert(ScanDirection::Forward.kernel().name(), "cumsum");
    routes.insert(ScanDirection::Reverse.kernel().name(), "cumsum VJP");
    for name in [
        scan::clumsy_cumsum_part_totals_f32::TYPED.name(),
        scan::clumsy_cumsum_parts_f32::TYPED.name(),
        scan::clumsy_reverse_cumsum_part_totals_f32::TYPED.name(),
        scan::clumsy_reverse_cumsum_parts_f32::TYPED.name(),
    ] {
        routes.insert(name, "native Fast ScanPlan: totals and partition passes");
    }
    narrow::<f32>(&mut routes);
    narrow::<BF16>(&mut routes);
    routes.insert(f32::LAYERNORM_VECTOR.unwrap().name(), "LayerNorm aligned vector rows");
    routes.insert(
        bf16::rows::clumsy_softmax_backward_bf16::TYPED.name(),
        "native ColumnSumPlan: subgroup BF16 softmax VJP",
    );
    routes.insert(
        bf16::softmax_output::clumsy_softmax_backward_bf16_f32_output::TYPED.name(),
        "BF16 softmax VJP: F32 seed finalization",
    );
    for name in [
        exports::clumsy_rmsnorm_bf16::TYPED.name(),
        exports::clumsy_rmsnorm_bf16_workgroup::TYPED.name(),
        exports::clumsy_rmsnorm_unit_offset_bf16_workgroup::TYPED.name(),
        exports::clumsy_rmsnorm_f32_workgroup::TYPED.name(),
        bf16::clumsy_rmsnorm_stats_bf16::TYPED.name(),
    ] {
        routes.insert(name, "RMSNorm, unit-offset scaling and BF16 VJP statistics");
    }
    classes::<u8>(&mut routes);
    classes::<u16>(&mut routes);
    classes::<U24>(&mut routes);
    classes::<u32>(&mut routes);
    classes::<i64>(&mut routes);
    coverage::verify(&clumsy_kernels::REDUCE, routes, &["clumsy_rmsnorm_bf16_q8_1"])
}

async fn check(cpu: &Tensor, gpu: &Tensor, expected: Tensor, actual: Tensor) -> Result<()> {
    let owner = gpu.device().to_owned();
    compare(
        &actual.contiguous().await?,
        &expected.contiguous().await?,
        &owner,
        false,
    )
    .await?;
    check_gradients(cpu, gpu, expected, actual).await
}

// Exercise both overwrite and accumulation with independently offset, stepped seeds.
async fn stepped_seeds(expected: &Tensor, owner: &Device) -> Result<[(Tensor, Tensor); 2]> {
    let n = expected.numel();
    let data: Vec<_> = (0..2 * n + 2).map(|i| (i % 11) as f32 - 4.).collect();
    let seed = Tensor::from_slice(&data, &[data.len()])?
        .to_dtype(expected.gradient_spec().unwrap().dtype())
        .await?;
    let moved = seed.to_device(owner).await?;
    let shape = expected.shape();
    let strides: Vec<_> = DynLayout::contiguous(&shape)?.strides().map(|s| s * 2).collect();
    let layout = DynLayout::strided(&shape, &strides)?;
    let pair = |offset| -> Result<_> { Ok((seed.view(layout.clone(), offset)?, moved.view(layout.clone(), offset)?)) };
    Ok([pair(1)?, pair(2)?])
}

async fn check_gradients(cpu: &Tensor, gpu: &Tensor, expected: Tensor, actual: Tensor) -> Result<()> {
    let owner = gpu.device().to_owned();
    let (mut reference, mut gradients) = (GradStore::new(), GradStore::new());
    for (seed, moved) in stepped_seeds(&expected, &owner).await? {
        reference.accumulate(&expected, Some(&seed)).await?;
        gradients.accumulate(&actual, Some(&moved)).await?;
        compare(gradients.get(gpu)?.unwrap(), reference.get(cpu)?.unwrap(), &owner, true).await?;
    }
    Ok(())
}

// Match the owning operations' forward and portable row VJP tolerances.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowCheck {
    Softmax,
    Normalization,
    Loss,
    Gradient,
}
async fn row_close(actual: &Tensor, expected: &Tensor, owner: &Device, check: RowCheck) -> Result<()> {
    let actual = actual.detach().contiguous().await?;
    let expected = expected.detach().contiguous().await?;
    if expected.dtype() == DType::BF16 {
        return compare(&actual, &expected, owner, check == RowCheck::Gradient).await;
    }
    assert!(actual.device().same_device(&owner.as_ref()));
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(actual.shape(), expected.shape());
    let (atol, rtol) = match actual.dtype() {
        DType::F64 if matches!(check, RowCheck::Loss | RowCheck::Gradient) => (1e-11, 1e-12),
        DType::F64 => (1e-12, 1e-12),
        DType::F32 if check == RowCheck::Softmax => (1e-7, 1e-5),
        DType::F32 => (1e-6, 1e-5),
        _ => unreachable!(),
    };
    let a = actual.to_device(&Device::Cpu).await?.to_dtype(DType::F64).await?;
    let b = expected.to_dtype(DType::F64).await?;
    for (i, (&x, &y)) in a.as_slice::<f64>()?.iter().zip(b.as_slice::<f64>()?.iter()).enumerate() {
        assert!(
            (x - y).abs() <= atol + rtol * y.abs(),
            "{:?} {check:?} [{i}] {x} vs CPU {y}",
            actual.shape()
        );
    }
    Ok(())
}

async fn check_rows(check: RowCheck, leaves: &[(&Tensor, &Tensor)], expected: Tensor, actual: Tensor) -> Result<()> {
    let owner = leaves[0].1.device().to_owned();
    row_close(&actual, &expected, &owner, check).await?;
    assert_eq!(
        actual.gradient_spec().unwrap().dtype(),
        expected.gradient_spec().unwrap().dtype()
    );
    let (mut reference, mut gradients) = (GradStore::new(), GradStore::new());
    for (seed, moved) in stepped_seeds(&expected, &owner).await? {
        reference.accumulate(&expected, Some(&seed)).await?;
        gradients.accumulate(&actual, Some(&moved)).await?;
        for &(cpu, gpu) in leaves {
            row_close(
                gradients.get(gpu)?.unwrap(),
                reference.get(cpu)?.unwrap(),
                &owner,
                RowCheck::Gradient,
            )
            .await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V, Float64 and 1024 workgroup invocations"]
async fn softmax_rows() -> Result<()> {
    let owner = vulkan(&["reduce", "data", "binary"])?;
    for (dtype, levels) in [(DType::F32, 12), (DType::F64, 11)] {
        // One width for every persistent and register specialization, then streaming.
        for cols in (0..levels)
            .map(|i| 1 << i)
            .chain(((1 << (levels - 1))..=9216).step_by(1024).map(|n| n + 1))
        {
            let data: Vec<_> = (0..3 * cols + 1).map(|i| (i % 31) as f64 / 8. - 2.).collect();
            let x = Tensor::from_slice(&data, &[data.len()])?.to_dtype(dtype).await?;
            let leaf = |x: &Tensor| x.view(DynLayout::contiguous(&[3, cols])?, 1)?.with_grad();
            let cpu = leaf(&x)?;
            let gpu = leaf(&x.to_device(&owner).await?)?;
            check_rows(
                RowCheck::Softmax,
                &[(&cpu, &gpu)],
                cpu.softmax(-1).await?,
                gpu.softmax(-1).await?,
            )
            .await?;
        }
    }
    for grad in [DType::BF16, DType::F32] {
        let data: Vec<_> = (0..2 * 133 + 1).map(|i| BF16::from_f32((i % 13) as f32 / 4.)).collect();
        let x = Tensor::from_slice(&data, &[data.len()])?;
        let leaf = |x: &Tensor| {
            x.view(DynLayout::strided(&[19, 7], &[14, 2])?, 1)?
                .with_grad_dtype(grad)
        };
        let cpu = leaf(&x)?;
        let gpu = leaf(&x.to_device(&owner).await?)?;
        check_rows(
            RowCheck::Softmax,
            &[(&cpu, &gpu)],
            cpu.softmax(0).await?,
            gpu.softmax(0).await?,
        )
        .await?;
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V, Float64 and 512 workgroup invocations"]
async fn normalization_rows() -> Result<()> {
    use DType::{
        BF16,
        F32,
        F64,
    };
    let owner = vulkan(&["reduce", "data", "binary"])?;
    for (dtype, dx, dw, cols) in [
        (F32, F32, F32, 7),
        (F32, F32, F32, 133),
        (F64, F64, F64, 7),
        (F64, F64, F64, 133),
        (F64, F64, F64, 8193),
        (BF16, BF16, BF16, 7),
        (BF16, F32, F32, 133),
        (BF16, BF16, F32, 13),
        (BF16, F32, BF16, 33),
        (BF16, BF16, BF16, 0),
    ] {
        eprintln!("normalization {dtype:?} dx={dx:?} dw={dw:?} cols={cols}");
        let pair = async |count, layout: DynLayout, grad| -> Result<_> {
            let data: Vec<_> = (0..count * 2 + 1).map(|i| (i % 29) as f32 / 16. - 0.75).collect();
            let source = Tensor::from_slice(&data, &[data.len()])?.to_dtype(dtype).await?;
            let view = |x: &Tensor| x.view(layout.clone(), 1)?.with_grad_dtype(grad);
            Ok((view(&source)?, view(&source.to_device(&owner).await?)?))
        };
        let (x, gx) = pair(5 * cols, DynLayout::strided(&[5, cols], &[cols * 2, 2])?, dx).await?;
        let (w, gw) = pair(cols, DynLayout::strided(&[cols], &[2])?, dw).await?;
        let (b, gb) = pair(cols, DynLayout::contiguous(&[cols])?, dx).await?;
        check_rows(
            RowCheck::Normalization,
            &[(&x, &gx), (&w, &gw)],
            rms_norm(&x, &w, 1e-6).await?,
            rms_norm(&gx, &gw, 1e-6).await?,
        )
        .await?;
        check_rows(
            RowCheck::Normalization,
            &[(&x, &gx), (&w, &gw), (&b, &gb)],
            layer_norm(&x, &w, &b, 1e-6).await?,
            layer_norm(&gx, &gw, &gb, 1e-6).await?,
        )
        .await?;
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and 512 workgroup invocations"]
async fn scans() -> Result<()> {
    let owner = vulkan(&["reduce", "binary", "data"])?;
    for (rows, cols, axis, offset) in [(33, 64, 1, 0), (1, 2053, 1, 1), (137, 5, 0, 1), (3, 0, 1, 1)] {
        let data: Vec<_> = (0..rows * cols + 1).map(|i| (i % 11) as f32 - 5.).collect();
        let source = Tensor::from_slice(&data, &[data.len()])?;
        let leaf = |x: &Tensor| x.view(DynLayout::contiguous(&[rows, cols])?, offset)?.with_grad();
        let cpu = leaf(&source)?;
        let gpu = leaf(&source.to_device(&owner).await?)?;
        let expected = cpu.cumsum(axis).await?;
        let actual = gpu.cumsum(axis).await?;
        assert!(actual.device().same_device(&owner.as_ref()));
        assert_eq!(actual.shape(), expected.shape());
        // Every prefix of these small integers is exactly representable in F32.
        assert_eq!(
            f32_values(&actual.contiguous().await?).await?,
            f32_values(&expected.contiguous().await?).await?
        );
        check_gradients(&cpu, &gpu, expected, actual).await?;
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn values_and_gradients() -> Result<()> {
    let owner = vulkan(&["reduce", "unary", "binary", "data"])?;
    // The small bias is exact in F64 but would disappear in F32 partial sums.
    let bias = 2f64.powi(-30);
    let data: Vec<_> = (0..200_010).map(|i| f64::from(i % 17 - 8) / 4. + bias).collect();
    let source = Tensor::from_slice(&data, &[data.len()])?;
    for dtype in [DType::F32, DType::F64] {
        let host = source.to_dtype(dtype).await?;
        let device = host.to_device(&owner).await?;
        let leaf = |x: &Tensor| x.view(DynLayout::strided(&[5, 137], &[1, 7])?, 3)?.with_grad();
        let cpu = leaf(&host)?;
        let gpu = leaf(&device)?;
        check(&cpu, &gpu, cpu.sum(0, false).await?, gpu.sum(0, false).await?).await?;
        check(&cpu, &gpu, cpu.mean(1, true).await?, gpu.mean(1, true).await?).await?;
        check(&cpu, &gpu, cpu.min(1, true).await?, gpu.min(1, true).await?).await?;
        check(&cpu, &gpu, cpu.max(1, false).await?, gpu.max(1, false).await?).await?;
        check(
            &cpu,
            &gpu,
            reduction::sum_squares_to_shape(&cpu, &[5, 1]).await?,
            reduction::sum_squares_to_shape(&gpu, &[5, 1]).await?,
        )
        .await?;
        let large = |x: &Tensor| x.view(DynLayout::strided(&[503, 391], &[397, 1])?, 3);
        compare(
            &large(&device)?.sum(.., false).await?,
            &large(&host)?.sum(.., false).await?,
            &owner,
            false,
        )
        .await?;
        check(&cpu, &gpu, cpu.mean(.., false).await?, gpu.mean(.., false).await?).await?;
    }
    for dtype in [DType::F32, DType::BF16] {
        let cpu = source
            .view(DynLayout::contiguous(&[73])?, 1)?
            .to_dtype(dtype)
            .await?
            .with_grad()?;
        let gpu = cpu.detach().to_device(&owner).await?.with_grad()?;
        check(
            &cpu,
            &gpu,
            reduction::sum_squares_f64(&cpu).await?,
            reduction::sum_squares_f64(&gpu).await?,
        )
        .await?;
    }
    let empty = Tensor::from_slice_on::<f64>(&[], &[2, 0], &owner).await?;
    for (result, value) in [
        (empty.sum(1, false).await?, 0.),
        (empty.min(1, false).await?, f64::INFINITY),
        (empty.max(1, false).await?, f64::NEG_INFINITY),
    ] {
        assert_eq!(result.to_device(&Device::Cpu).await?.as_slice::<f64>()?, [value; 2]);
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn index_policies() -> Result<()> {
    let owner = vulkan(&["reduce", "data"])?;
    // Relaxed mode has no specified winner among ties or NaNs.
    let data = [0f32, 4., 2., 3., 4., -1., -3., -4., 1.];
    for dtype in [DType::F32, DType::F64, DType::BF16] {
        let host = Tensor::from_slice(&data, &[9])?.to_dtype(dtype).await?;
        let view = |x: &Tensor| x.view(DynLayout::strided(&[2, 4], &[1, 2])?, 1);
        let cpu = view(&host)?;
        let gpu = view(&host.to_device(&owner).await?)?;
        for which in [reduction::Extremum::Min, reduction::Extremum::Max] {
            for strict in [true, false] {
                let expected = reduction::extreme_index_on_owner(&cpu, 1, which, strict).await?;
                let actual = reduction::extreme_index_on_owner(&gpu, 1, which, strict).await?;
                assert!(!actual.requires_grad());
                compare(&actual, &expected, &owner, false).await?;
            }
        }
        if dtype == DType::BF16 {
            for result in [gpu.min(1, true).await, gpu.max(1, true).await] {
                assert!(matches!(
                    result.unwrap_err().downcast_ref::<TensorError>(),
                    Some(TensorError::UnsupportedOperation { dtype: DType::BF16, .. })
                ));
            }
        }
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V, indexing and Float64"]
async fn selected_maximum() -> Result<()> {
    let owner = vulkan(&["reduce", "indexing", "binary", "data"])?;
    let data = [0f32, 4., 2., 3., 4., 4., -3., -4., 4.];
    for dtype in [DType::F32, DType::F64, DType::BF16] {
        let host = Tensor::from_slice(&data, &[9])?.to_dtype(dtype).await?;
        let leaf = |x: &Tensor| x.view(DynLayout::strided(&[2, 4], &[1, 2])?, 1)?.with_grad();
        let cpu = leaf(&host)?;
        let gpu = leaf(&host.to_device(&owner).await?)?;
        let (expected, indices) = reduction::max_with_index(&cpu, 1).await?;
        let (actual, selected) = reduction::max_with_index(&gpu, 1).await?;
        assert!(!selected.requires_grad());
        compare(&selected, &indices, &owner, false).await?;
        check(&cpu, &gpu, expected, actual).await?;
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires filtered row entries without Sub, wide RMSNorm or the BF16 RMSNorm dx finalizer"]
async fn filtered_rows() -> Result<()> {
    let owner = vulkan(&["reduce", "binary", "data"])?;
    let binary = clumsy_kernels::catalogue::with_variant(&clumsy_kernels::BINARY, clumsy_wgpu_backend::KEY, |_, v| {
        v.and_then(clumsy_kernels::Variant::shaders)
    })
    .unwrap();
    // No composed subtraction can cover up a missing input adjoint or finalizer.
    assert!(!binary.entries.iter().any(|e| e.name.starts_with("clumsy_sub_")));
    let data: Vec<_> = (0..21).map(|i| (i % 13) as f32 / 8. - 0.5).collect();
    let pair = async |x: Tensor| -> Result<_> { Ok((x.with_grad()?, x.to_device(&owner).await?.with_grad()?)) };
    let (x, gx) = pair(Tensor::from_slice(&data, &[3, 7])?).await?;
    let (w, gw) = pair(Tensor::from_slice(&data[..7], &[7])?).await?;
    let b = w.detach();
    let gb = gw.detach();
    check_rows(
        RowCheck::Softmax,
        &[(&x, &gx)],
        x.softmax(-1).await?,
        gx.softmax(-1).await?,
    )
    .await?;
    check_rows(
        RowCheck::Normalization,
        &[(&x, &gx), (&w, &gw)],
        layer_norm(&x, &w, &b, 1e-6).await?,
        layer_norm(&gx, &gw, &gb, 1e-6).await?,
    )
    .await?;
    check_rows(
        RowCheck::Normalization,
        &[(&x, &gx), (&w, &gw)],
        rms_norm(&x, &w, 1e-6).await?,
        rms_norm(&gx, &gw, 1e-6).await?,
    )
    .await?;
    let (x, gx) = pair(x.detach().to_dtype(DType::BF16).await?).await?;
    let (w, gw) = pair(w.detach().to_dtype(DType::BF16).await?).await?;
    check_rows(
        RowCheck::Softmax,
        &[(&x, &gx)],
        x.softmax(-1).await?,
        gx.softmax(-1).await?,
    )
    .await?;
    // The absent input gradient must not block a weight-only derivative.
    check(
        &w,
        &gw,
        rms_norm(&x.detach(), &w, 1e-6).await?,
        rms_norm(&gx.detach(), &gw, 1e-6).await?,
    )
    .await?;
    let error = rms_norm(&gx, &gw, 1e-6).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<UnsupportedOperation>().unwrap().operation,
        <f32 as bf16::BackwardKernel>::INPUT_F32.name()
    );
    // Wide-row specialization is optional: use the ordinary RMSNorm entry.
    let wide = Tensor::from_slice(&[0.75f32; 129], &[129])?;
    let moved = wide.to_device(&owner).await?;
    row_close(
        &rms_norm(&moved, &moved, 1e-6).await?,
        &rms_norm(&wide, &wide, 1e-6).await?,
        &owner,
        RowCheck::Normalization,
    )
    .await?;
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires the filtered scan and mask bundle, without reverse scan or Equal"]
async fn filtered_scan_and_mask() -> Result<()> {
    let owner = vulkan(&["reduce", "binary", "data"])?;
    let binary = clumsy_kernels::catalogue::with_variant(&clumsy_kernels::BINARY, clumsy_wgpu_backend::KEY, |_, v| {
        v.and_then(clumsy_kernels::Variant::shaders)
    })
    .unwrap();
    // A composed equality mask must not be able to hide a missing direct mask.
    assert!(!binary.entries.iter().any(|e| e.name.starts_with("clumsy_equal_")));
    let host = Tensor::from_slice(&[0f32, 1., -2., 3., 3., 3., -2.], &[7])?;
    let view = |x: &Tensor| x.view(DynLayout::strided(&[2, 3], &[1, 2])?, 1);
    let cpu = view(&host)?;
    let gpu = view(&host.to_device(&owner).await?)?;
    compare(&gpu.cumsum(1).await?, &cpu.cumsum(1).await?, &owner, false).await?;
    let cpu = cpu.with_grad()?;
    let gpu = gpu.with_grad()?;
    let error = gpu.cumsum(1).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<UnsupportedOperation>().unwrap().operation,
        ScanDirection::Reverse.kernel().name()
    );
    check(&cpu, &gpu, cpu.max(1, true).await?, gpu.max(1, true).await?).await?;
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn class_loss() -> Result<()> {
    let owner = vulkan(&["reduce", "data", "indexing", "binary"])?;
    let labels = [
        Tensor::from_slice(&[0u8, 0, 32, u8::MAX, 7, 33, 34], &[7])?,
        Tensor::from_slice(&[0u16, 0, 32, u16::MAX, 7, 33, 34], &[7])?,
        Tensor::from_slice(&[0, 0, 32, U24::MAX, 7, 33, 34].map(U24::new), &[7])?,
        Tensor::from_slice(&[0u32, 0, 32, u32::MAX, 7, 33, 34], &[7])?,
        Tensor::from_slice(&[0i64, 0, 32, i64::MAX, 7, 1 << 32, -1], &[7])?,
    ];
    for dtype in [DType::F32, DType::F64] {
        let logits = async |n| {
            let data: Vec<_> = (0..n).map(|i| (i % 31) as f64 / 8. - 2.).collect();
            Tensor::from_slice(&data, &[data.len()])?.to_dtype(dtype).await
        };
        let x = logits(4 * 33 + 1).await?;
        let gx = x.to_device(&owner).await?;
        for ids in &labels {
            eprintln!("class loss {dtype:?} {:?}", ids.dtype());
            let moved = ids.to_device(&owner).await?;
            for (axis, layout, targets) in [
                (1, DynLayout::contiguous(&[4, 33])?, DynLayout::contiguous(&[4])?),
                (
                    0,
                    DynLayout::strided(&[33, 2], &[4, 2])?,
                    DynLayout::strided(&[2], &[2])?,
                ),
            ] {
                let cpu = x.view(layout.clone(), 1)?.with_grad()?;
                let gpu = gx.view(layout, 1)?.with_grad()?;
                let t = ids.view(targets.clone(), 1)?;
                let gt = moved.view(targets, 1)?;
                for reduction in [Reduction::None, Reduction::Sum, Reduction::Mean] {
                    check_rows(
                        RowCheck::Loss,
                        &[(&cpu, &gpu)],
                        cross_entropy(&cpu, &t, axis, reduction).await?,
                        cross_entropy(&gpu, &gt, axis, reduction).await?,
                    )
                    .await?;
                }
            }
            // The first invalid I64 has a zero low word. The next is negative.
            for (offset, row) in [(4, 1), (6, 0)] {
                let bad = moved.view(DynLayout::contiguous(&[7 - offset])?, offset)?;
                let values = gx.view(DynLayout::contiguous(&[bad.numel(), 33])?, 1)?;
                let error = cross_entropy(&values, &bad, -1, Reduction::None).await.unwrap_err();
                assert_eq!(
                    error.to_string(),
                    format!("cross entropy label at row {row} is outside [0, 33)")
                );
            }
        }
        // Wide native rows and the fixed-width shader tree must agree on the tail.
        let cols = 16385;
        let cpu = logits(2 * cols).await?.reshape(&[2, cols])?.with_grad()?;
        let gpu = cpu.detach().to_device(&owner).await?.with_grad()?;
        let ids = Tensor::from_slice(&[16384i64, 0], &[2])?;
        check_rows(
            RowCheck::Loss,
            &[(&cpu, &gpu)],
            cross_entropy(&cpu, &ids, -1, Reduction::None).await?,
            cross_entropy(&gpu, &ids.to_device(&owner).await?, -1, Reduction::None).await?,
        )
        .await?;
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V"]
async fn class_loss_edges() -> Result<()> {
    let owner = vulkan(&["reduce", "data", "indexing", "binary"])?;
    // U8::MAX stays masked even when 255 would be a valid class.
    for rows in [0, 1] {
        let x = Tensor::from_slice_on(&vec![f32::NAN; rows * 256], &[rows, 256], &owner)
            .await?
            .with_grad()?;
        let labels = Tensor::from_slice_on(&vec![u8::MAX; rows], &[rows], &owner).await?;
        let losses = cross_entropy(&x, &labels, -1, Reduction::None).await?;
        assert_eq!(
            &*losses.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            &vec![0.; rows]
        );
        for reduction in [Reduction::Sum, Reduction::Mean] {
            let loss = cross_entropy(&x, &labels, -1, reduction).await?;
            let scalar = loss.to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
            if reduction == Reduction::Sum {
                assert_eq!(scalar, 0.);
            } else {
                assert!(scalar.is_nan());
            }
            let mut grads = GradStore::new();
            grads.accumulate(&loss, None).await?;
            let grad = grads.get(&x)?.unwrap();
            assert!(grad.device().same_device(&owner.as_ref()));
            assert_eq!(grad.shape(), x.shape());
            assert!(
                grad.to_device(&Device::Cpu)
                    .await?
                    .as_slice::<f32>()?
                    .iter()
                    .all(|&v| v == 0.)
            );
        }
    }
    let x = Tensor::from_slice_on(&[1f32], &[1, 1], &owner)
        .await?
        .broadcast_as(&[2, 1 << 30])?;
    let ids = Tensor::from_slice_on(&[0u8, 0], &[2], &owner).await?;
    let error = cross_entropy(&x, &ids, -1, Reduction::None).await.unwrap_err();
    assert!(error.is::<UnsupportedOperation>(), "{error:#}");
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires the class validator and forward loss without the logits VJP"]
async fn filtered_loss() -> Result<()> {
    let owner = vulkan(&["reduce"])?;
    let cpu = Tensor::from_slice(&[0f32, 1., -2.], &[1, 3])?;
    let gpu = cpu.to_device(&owner).await?;
    let ids = Tensor::from_slice(&[2u8], &[1])?;
    let moved = ids.to_device(&owner).await?;
    row_close(
        &cross_entropy(&gpu, &moved, -1, Reduction::None).await?,
        &cross_entropy(&cpu, &ids, -1, Reduction::None).await?,
        &owner,
        RowCheck::Loss,
    )
    .await?;
    let error = cross_entropy(&gpu.with_grad()?, &moved, -1, Reduction::None)
        .await
        .unwrap_err();
    assert_eq!(
        error.downcast_ref::<UnsupportedOperation>().unwrap().operation,
        <f32 as CrossEntropyKernel<u8>>::BACKWARD.name()
    );
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V with optional features disabled"]
async fn no_float64() -> Result<()> {
    let owner = vulkan(&["reduce"])?;
    let input = Tensor::from_slice_on(&[1f64; 6], &[2, 3], &owner).await?;
    let weight = Tensor::from_slice_on(&[1f64; 3], &[3], &owner).await?;
    let ids = Tensor::from_slice_on(&[0u8, 2], &[2], &owner).await?;
    for result in [
        cross_entropy(&input, &ids, -1, Reduction::None).await,
        input.softmax(-1).await,
        rms_norm(&input, &weight, 1e-6).await,
        layer_norm(&input, &weight, &weight, 1e-6).await,
        input.sum(.., false).await,
        input.mean(1, true).await,
        input.max(.., false).await,
        input.argmin(1).await,
    ] {
        let error = result.unwrap_err();
        assert!(error.is::<UnsupportedOperation>(), "{error:#}");
    }
    owner.synchronize().await
}
