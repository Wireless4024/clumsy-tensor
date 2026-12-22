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

// Keep the later operation groups explicit, without crediting them as tested.
const ROWS: &str = "pending #106: softmax and normalization";
const LOSS: &str = "pending #106: class validation and cross-entropy";

fn floating<T: ReduceKernel + RowKernel + RowBackwardKernel>(routes: &mut Routes, subgroup: usize, registers: usize) {
    routes.insert(T::KERNEL.name(), "axis sum/mean");
    routes.insert(T::FULL_SUM_INLINE.name(), "full sum/mean");
    routes.insert(T::FULL_SUM.name(), "native FullSumPlan: indirect axes");
    routes.insert(T::COLUMN_SUM.name(), "native ColumnSumPlan: batched columns");
    assert_eq!(T::SOFTMAX_SUBGROUP.len(), subgroup);
    assert_eq!(T::SOFTMAX_REG.len(), registers);
    for entry in T::SOFTMAX_SUBGROUP.iter().chain(T::SOFTMAX_REG) {
        routes.insert(entry.name(), ROWS);
    }
    for name in [
        T::SOFTMAX.name(),
        T::SOFTMAX_BACKWARD.name(),
        T::LAYERNORM_MOMENTS.name(),
        T::LAYERNORM_AFFINE.name(),
        T::RMSNORM.name(),
        T::RMS_STATS.name(),
        T::RMS_INPUT.name(),
        T::LAYER_INPUT.name(),
        T::NORM_WEIGHT.name(),
    ] {
        routes.insert(name, ROWS);
    }
}

fn narrow<T: bf16::BackwardKernel>(routes: &mut Routes) {
    for name in [
        T::WEIGHT_TERMS.name(),
        T::WEIGHT_SUM.name(),
        T::PROJECTION_TERMS.name(),
        T::INPUT_BF16.name(),
        T::INPUT_F32.name(),
    ] {
        routes.insert(name, ROWS);
    }
}

fn classes<I: ClassKernel>(routes: &mut Routes)
where
    f32: CrossEntropyKernel<I>,
    f64: CrossEntropyKernel<I>,
{
    for name in [
        I::VALIDATE.name(),
        <f32 as CrossEntropyKernel<I>>::FORWARD.name(),
        <f32 as CrossEntropyKernel<I>>::BACKWARD.name(),
        <f64 as CrossEntropyKernel<I>>::FORWARD.name(),
        <f64 as CrossEntropyKernel<I>>::BACKWARD.name(),
    ] {
        routes.insert(name, LOSS);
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
    for name in [
        f32::LAYERNORM_VECTOR.unwrap().name(),
        exports::clumsy_rmsnorm_bf16::TYPED.name(),
        exports::clumsy_rmsnorm_bf16_workgroup::TYPED.name(),
        exports::clumsy_rmsnorm_unit_offset_bf16_workgroup::TYPED.name(),
        exports::clumsy_rmsnorm_f32_workgroup::TYPED.name(),
        bf16::clumsy_rmsnorm_stats_bf16::TYPED.name(),
        bf16::rows::clumsy_softmax_backward_bf16::TYPED.name(),
        bf16::softmax_output::clumsy_softmax_backward_bf16_f32_output::TYPED.name(),
    ] {
        routes.insert(name, ROWS);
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
async fn check_gradients(cpu: &Tensor, gpu: &Tensor, expected: Tensor, actual: Tensor) -> Result<()> {
    let owner = gpu.device().to_owned();
    let n = expected.numel();
    let data: Vec<_> = (0..2 * n + 2).map(|i| (i % 11) as f32 - 4.).collect();
    let seed = Tensor::from_slice(&data, &[data.len()])?
        .to_dtype(expected.gradient_spec().unwrap().dtype())
        .await?;
    let moved = seed.to_device(&owner).await?;
    let shape = expected.shape();
    let strides: Vec<_> = DynLayout::contiguous(&shape)?.strides().map(|s| s * 2).collect();
    let layout = DynLayout::strided(&shape, &strides)?;
    let (mut reference, mut gradients) = (GradStore::new(), GradStore::new());
    for offset in [1, 2] {
        let view = |x: &Tensor| x.view(layout.clone(), offset);
        reference.accumulate(&expected, Some(&view(&seed)?)).await?;
        gradients.accumulate(&actual, Some(&view(&moved)?)).await?;
        compare(gradients.get(gpu)?.unwrap(), reference.get(cpu)?.unwrap(), &owner, true).await?;
    }
    Ok(())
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
#[ignore = "requires Vulkan SPIR-V with optional features disabled"]
async fn no_float64() -> Result<()> {
    let owner = vulkan(&["reduce"])?;
    let input = Tensor::from_slice_on(&[1f64; 6], &[2, 3], &owner).await?;
    for result in [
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
