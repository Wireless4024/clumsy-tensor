//! The typed exports and their public value and cotangent signatures.
use super::*;
use clumsy_compute::Scalar;
use clumsy_kernels::indexing::{
    IndexOp,
    arguments::{
        IndexKernel,
        ValidateKernel,
    },
    backward::IndexBackwardKernel,
};
use clumsy_tensor::GradStore;
use coverage::{
    Routes,
    exact,
};

const OPS: [(IndexOp, &str); 5] = [
    (IndexOp::IndexSelect, "index_select / embedding"),
    (IndexOp::Gather, "gather"),
    (IndexOp::Scatter, "scatter"),
    (IndexOp::ScatterAdd, "scatter_add"),
    (IndexOp::IndexAdd, "index_add"),
];

#[derive(Default)]
struct Cases {
    routes: Routes,
    excluded: Routes,
    pairs: Vec<(DType, DType)>,
}

fn cases() -> Cases {
    let mut cases = Cases::default();
    macro_rules! entries {
        ($I:ty) => { entries!($I; u8, u16, u32, i64, F16, BF16, f32, f64) };
        ($I:ty; $($T:ty),+) => {{
            cases.routes.insert(<$I as ValidateKernel>::VALIDATE.name(), "internal: checked indexing and saved IDs");
            $(
                cases.pairs.push((<$I as Scalar>::DTYPE, <$T as Scalar>::DTYPE));
                for (op, route) in OPS {
                    cases.routes.insert(<$I as IndexKernel<$T>>::kernel(op).name(), route);
                }
            )+
            for name in [
                <$I as IndexBackwardKernel<f32>>::BACKWARD.name(),
                <$I as IndexBackwardKernel<f64>>::BACKWARD.name(),
                <$I as IndexBackwardKernel<BF16>>::BACKWARD.name(),
                <$I as IndexBackwardKernel<f32, BF16>>::BACKWARD.name(),
            ] {
                cases.routes.insert(name, "indexing value VJP");
            }
            cases.routes.insert(
                <$I as IndexBackwardKernel<BF16, f32>>::BACKWARD.name(),
                "blocked: an F32 gradient destination requires an F32 output cotangent",
            );
            for name in [
                <$I as IndexKernel<f32>>::atomic_scatter_add().unwrap().name(),
                <$I as IndexKernel<f64>>::atomic_scatter_add().unwrap().name(),
            ] {
                cases.excluded.insert(name, "floating-point atomic add has no shader implementation");
            }
        }};
    }
    entries!(u8);
    entries!(u16);
    entries!(U24);
    entries!(u32);
    entries!(i64);
    cases
}

#[test]
#[ignore = "requires the all-generated indexing inventory and embedded bundle"]
fn inventory() -> Result<()> {
    let cases = cases();
    coverage::verify(&clumsy_kernels::INDEXING, cases.routes, &[], cases.excluded)
}

fn ids(dtype: DType) -> Result<Tensor> {
    // Odd slots are the map; even slots are deliberately out of bounds.
    let row = [4, 1, 4, -1, 2, 2, 0];
    let data: Vec<_> = row
        .into_iter()
        .chain(row.into_iter().rev())
        .chain(row)
        .flat_map(|id| [9, id])
        .collect();
    macro_rules! make {
        ($T:ty) => {{
            let raw: Vec<_> = data.iter().map(|&x| if x < 0 { <$T>::MAX } else { x as $T }).collect();
            Tensor::from_slice(&raw, &[raw.len()])
        }};
    }
    match dtype {
        DType::U8 => make!(u8),
        DType::U16 => make!(u16),
        DType::U24 => {
            let raw: Vec<_> = data
                .iter()
                .map(|&x| U24::new(if x < 0 { U24::MAX } else { x as u32 }))
                .collect();
            Tensor::from_slice(&raw, &[raw.len()])
        }
        DType::U32 => make!(u32),
        DType::I64 => make!(i64),
        _ => unreachable!(),
    }
}

async fn check(
    op: IndexOp,
    owner: &Device,
    [ids, moved]: &[Tensor; 2],
    [base, gpu_base]: &[Tensor; 2],
    [src, gpu_src]: &[Tensor; 2],
) -> Result<()> {
    let layout = match op {
        IndexOp::Gather => DynLayout::strided(&[2, 7], &[14, 2])?,
        IndexOp::Scatter | IndexOp::ScatterAdd => DynLayout::strided(&[3, 7], &[14, 2])?,
        _ => DynLayout::strided(&[7], &[2])?,
    };
    let apply = async |x: &Tensor, ids: &Tensor, src: &Tensor| {
        let ids = ids.view(layout.clone(), 1)?;
        match op {
            IndexOp::IndexSelect => x.index_select(&ids, 1).await,
            IndexOp::Gather => x.gather(&ids, 1).await,
            IndexOp::Scatter => x.scatter(&ids, src, 1).await,
            IndexOp::ScatterAdd => x.scatter_add(&ids, src, 1).await,
            IndexOp::IndexAdd => x.index_add(&ids, src, 1).await,
        }
    };
    let expected = apply(base, ids, src).await?;
    let actual = apply(gpu_base, moved, gpu_src).await?;
    exact(&expected, &actual, owner).await?;
    assert_eq!(actual.requires_grad(), base.requires_grad());
    if !base.requires_grad() {
        return Ok(());
    }
    let (mut reference, mut gradients) = (GradStore::new(), GradStore::new());
    for (seed, moved) in coverage::stepped_seeds(&expected, owner).await? {
        reference.accumulate(&expected, Some(&seed)).await?;
        gradients.accumulate(&actual, Some(&moved)).await?;
        exact(reference.get(base)?.unwrap(), gradients.get(gpu_base)?.unwrap(), owner).await?;
        if op.updates() {
            exact(reference.get(src)?.unwrap(), gradients.get(gpu_src)?.unwrap(), owner).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn matrix() -> Result<()> {
    let owner = vulkan(&["indexing", "data", "binary"])?;
    let data: Vec<_> = (0..40).map(|i| (i * 5 + 1) as f32).collect();
    let values = Tensor::from_slice(&data, &[data.len()])?;
    for (index, value) in cases().pairs {
        let map = ids(index)?;
        let maps = [map.clone(), map.to_device(&owner).await?];
        let cpu = values.to_dtype(value).await?;
        let gpu = cpu.to_device(&owner).await?;
        let signatures: &[_] = match value {
            DType::BF16 => &[
                (DType::F32, DType::F32),
                (DType::BF16, DType::BF16),
                (DType::F32, DType::BF16),
                (DType::BF16, DType::F32),
            ],
            _ => &[(value, value)],
        };
        for &(base_grad, source_grad) in signatures {
            let pair = |cols, offset, grad| -> Result<_> {
                let view = |t: &Tensor| {
                    let t = t.view(DynLayout::strided(&[3, cols], &[1, 5])?, offset)?;
                    match value {
                        DType::F32 | DType::F64 | DType::BF16 => t.with_grad_dtype(grad),
                        _ => Ok(t),
                    }
                };
                Ok([view(&cpu)?, view(&gpu)?])
            };
            let base = pair(5, 1, base_grad)?;
            let src = pair(7, 2, source_grad)?;
            for (op, _) in OPS {
                if op.updates() || base_grad == source_grad {
                    check(op, &owner, &maps, &base, &src).await?;
                }
            }
        }
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V"]
async fn saved_ids_and_seed() -> Result<()> {
    let owner = vulkan(&["indexing", "data"])?;
    let mut ids = TensorMut::from_slice_on(&[1u32, 0], &[2], &owner).await?;
    let x = Tensor::from_slice_on(&[BF16::from_f32(1.); 2], &[2], &owner)
        .await?
        .with_grad()?;
    let output = x.index_select(&ids, 0).await?;
    let err = backward(&output, Some(&x.detach()), BackwardMode::Detached)
        .await
        .unwrap_err();
    assert!(matches!(
        err.downcast_ref::<TensorError>(),
        Some(TensorError::DType {
            expected: DType::F32,
            actual: DType::BF16
        })
    ));
    ids.fill(2u32).await?;
    let err = backward(&output, None, BackwardMode::Detached).await.unwrap_err();
    assert!(format!("{err:#}").contains("logical position 0"), "{err:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V with optional features disabled"]
async fn no_float64() -> Result<()> {
    let owner = vulkan(&["indexing"])?;
    let x = Tensor::from_slice_on(&[3f64, 4.], &[2], &owner).await?;
    let ids = Tensor::from_slice_on(&[1u32, 0], &[2], &owner).await?;
    // Selection copies bits; the corresponding adjoint adds floating values.
    let selected = x.index_select(&ids, 0).await?;
    exact(&Tensor::from_slice(&[4f64, 3.], &[2])?, &selected, &owner).await?;
    for result in [
        x.with_grad()?.index_select(&ids, 0).await,
        x.scatter_add(&ids, &x, 0).await,
    ] {
        let err = result.unwrap_err();
        assert!(err.is::<UnsupportedOperation>(), "{err:#}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires the filtered indexing and data bundle documented in backends/wgpu"]
async fn filtered_backward() -> Result<()> {
    let owner = vulkan(&["indexing", "data"])?;
    let x = Tensor::from_slice_on(&[1f32, 2.], &[2], &owner).await?.with_grad()?;
    let ids = Tensor::from_slice_on(&[1u32, 0], &[2], &owner).await?;
    let y = clumsy_tensor::no_grad(x.index_select(&ids, 0)).await?;
    assert!(!y.requires_grad());
    assert!(x.index_add(&ids, &y, 0).await?.requires_grad());
    let empty = x.narrow(0, 0, 0)?;
    empty.index_select(&ids.narrow(0, 0, 0)?, 0).await?;
    let ids16 = Tensor::from_slice_on(&[1u16, 0], &[2], &owner).await?;
    // SAFETY: both IDs are in bounds and the storage is never modified.
    unsafe { y.index_select_unchecked(&ids16, 0).await? };
    let ids8 = Tensor::from_slice_on(&[1u8, 0], &[2], &owner).await?;
    let bf = Tensor::from_slice_on(&[BF16::from_f32(1.); 2], &[2], &owner).await?;
    for (error, name) in [
        (
            x.index_select(&ids, 0).await.unwrap_err(),
            "clumsy_index_backward_u32_f32",
        ),
        (
            x.scatter(&ids, &y, 0).await.unwrap_err(),
            "clumsy_index_backward_u32_f32",
        ),
        // SAFETY: same immutable, in-bounds IDs as the untracked selection.
        (
            unsafe { x.index_select_unchecked(&ids16, 0).await }.unwrap_err(),
            "clumsy_validate_indices_u16",
        ),
        (
            bf.with_grad_dtype(DType::BF16)?
                .index_add(&ids8, &bf.with_grad()?, 0)
                .await
                .unwrap_err(),
            "clumsy_cast_f32_bf16",
        ),
    ] {
        assert_eq!(
            error.downcast_ref::<UnsupportedOperation>().map(|e| e.operation),
            Some(name),
            "{error:#}"
        );
    }
    Ok(())
}
