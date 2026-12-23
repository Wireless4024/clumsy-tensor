//! Public DATA routes, including the same cast table used by Tensor dispatch.
use super::*;
use clumsy_compute::{
    Scalar,
    element::packet::BoundAxes,
    encoding::{
        BlockScaledF8E4M3FN,
        ScaledF8E4M3FN,
        ScaledF8E5M2,
        codec::{
            DecodeKernel,
            EncodeKernel,
        },
    },
};
use clumsy_kernels::data::{
    arguments::{
        CopyKernel,
        FillKernel,
        RandomKernel,
    },
    block_codec::{
        Codecs,
        Fp8BlockEncodeKernel,
        clumsy_fp8_e5m2_peak,
        clumsy_fp8_e5m2_to_e4,
        clumsy_fp8_header,
    },
    cast::CastKernel,
    dropout::DropoutKernel,
    row_sort::RowSortKernel,
};
use clumsy_tensor::{
    GradStore,
    Sort,
    SortOrder,
    operation::sorting,
};
use coverage::Routes;

fn casts() -> [(DType, DType, &'static str); 216] {
    macro_rules! pairs {
        ($($s:ident : $S:ty => [$($d:ident : $D:ty),+ $(,)?]);+ $(;)?) => {
            [$($( (<$S as Scalar>::DTYPE, <$D as Scalar>::DTYPE, <$S as CastKernel<$D>>::KERNEL.name()), )+)+]
        };
    }
    clumsy_kernels::data::cast_pairs!(pairs)
}

fn words<T>(routes: &mut Routes)
where
    T: FillKernel + CopyKernel + CopyKernel<Axes<2, 4>> + CopyKernel<BoundAxes<2>>,
{
    routes.insert(<T as FillKernel>::KERNEL.name(), "full and fill");
    routes.insert(<T as CopyKernel>::KERNEL.name(), "flat copy");
    routes.insert(<T as CopyKernel<Axes<2, 4>>>::KERNEL.name(), "inline copy");
    routes.insert(<T as CopyKernel<BoundAxes<2>>>::KERNEL.name(), "external axes copy");
}

fn random<T: RandomKernel>(routes: &mut Routes) {
    routes.insert(T::UNIFORM.name(), "Rng::uniform");
    routes.insert(T::NORMAL.name(), "Rng::normal");
}

fn codecs<T>(routes: &mut Routes)
where
    T: EncodeKernel<ScaledF8E4M3FN, Codecs>
        + EncodeKernel<ScaledF8E5M2, Codecs>
        + Fp8BlockEncodeKernel
        + DecodeKernel<ScaledF8E4M3FN, Codecs>
        + DecodeKernel<ScaledF8E5M2, Codecs>
        + DecodeKernel<BlockScaledF8E4M3FN, Codecs>,
{
    for name in [
        <T as EncodeKernel<ScaledF8E4M3FN, Codecs>>::ENCODE.name(),
        <T as EncodeKernel<ScaledF8E5M2, Codecs>>::ENCODE.name(),
    ] {
        routes.insert(name, "quantize_with");
    }
    routes.insert(T::FP8_BLOCK_ENCODE.name(), "quantize_fp8_{block,group,row}wise");
    for name in [
        <T as DecodeKernel<ScaledF8E4M3FN, Codecs>>::DECODE.name(),
        <T as DecodeKernel<ScaledF8E5M2, Codecs>>::DECODE.name(),
        <T as DecodeKernel<BlockScaledF8E4M3FN, Codecs>>::DECODE.name(),
    ] {
        routes.insert(name, "dequantize");
    }
}

#[test]
#[ignore = "requires the all-generated data inventory and embedded bundle"]
fn inventory() -> Result<()> {
    let mut routes = Routes::new();
    for (_, _, name) in casts() {
        routes.insert(name, "to_dtype");
    }
    words::<u8>(&mut routes);
    words::<u16>(&mut routes);
    words::<u32>(&mut routes);
    words::<u64>(&mut routes);
    random::<f32>(&mut routes);
    random::<f64>(&mut routes);
    random::<BF16>(&mut routes);
    for name in [
        <f32 as DropoutKernel>::KERNEL.name(),
        <f64 as DropoutKernel>::KERNEL.name(),
        <F16 as DropoutKernel>::KERNEL.name(),
        <BF16 as DropoutKernel>::KERNEL.name(),
    ] {
        routes.insert(name, "dropout and replay (VJP in F32/F64)");
    }
    for name in [
        u8::ARGSORT.name(),
        u16::ARGSORT.name(),
        u32::ARGSORT.name(),
        i64::ARGSORT.name(),
        F16::ARGSORT.name(),
        BF16::ARGSORT.name(),
    ] {
        routes.insert(name, "argsort / sort");
    }
    for name in [u32::KEYS.name(), i64::KEYS.name()] {
        routes.insert(name, "sort_values keys only");
    }
    codecs::<f32>(&mut routes);
    codecs::<F16>(&mut routes);
    codecs::<BF16>(&mut routes);
    routes.insert(clumsy_fp8_header::TYPED.name(), "internal: Fp8Scale::AbsMax header");
    for name in [clumsy_fp8_e5m2_peak::TYPED.name(), clumsy_fp8_e5m2_to_e4::TYPED.name()] {
        routes.insert(name, "internal: paged FP8 attention's fp8_to_e4");
    }
    coverage::verify(&clumsy_kernels::DATA, routes, &[])
}

async fn exact(cpu: &Tensor, gpu: &Tensor, owner: &Device) -> Result<()> {
    assert!(gpu.device().same_device(&owner.as_ref()));
    assert_eq!(cpu.shape(), gpu.shape());
    assert_eq!(cpu.dtype(), gpu.dtype());
    assert_eq!(to_le_bytes(cpu).await?, to_le_bytes(gpu).await?);
    Ok(())
}

async fn tracked(cpu: &Tensor, gpu: &Tensor, expected: Tensor, actual: Tensor) -> Result<()> {
    let owner = gpu.device().to_owned();
    exact(&expected, &actual, &owner).await?;
    let (mut reference, mut gradients) = (GradStore::new(), GradStore::new());
    for (seed, moved) in coverage::stepped_seeds(&expected, &owner).await? {
        reference.accumulate(&expected, Some(&seed)).await?;
        gradients.accumulate(&actual, Some(&moved)).await?;
        exact(reference.get(cpu)?.unwrap(), gradients.get(gpu)?.unwrap(), &owner).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn conversions() -> Result<()> {
    let owner = vulkan(&["data"])?;
    let values = [
        -5.5f32, -2.25, -0., 0.25, 0.5, 1., 1.5, 2., 3.5, 5., 6., 42., 127.5, 255., 256., 1023.,
    ];
    let base = Tensor::from_slice(&values, &[16])?;
    for (from, to, name) in casts() {
        if (from, to) == (DType::F16, DType::F64) {
            continue; // mixed_precision_cast needs independent denormal modes.
        }
        let source = base.to_dtype(from).await?;
        let view = |t: &Tensor| t.view(DynLayout::contiguous(&[3, 5])?, 1);
        let cpu = view(&source)?.to_dtype(to).await?;
        let gpu = view(&source.to_device(&owner).await?)?.to_dtype(to).await?;
        assert!(gpu.device().same_device(&owner.as_ref()));
        assert_eq!(gpu.dtype(), to);
        assert_eq!(to_le_bytes(&cpu).await?, to_le_bytes(&gpu).await?, "{name}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V, Float64 and independent F16/F64 denormal modes"]
async fn mixed_precision_cast() -> Result<()> {
    let owner = vulkan(&["data", "binary"])?;
    let half = Tensor::from_slice(&[0u16, 1, 0x8001, 0x8000, 0x7bff, 0x0400, 0x3c00], &[7])?.reinterpret(DType::F16)?;
    let leaf = |t: &Tensor| t.narrow(0, 1, 5)?.with_grad();
    let (cpu, gpu) = (leaf(&half)?, leaf(&half.to_device(&owner).await?)?);
    tracked(
        &cpu,
        &gpu,
        cpu.to_dtype(DType::F64).await?,
        gpu.to_dtype(DType::F64).await?,
    )
    .await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn copies_and_cast_gradients() -> Result<()> {
    let owner = vulkan(&["data", "binary"])?;
    let values: Vec<_> = (0..99).map(|i| (i % 39) as f32 - 17.25).collect();
    let base = Tensor::from_slice(&values, &[99])?;
    for dtype in [DType::I8, DType::I16, DType::F32, DType::F64] {
        let source = base.to_dtype(dtype).await?;
        let moved = source.to_device(&owner).await?;
        for dims in [&[3usize, 31][..], &[2, 2, 2, 3, 4]] {
            let turn = |t: &Tensor| {
                t.view(DynLayout::contiguous(dims)?, 1)?
                    .permute(&(0..dims.len()).rev().collect::<Vec<_>>())
            };
            let (cpu, gpu) = (turn(&source)?, turn(&moved)?);
            let copy = gpu.copy().await?;
            assert!(!copy.shares_storage(&gpu));
            exact(&cpu.copy().await?, &copy, &owner).await?;
        }
    }
    for from in [
        DType::F32,
        DType::F64,
        DType::F16,
        DType::BF16,
        DType::F8E4M3FN,
        DType::F8E5M2,
    ] {
        let source = base.to_dtype(from).await?;
        let leaf = |t: &Tensor| t.view(DynLayout::strided(&[3, 7], &[1, 5])?, 1)?.with_grad();
        let (cpu, gpu) = (leaf(&source)?, leaf(&source.to_device(&owner).await?)?);
        tracked(&cpu, &gpu, cpu.copy().await?, gpu.copy().await?).await?;
        for to in [DType::F32, DType::F64, DType::BF16] {
            if to != from && (to != DType::BF16 || from == DType::F32) && (from, to) != (DType::F16, DType::F64) {
                tracked(&cpu, &gpu, cpu.to_dtype(to).await?, gpu.to_dtype(to).await?).await?;
            }
        }
    }
    // The declared leaf gradient, not the leaf's storage, selects the reverse cast.
    for (from, to, grad) in [
        (DType::BF16, DType::F32, DType::BF16),
        (DType::BF16, DType::F64, DType::BF16),
        (DType::F32, DType::BF16, DType::F64),
    ] {
        let source = base.to_dtype(from).await?;
        let cpu = source.with_grad_dtype(grad)?;
        let gpu = source.to_device(&owner).await?.with_grad_dtype(grad)?;
        tracked(&cpu, &gpu, cpu.to_dtype(to).await?, gpu.to_dtype(to).await?).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn dropout_gradients() -> Result<()> {
    let owner = vulkan(&["data", "binary"])?;
    let values: Vec<_> = (0..280).map(|i| (i % 17) as f32 - 7.5).collect();
    let base = Tensor::from_slice(&values, &[7, 40])?;
    for dtype in [DType::F32, DType::F64, DType::BF16, DType::F16] {
        let source = base.to_dtype(dtype).await?;
        let leaf = |t: &Tensor| t.narrow(1, 1, 37)?.permute(&[1, 0])?.with_grad();
        let (cpu, gpu) = (leaf(&source)?, leaf(&source.to_device(&owner).await?)?);
        let rng = Rng::new(0x1234_5678_9abc_def0);
        for p in [0.3, 1.] {
            let (actual, replay) = rng.dropout(&gpu, p).await?;
            tracked(&cpu, &gpu, replay.apply(&cpu).await?, actual).await?;
        }
        let high = DropoutReplay::new(rng.seed(), (1 << 42) + 3, gpu.numel(), 0.5)?;
        tracked(&cpu, &gpu, high.apply(&cpu).await?, high.apply(&gpu).await?).await?;
        assert_eq!(rng.position(), 1);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V DATA and INDEXING"]
async fn sorting_rows() -> Result<()> {
    let owner = vulkan(&["data", "indexing", "binary"])?;
    let values: Vec<_> = (0..70 * 7).map(|i| (i % 13) as f32 - 6.).collect();
    let base = Tensor::from_slice(&values, &[7, 70])?;
    for dtype in [DType::U8, DType::U16, DType::U32, DType::I64, DType::F16, DType::BF16] {
        let source = match dtype {
            DType::I64 => {
                let keys: Vec<_> = (0..490).map(|i| ((i % 11 - 5i64) << 48) + i % 3).collect();
                Tensor::from_slice(&keys, &[7, 70])?
            }
            DType::F16 | DType::BF16 => {
                // Both encodings distinguish signed zeros and order NaNs by their bits.
                let bits = [0xffc1u16, 0, 0x8000, 0x7fc2, 0x7fc1, 0x8000, 0x3c00];
                Tensor::from_slice(&bits.repeat(70), &[7, 70])?.reinterpret(dtype)?
            }
            _ => base.to_dtype(dtype).await?,
        };
        let view = |t: &Tensor| t.view(DynLayout::contiguous(&[7, 67])?, 1);
        let cpu = view(&source)?;
        let gpu = view(&source.to_device(&owner).await?)?;
        for (dim, order) in [(0, SortOrder::Desc), (1, SortOrder::Asc)] {
            let options = Sort {
                order,
                ..Sort::default()
            };
            let (values, indices) = sorting::sort(&cpu, dim, options).await?;
            let (sorted, permutation) = sorting::sort(&gpu, dim, options).await?;
            exact(&indices, &permutation, &owner).await?;
            exact(&values, &sorted, &owner).await?;
            exact(&values, &sorting::sort_values(&gpu, dim, options).await?, &owner).await?;
        }
        if dtype == DType::BF16 {
            for grad in [DType::F32, DType::BF16] {
                let (cpu, gpu) = (cpu.with_grad_dtype(grad)?, gpu.with_grad_dtype(grad)?);
                tracked(
                    &cpu,
                    &gpu,
                    sorting::sort_values(&cpu, 0, Sort::default()).await?,
                    sorting::sort_values(&gpu, 0, Sort::default()).await?,
                )
                .await?;
            }
        }
    }
    for dtype in [DType::F32, DType::F64] {
        let source = base.to_dtype(dtype).await?.to_device(&owner).await?;
        let error = sorting::argsort(&source, 1, Sort::default()).await.unwrap_err();
        assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a filtered DATA bundle with dropout_bf16 and cast_f32_bf16 only"]
async fn filtered_backward() -> Result<()> {
    let owner = vulkan(&["data"])?;
    let input = Tensor::from_slice_on(&[1f32, -2., 3.], &[3], &owner).await?;
    let narrow = input.to_dtype(DType::BF16).await?;
    let rng = Rng::new(33);
    rng.dropout(&narrow, 0.5).await?;
    for (error, name) in [
        (
            rng.dropout(&narrow.with_grad()?, 0.5).await.unwrap_err(),
            "clumsy_dropout_f32",
        ),
        (
            input.with_grad()?.to_dtype(DType::BF16).await.unwrap_err(),
            "clumsy_cast_bf16_f32",
        ),
    ] {
        assert_eq!(error.downcast_ref::<UnsupportedOperation>().unwrap().operation, name);
    }
    assert_eq!(rng.position(), 1);
    Ok(())
}
