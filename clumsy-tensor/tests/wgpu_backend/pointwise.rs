//! One typed list for the pointwise inventory and public Vulkan execution.
use super::*;
use clumsy_compute::{
    F8E4M3FN,
    F8E5M2,
    Scalar,
    ops::{
        Add,
        BitAnd,
        BitOr,
        Div,
        Equal,
        Fma,
        Greater,
        GreaterEqual,
        Less,
        LessEqual,
        Maximum,
        Minimum,
        Mul,
        NotEqual,
        Policy,
        Sub,
    },
};
use clumsy_kernels::{
    binary::{
        BinaryKernel,
        accumulate::{
            AccumulateKernel,
            transpose::TransposeKernel,
        },
        backward::{
            MulBackwardKernel,
            division::DivBackwardKernel,
            transpose::TransposeMulKernel,
        },
    },
    ternary::{
        WhereKernel,
        clamp::{
            ClampKernel,
            backward::{
                ClampBackwardKernel,
                transpose::TransposeClampKernel,
            },
        },
        fma::FmaKernel,
    },
};
use clumsy_tensor::{
    GradStore,
    operation,
};
use coverage::Routes;
use futures_util::{
    FutureExt,
    future::LocalBoxFuture,
};

type Apply = dyn Fn(&[Tensor]) -> LocalBoxFuture<'_, Result<Tensor>>;

struct Case {
    entries: [&'static str; 2],
    inputs: Box<[DType]>,
    differentiate: bool,
    apply: Box<Apply>,
}

#[derive(Default)]
struct Matrix {
    binary: Routes,
    ternary: Routes,
    cases: Vec<Case>,
}

fn shaders<A, W>(routes: &mut Routes, entries: [TypedKernel<A, W>; 2], route: &'static str) -> [&'static str; 2] {
    entries.map(|entry| {
        assert!(
            entry.shader_form().is_some() && entry.admission().is_some(),
            "{}",
            entry.name()
        );
        routes.insert(entry.name(), route);
        entry.name()
    })
}

fn writes<A>(
    routes: &mut Routes,
    [flat, inline, external]: [TypedKernel<A, MapWork>; 3],
    route: &'static str,
) -> [&'static str; 2] {
    routes.insert(
        external.name(),
        "alternative: native destination writer with external axes",
    );
    shaders(routes, [flat, inline], route)
}

impl Matrix {
    fn binary<T: TensorElement, R: TensorElement, Op: BinaryKernel<T, R> + 'static>(&mut self, op: Op)
    where
        Op::Output: TensorElement,
    {
        let [flat, tiles, external] = Op::KERNELS;
        let entries = shaders(&mut self.binary, [flat, Op::INLINE_GRID_STRIDE1], "Tensor::map_binary");
        for entry in [
            Some(tiles),
            Some(external),
            Some(Op::INLINE_GRID_STRIDE2),
            Op::PACKET128,
        ]
        .into_iter()
        .flatten()
        {
            self.binary
                .insert(entry.name(), "alternative: native BinaryRecipe planner");
        }
        self.cases.push(Case {
            entries,
            inputs: Box::new([T::DTYPE, R::DTYPE]),
            differentiate: matches!(Op::Output::DTYPE, DType::F32 | DType::F64 | DType::BF16),
            apply: Box::new(move |x| async move { x[0].map_binary(&x[1], &op).await }.boxed_local()),
        });
    }

    fn select<I: TensorElement + WhereKernel<T>, T: TensorElement>(&mut self) {
        self.ternary
            .insert(I::KERNEL.name(), "alternative: native where_cond planner");
        self.cases.push(Case {
            entries: shaders(
                &mut self.ternary,
                [I::CONTIGUOUS, I::INLINE_GRID_STRIDE1],
                "Tensor::where_cond",
            ),
            inputs: Box::new([I::DTYPE, T::DTYPE, T::DTYPE]),
            differentiate: matches!(T::DTYPE, DType::F32 | DType::F64 | DType::BF16),
            apply: Box::new(|x| x[0].where_cond(&x[1], &x[2]).boxed_local()),
        });
    }

    fn fma<T: TensorElement + FmaKernel>(&mut self) {
        self.ternary.insert(T::KERNEL.name(), "alternative: native Fma planner");
        self.cases.push(Case {
            entries: shaders(
                &mut self.ternary,
                [T::CONTIGUOUS, T::INLINE_GRID_STRIDE1],
                "operation::invoke(Fma)",
            ),
            inputs: Box::new([T::DTYPE; 3]),
            differentiate: true,
            apply: Box::new(|x| operation::invoke(Fma(Policy::Full), x.try_into().unwrap()).boxed_local()),
        });
    }

    fn clamp<T: TensorElement + ClampKernel>(&mut self) {
        self.cases.push(Case {
            entries: shaders(&mut self.ternary, [T::KERNEL; 2], "Tensor::clamp"),
            inputs: Box::new([T::DTYPE; 3]),
            differentiate: T::DTYPE != DType::F16,
            apply: Box::new(|x| x[0].clamp(&x[1], &x[2]).boxed_local()),
        });
    }

    fn accumulate<T: TensorElement + AccumulateKernel + TransposeKernel>(&mut self) {
        self.binary.insert(
            T::TRANSPOSE.name(),
            "alternative: native TensorMut::add_assign transpose",
        );
        self.cases.push(Case {
            entries: writes(&mut self.binary, T::KERNELS, "TensorMut::add_assign"),
            inputs: Box::new([T::DTYPE; 2]),
            differentiate: false,
            apply: Box::new(|x| {
                async move {
                    let mut target = TensorMut::copy(&x[0]).await?;
                    let alias = target.to_tensor();
                    target.add_assign(&x[1]).await?;
                    Ok(alias)
                }
                .boxed_local()
            }),
        });
    }

    fn gradients<
        S: TensorElement,
        G: TensorElement,
        D: TensorElement + TransposeMulKernel<S, G> + DivBackwardKernel<S, G> + TransposeClampKernel<S, G>,
    >(
        &mut self,
    ) {
        writes(&mut self.binary, <D as MulBackwardKernel<S, G>>::KERNELS, "Mul VJP");
        writes(&mut self.binary, <D as DivBackwardKernel<S, G>>::KERNELS, "Div RHS VJP");
        writes(
            &mut self.ternary,
            <D as ClampBackwardKernel<S, G>>::KERNELS,
            "clamp VJP",
        );
        self.binary.insert(
            <D as TransposeMulKernel<S, G>>::TRANSPOSE.name(),
            "alternative: native Mul VJP transpose",
        );
        self.ternary.insert(
            <D as TransposeClampKernel<S, G>>::TRANSPOSE.name(),
            "alternative: native clamp VJP transpose",
        );
    }
}

fn cases() -> Matrix {
    let mut m = Matrix::default();
    macro_rules! numeric {
        ($($t:ty),+) => {$(
            m.binary::<$t, $t, _>(Add);
            m.binary::<$t, $t, _>(Sub);
            m.binary::<$t, $t, _>(Mul);
            m.binary::<$t, $t, _>(Div::default());
            m.clamp::<$t>();
        )+};
    }
    numeric!(f32, f64, BF16, F16);
    m.binary::<BF16, f32, _>(Add);
    m.binary::<u8, u8, _>(BitAnd);
    m.binary::<u8, u8, _>(BitOr);
    macro_rules! ordered {
        ($($t:ty),+) => {$(
            m.binary::<$t, $t, _>(Minimum);
            m.binary::<$t, $t, _>(Maximum);
            m.binary::<$t, $t, _>(Equal);
            m.binary::<$t, $t, _>(NotEqual);
            m.binary::<$t, $t, _>(Less);
            m.binary::<$t, $t, _>(LessEqual);
            m.binary::<$t, $t, _>(Greater);
            m.binary::<$t, $t, _>(GreaterEqual);
            m.select::<u8, $t>();
            m.select::<u16, $t>();
            m.select::<u32, $t>();
            m.select::<i64, $t>();
        )+};
    }
    ordered!(f32, f64, BF16, F16, u8, u16, u32, i64);
    m.fma::<f32>();
    m.fma::<f64>();
    m.fma::<F8E4M3FN>();
    m.fma::<F8E5M2>();
    m.accumulate::<f32>();
    m.accumulate::<f64>();
    m.accumulate::<BF16>();
    m.gradients::<f32, f32, f32>();
    m.gradients::<f64, f64, f64>();
    m.gradients::<BF16, BF16, BF16>();
    m.gradients::<BF16, f32, f32>();
    m.gradients::<BF16, f32, BF16>();
    m
}

#[test]
#[ignore = "requires unfiltered binary and ternary xtask spirv builds and their CLUMSY_KERNEL_BUNDLE"]
fn inventory() -> Result<()> {
    let matrix = cases();
    coverage::verify(&clumsy_kernels::BINARY, matrix.binary)?;
    coverage::verify(&clumsy_kernels::TERNARY, matrix.ternary)
}

// Powers of two for divisors make the Full results and both division partials
// exact. Include ties, reversed bounds, and zero and non-unit integer masks.
async fn input(dtype: DType, slot: usize) -> Result<Tensor> {
    let pattern = match slot {
        0 => &[-2., 0., 1., 2., 3., 4., 5.],
        1 => &[1., 2., 4., 2., 1., 4., 1.],
        2 => &[4., 3., 2., 1., 2., 4., 5.],
        _ => &[-0.25f32, -0.5, 0.25, 0.75, -1., 1., 0.5],
    };
    let values: Vec<_> = pattern.iter().copied().cycle().take(264).collect();
    Tensor::from_slice(&values, &[values.len()])?.to_dtype(dtype).await
}

#[derive(Clone, Copy, Debug)]
enum Layout {
    Flat,
    Inline,
    Broadcast,
    Packed,
}

impl Layout {
    fn view(self, source: &Tensor, offset: usize, row: bool) -> Result<Tensor> {
        let layout = match self {
            Self::Flat => DynLayout::contiguous(&[73])?,
            Self::Inline => DynLayout::strided(&[73], &[2])?,
            Self::Broadcast if row => DynLayout::strided(&[5], &[2])?,
            Self::Broadcast => DynLayout::strided(&[15, 5], &[11, 2])?,
            Self::Packed => DynLayout::strided(&[2; 7], &[2, 4, 8, 16, 32, 64, 128])?,
        };
        source.view(layout, offset)
    }
}

async fn run(case: &Case, owner: &Device, layout: Layout, bf16_grads: [DType; 3]) -> Result<()> {
    let entry = case.entries[usize::from(matches!(layout, Layout::Inline | Layout::Broadcast))];
    eprintln!("WGPU_POINTWISE case={entry} {layout:?} bf16_grads={bf16_grads:?}");
    let mut cpu = Vec::new();
    let mut gpu = Vec::new();
    for (slot, &dtype) in case.inputs.iter().enumerate() {
        let source = input(dtype, slot).await?;
        let leaf = |source: &Tensor| -> Result<Tensor> {
            let view = layout.view(source, slot + 1, slot == 1)?;
            if !case.differentiate {
                return Ok(view);
            }
            match dtype {
                DType::F64 | DType::F32 => view.with_grad_dtype(dtype),
                DType::F8E4M3FN | DType::F8E5M2 => view.with_grad_dtype(DType::F32),
                DType::BF16 => view.with_grad_dtype(bf16_grads[slot]),
                _ => Ok(view), // integer mask
            }
        };
        cpu.push(leaf(&source)?);
        gpu.push(leaf(&source.to_device(owner).await?)?);
    }
    let expected = (case.apply)(&cpu).await?;
    let actual = (case.apply)(&gpu).await?;
    assert!(actual.device().same_device(&owner.as_ref()));
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(
        to_le_bytes(&actual.detach().to_device(&Device::Cpu).await?).await?,
        to_le_bytes(&expected.detach()).await?,
        "{entry}"
    );
    assert_eq!(actual.requires_grad(), case.differentiate);
    if !case.differentiate {
        return Ok(());
    }
    let seeds = input(expected.gradient_spec().unwrap().dtype(), 3).await?;
    let moved = seeds.to_device(owner).await?;
    let (mut reference, mut gradients) = (GradStore::new(), GradStore::new());
    for offset in [1, 2] {
        reference
            .accumulate(&expected, Some(&layout.view(&seeds, offset, false)?))
            .await?;
        gradients
            .accumulate(&actual, Some(&layout.view(&moved, offset, false)?))
            .await?;
        for (host, device) in cpu.iter().zip(&gpu).filter(|(x, _)| x.requires_grad()) {
            let value = gradients.get(device)?.unwrap();
            assert_eq!(value.dtype(), host.gradient_spec().unwrap().dtype());
            coverage::compare(value, reference.get(host)?.unwrap(), owner, true).await?;
        }
    }
    Ok(())
}

fn vulkan(families: &[&'static str]) -> Result<Device> {
    let owner = device()?;
    let Device::Dynamic(dynamic) = &owner else {
        unreachable!()
    };
    assert!(
        clumsy_wgpu_backend::device_features(dynamic.erased())
            .unwrap()
            .contains(clumsy_wgpu_backend::SHADER_PASSTHROUGH)
    );
    log_shaders(&owner, families);
    Ok(owner)
}

// No ordinary Add to hide a missing accumulation launch; no direct VJPs
// to hide a missing composition. Check the embedded family, not just the store.
#[clumsy_compute_macros::test]
#[ignore = "requires the ten-entry diagnostic binary bundle, data and Vulkan Float64"]
async fn filtered_binary() -> Result<()> {
    let owner = vulkan(&["binary"])?;
    let mut matrix = Matrix::default();
    matrix.accumulate::<f32>();
    matrix.accumulate::<f64>();
    matrix.accumulate::<BF16>();
    matrix.binary::<f32, f32, _>(Mul);
    matrix.binary::<f32, f32, _>(Div::default());
    let mut expected = matrix.cases.iter().flat_map(|case| case.entries).collect::<Vec<_>>();
    expected.sort_unstable();
    let shaders = clumsy_kernels::catalogue::with_variant(&clumsy_kernels::BINARY, clumsy_wgpu_backend::KEY, |_, v| {
        v.and_then(clumsy_kernels::Variant::shaders)
    })
    .unwrap();
    assert_eq!(shaders.entries.iter().map(|e| e.name).collect::<Vec<_>>(), expected);
    for case in matrix.cases {
        for layout in [Layout::Flat, Layout::Inline] {
            run(&case, &owner, layout, [DType::BF16; 3]).await?;
        }
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V with Float64 and the binary, ternary, unary and data families"]
async fn matrix() -> Result<()> {
    if clumsy_compute::math::ALGEBRAIC_ON_ACCURATE {
        anyhow::bail!("the division RHS kernels require ordered Full division");
    }
    let owner = vulkan(&["binary", "ternary"])?;
    for case in cases().cases {
        for layout in [Layout::Flat, Layout::Inline] {
            run(&case, &owner, layout, [DType::BF16; 3]).await?;
            if case.differentiate && case.inputs.contains(&DType::BF16) {
                run(&case, &owner, layout, [DType::F32; 3]).await?;
                if case.inputs[1] == DType::BF16 {
                    // A wide seed can also feed a narrow RHS destination.
                    run(&case, &owner, layout, [DType::F32, DType::BF16, DType::F32]).await?;
                }
            }
        }
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires the WGPU binary, ternary and data families"]
async fn boundaries() -> Result<()> {
    let owner = device()?;
    let mut target = TensorMut::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], &owner).await?;
    let alias = target.to_tensor();
    let error = target.add_assign(&alias.permute(&[1, 0])?).await.unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::AliasedMutation));
    target.add_assign(&alias).await?;
    assert_eq!(f32_values(&alias).await?, [2., 4., 6., 8.]);
    let local = Tensor::from_slice(&[1f32], &[1])?;
    let error = alias.clamp(&local, &alias).await.unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::BackendMismatch));

    let half = Tensor::from_slice_on(&[F16::from_f32(1.)], &[1], &owner).await?;
    let error = half.with_grad()?.clamp(&half, &half).await.unwrap_err();
    assert!(
        matches!(
            error.downcast_ref::<TensorError>(),
            Some(TensorError::UnsupportedOperation { dtype: DType::F16, .. })
        ),
        "{error:#}"
    );

    let wide = Tensor::from_slice_on(&[1f64, 2.], &[2], &owner).await?;
    let Device::Dynamic(dynamic) = &owner else {
        unreachable!()
    };
    if !clumsy_wgpu_backend::device_features(dynamic.erased())
        .unwrap()
        .intersects(clumsy_wgpu_backend::OPTIONAL_SHADER_FEATURES)
    {
        for error in [
            wide.mul(&wide).await.unwrap_err(),
            wide.clamp(&wide, &wide).await.unwrap_err(),
        ] {
            assert!(error.is::<UnsupportedOperation>(), "{error:#}");
        }
    }
    owner.synchronize().await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V, Float64 and F32 axis reductions"]
async fn broadcast_and_packing() -> Result<()> {
    let owner = vulkan(&["binary", "ternary"])?;
    // The F64 forward entry does not supply an F64 broadcast reduction.
    let wide = Tensor::from_slice_on(&[1f64, 2.], &[2], &owner).await?;
    let scalar = wide.view(DynLayout::contiguous(&[1])?, 0)?.with_grad()?;
    let output = wide.clamp(&scalar, &wide).await?;
    let error = GradStore::new().accumulate(&output, Some(&wide)).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<UnsupportedOperation>().map(|e| e.operation),
        Some("F64 sum_to_shape"),
        "{error:#}"
    );
    for case in cases().cases {
        if case.differentiate && case.inputs[1] != DType::F64 {
            run(&case, &owner, Layout::Broadcast, [DType::BF16; 3]).await?;
        }
        run(&case, &owner, Layout::Packed, [DType::BF16; 3]).await?;
    }
    owner.synchronize().await
}
