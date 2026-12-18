use super::*;
use crate::spec::services;
use crate::{
    DType,
    Device,
    Result,
    TensorMut,
};
use clumsy_compute::ops::UMul;
use std::{
    cell::Cell,
    future::Future,
    rc::Rc,
};

#[clumsy_compute_macros::test]
async fn structural_zeros_preserve_accumulation_windows_and_symbolic_intermediates() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], &[2])?.with_grad()?;
    let unused = Tensor::from_slice(&[1f64], &[])?.with_grad()?;
    let root = x.mul(&x).await?;
    let mut store = GradStore::new();
    no_grad(store.window(async |store| run(&root, None, store, true).await)).await?;
    assert_eq!(store.get(&x)?.unwrap().as_slice::<f64>()?, [0.; 2]);
    assert!(store.get(&unused)?.is_none());
    let held = store.get(&x)?.unwrap().clone();
    store.reset();
    x.apply(UMul(3f64)).await?.backward_into(None, &mut store).await?;
    no_grad(store.window(async |store| run(&root, None, store, true).await)).await?;
    assert_eq!(store.get(&x)?.unwrap().as_slice::<f64>()?, [3.; 2]);
    unused.backward_into(None, &mut store).await?;
    assert_eq!(store.len()?, 2);
    assert_eq!(held.as_slice::<f64>()?, [3.; 2]);
    let negative = Tensor::from_slice(&[-3f64; 2], &[2])?;
    x.backward_into(Some(&negative), &mut store).await?;
    assert_eq!(store.get(&x)?.unwrap().as_slice::<f64>()?, [0.; 2]);
    let middle = x.copy().await?;
    let mut pending = GradStore::new();
    pending
        .window(async |pending| {
            pending.zero(&middle, false).await?;
            assert!(matches!(pending.slots[&middle.id().unwrap()].value, Gradient::Zero));
            pending
                .write(&middle, async |target, mode| {
                    assert!(matches!(mode, unary::WriteMode::Overwrite));
                    target.fill(-0f64).await
                })
                .await
        })
        .await?;
    assert!(
        pending
            .get(&middle)?
            .unwrap()
            .as_slice::<f64>()?
            .iter()
            .all(|value| value.to_bits() == (-0f64).to_bits())
    );
    let empty = Tensor::from_slice::<f32>(&[], &[2, 0])?.with_grad_dtype(DType::F64)?;
    no_grad(store.window(async |store| run(&empty, None, store, true).await)).await?;
    assert_eq!(store.get(&empty)?.unwrap().numel(), 0);
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Failure {
    None,
    Error,
    Panic,
}
#[derive(Debug)]
struct FailingRule {
    failure: Rc<Cell<Failure>>,
}
impl unary::Rule for FailingRule {
    fn name(&self) -> &'static str {
        "test.partial-writer"
    }
    fn backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        target: &mut TensorMut,
        mode: unary::WriteMode,
    ) -> Result<()> {
        // This private rule is a synchronous CPU kernel leaf, not Tensor orchestration.
        let mut storage = target.storage().write()?;
        let output = storage.cpu_mut("test.partial-writer")?.as_mut_ptr().cast::<f64>();
        for i in 0..target.numel() {
            let value = match self.failure.get() {
                Failure::Error | Failure::Panic => 7f64,
                Failure::None => match mode {
                    unary::WriteMode::Overwrite => 2f64,
                    // SAFETY: x is an F64 leaf, so `output` is the base of its f64-aligned, initialized gradient
                    // destination under the held write guard, and i < target.numel() stays inside that allocation.
                    unary::WriteMode::Add => (unsafe { *output.add(i) }) + 2f64,
                },
            };
            // SAFETY: the held write guard gives exclusive access to x's f64 gradient destination, and
            // i < target.numel() stays inside that f64-aligned allocation.
            unsafe {
                output.add(i).write(value);
            }
        }
        match self.failure.get() {
            Failure::Error => anyhow::bail!("injected error after a write"),
            Failure::Panic => panic!("injected unwind after a write"),
            Failure::None => Ok(()),
        }
    }
}

#[clumsy_compute_macros::test]
async fn failed_writes_reject_reads_until_full_window_redo() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], &[2])?.with_grad()?;
    let a = x.apply(UMul(3f64)).await?;
    let failure = Rc::new(Cell::new(Failure::None));
    let b = builtin::unary(
        no_grad(x.apply(UMul(2f64))).await?,
        &x,
        FailingRule {
            failure: failure.clone(),
        },
        services::<f64>(),
    )?;
    let mut store = GradStore::new();
    for kind in [Failure::Error, Failure::Panic] {
        store.reset();
        a.backward_into(None, &mut store).await?;
        failure.set(kind);
        let failed = {
            let mut work = std::pin::pin!(b.backward_into(None, &mut store));
            std::future::poll_fn(|cx| {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work.as_mut().poll(cx))) {
                    Ok(poll) => poll.map(Ok),
                    Err(error) => std::task::Poll::Ready(Err(error)),
                }
            })
            .await
        };
        assert!(failed.is_err() || failed.unwrap().is_err());
        assert!(store.get(&x).is_err());
        assert!(store.get(&Tensor::from_slice(&[0f64], &[])?).is_err());
        assert!(store.len().is_err() && store.is_empty().is_err() && store.check_valid().is_err());
        failure.set(Failure::None);
        assert!(b.backward_into(None, &mut store).await.is_err());
        store.reset();
        a.backward_into(None, &mut store).await?;
        b.backward_into(None, &mut store).await?;
        assert_eq!(store.get(&x)?.unwrap().as_slice::<f64>()?, [5.; 2]);
    }
    // An author catching a failed direct write cannot mark the request successful.
    assert!(
        store
            .window(async |store| {
                let _ = store
                    .write(&x, async |target, _| {
                        target.fill(9f64).await?;
                        anyhow::bail!("caught writer error")
                    })
                    .await;
                Ok(())
            })
            .await
            .is_err()
    );
    assert!(store.get(&x).is_err());
    store.clear();
    assert!(store.is_empty()?);
    // Typed service allocation is independent of primal width and owner metadata.
    let spec = crate::GradientSpec::dense::<f64>(&[2], Device::Cpu)?;
    assert_eq!(spec.zeros(None).await?.dtype(), DType::F64);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn derivative_arithmetic_keeps_full_policy_under_configured_defaults() -> Result<()> {
    use crate::capture::test_observer::observe;
    use clumsy_compute::ops::{
        Div,
        Exp,
        Fma,
        Gelu,
        GeluVariant,
        Log,
        Policy,
        Rsqrt,
        Sqrt,
        UDiv,
    };
    if std::env::var_os("CLUMSY_EXPECT_APPROX_DEFAULTS").is_some() {
        assert_eq!(Div::default().0, Policy::Approx);
        assert_eq!(Fma::default().0, Policy::Approx);
        assert_eq!(Sqrt::default().0, Policy::Approx);
    }
    for dtype in [DType::F32, DType::F64] {
        let make = async |data: &[f64]| {
            Tensor::from_slice(data, &[data.len()])?
                .to_dtype(dtype)
                .await?
                .with_grad()
        };
        let x = make(&[0.5, 1.25, 2.]).await?;
        let weight = make(&[1., 0.75, -0.5]).await?;
        let bias = make(&[0.1, -0.2, 0.3]).await?;
        let seed = make(&[0.5, -1., 2.]).await?;
        // Observe operation-owned metadata without enabling forward capture.
        // Public backward/capture admission and constant construction stay intact.
        let (_, forward) = observe(async {
            Ok((
                x.div(&weight).await?,
                crate::operation::invoke(Fma::default(), &[x.clone(), weight.clone(), bias.clone()]).await?,
                x.sqrt().await?,
            ))
        })
        .await?;
        for (kind, policy) in [
            ("clumsy.math.div", Div::default().0),
            ("clumsy.math.fma", Fma::default().0),
            ("clumsy.math.sqrt", Sqrt::default().0),
        ] {
            let nodes: Vec<_> = forward.iter().filter(|node| node.kind == kind).collect();
            assert!(!nodes.is_empty(), "missing configured forward control: {kind}");
            for node in nodes {
                assert_eq!(node.config["policy"], serde_json::to_value(policy)?);
            }
        }
        for policy in [Policy::Full, Policy::Approx] {
            let (_, operations) = observe(x.apply(Sqrt(policy))).await?;
            let roots: Vec<_> = operations
                .iter()
                .filter(|node| node.kind == "clumsy.math.sqrt")
                .collect();
            assert_eq!(roots.len(), 1);
            assert_eq!(roots[0].config["policy"], serde_json::to_value(policy)?);
        }
        for case in 0..10 {
            let mut output = match case {
                0 => x.apply(Log).await,
                1 => x.apply(Sqrt(Policy::Full)).await,
                2 => x.apply(Rsqrt(Policy::Full)).await,
                3 => {
                    let cubic = x.sqr().await?.mul(&x).await?;
                    match dtype {
                        DType::F32 => cubic.apply(UDiv(1.25f32)).await,
                        DType::F64 => cubic.apply(UDiv(1.25f64)).await,
                        _ => unreachable!(),
                    }
                }
                4 => x.div(&weight).await,
                5 => crate::operation::normalization::layer_norm(&x, &weight, &bias, 0.03).await,
                6 => crate::operation::normalization::rms_norm(&x, &weight, 0.03).await,
                7 => x.apply(Exp).await,
                8 => x.apply(Gelu::new(GeluVariant::Tanh)).await,
                9 => x.apply(Sqrt(Policy::Approx)).await,
                _ => unreachable!(),
            }?;
            let input = if case == 4 { &weight } else { &x };
            for order in 1..=3 {
                let (next, operations) = observe(async {
                    let gradients = output.backward_graph_with(&seed).await?;
                    Ok(gradients.get(input)?.expect("nonconstant derivative witness").clone())
                })
                .await?;
                output = next;
                let mut divisions = 0;
                let mut fmas = 0;
                let mut roots = 0;
                let mut reciprocal_roots = 0;
                for node in operations {
                    match node.kind.as_str() {
                        "clumsy.math.div" => divisions += 1,
                        "clumsy.math.fma" => fmas += 1,
                        "clumsy.math.sqrt" => roots += 1,
                        "clumsy.math.rsqrt" => reciprocal_roots += 1,
                        _ => continue,
                    }
                    assert_eq!(
                        node.config["policy"],
                        serde_json::json!("full"),
                        "{dtype:?} case={case} order={order}: {node:?}"
                    );
                }
                if case != 7 {
                    assert!(
                        divisions > 0,
                        "{dtype:?} case={case} order={order}: no division witness"
                    );
                }
                // LayerNorm uses kernel-owned statistics; RMSNorm records its explicit Rsqrt.
                if case == 6 && order == 1 {
                    assert!(reciprocal_roots > 0, "{dtype:?} case={case}: no rsqrt witness");
                }
                if (case == 7 && dtype == DType::F32) || (case == 8 && order == 1) {
                    assert!(fmas > 0, "{dtype:?} case={case} order={order}: no FMA witness");
                }
                println!(
                    "DERIVATIVE_POLICY {dtype:?} case={case} order={order} div={divisions} fma={fmas} sqrt={roots} rsqrt={reciprocal_roots} Full"
                );
            }
        }
        let ties = make(&[2., 2., 2.]).await?;
        for case in 0..4 {
            let output = match case {
                0 => ties.maximum(&ties).await,
                1 => ties.minimum(&ties).await,
                2 => ties.max(.., false).await,
                _ => ties.min(.., false).await,
            }?;
            let (_, operations) = observe(output.backward()).await?;
            let divisions: Vec<_> = operations
                .iter()
                .filter(|node| node.kind == "clumsy.math.div")
                .collect();
            assert_eq!(divisions.len(), 1, "{dtype:?} terminal extrema case={case}");
            assert_eq!(divisions[0].config["policy"], serde_json::json!("full"));
            println!("DERIVATIVE_POLICY {dtype:?} terminal-extrema={case} div=1 Full");
        }
    }
    Ok(())
}
