//! Public one-tensor operations and operation-owned first-order differentiation.
use clumsy_compute::ops::{
    UAdd,
    UDiv,
    UMul,
    UPowf,
    UPowi,
    USub,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    DynLayout,
    Tensor,
    TensorError,
};

#[clumsy_compute_macros::test]
async fn tensor_apply_keeps_parameters_typed_and_preserves_right_operand_order() {
    let x = Tensor::from_slice(&[2.0f32, 4.0, 9.0], &[3]).unwrap();
    assert_eq!(
        x.apply(UAdd(3.0f32)).await.unwrap().as_slice::<f32>().unwrap(),
        [5., 7., 12.]
    );
    assert_eq!(
        x.apply(USub(3.0f32)).await.unwrap().as_slice::<f32>().unwrap(),
        [-1., 1., 6.]
    );
    assert_eq!(
        x.apply(UMul(3.0f32)).await.unwrap().as_slice::<f32>().unwrap(),
        [6., 12., 27.]
    );
    assert_eq!(
        x.apply(UDiv(2.0f32)).await.unwrap().as_slice::<f32>().unwrap(),
        [1., 2., 4.5]
    );
    assert_eq!(
        x.apply(UPowi(3)).await.unwrap().as_slice::<f32>().unwrap(),
        [8., 64., 729.]
    );
    let y = Tensor::from_slice(&[4.0f64, 9.0], &[2])
        .unwrap()
        .apply(UPowf(0.5f64))
        .await
        .unwrap();
    assert_eq!(y.as_slice::<f64>().unwrap(), [2., 3.]);
    let e = x.apply(UAdd(2.0f64)).await.unwrap_err();
    assert!(matches!(
        e.downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedOperation { .. })
    ));
    let wider = x.apply(|v: f32| f64::from(v)).await.unwrap();
    assert_eq!(wider.as_slice::<f64>().unwrap(), [2., 4., 9.]);
    assert_eq!(x.as_slice::<f32>().unwrap(), [2., 4., 9.]);
    assert!(!y.shares_storage(&x));
}

#[clumsy_compute_macros::test]
async fn tensor_views_empty_domains_and_original_input_lifetimes() {
    for (dims, strides) in [
        (vec![0], vec![1]),
        (vec![], vec![]),
        (vec![3, 17], vec![24, 1]),
        (vec![17, 3], vec![1, 24]),
        (vec![3, 17], vec![0, 1]),
        (vec![2; 7], vec![1093, 364, 121, 59, 28, 13, 5]),
    ] {
        let layout = DynLayout::strided(&dims, &strides).unwrap();
        let data: Vec<f64> = (0..layout.span_elements() + 1).map(|i| (i % 9 + 1) as f64).collect();
        let base = Tensor::from_slice(&data, &[data.len()]).unwrap();
        let x = base.view(layout.clone(), 1).unwrap();
        let y = x.apply(UPowf(3.0f64)).await.unwrap();
        assert_eq!(y.layout().dims().collect::<Vec<_>>(), dims);
        assert!(y.layout().is_contiguous());
        assert_eq!(y.start_offset(), 0);
        for (i, got) in y.as_slice::<f64>().unwrap().iter().enumerate() {
            let mut at = i;
            let mut offset = 1;
            for axis in (0..layout.rank()).rev() {
                offset += (at % layout.dim(axis)) * layout.stride(axis);
                at /= layout.dim(axis);
            }
            assert_eq!(*got, data[offset] * data[offset] * data[offset]);
        }
        assert_eq!(base.as_slice::<f64>().unwrap(), data);
    }
}

mod gradients {
    use super::*;
    use clumsy_compute::ops::{
        UnaryBackward,
        UnaryOp,
    };
    use clumsy_tensor::{
        GradStore,
        TensorMut,
        no_grad,
    };
    use std::{
        cell::Cell,
        rc::Rc,
    };

    fn close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= 2e-8 * (1.0 + e.abs()), "{a} != {e}");
        }
    }
    #[clumsy_compute_macros::test]
    async fn all_six_bound_rules_are_dispatched_without_tensor_formulas() {
        let x = Tensor::from_slice(&[-2.0f64, 0.5, 3.0], &[3])
            .unwrap()
            .with_grad()
            .unwrap();
        let seed = Tensor::from_slice(&[1.0f64, 2.0, -1.0], &[3]).unwrap();
        let ys = [
            x.apply(UAdd(7.0)).await.unwrap(),
            x.apply(USub(7.0)).await.unwrap(),
            x.apply(UMul(7.0)).await.unwrap(),
            x.apply(UDiv(2.0)).await.unwrap(),
            x.apply(UPowf(3.0)).await.unwrap(),
            x.apply(UPowi(3)).await.unwrap(),
        ];
        let expects = [
            [1., 2., -1.],
            [1., 2., -1.],
            [7., 14., -7.],
            [0.5, 1., -0.5],
            [12., 1.5, -27.],
            [12., 1.5, -27.],
        ];
        for (y, expected) in ys.iter().zip(expects) {
            let grads = backward(y, Some(&seed), BackwardMode::Detached).await.unwrap();
            assert_eq!(grads.len().unwrap(), 1);
            let dx = grads.get(&x).unwrap().unwrap();
            close(&dx.as_slice::<f64>().unwrap(), &expected);
            assert!(!dx.requires_grad());
            assert!(!dx.shares_storage(&x));
            assert!(dx.layout().is_contiguous());
        }
        let x = Tensor::from_slice(&[2.0f32], &[]).unwrap().with_grad().unwrap();
        let grads = backward(&x.apply(UPowf(3.0f32)).await.unwrap(), None, BackwardMode::Detached)
            .await
            .unwrap();
        assert_eq!(grads.get(&x).unwrap().unwrap().as_slice::<f32>().unwrap(), [12.]);
    }

    // Intentionally neither Clone nor Default. Only its actual instance knows
    // the parameter; the engine must call this rule, not a built-in derivative.
    struct OwnedRule {
        scale: Box<f64>,
        observed: Rc<Cell<bool>>,
        dropped: Rc<Cell<usize>>,
    }
    impl UnaryOp<f64> for OwnedRule {
        type Output = f64;
        fn scalar(&self, x: f64) -> f64 {
            *self.scale * x * x + 1.0
        }
    }
    impl UnaryBackward<f64> for OwnedRule {
        type InputGrad = f64;
        type OutputGrad = f64;
        fn backward(&self, x: f64, y: f64, g: f64) -> f64 {
            assert_eq!(y, *self.scale * x * x + 1.0);
            self.observed.set(true);
            g * (2.0 * *self.scale * x)
        }
    }
    impl Drop for OwnedRule {
        fn drop(&mut self) {
            self.dropped.set(self.dropped.get() + 1);
        }
    }
    #[clumsy_compute_macros::test]
    async fn generic_rule_retains_owned_configuration_and_actual_output_without_a_cycle() {
        let observed = Rc::new(Cell::new(false));
        let dropped = Rc::new(Cell::new(0));
        let x = Tensor::from_slice(&[2.0f64, 3.0], &[2]).unwrap().with_grad().unwrap();
        let y = x
            .apply(OwnedRule {
                scale: Box::new(7.0),
                observed: observed.clone(),
                dropped: dropped.clone(),
            })
            .await
            .unwrap();
        assert_eq!(dropped.get(), 0);
        let grads = backward(&y, None, BackwardMode::Detached).await.unwrap();
        close(&grads.get(&x).unwrap().unwrap().as_slice::<f64>().unwrap(), &[28., 42.]);
        assert!(observed.get());
        drop(y);
        assert_eq!(dropped.get(), 1);
        assert_eq!(Rc::strong_count(&observed), 1);
        assert_eq!(Rc::strong_count(&dropped), 1);
    }

    #[clumsy_compute_macros::test]
    async fn shared_parents_views_and_gradstore_reuse_stay_correct() {
        let base = Tensor::from_slice(&[1.0f64, 2., 3., 4., 5., 6.], &[2, 3])
            .unwrap()
            .with_grad()
            .unwrap();
        let view = base.permute(&[1, 0]).unwrap();
        let y = view
            .apply(UPowf(3.0f64))
            .await
            .unwrap()
            .add(&view.apply(UMul(5.0f64)).await.unwrap())
            .await
            .unwrap();
        let mut grads = GradStore::new();
        grads.accumulate(&y, None).await.unwrap();
        let expected = [8., 17., 32., 53., 80., 113.];
        close(
            &grads.get(&base).unwrap().unwrap().as_slice::<f64>().unwrap(),
            &expected,
        );
        let ptr = grads.get(&base).unwrap().unwrap().as_slice::<f64>().unwrap().as_ptr();
        grads.reset();
        grads.accumulate(&y, None).await.unwrap();
        assert_eq!(
            ptr,
            grads.get(&base).unwrap().unwrap().as_slice::<f64>().unwrap().as_ptr()
        );
        close(
            &grads.get(&base).unwrap().unwrap().as_slice::<f64>().unwrap(),
            &expected,
        );
        grads.accumulate(&y, None).await.unwrap();
        close(
            &grads.get(&base).unwrap().unwrap().as_slice::<f64>().unwrap(),
            &expected.map(|v| 2. * v),
        );
        let scalar = Tensor::from_slice(&[2.0f64], &[]).unwrap().with_grad().unwrap();
        let y = scalar.broadcast_as(&[2, 3]).unwrap().apply(UPowi(3)).await.unwrap();
        close(
            &backward(&y, None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&scalar)
                .unwrap()
                .unwrap()
                .as_slice::<f64>()
                .unwrap(),
            &[72.],
        );
        let empty = Tensor::from_slice::<f64>(&[], &[0, 3]).unwrap().with_grad().unwrap();
        assert!(
            backward(&empty.apply(UPowi(3)).await.unwrap(), None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&empty)
                .unwrap()
                .unwrap()
                .is_empty()
        );
    }

    #[clumsy_compute_macros::test]
    async fn noncontiguous_seed_and_leaf_have_dense_logical_gradients() {
        let base = Tensor::from_slice(&(0..40).map(|i| i as f64).collect::<Vec<_>>(), &[40]).unwrap();
        let x = base
            .view(DynLayout::strided(&[2, 3], &[12, 2]).unwrap(), 1)
            .unwrap()
            .with_grad()
            .unwrap();
        let seed = Tensor::from_slice(&[1.0f64, 2., 3., 4., 5., 6.], &[3, 2])
            .unwrap()
            .permute(&[1, 0])
            .unwrap();
        let grads = backward(&x.apply(UPowi(2)).await.unwrap(), Some(&seed), BackwardMode::Detached)
            .await
            .unwrap();
        close(
            &grads.get(&x).unwrap().unwrap().as_slice::<f64>().unwrap(),
            &[2., 18., 50., 52., 120., 204.],
        );
    }

    #[clumsy_compute_macros::test]
    async fn unimplemented_rules_fail_before_forward_and_no_grad_remains_explicit() {
        let calls = Rc::new(Cell::new(0));
        let x = Tensor::from_slice(&[2.0f64], &[]).unwrap().with_grad().unwrap();
        let seen = calls.clone();
        let err = x
            .apply(move |v: f64| {
                seen.set(seen.get() + 1);
                v
            })
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<TensorError>(),
            Some(TensorError::BackwardNotSupported { .. })
        ));
        assert_eq!(calls.get(), 0);
        let y = no_grad(async { x.apply(|v: f64| v + 1.0).await }).await.unwrap();
        assert!(!y.requires_grad());
        struct TerminalCube;
        impl UnaryOp<f64> for TerminalCube {
            type Output = f64;
            fn scalar(&self, x: f64) -> f64 {
                x * x * x
            }
        }
        impl UnaryBackward<f64> for TerminalCube {
            type InputGrad = f64;
            type OutputGrad = f64;
            fn backward(&self, x: f64, _: f64, g: f64) -> f64 {
                3.0 * x * x * g
            }
        }
        let y = x.apply(TerminalCube).await.unwrap();
        let err = backward(&y, None, BackwardMode::Recorded).await.unwrap_err();
        assert!(matches!(
            err.downcast_ref::<TensorError>(),
            Some(TensorError::HigherOrderNotSupported { .. })
        ));
        assert_eq!(
            backward(&y, None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&x)
                .unwrap()
                .unwrap()
                .as_slice::<f64>()
                .unwrap(),
            [12.]
        );
        // Previously supported graph-building binary backward is untouched.
        let old = backward(&x.mul(&x).await.unwrap(), None, BackwardMode::Recorded)
            .await
            .unwrap();
        assert_eq!(
            backward(old.get(&x).unwrap().unwrap(), None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&x)
                .unwrap()
                .unwrap()
                .as_slice::<f64>()
                .unwrap(),
            [2.]
        );
    }

    #[clumsy_compute_macros::test]
    async fn saved_input_storage_remains_borrowed_during_the_local_rule() {
        use std::cell::RefCell;
        struct Check(Rc<RefCell<TensorMut>>);
        impl UnaryOp<f64> for Check {
            type Output = f64;
            fn scalar(&self, x: f64) -> f64 {
                x * x
            }
        }
        impl UnaryBackward<f64> for Check {
            type InputGrad = f64;
            type OutputGrad = f64;
            fn backward(&self, x: f64, _: f64, g: f64) -> f64 {
                let err = clumsy_runtime::block_on(self.0.borrow_mut().fill(0.0f64)).unwrap_err();
                assert_eq!(err.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
                2.0 * x * g
            }
        }
        let mutable = Rc::new(RefCell::new(TensorMut::from_slice(&[2.0f64], &[]).unwrap()));
        let x = mutable.borrow().to_tensor().with_grad().unwrap();
        let y = x.apply(Check(mutable)).await.unwrap();
        assert_eq!(
            backward(&y, None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&x)
                .unwrap()
                .unwrap()
                .as_slice::<f64>()
                .unwrap(),
            [4.]
        );
    }
}
