use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    DynLayout,
    GradStore,
    Tensor,
    TensorError,
    TensorMut,
    no_grad,
};

async fn values(tensor: &Tensor) -> Vec<f64> {
    tensor.contiguous().await.unwrap().as_slice::<f64>().unwrap().to_vec()
}
fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 1e-8 * (1. + b.abs()), "{a} != {b}");
    }
}

#[clumsy_compute_macros::test]
async fn mutable_leaves_share_identity_and_candle_style_backward_accumulates() {
    let a = TensorMut::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3])
        .unwrap()
        .with_grad()
        .unwrap();
    let b = TensorMut::from_slice(&[10f64, 20., 30.], &[3])
        .unwrap()
        .with_grad()
        .unwrap();
    assert_eq!(a.to_tensor().id(), a.to_tensor().id());
    let y = a.mul(&b).await.unwrap().add(&a).await.unwrap();
    let grads = backward(&y, None, BackwardMode::Detached).await.unwrap();
    assert_eq!(grads.len().unwrap(), 2);
    close(
        &values(grads.get(&a).unwrap().unwrap()).await,
        &[11., 21., 31., 11., 21., 31.],
    );
    close(&values(grads.get(&b).unwrap().unwrap()).await, &[5., 7., 9.]);
    for input in [a.as_tensor(), b.as_tensor()] {
        let grad = grads.get(input).unwrap().unwrap();
        assert!(grad.layout().is_contiguous());
        assert_eq!(grad.start_offset(), 0);
        assert!(!grad.requires_grad());
        assert!(!grad.shares_storage(input));
    }
}

#[clumsy_compute_macros::test]
async fn repeated_operands_and_graph_building_support_second_and_third_derivatives() {
    let x = TensorMut::from_slice(&[2f64], &[]).unwrap().with_grad().unwrap();
    let y = x.mul(&x).await.unwrap().add(&x).await.unwrap();
    close(
        &values(
            backward(&y, None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await,
        &[5.],
    );
    let first = backward(&y, None, BackwardMode::Recorded).await.unwrap();
    let dx = first.get(&x).unwrap().unwrap();
    assert!(dx.requires_grad());
    close(
        &values(
            backward(dx, None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await,
        &[2.],
    );
    let cubic = x.mul(&x).await.unwrap().mul(&x).await.unwrap();
    let first = backward(&cubic, None, BackwardMode::Recorded).await.unwrap();
    let second = backward(first.get(&x).unwrap().unwrap(), None, BackwardMode::Recorded)
        .await
        .unwrap();
    let third = backward(second.get(&x).unwrap().unwrap(), None, BackwardMode::Detached)
        .await
        .unwrap();
    close(&values(first.get(&x).unwrap().unwrap()).await, &[12.]);
    close(&values(second.get(&x).unwrap().unwrap()).await, &[12.]);
    close(&values(third.get(&x).unwrap().unwrap()).await, &[6.]);
}

#[clumsy_compute_macros::test]
async fn broadcasting_both_operands_reduces_to_their_original_shapes() {
    let a = Tensor::from_slice(&[2f64, 4.], &[2, 1]).unwrap().with_grad().unwrap();
    let b = Tensor::from_slice(&[5f64, 6., 7.], &[1, 3])
        .unwrap()
        .with_grad()
        .unwrap();
    let seed = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let grads = backward(&a.mul(&b).await.unwrap(), Some(&seed), BackwardMode::Detached)
        .await
        .unwrap();
    close(&values(grads.get(&a).unwrap().unwrap()).await, &[38., 92.]);
    close(&values(grads.get(&b).unwrap().unwrap()).await, &[18., 24., 30.]);
    assert_eq!(
        grads.get(&a).unwrap().unwrap().layout().dims().collect::<Vec<_>>(),
        [2, 1]
    );
    assert_eq!(
        grads.get(&b).unwrap().unwrap().layout().dims().collect::<Vec<_>>(),
        [1, 3]
    );
    close(&values(&seed).await, &[1., 2., 3., 4., 5., 6.]);
}

#[clumsy_compute_macros::test]
async fn semantic_views_and_copies_have_logical_adjoints() {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3])
        .unwrap()
        .with_grad()
        .unwrap();
    let weights = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[6]).unwrap();
    let flat = x.permute(&[1, 0]).unwrap().copy().await.unwrap().reshape(&[6]).unwrap();
    let y = flat.mul(&weights).await.unwrap().sum(.., false).await.unwrap();
    close(
        &values(
            backward(&y, None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await,
        &[1., 3., 5., 2., 4., 6.],
    );
    let squared = flat.mul(&flat).await.unwrap().sum(.., false).await.unwrap();
    let first = backward(&squared, None, BackwardMode::Recorded).await.unwrap();
    let second = backward(first.get(&x).unwrap().unwrap(), None, BackwardMode::Detached)
        .await
        .unwrap();
    close(
        &values(first.get(&x).unwrap().unwrap()).await,
        &[2., 4., 6., 8., 10., 12.],
    );
    close(&values(second.get(&x).unwrap().unwrap()).await, &[2.; 6]);
}

#[clumsy_compute_macros::test]
async fn explicit_broadcast_and_sum_to_shape_compose() {
    let x = Tensor::from_slice(&[3f64], &[]).unwrap().with_grad().unwrap();
    let expanded = x.broadcast_as(&[2, 3]).unwrap();
    close(
        &values(
            backward(&expanded.sum(.., false).await.unwrap(), None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await,
        &[6.],
    );
    let a = Tensor::from_slice(&[1f64; 6], &[2, 3]).unwrap().with_grad().unwrap();
    let seed = Tensor::from_slice(&[1f64, 2., 3.], &[1, 3]).unwrap();
    let grads = backward(
        &reduction::sum_to_shape(&a, &[1, 3]).await.unwrap(),
        Some(&seed),
        BackwardMode::Detached,
    )
    .await
    .unwrap();
    close(
        &values(grads.get(&a).unwrap().unwrap()).await,
        &[1., 2., 3., 1., 2., 3.],
    );
}

#[clumsy_compute_macros::test]
async fn empty_broadcast_domains_produce_zero_and_empty_gradients() {
    let x = Tensor::from_slice::<f64>(&[], &[0, 3]).unwrap().with_grad().unwrap();
    let b = Tensor::from_slice(&[2f64, 3., 4.], &[3]).unwrap().with_grad().unwrap();
    let y = x.mul(&b).await.unwrap().sum(.., false).await.unwrap();
    close(&values(&y).await, &[0.]);
    let grads = backward(&y, None, BackwardMode::Detached).await.unwrap();
    assert!(grads.get(&x).unwrap().unwrap().is_empty());
    assert_eq!(
        grads.get(&x).unwrap().unwrap().layout().dims().collect::<Vec<_>>(),
        [0, 3]
    );
    close(&values(grads.get(&b).unwrap().unwrap()).await, &[0., 0., 0.]);
}

#[clumsy_compute_macros::test]
async fn strided_leaf_gradients_are_dense_and_raw_tracked_views_fail_explicitly() {
    let base = Tensor::from_vec((0..12).map(|v| v as f64).collect(), &[12]).unwrap();
    let x = base
        .view(DynLayout::strided(&[2, 3], &[6, 2]).unwrap(), 1)
        .unwrap()
        .with_grad()
        .unwrap();
    let grads = backward(&x.mul(&x).await.unwrap(), None, BackwardMode::Detached)
        .await
        .unwrap();
    close(
        &values(grads.get(&x).unwrap().unwrap()).await,
        &[2., 6., 10., 14., 18., 22.],
    );
    assert!(x.view(x.layout().clone(), x.start_offset()).is_err());
    let unrecorded = no_grad(async { x.view(x.layout().clone(), x.start_offset()) })
        .await
        .unwrap();
    assert!(!unrecorded.requires_grad());
    assert!(unrecorded.shares_storage(&x));
}

#[clumsy_compute_macros::test]
async fn constants_are_saved_and_detach_only_removes_connectivity() {
    let x = TensorMut::from_slice(&[2f64], &[]).unwrap().with_grad().unwrap();
    let constant = Tensor::from_slice(&[3f64], &[]).unwrap();
    let y = x.mul(&constant).await.unwrap();
    drop(constant);
    close(
        &values(
            backward(&y, None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await,
        &[3.],
    );
    let square = x.mul(&x).await.unwrap().detach();
    assert!(!square.requires_grad());
    close(
        &values(
            backward(&square.mul(&x).await.unwrap(), None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await,
        &[4.],
    );
    let separate_leaf = x.detach().with_grad().unwrap();
    assert_ne!(x.id(), separate_leaf.id());
    assert!(x.shares_storage(&separate_leaf));
    let grads = backward(&x.mul(&separate_leaf).await.unwrap(), None, BackwardMode::Detached)
        .await
        .unwrap();
    assert_eq!(grads.len().unwrap(), 2);
    close(&values(grads.get(&x).unwrap().unwrap()).await, &[2.]);
    close(&values(grads.get(&separate_leaf).unwrap().unwrap()).await, &[2.]);
}

#[clumsy_compute_macros::test]
async fn reusable_leaf_slots_distinguish_absence_and_preserve_allocation() {
    let mut x = TensorMut::from_slice(&[2f64, 3.], &[2]).unwrap().with_grad().unwrap();
    let mut store = GradStore::new();
    let y = x.mul(&x).await.unwrap();
    store.accumulate(&y, None).await.unwrap();
    let alias = store.get(&x).unwrap().unwrap().clone();
    let address = alias.as_slice::<f64>().unwrap().as_ptr();
    store.accumulate(&y, None).await.unwrap();
    close(&values(store.get(&x).unwrap().unwrap()).await, &[8., 12.]);
    store.reset();
    assert!(store.get(&x).unwrap().is_none());
    // Mutate only after the previous backward; the old forward is not reused.
    x.fill(4f64).await.unwrap();
    store.accumulate(&x.mul(&x).await.unwrap(), None).await.unwrap();
    close(&values(store.get(&x).unwrap().unwrap()).await, &[8., 8.]);
    assert_eq!(
        store.get(&x).unwrap().unwrap().as_slice::<f64>().unwrap().as_ptr(),
        address
    );
    close(&values(&alias).await, &[8., 8.]);
    store.clear();
    assert!(store.is_empty().unwrap());
}

#[clumsy_compute_macros::test]
async fn invalid_seeds_and_unsupported_operations_fail_without_recording_a_fake_rule() {
    use clumsy_compute::ops::BinaryOp;
    use std::{
        cell::Cell,
        rc::Rc,
    };
    struct Custom(Rc<Cell<usize>>);
    impl BinaryOp<f64> for Custom {
        type Output = f64;
        fn scalar(&self, a: f64, b: f64) -> f64 {
            self.0.set(self.0.get() + 1);
            a + b
        }
    }
    let x = Tensor::from_slice(&[1f64, 2.], &[2]).unwrap().with_grad().unwrap();
    let calls = Rc::new(Cell::new(0));
    let op = Custom(calls.clone());
    assert!(x.map_binary(&x, &op).await.is_err());
    assert_eq!(calls.get(), 0);
    let output = no_grad(async { x.map_binary(&x, &op).await }).await.unwrap();
    assert!(!output.requires_grad());
    assert_eq!(calls.get(), 2);
    assert!(
        backward(
            &x,
            Some(&Tensor::from_slice(&[1f64], &[]).unwrap()),
            BackwardMode::Detached
        )
        .await
        .is_err()
    );
    assert!(
        backward(
            &x,
            Some(&Tensor::from_slice(&[1f32, 2.], &[2]).unwrap()),
            BackwardMode::Detached
        )
        .await
        .is_err()
    );
    assert_eq!(
        backward(&output, None, BackwardMode::Detached)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::NoGradient)
    );
    assert!(Tensor::from_slice(&[1u32], &[]).unwrap().with_grad().is_err());
}

#[clumsy_compute_macros::test]
async fn compute_metadata_selects_a_builtin_rule_without_a_typeid_table() {
    use clumsy_compute::ops::{
        Binary,
        BinaryOp,
    };
    struct EquivalentAdd;
    impl BinaryOp<f64> for EquivalentAdd {
        type Output = f64;
        const OP: Option<Binary> = Some(Binary::Add);
        fn scalar(&self, a: f64, b: f64) -> f64 {
            a + b
        }
    }
    let x = Tensor::from_slice(&[2f64, 3.], &[2]).unwrap().with_grad().unwrap();
    let y = x.map_binary(&x, &EquivalentAdd).await.unwrap();
    close(&values(&y).await, &[4., 6.]);
    close(
        &values(
            backward(&y, None, BackwardMode::Detached)
                .await
                .unwrap()
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await,
        &[2., 2.],
    );
}

#[clumsy_compute_macros::test]
async fn metadata_does_not_invent_a_cast_adjoint_or_a_bitwise_derivative() {
    use clumsy_compute::ops::{
        Binary,
        BinaryOp,
    };
    struct DifferentOutput;
    impl BinaryOp<f64> for DifferentOutput {
        type Output = f32;
        const OP: Option<Binary> = Some(Binary::Add);
        fn scalar(&self, _: f64, _: f64) -> f32 {
            panic!("must reject before forward")
        }
    }
    struct Unsupported;
    impl BinaryOp<f64> for Unsupported {
        type Output = f64;
        const OP: Option<Binary> = Some(Binary::BitAnd);
        fn scalar(&self, _: f64, _: f64) -> f64 {
            panic!("must reject before forward")
        }
    }
    let x = Tensor::from_slice(&[2f64], &[]).unwrap().with_grad().unwrap();
    for error in [
        x.map_binary(&x, &DifferentOutput).await.unwrap_err(),
        x.map_binary(&x, &Unsupported).await.unwrap_err(),
    ] {
        assert!(matches!(
            error.downcast_ref::<TensorError>(),
            Some(TensorError::BackwardNotSupported { .. })
        ));
    }
}

#[clumsy_compute_macros::test]
async fn no_grad_is_nested_and_unwind_safe_and_does_not_change_leaf_identity() {
    let x = Tensor::from_slice(&[2f64], &[]).unwrap().with_grad().unwrap();
    let id = x.id();
    no_grad(async {
        assert!(!x.add(&x).await.unwrap().requires_grad());
        no_grad(async { assert!(!x.mul(&x).await.unwrap().requires_grad()) }).await;
        assert!(!x.sub(&x).await.unwrap().requires_grad());
    })
    .await;
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        clumsy_runtime::block_on(no_grad(async { panic!("intentional mode unwind") }))
    }));
    assert!(caught.is_err());
    assert!(x.mul(&x).await.unwrap().requires_grad());
    assert_eq!(x.id(), id);
}

#[clumsy_compute_macros::test]
async fn active_zero_cotangents_are_not_structurally_disconnected() {
    let x = Tensor::from_slice(&[0f64], &[]).unwrap().with_grad().unwrap();
    let c = Tensor::from_slice(&[f64::INFINITY], &[]).unwrap();
    let seed = Tensor::from_slice(&[0f64], &[]).unwrap();
    let grads = backward(&x.mul(&c).await.unwrap(), Some(&seed), BackwardMode::Detached)
        .await
        .unwrap();
    assert!(values(grads.get(&x).unwrap().unwrap()).await[0].is_nan());
    let minus_zero = Tensor::from_slice(&[-0f64], &[]).unwrap();
    let one = Tensor::from_slice(&[1f64], &[]).unwrap();
    let grads = backward(&x.add(&one).await.unwrap(), Some(&minus_zero), BackwardMode::Detached)
        .await
        .unwrap();
    assert_eq!(
        values(grads.get(&x).unwrap().unwrap()).await[0].to_bits(),
        (-0f64).to_bits()
    );
}

#[clumsy_compute_macros::test]
async fn tensor_formulas_conform_to_compute_reference_rules() {
    use clumsy_compute::ops::{
        Add,
        BinaryBackward,
        BinaryOp,
        Div,
        Mul,
        Sub,
    };
    for (a, b, g) in [(2f64, 3., 4.), (-0.5, 0.25, -2.), (7., -3., 0.125)] {
        let lhs = Tensor::from_slice(&[a], &[]).unwrap().with_grad().unwrap();
        let rhs = Tensor::from_slice(&[b], &[]).unwrap().with_grad().unwrap();
        let seed = Tensor::from_slice(&[g], &[]).unwrap();
        for (result, expected) in [
            (lhs.add(&rhs).await, Add.backward(a, b, Add.scalar(a, b), g)),
            (lhs.sub(&rhs).await, Sub.backward(a, b, Sub.scalar(a, b), g)),
            (lhs.mul(&rhs).await, Mul.backward(a, b, Mul.scalar(a, b), g)),
            (
                lhs.div(&rhs).await,
                Div::default().backward(a, b, Div::default().scalar(a, b), g),
            ),
        ] {
            let grads = backward(&result.unwrap(), Some(&seed), BackwardMode::Detached)
                .await
                .unwrap();
            close(&values(grads.get(&lhs).unwrap().unwrap()).await, &[expected.0]);
            close(&values(grads.get(&rhs).unwrap().unwrap()).await, &[expected.1]);
        }
    }
}

#[clumsy_compute_macros::test]
async fn composed_graph_matches_independent_finite_difference_objective() {
    fn objective(a: &[f64; 6], b: &[f64; 3]) -> f64 {
        let mut result = 0.;
        for i in 0..6 {
            result += ((a[i] * b[i % 3] + a[i]) / b[i % 3]) * (i + 1) as f64;
        }
        result
    }
    let a = [0.1, 0.5, 1., 1.5, 2., 3.];
    let b = [0.25, 1.25, 2.5];
    let lhs = Tensor::from_slice(&a, &[2, 3]).unwrap().with_grad().unwrap();
    let rhs = Tensor::from_slice(&b, &[3]).unwrap().with_grad().unwrap();
    let seed = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let result = lhs
        .mul(&rhs)
        .await
        .unwrap()
        .add(&lhs)
        .await
        .unwrap()
        .div(&rhs)
        .await
        .unwrap();
    let grads = backward(&result, Some(&seed), BackwardMode::Detached).await.unwrap();
    let h = 1e-5;
    let mut da = Vec::new();
    let mut db = Vec::new();
    for i in 0..6 {
        let mut hi = a;
        let mut lo = a;
        hi[i] += h;
        lo[i] -= h;
        da.push((objective(&hi, &b) - objective(&lo, &b)) / (2. * h));
    }
    for i in 0..3 {
        let mut hi = b;
        let mut lo = b;
        hi[i] += h;
        lo[i] -= h;
        db.push((objective(&a, &hi) - objective(&a, &lo)) / (2. * h));
    }
    close(&values(grads.get(&lhs).unwrap().unwrap()).await, &da);
    close(&values(grads.get(&rhs).unwrap().unwrap()).await, &db);
}

#[clumsy_compute_macros::test]
async fn f32_tails_and_recorded_seed_dependencies_work() {
    let x = TensorMut::from_slice(&[2f32; 17], &[17]).unwrap().with_grad().unwrap();
    let grads = backward(&x.mul(&x).await.unwrap(), None, BackwardMode::Detached)
        .await
        .unwrap();
    assert_eq!(grads.get(&x).unwrap().unwrap().as_slice::<f32>().unwrap(), &[4.; 17]);
    let a = Tensor::from_slice(&[2f64], &[]).unwrap().with_grad().unwrap();
    let seed = Tensor::from_slice(&[3f64], &[]).unwrap().with_grad().unwrap();
    let first = backward(&a.mul(&a).await.unwrap(), Some(&seed), BackwardMode::Recorded)
        .await
        .unwrap();
    let second = backward(first.get(&a).unwrap().unwrap(), None, BackwardMode::Detached)
        .await
        .unwrap();
    close(&values(second.get(&a).unwrap().unwrap()).await, &[6.]);
    close(&values(second.get(&seed).unwrap().unwrap()).await, &[4.]);
}

#[clumsy_compute_macros::test]
async fn mode_is_restored_after_backward_errors_and_explicit_mode_overrides_outer_no_grad() {
    let x = Tensor::from_slice(&[2f64], &[]).unwrap().with_grad().unwrap();
    let y = x.mul(&x).await.unwrap();
    let bad_seed = Tensor::from_slice(&[1f64, 2.], &[2]).unwrap();
    assert!(backward(&y, Some(&bad_seed), BackwardMode::Detached).await.is_err());
    assert!(x.add(&x).await.unwrap().requires_grad());
    no_grad(async {
        let grads = backward(&y, None, BackwardMode::Recorded).await.unwrap();
        assert!(grads.get(&x).unwrap().unwrap().requires_grad());
        assert!(!x.add(&x).await.unwrap().requires_grad());
    })
    .await;
}

#[clumsy_compute_macros::test]
async fn externally_borrowed_gradient_slice_is_not_overwritten_on_reset() {
    let x = Tensor::from_slice(&[2f64], &[]).unwrap().with_grad().unwrap();
    let y = x.mul(&x).await.unwrap();
    let mut store = backward(&y, None, BackwardMode::Detached).await.unwrap();
    let alias = store.get(&x).unwrap().unwrap().clone();
    let read = alias.as_slice::<f64>().unwrap();
    store.reset();
    assert_eq!(
        store
            .accumulate(&y, None)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::StorageBorrow)
    );
    assert_eq!(read, &[4.]);
    drop(read);
    store.accumulate(&y, None).await.unwrap();
    close(&values(store.get(&x).unwrap().unwrap()).await, &[4.]);
}

#[clumsy_compute_macros::test]
async fn fixed_fp8_codes_can_train_f32_scales_after_explicit_decoding() {
    use clumsy_tensor::{
        F8E4M3FN,
        F8E5M2,
    };
    for decoded in [
        [1., 2., 3., 4., 5., 6.].map(|v| F8E4M3FN::from_f32(v).to_f32()),
        [1., 2., 3., 4., 5., 6.].map(|v| F8E5M2::from_f32(v).to_f32()),
    ] {
        // q is constant data; y = q * s. This differentiates s, not rounding or
        // discrete code selection. Native scaled storage/quantizers are TODO.
        let q = Tensor::from_slice(&decoded, &[2, 3]).unwrap();
        let scale = TensorMut::from_slice(&[0.5f32, 2., 4.], &[3])
            .unwrap()
            .with_grad()
            .unwrap();
        let seed = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
        let grads = backward(&q.mul(&scale).await.unwrap(), Some(&seed), BackwardMode::Detached)
            .await
            .unwrap();
        assert_eq!(grads.len().unwrap(), 1);
        assert!(grads.get(&q).unwrap().is_none());
        assert_eq!(
            grads.get(&scale).unwrap().unwrap().as_slice::<f32>().unwrap(),
            &[17., 29., 45.]
        );
    }
    // Leaf contracts no longer imply a blanket promise of numerical support.
    let narrow = Tensor::from_slice(&[clumsy_tensor::BF16::from_f32(1.)], &[])
        .unwrap()
        .with_grad()
        .unwrap();
    assert_eq!(narrow.gradient_spec().unwrap().dtype(), clumsy_tensor::DType::F32);
    let grads = backward(&narrow.mul(&narrow).await.unwrap(), None, BackwardMode::Detached)
        .await
        .unwrap();
    assert_eq!(grads.get(&narrow).unwrap().unwrap().as_slice::<f32>().unwrap(), &[2.]);
    let tiny = Tensor::from_slice(&[F8E4M3FN::from_f32(1.)], &[])
        .unwrap()
        .with_grad()
        .unwrap();
    assert_eq!(tiny.gradient_spec().unwrap().dtype(), clumsy_tensor::DType::F32);
}
