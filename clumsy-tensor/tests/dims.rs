use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::reduction::{
    self,
    Extremum,
    extreme_index,
};
use clumsy_tensor::operation::shape;
use clumsy_tensor::operation::sorting;
use clumsy_tensor::{
    D,
    DType,
    Device,
    Dim,
    Dims,
    DynLayout,
    Result,
    Sort,
    Tensor,
};

#[test]
fn selectors_preserve_fixed_and_borrowed_storage() -> Result<()> {
    let layout = DynLayout::contiguous(&[2, 3, 4])?;
    let axes: [usize; 3] = (D::Minus1, 0usize, -2).to_indexes(&layout, "test")?;
    assert_eq!(axes, [2, 0, 1]);
    let array: [usize; 2] = [-1isize, -3].to_indexes(&layout, "test")?;
    assert_eq!(array, [2, 0]);
    let borrowed: &[usize] = &[2, 0];
    let resolved = borrowed.to_indexes(&layout, "test")?;
    assert!(core::ptr::eq(resolved, borrowed));
    let owned = vec![2usize, 0];
    let pointer = owned.as_ptr();
    let resolved = owned.to_indexes(&layout, "test")?;
    assert_eq!(resolved.as_ptr(), pointer);
    assert_eq!(vec![-1i32, -3].to_indexes(&layout, "test")?, [2, 0]);
    assert_eq!([D::Minus2, D::Minus(3)].to_indexes(&layout, "test")?, [1, 0]);
    assert_eq!((-3i64).to_index(&layout, "test")?, 0);
    for axis in [3, -4, i32::MIN] {
        assert!(axis.to_index(&layout, "test").is_err());
    }
    assert!(isize::MIN.to_index(&layout, "test").is_err());
    assert!(usize::MAX.to_index(&layout, "test").is_err());
    assert!(D::Minus(0).to_index(&layout, "test").is_err());
    assert!((0, -3).to_indexes(&layout, "test").is_err());
    let scalar = DynLayout::contiguous(&[])?;
    assert!(().to_indexes(&scalar, "test")?.is_empty());
    assert!(D::Minus1.to_index(&scalar, "test").is_err());
    let high = DynLayout::contiguous(&[1; 9])?;
    assert_eq!(D::Minus(9).to_index(&high, "test")?, 0);
    Ok(())
}

async fn values(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.detach()
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 1e-11 + 1e-12 * b.abs(), "{a} != {b}");
    }
}
async fn ids(t: &Tensor) -> Result<Vec<u32>> {
    Ok(t.contiguous()
        .await?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<u32>()?
        .to_vec())
}

#[clumsy_compute_macros::test]
async fn selected_reductions_and_strided_shapes() -> Result<()> {
    let device = Device::from_env()?;
    let x = Tensor::from_slice_on(&(1..=24).map(|i| i as f64).collect::<Vec<_>>(), &[2, 3, 4], &device).await?;
    for (output, expected) in [
        (x.sum((0, -1), false).await?, vec![68., 100., 132.]),
        (x.mean([0, -1], false).await?, vec![8.5, 12.5, 16.5]),
        (x.min((0, D::Minus1), false).await?, vec![1., 5., 9.]),
        (x.max(vec![0, -1], false).await?, vec![16., 20., 24.]),
    ] {
        assert!(output.layout().dims().eq([3]));
        close(&values(&output).await?, &expected);
    }
    for output in [
        x.sum((0, -1), true).await?,
        x.mean((0, -1), true).await?,
        x.min((0, -1), true).await?,
        x.max((0, -1), true).await?,
    ] {
        assert!(output.layout().dims().eq([1, 3, 1]));
    }
    assert_eq!(ids(&x.argmax(D::Minus1).await?).await?, [3; 6]);
    assert_eq!(ids(&x.argmin(-1).await?).await?, [0; 6]);
    assert_eq!(ids(&extreme_index(&x, -1, Extremum::Max, true)?).await?, [3; 6]);
    assert!(x.sum((0, -3), false).await.is_err());
    assert!(x.mean(-4, false).await.is_err());
    let view = x.reshape(&[2, 1, 12])?.permute((2, 1, 0))?;
    assert!(!view.layout().is_contiguous());
    assert!(view.sum((), false).await?.shares_storage(&view));
    assert!(view.sum([0usize; 0], true).await?.shares_storage(&view));
    let total = view.sum(.., false).await?;
    assert_eq!(total.rank(), 0);
    assert_eq!(values(&total).await?, [300.]);
    let mean = view.mean(.., true).await?;
    assert_eq!(mean.shape(), [1, 1, 1]);
    assert_eq!(values(&mean).await?, [12.5]);
    let squeezed = view.sum(1, false).await?;
    assert!(squeezed.layout().dims().eq([12, 2]));
    close(&values(&squeezed).await?, &values(&view).await?);
    let target = DynLayout::contiguous(&[1, 3, 1])?;
    close(
        &values(&reduction::sum_to_shape(&x, &target).await?).await?,
        &[68., 100., 132.],
    );
    let scalar = Tensor::from_slice_on(&[7f64], &[], &device).await?;
    assert_eq!(values(&scalar.sum((), false).await?).await?, [7.]);
    assert!(scalar.sum(-1, false).await.is_err());
    let empty = Tensor::from_slice_on::<f64>(&[], &[2, 0, 3], &device).await?;
    assert_eq!(values(&empty.sum(1, false).await?).await?, [0.; 6]);
    assert!(values(&empty.mean(1, false).await?).await?.iter().all(|x| x.is_nan()));
    assert_eq!(values(&empty.min(1, false).await?).await?, [f64::INFINITY; 6]);
    assert_eq!(values(&empty.max(1, false).await?).await?, [f64::NEG_INFINITY; 6]);
    Ok(())
}

const LOGITS: [f64; 12] = [3., 1., 4., 0., 2., 5., 6., -1., 0., 4., 2., 3.];
fn expected_loss() -> ([f64; 4], [f64; 12]) {
    let labels = [1, 2, 0, usize::MAX];
    let mut losses = [0.; 4];
    let mut probabilities = [0.; 12];
    for batch in 0..2 {
        for position in 0..2 {
            let row = batch * 2 + position;
            let logits = [0, 1, 2].map(|class| LOGITS[batch * 6 + class * 2 + position]);
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum = logits.iter().map(|x| (x - max).exp()).sum::<f64>();
            if labels[row] != usize::MAX {
                losses[row] = max - logits[labels[row]] + sum.ln();
            }
            for class in 0..3 {
                probabilities[batch * 6 + class * 2 + position] = (logits[class] - max).exp() / sum;
            }
        }
    }
    (losses, probabilities)
}

#[clumsy_compute_macros::test]
async fn nonlast_softmax_loss_scan_and_sort() -> Result<()> {
    let device = Device::from_env()?;
    let x = Tensor::from_slice_on(&LOGITS, &[2, 3, 2], &device).await?;
    let targets = Tensor::from_slice_on(&[1u32, 2, 0, u32::MAX], &[2, 2], &device).await?;
    let (losses, probabilities) = expected_loss();
    let actual = cross_entropy(&x, &targets, -2, Reduction::None).await?;
    assert!(actual.layout().dims().eq([2, 2]));
    close(&values(&actual).await?, &losses);
    let total = losses.iter().sum::<f64>();
    for (reduction, expected) in [(Reduction::Sum, total), (Reduction::Mean, total / 3.)] {
        let loss = cross_entropy(&x, &targets, 1, reduction).await?;
        assert_eq!(loss.layout().rank(), 0);
        close(&values(&loss).await?, &[expected]);
    }
    close(&values(&x.softmax(D::Minus2).await?).await?, &probabilities);
    let last = x.movedim(1, -1)?;
    close(
        &values(&cross_entropy(&last, &targets, -1, Reduction::None).await?).await?,
        &losses,
    );
    close(&values(&last.softmax(-1).await?.movedim(-1, 1)?).await?, &probabilities);
    let (sorted, index) = sorting::sort(&x, -2, Sort::default()).await?;
    close(
        &values(&sorted).await?,
        &[2., 0., 3., 1., 4., 5., 0., -1., 2., 3., 6., 4.],
    );
    assert_eq!(ids(&index).await?, [2, 1, 0, 0, 1, 2, 1, 0, 2, 2, 0, 1]);
    assert_eq!(
        ids(&sorting::argsort(&x, 1, Sort::default()).await?).await?,
        ids(&index).await?
    );
    close(
        &values(&sorting::sort_values(&x, 1, Sort::default()).await?).await?,
        &values(&sorted).await?,
    );
    let scanned = x.to_dtype(DType::F32).await?.cumsum(-2).await?;
    close(
        &values(&scanned).await?,
        &[3., 1., 7., 1., 9., 6., 6., -1., 6., 3., 8., 6.],
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn negative_indexing_and_views() -> Result<()> {
    let device = Device::from_env()?;
    let x = Tensor::from_slice_on(&[1f64, 2., 3., 4., 5., 6.], &[2, 3], &device).await?;
    let index = Tensor::from_slice_on(&[1u32, 0], &[2], &device).await?;
    assert_eq!(values(&x.index_select(&index, -1).await?).await?, [2., 1., 5., 4.]);
    let unchecked = unsafe { x.index_select_unchecked(&index, D::Minus1).await? };
    assert_eq!(values(&unchecked).await?, [2., 1., 5., 4.]);
    let indices = Tensor::from_slice_on(&[2u32, 0, 1, 2], &[2, 2], &device).await?;
    let selected = x.gather(&indices, -1).await?;
    assert_eq!(values(&selected).await?, [3., 1., 5., 6.]);
    for (negative, positive) in [
        (
            x.scatter(&indices, &selected, -1).await?,
            x.scatter(&indices, &selected, 1).await?,
        ),
        (
            x.scatter_add(&indices, &selected, -1).await?,
            x.scatter_add(&indices, &selected, 1).await?,
        ),
        (
            x.index_add(&index, &selected, -1).await?,
            x.index_add(&index, &selected, 1).await?,
        ),
    ] {
        assert_eq!(values(&negative).await?, values(&positive).await?);
    }
    let left = x.narrow(-1, 0, 1)?;
    let right = x.narrow(D::Minus1, 1, 2)?;
    assert_eq!(
        values(&shape::cat(&[&left, &right], -1).await?).await?,
        values(&x).await?
    );
    assert!(x.permute((D::Minus1, 0))?.layout().dims().eq([3, 2]));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn axis_adapters_preserve_gradients() -> Result<()> {
    let device = Device::from_env()?;
    let x = Tensor::from_slice_on(&LOGITS, &[2, 3, 2], &device).await?.with_grad()?;
    let targets = Tensor::from_slice_on(&[1u32, 2, 0, u32::MAX], &[2, 2], &device).await?;
    let (_, mut expected) = expected_loss();
    expected[2] -= 1.;
    expected[5] -= 1.;
    expected[6] -= 1.;
    for i in [7, 9, 11] {
        expected[i] = 0.;
    }
    for (reduction, divisor) in [(Reduction::Sum, 1.), (Reduction::Mean, 3.)] {
        let loss = cross_entropy(&x, &targets, -2, reduction).await?;
        let gradients = backward(&loss, None, BackwardMode::Detached).await?;
        close(
            &values(gradients.get(&x)?.unwrap()).await?,
            &expected.map(|g| g / divisor),
        );
    }
    let total = x.permute((-1, 0, 1))?.sum((0, -1), false).await?.sum(.., false).await?;
    let gradients = backward(&total, None, BackwardMode::Detached).await?;
    assert_eq!(values(gradients.get(&x)?.unwrap()).await?, [1.; 12]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn resolved_axes_capture_existing_operations() -> Result<()> {
    let x = Tensor::from_slice(&LOGITS, &[2, 3, 2])?;
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("x", &x)?;
        x.permute((0, -1, 1))?.sum(-1, false).await
    })
    .await?;
    close(&values(&captured.output).await?, &[9., 6., 8., 6.]);
    let nodes = &captured.trace.nodes;
    assert_eq!(nodes[0].operation.kind, "clumsy.view.permute");
    assert_eq!(nodes[0].operation.config["dims"], serde_json::json!([0, 2, 1]));
    let reduction = nodes.iter().find(|n| n.operation.kind == "clumsy.view.sum_to").unwrap();
    assert_eq!(reduction.operation.config["dims"], serde_json::json!([2, 2, 1]));
    let reshape = nodes
        .iter()
        .find(|n| n.operation.kind == "clumsy.view.reshape")
        .unwrap();
    assert_eq!(reshape.operation.config["dims"], serde_json::json!([2, 2]));
    Ok(())
}
