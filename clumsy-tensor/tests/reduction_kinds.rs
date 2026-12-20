//! Reductions that carry what a later combination needs: a weight, a square or an index.

use clumsy_tensor::autograd::{
    BackwardMode,
    ConstantOutputs,
    backward,
    grad_graph,
    jvp,
    jvp_graph,
};
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
    max_with_index,
    sum_squares_to_shape,
    weighted_mean_to_shape,
    weighted_sum_to_shape,
};
use clumsy_tensor::{
    Result,
    Tensor,
};

const ROWS: [usize; 2] = [2, 1];

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.), "element {index}: {a} != {b}");
    }
}

async fn gradient(output: &Tensor, input: &Tensor) -> Result<Vec<f64>> {
    let gradients = backward(&output.sum(.., false).await?, None, BackwardMode::Detached).await?;
    Ok(gradients.get(input).unwrap().unwrap().as_slice::<f64>()?.to_vec())
}

#[clumsy_compute_macros::test]
async fn unit_weights_give_the_mean() -> Result<()> {
    let input = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 7.], &[2, 3])?.with_grad()?;
    let ones = Tensor::from_slice(&[1f64; 6], &[2, 3])?;
    for target in [&[2usize, 1][..], &[3][..]] {
        let weighted = weighted_mean_to_shape(&input, &ones, target).await?;
        let mean = clumsy_tensor::operation::reduction::mean_to_shape(&input, target).await?;
        assert!(weighted.layout().dims().eq(mean.layout().dims()));
        close(&weighted.as_slice::<f64>()?, &mean.as_slice::<f64>()?);
        close(&gradient(&weighted, &input).await?, &gradient(&mean, &input).await?);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_weighted_mean_follows_its_weights() -> Result<()> {
    let input = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3])?.with_grad()?;
    let weights = Tensor::from_slice(&[1f64, 0., 3., 2., 2., 0.], &[2, 3])?.with_grad()?;
    let mean = weighted_mean_to_shape(&input, &weights, &ROWS).await?;
    close(&mean.as_slice::<f64>()?, &[2.5, 4.5]);
    close(&gradient(&mean, &input).await?, &[0.25, 0., 0.75, 0.5, 0.5, 0.]);
    close(
        &gradient(&mean, &weights).await?,
        &[-0.375, -0.125, 0.125, -0.125, 0.125, 0.375],
    );

    let (sum, weight) = weighted_sum_to_shape(&input, &weights, &ROWS).await?;
    close(&sum.as_slice::<f64>()?, &[10., 18.]);
    close(&weight.as_slice::<f64>()?, &[4., 4.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn weighted_sums_of_two_parts_combine_into_the_mean_over_both() -> Result<()> {
    let whole = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3])?;
    let whole_weights = Tensor::from_slice(&[1f64, 0.5, 3., 2., 2., 0.25], &[2, 3])?;
    let left = Tensor::from_slice(&[1f64, 2., 4., 5.], &[2, 2])?;
    let left_weights = Tensor::from_slice(&[1f64, 0.5, 2., 2.], &[2, 2])?;
    let right = Tensor::from_slice(&[3f64, 6.], &[2, 1])?;
    let right_weights = Tensor::from_slice(&[3f64, 0.25], &[2, 1])?;

    let (left_sum, left_weight) = weighted_sum_to_shape(&left, &left_weights, &ROWS).await?;
    let (right_sum, right_weight) = weighted_sum_to_shape(&right, &right_weights, &ROWS).await?;
    let combined = left_sum
        .add(&right_sum)
        .await?
        .div(&left_weight.add(&right_weight).await?)
        .await?;
    let reference = weighted_mean_to_shape(&whole, &whole_weights, &ROWS).await?;
    close(&combined.as_slice::<f64>()?, &reference.as_slice::<f64>()?);

    let narrow = Tensor::from_slice(&[1f64, 1.], &[2, 1])?;
    assert!(weighted_sum_to_shape(&whole, &narrow, &ROWS).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_sum_of_squares_matches_square_then_sum() -> Result<()> {
    let data = [1.5f64, -2., 3., 0., 0.25, -6.];
    let scale = Tensor::from_slice(&[1f64, -2.], &[2, 1])?;
    let direction = Tensor::from_slice(&[0.5f64, 1., -1., 2., 0., 3.], &[2, 3])?;
    for target in [&[2usize, 1][..], &[3][..], &[2, 3][..]] {
        let input = Tensor::from_slice(&data, &[2, 3])?.with_grad()?;
        let fused = sum_squares_to_shape(&input, target).await?;
        let chained = clumsy_tensor::operation::reduction::sum_to_shape(&input.sqr().await?, target).await?;
        assert!(fused.requires_grad());
        assert!(fused.layout().dims().eq(chained.layout().dims()));
        assert_eq!(&*fused.as_slice::<f64>()?, &*chained.as_slice::<f64>()?);

        // An uneven cotangent tells a broadcast of the wrong axis from the right one.
        let uneven = target == [2, 1];
        let weigh = async |output: &Tensor| {
            if uneven {
                output.mul(&scale).await
            } else {
                Ok(output.clone())
            }
        };
        let expected = gradient(&weigh(&chained).await?, &input).await?;
        close(&gradient(&weigh(&fused).await?, &input).await?, &expected);

        let forward = jvp(&[&chained], &[&input], &[&direction], ConstantOutputs::Reject)
            .await?
            .remove(0);
        let plain = jvp(&[&fused], &[&input], &[&direction], ConstantOutputs::Reject)
            .await?
            .remove(0);
        let graph = clumsy_tensor::no_grad(async {
            jvp_graph(&[&fused], &[&input], &[&direction], ConstantOutputs::Reject).await
        })
        .await?
        .remove(0);
        close(&plain.as_slice::<f64>()?, &forward.as_slice::<f64>()?);
        close(&graph.as_slice::<f64>()?, &forward.as_slice::<f64>()?);
    }
    // Graph mode: the first derivative is itself differentiable, and so is the tangent.
    let input = Tensor::from_slice(&data, &[2, 3])?.with_grad()?;
    let twice: Vec<f64> = direction.as_slice::<f64>()?.iter().map(|v| 2. * v).collect();
    let fused = sum_squares_to_shape(&input, &ROWS).await?.sum(.., false).await?;
    let chained = input.sqr().await?.sum(.., false).await?;
    let first = grad_graph(&fused, &[&input]).await?.remove(0);
    assert!(first.requires_grad());
    close(
        &first.as_slice::<f64>()?,
        &grad_graph(&chained, &[&input]).await?.remove(0).as_slice::<f64>()?,
    );
    close(&gradient(&first.mul(&direction).await?, &input).await?, &twice);

    let tracked = sum_squares_to_shape(&input, &ROWS).await?;
    let tangent = jvp_graph(&[&tracked], &[&input], &[&direction], ConstantOutputs::Reject)
        .await?
        .remove(0);
    assert!(tangent.requires_grad());
    close(&gradient(&tangent, &input).await?, &twice);

    let untracked = Tensor::from_slice(&data, &[2, 3])?;
    assert!(!sum_squares_to_shape(&untracked, &ROWS).await?.requires_grad());
    assert!(
        !clumsy_tensor::no_grad(sum_squares_to_shape(&untracked.with_grad()?, &ROWS))
            .await?
            .requires_grad()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn the_lowest_index_wins_a_tied_maximum() -> Result<()> {
    let input = Tensor::from_slice(&[2f64, 7., 7., 1., 9., 5., 3., 9.], &[2, 4])?.with_grad()?;
    let (values, indices) = max_with_index(&input, 1).await?;
    assert!(values.layout().dims().eq([2, 1]));
    assert!(indices.layout().dims().eq([2, 1]));
    assert_eq!(&*indices.as_slice::<u32>()?, [1, 0]);
    assert!(!indices.requires_grad());
    assert_eq!(
        &*values.as_slice::<f64>()?,
        &*input.max(1, true).await?.as_slice::<f64>()?
    );

    // The reference is the strict index and a gather; `max` shares a tied cotangent instead.
    let strict = extreme_index(&input, 1, Extremum::Max, true)?;
    assert_eq!(&*indices.as_slice::<u32>()?, &*strict.as_slice::<u32>()?);
    let selected = gradient(&values, &input).await?;
    assert_eq!(selected, [0., 1., 0., 0., 1., 0., 0., 0.]);
    assert_eq!(selected, gradient(&input.gather(&strict, 1).await?, &input).await?);
    assert_eq!(
        gradient(&input.max(1, true).await?, &input).await?,
        [0., 0.5, 0.5, 0., 0.5, 0., 0., 0.5]
    );

    let (columns, rows) = max_with_index(&input, 0).await?;
    assert_eq!(&*columns.as_slice::<f64>()?, [9., 7., 7., 9.]);
    assert_eq!(&*rows.as_slice::<u32>()?, [1, 0, 0, 1]);

    let empty = Tensor::from_slice(&[] as &[f64], &[2, 0])?;
    assert!(max_with_index(&empty, 1).await.is_err());
    Ok(())
}
