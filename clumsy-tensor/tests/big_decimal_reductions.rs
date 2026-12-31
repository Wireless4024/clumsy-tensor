use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalError,
};
use clumsy_tensor::{
    Result,
    Tensor,
    TensorElement,
    autograd::{
        BackwardMode,
        ConstantOutputs::Reject,
        backward,
        grad,
        jvp,
        jvp_graph,
        vjp_graph,
    },
    capture,
    operation::reduction::{
        Extremum,
        extreme_index,
        extreme_index_on_owner,
        max_to_shape,
        min_to_shape,
    },
};

// One ULP above one at this width. Rounding through F64 would tie the two.
fn above_one<const N: usize>() -> BigDecimal<N> {
    let scale = BigDecimal::<N>::max_precision() as i32 - 1;
    let unit = (0..scale).fold(BigInteger::ONE, |x, _| x * BigInteger::TEN);
    BigDecimal::from_parts(unit + BigInteger::ONE, scale)
}

async fn layouts<const N: usize>() -> Result<()>
where
    BigDecimal<N>: TensorElement,
{
    let one = BigDecimal::<N>::ONE;
    let high = above_one::<N>();
    let x = Tensor::from_slice(&[high, -high, one, -one, high, -high, high, -high], &[4, 2])?
        .narrow(0, 1, 3)?
        .with_grad()?;
    let repeated = x.broadcast_as(&[4, 3, 2])?;
    let captured = capture::with_capture(async {
        capture::input("x", &repeated)?;
        Ok([
            min_to_shape(&repeated, &[2]).await?,
            max_to_shape(&repeated, &[2]).await?,
            extreme_index(&repeated, -2, Extremum::Min, true)?,
            extreme_index_on_owner(&repeated, -2, Extremum::Max, true).await?,
        ])
    })
    .await?;
    let [min, max, imin, imax] = captured.output;
    assert_eq!(min.detach().as_slice::<BigDecimal<N>>()?, [one, -high]);
    assert_eq!(max.detach().as_slice::<BigDecimal<N>>()?, [high, -one]);
    for (index, expected) in [(&imin, [0, 1]), (&imax, [1, 0])] {
        assert!(!index.requires_grad());
        assert!(index.layout().dims().eq([4, 1, 2]));
        assert_eq!(&*index.as_slice::<u32>()?, expected.repeat(4));
    }
    let nodes = &captured.trace.nodes;
    assert_eq!(nodes.len(), 4);
    assert_eq!(nodes[0].operation.kind, "clumsy.view.min_to");
    assert_eq!(nodes[1].operation.kind, "clumsy.view.max_to");
    assert_eq!(nodes[2].operation.kind, "clumsy.view.argmin");
    assert_eq!(nodes[3].operation.kind, "clumsy.view.argmax");
    assert_eq!(nodes[3].operation.config, serde_json::json!({"axis":1,"strict":true}));

    assert_eq!(repeated.argmax(0).await?.as_slice::<u32>()?, [0; 6]);
    assert_eq!(x.argmin(-2).await?.as_slice::<u32>()?, [0, 1]);
    assert_eq!(x.min(.., false).await?.detach().as_slice::<BigDecimal<N>>()?, [-high]);
    let kept = repeated.max((0, 1), true).await?;
    assert!(kept.layout().dims().eq([1, 1, 2]));
    let dx = grad(&kept.sum(.., false).await?, &[&x]).await?.remove(0);
    let zero = BigDecimal::ZERO;
    let half = BigDecimal::from_parts(BigInteger::from(5i64), 1);
    assert_eq!(dx.as_slice::<BigDecimal<N>>()?, [zero, one, half, zero, half, zero]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn exact_winners_strides_broadcast_and_capture() -> Result<()> {
    layouts::<3>().await?;
    layouts::<15>().await
}

async fn empty<const N: usize>() -> Result<()>
where
    BigDecimal<N>: TensorElement,
{
    let x = Tensor::from_slice::<BigDecimal<N>>(&[], &[2, 0])?.with_grad()?;
    for result in [x.min(1, true).await, x.max(.., false).await] {
        assert_eq!(
            result.unwrap_err().downcast_ref::<DecimalError>(),
            Some(&DecimalError::Domain)
        );
    }
    for index in [x.argmin(-1).await?, x.argmax(-1).await?] {
        assert!(index.layout().dims().eq([2, 1]));
        assert_eq!(index.as_slice::<u32>()?, [0, 0]);
    }
    assert!(x.argmax(0).await?.layout().dims().eq([1, 0]));
    assert!(x.min((), false).await?.layout().dims().eq([2, 0]));
    let y = x.max(0, false).await?;
    assert!(y.layout().dims().eq([0]));
    assert!(
        grad(&y.sum(.., false).await?, &[&x]).await?[0]
            .layout()
            .dims()
            .eq([2, 0])
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn empty_buckets_and_empty_outputs_are_distinct() -> Result<()> {
    empty::<3>().await?;
    empty::<15>().await
}

async fn derivatives<const N: usize>() -> Result<()>
where
    BigDecimal<N>: TensorElement,
{
    let zero = BigDecimal::<N>::ZERO;
    let one = BigDecimal::<N>::ONE;
    let half = BigDecimal::from_parts(BigInteger::from(5i64), 1);
    let high = above_one::<N>();
    let twice = high + high;
    let x = Tensor::from_slice(&[one, high, high, -one, -high, -high], &[2, 3])?.with_grad()?;
    let seed = Tensor::from_slice(&[twice, zero], &[2])?.with_grad()?;
    let direction = Tensor::from_slice(&[one, zero, twice, -one, zero, -twice], &[2, 3])?.with_grad()?;
    for (y, reverse, forward, shares) in [
        (
            x.min(-1, false).await?,
            [twice, zero, zero, zero, zero, zero],
            [one, -high],
            [one, zero, zero, zero, half, half],
        ),
        (
            x.max(-1, false).await?,
            [zero, high, high, zero, zero, zero],
            [high, -one],
            [zero, half, half, one, zero, zero],
        ),
    ] {
        let terminal = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        let vjp = vjp_graph(&[(&y, &seed)], &[&x], Reject).await?.remove(0);
        for dx in [terminal.get(&x)?.unwrap(), &vjp] {
            assert_eq!(dx.detach().as_slice::<BigDecimal<N>>()?, reverse);
        }
        let direct = jvp(&[&y], &[&x], &[&direction], Reject).await?.remove(0);
        let tangent = jvp_graph(&[&y], &[&x], &[&direction], Reject).await?.remove(0);
        for dy in [&direct, &tangent] {
            assert_eq!(dy.detach().as_slice::<BigDecimal<N>>()?, forward);
        }
        // Freeze the winner set, not the seed (even a zero seed) or direction.
        let ds = grad(&vjp.sum(.., false).await?, &[&seed]).await?;
        assert_eq!(ds[0].as_slice::<BigDecimal<N>>()?, [one, one]);
        let dd = grad(&tangent.sum(.., false).await?, &[&direction]).await?;
        assert_eq!(dd[0].as_slice::<BigDecimal<N>>()?, shares);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn equal_shares_and_retained_seed_histories() -> Result<()> {
    derivatives::<3>().await?;
    derivatives::<15>().await
}
