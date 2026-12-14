use clumsy_tensor::{
    Device,
    GradStore,
    Result,
    Tensor,
};

async fn host(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(clumsy_tensor::DType::F64)
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * b.abs().max(1.) || (a.is_nan() && b.is_nan()),
            "gradient {i}: {a} != {b}"
        );
    }
}
// Numerical derivatives use only public forward values and independently
// perturbed F64 inputs, not any derivative body or device reference result.
async fn finite_difference(
    device: &Device,
    values: &[(&[f64], &[usize])],
    f: impl AsyncFn(&[Tensor]) -> Result<Tensor>,
) -> Result<()> {
    let mut inputs = Vec::new();
    for (x, s) in values {
        inputs.push(Tensor::from_slice_on(x, s, device).await?.with_grad()?);
    }
    let output = f(&inputs).await?;
    let shape = output.layout().dims().collect::<Vec<_>>();
    let seed = (0..output.numel())
        .map(|i| ((i % 7) as f64 - 2.5) * 0.3)
        .collect::<Vec<_>>();
    let gradient = Tensor::from_slice_on(&seed, &shape, device).await?;
    let mut store = GradStore::new();
    output.backward_into(Some(&gradient), &mut store).await?;
    let mut expected = Vec::new();
    for x in &inputs {
        expected.push(host(store.get(x).unwrap().expect("all input gradients")).await?);
    }
    for (index, (value, _)) in values.iter().enumerate() {
        for at in 0..value.len() {
            let h = 1e-5 * (1. + value[at].abs());
            let mut losses = [0.; 2];
            for (side, loss) in losses.iter_mut().enumerate() {
                let altered = values
                    .iter()
                    .enumerate()
                    .map(|(i, (data, shape))| {
                        let mut data = data.to_vec();
                        if i == index {
                            data[at] += if side == 0 { h } else { -h };
                        }
                        Tensor::from_slice(&data, shape)
                    })
                    .collect::<Result<Vec<_>>>()?;
                *loss = host(&f(&altered).await?)
                    .await?
                    .iter()
                    .zip(&seed)
                    .map(|(a, b)| a * b)
                    .sum();
            }
            close(&[expected[index][at]], &[(losses[0] - losses[1]) / (2. * h)], 2e-7);
        }
    }
    let held = inputs
        .iter()
        .map(|x| store.get(x).unwrap().unwrap().clone())
        .collect::<Vec<_>>();
    output.backward_into(Some(&gradient), &mut store).await?;
    for (x, want) in inputs.iter().zip(&expected) {
        close(
            &host(store.get(x).unwrap().unwrap()).await?,
            &want.iter().map(|v| 2. * v).collect::<Vec<_>>(),
            2e-12,
        );
    }
    store.reset();
    output.backward_into(Some(&gradient), &mut store).await?;
    for ((x, held), want) in inputs.iter().zip(&held).zip(&expected) {
        assert!(held.shares_storage(store.get(x).unwrap().unwrap()));
        close(&host(held).await?, want, 2e-12);
    }
    Ok(())
}
#[path = "expanded_backward/elementwise.rs"]
mod elementwise;
#[path = "expanded_backward/indexing.rs"]
mod indexing;
