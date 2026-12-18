use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    DType,
    Device,
    DeviceRef,
    DynLayout,
    Result,
    Tensor,
    autograd::{
        ConstantOutputs,
        GradStore,
        direction_coefficients,
        grad,
        jvp,
        jvp_graph,
        taylor,
        taylor_graph,
        vjp,
        vjp_graph,
    },
};

const W: usize = 128;
const REJECT: ConstantOutputs = ConstantOutputs::Reject;

async fn eager(x: &[Tensor; 6]) -> Result<(Tensor, Tensor)> {
    let [s, k, q, v, d, b] = x;
    let h = s.layout().dim(1);
    let decayed = s.mul(d).await?;
    let memory = reduction::sum_to_shape(&decayed.mul(k).await?, &[1, h, 1, W]).await?;
    let update = v.sub(&memory).await?.mul(b).await?;
    let next = decayed.add(&k.mul(&update).await?).await?;
    Ok((reduction::sum_to_shape(&next.mul(q).await?, &[1, h, 1, W]).await?, next))
}
async fn step(x: &[Tensor; 6]) -> Result<(Tensor, Tensor)> {
    let result = super::fused_step(x.each_ref()).await?;
    if matches!(x[0].device(), DeviceRef::Cpu) {
        assert!(result.is_none());
        // Exercise the production attachment and rules with CPU eager forward values. This is not a
        // public CPU fused specialization or a claim about the native forward reduction tree.
        let (output, next) = clumsy_tensor::no_grad(eager(x)).await?;
        super::derivatives::record(output, next, x.each_ref())
    } else {
        Ok(result.expect("eligible tracked native step"))
    }
}
async fn data(values: &[f32], shape: &[usize], device: &Device, offset: usize) -> Result<Tensor> {
    let mut backing = vec![19.25; values.len() + offset].into_boxed_slice();
    backing[offset..].copy_from_slice(values);
    Tensor::from_slice_on(&backing, &[backing.len()], device)
        .await?
        .narrow(0, offset, values.len())?
        .reshape(shape)
}
async fn sparse(shape: &[usize], value: f32, device: &Device) -> Result<Tensor> {
    let mut values = vec![0f32; shape.iter().product()].into_boxed_slice();
    values[0] = value;
    data(&values, shape, device, 0).await
}
async fn fixture(device: &Device, values: [f32; 6], tracked: [bool; 6]) -> Result<[Tensor; 6]> {
    let shapes = [
        [1, 1, W, W],
        [1, 1, W, 1],
        [1, 1, W, 1],
        [1, 1, 1, W],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
    ];
    let mut result = Vec::new();
    for i in 0..6 {
        let t = sparse(&shapes[i], values[i], device).await?;
        result.push(if tracked[i] { t.with_grad()? } else { t });
    }
    Ok(result.try_into().unwrap())
}
async fn first(tensor: &Tensor) -> Result<f32> {
    Ok(tensor.to_device(&Device::Cpu).await?.as_slice::<f32>()?[0])
}
async fn is_sparse(tensor: &Tensor, expected: f32) -> Result<()> {
    let host = tensor.to_device(&Device::Cpu).await?;
    let values = host.as_slice::<f32>()?;
    assert_eq!(values[0], expected);
    assert!(values[1..].iter().all(|&v| v == 0.));
    Ok(())
}
async fn same(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.dtype(), b.dtype());
    assert_eq!(a.shape(), b.shape());
    let a = a.to_device(&Device::Cpu).await?;
    let b = b.to_device(&Device::Cpu).await?;
    for (i, (&a, &b)) in a.as_slice::<f32>()?.iter().zip(b.as_slice::<f32>()?.iter()).enumerate() {
        assert!(
            (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits(),
            "index{i}: {a} vs {b}"
        );
    }
    Ok(())
}
async fn linear(direction: &Tensor, order: usize) -> Result<Box<[Tensor]>> {
    Ok(direction_coefficients(direction, order).await?.into_boxed_slice())
}

async fn alias_contracts(device: &Device) -> Result<()> {
    let mut x = fixture(
        device,
        [1., 1., 0., 2., 1., 1. / 16777216.],
        [false, true, false, false, false, false],
    )
    .await?;
    x[2] = x[1].clone();
    let pair = step(&x).await?;
    let seed = sparse(&[1, 1, 1, W], 16777216., device).await?;
    let store = backward(&pair.0, Some(&seed), BackwardMode::Detached).await?;
    is_sparse(store.get(&x[1])?.unwrap(), 16777215.).await?;
    let baseline = backward(&eager(&x).await?.0, Some(&seed), BackwardMode::Detached).await?;
    same(store.get(&x[1])?.unwrap(), baseline.get(&x[1])?.unwrap()).await?;

    let mut x = fixture(
        device,
        [1., 2., 0., 2.5, 1., 0.],
        [false, false, false, false, true, false],
    )
    .await?;
    x[5] = x[4].clone();
    let pair = step(&x).await?;
    let seed = sparse(&[1, 1, W, W], 1., device).await?;
    let old = sparse(&[1, 1, 1, 1], 16777216., device).await?;
    let mut store = GradStore::new();
    store.accumulate(&x[4], Some(&old)).await?;
    store.accumulate(&pair.1, Some(&seed)).await?;
    is_sparse(store.get(&x[4])?.unwrap(), 16777213.).await?;
    store.reset();
    store.accumulate(&pair.1, Some(&seed)).await?;
    is_sparse(store.get(&x[4])?.unwrap(), -2.).await?;
    let zeros = creation::full_like(&seed, 0.).await?;
    let zero_store = backward(&pair.1, Some(&zeros), BackwardMode::Detached).await?;
    is_sparse(zero_store.get(&x[4])?.unwrap(), 0.).await?;
    let repeat = backward(&pair.1, Some(&seed), BackwardMode::Detached).await?;
    is_sparse(repeat.get(&x[4])?.unwrap(), -2.).await?;

    let ancestor = sparse(&[W * W], 2., device).await?.with_grad()?;
    let prefix = ancestor.narrow(0, 0, W)?;
    let key = prefix.reshape(&[1, 1, W, 1])?;
    let factor = ancestor.narrow(0, 0, 1)?.reshape(&[1, 1, 1, 1])?;
    let x = [
        ancestor.reshape(&[1, 1, W, W])?,
        key.clone(),
        key,
        prefix.reshape(&[1, 1, 1, W])?,
        factor.clone(),
        factor,
    ];
    let pair = step(&x).await?;
    is_sparse(&pair.1, -20.).await?;
    is_sparse(&pair.0, -40.).await?;
    let seed = sparse(&[1, 1, 1, W], 1., device).await?;
    let derivatives = vjp(&[(&pair.0, &seed)], &[&ancestor], REJECT).await?;
    is_sparse(&derivatives[0], -148.).await?;
    Ok(())
}

async fn derivative_histories(device: &Device) -> Result<()> {
    for (k, first_value, later) in [(0.5, 4.5, 3.), (0., 0., 15.)] {
        let x = fixture(
            device,
            [2., k, 3., 5., 1., 0.5],
            [false, true, false, false, false, false],
        )
        .await?;
        let pair = step(&x).await?;
        let h = x[1].mul_scalar(2f32).await?;
        let seed = h.reshape(&[1, 1, 1, W])?;
        let v = vjp_graph(&[(&pair.0, &seed)], &[&x[1]], REJECT).await?.remove(0);
        let j = jvp_graph(&[&pair.0], &[&x[1]], &[&h], REJECT).await?.remove(0);
        let t = taylor_graph(&[&pair.0], &[&x[1]], &[&[&h]], REJECT)
            .await?
            .remove(1)
            .remove(0);
        for value in [v, j, t] {
            assert!(value.requires_grad());
            is_sparse(&value, first_value).await?;
            let loss = reduction::sum_to_shape(&value, &[]).await?;
            let next = grad(&loss, &[&x[1]]).await?;
            is_sparse(&next[0], later).await?;
        }
        let v = vjp(&[(&pair.0, &seed)], &[&x[1]], REJECT).await?.remove(0);
        let j = jvp(&[&pair.0], &[&x[1]], &[&h], REJECT).await?.remove(0);
        let t = taylor(&[&pair.0], &[&x[1]], &[&[&h]], REJECT)
            .await?
            .remove(1)
            .remove(0);
        for value in [v, j, t] {
            assert!(!value.requires_grad());
            is_sparse(&value, first_value).await?;
        }
    }
    Ok(())
}

async fn selected_state(device: &Device) -> Result<()> {
    let x = fixture(device, [2., 0.5, 3., 5., 1., 0.5], [true; 6]).await?;
    let pair = step(&x).await?;
    is_sparse(&pair.1, 3.).await?;
    is_sparse(&pair.0, 9.).await?;
    let rseed = sparse(&[1, 1, 1, W], 1., device).await?;
    let nseed = sparse(&[1, 1, W, W], 1., device).await?;
    let v = vjp(&[(&pair.0, &rseed)], &[&pair.1, &x[2]], REJECT).await?;
    is_sparse(&v[0], 3.).await?;
    is_sparse(&v[1], 3.).await?;
    let v = vjp(&[(&pair.0, &rseed), (&pair.1, &nseed)], &[&pair.1, &x[2]], REJECT).await?;
    is_sparse(&v[0], 4.).await?;
    let dn = sparse(&[1, 1, W, W], 2., device).await?;
    let dq = sparse(&[1, 1, W, 1], 5., device).await?;
    let j = jvp(&[&pair.0], &[&pair.1, &x[2]], &[&dn, &dq], REJECT).await?;
    is_sparse(&j[0], 21.).await?;
    let cn = linear(&dn, 3).await?;
    let cq = linear(&dq, 3).await?;
    let rn = cn.iter().collect::<Box<[_]>>();
    let rq = cq.iter().collect::<Box<[_]>>();
    let series = taylor(&[&pair.0, &pair.1], &[&pair.1, &x[2]], &[&rn, &rq], REJECT).await?;
    assert_eq!(series.len(), 4);
    for (row, expected) in series.iter().zip([[9., 3.], [21., 2.], [10., 0.], [0., 0.]]) {
        assert_eq!(row.len(), 2);
        for (t, v) in row.iter().zip(expected) {
            is_sparse(t, v).await?;
        }
    }
    assert!(vjp(&[(&pair.0, &rseed)], &[&pair.1, &x[0]], REJECT).await.is_err());
    assert!(
        jvp(&[&pair.0], &[&pair.1, &x[0]], &[&dn, &nseed], REJECT)
            .await
            .is_err()
    );
    assert!(
        taylor(&[&pair.0], &[&pair.1, &x[0]], &[&[&dn], &[&nseed]], REJECT)
            .await
            .is_err()
    );
    let mut aliased = x;
    aliased[2] = aliased[1].clone();
    let pair = step(&aliased).await?;
    assert!(
        vjp(&[(&pair.0, &rseed)], &[&pair.1, &aliased[2]], REJECT)
            .await
            .is_err()
    );
    Ok(())
}

async fn taylor_activity_and_degree(device: &Device) -> Result<()> {
    let mut x = fixture(
        device,
        [0., 1., 0., 0., 1., 1.],
        [false, false, false, true, false, false],
    )
    .await?;
    let mut k = vec![0f32; W].into_boxed_slice();
    k[0] = 1.;
    k[1] = f32::INFINITY;
    x[1] = data(&k, &[1, 1, W, 1], device, 0).await?;
    let dv = sparse(&[1, 1, 1, W], 1., device).await?;
    let pair = step(&x).await?;
    let series = taylor(&[&pair.1], &[&x[3]], &[&[&dv]], REJECT).await?;
    assert_eq!(first(&series[1][0]).await?, 1.);
    let series = taylor_graph(&[&pair.1], &[&x[3]], &[&[&dv]], REJECT).await?;
    assert_eq!(first(&series[1][0]).await?, 1.);
    let tangent = jvp(&[&pair.1], &[&x[3]], &[&dv], REJECT).await?;
    assert_eq!(first(&tangent[0]).await?, 1.);
    x[0] = x[0].with_grad()?;
    let ds = creation::full_like(&x[0], 0.).await?;
    let pair = step(&x).await?;
    let series = taylor(&[&pair.1], &[&x[0], &x[3]], &[&[&ds], &[&dv]], REJECT).await?;
    assert!(first(&series[1][0]).await?.is_nan());
    let tangent = jvp(&[&pair.1], &[&x[0], &x[3]], &[&ds, &dv], REJECT).await?;
    assert!(first(&tangent[0]).await?.is_nan());

    let x = fixture(device, [1.; 6], [true; 6]).await?;
    let pair = step(&x).await?;
    let mut coefficients = Vec::new();
    for t in &x {
        coefficients.push(linear(&t.detach(), 7).await?);
    }
    let rows = coefficients
        .iter()
        .map(|row| row.iter().collect::<Box<[_]>>())
        .collect::<Box<[_]>>();
    let slices = rows.iter().map(|row| row.as_ref()).collect::<Box<[_]>>();
    let actual = taylor(&[&pair.0, &pair.1], &x.each_ref(), &slices, REJECT).await?;
    assert_eq!(actual.len(), 8);
    for (row, expected) in actual.iter().zip([
        [1., 1.],
        [1., 0.],
        [-6., -6.],
        [-15., -9.],
        [-14., -5.],
        [-6., -1.],
        [-1., 0.],
        [0., 0.],
    ]) {
        assert_eq!(row.len(), 2);
        for (t, v) in row.iter().zip(expected) {
            is_sparse(t, v).await?;
        }
    }
    Ok(())
}

async fn recurrence(device: &Device) -> Result<()> {
    let x = fixture(device, [1., 1., 1., 2., 1., 0.5], [true, true, true, true, false, true]).await?;
    let mut inputs = x.clone();
    let mut output = None;
    for expected in [1.5, 1.75, 1.875] {
        let pair = step(&inputs).await?;
        is_sparse(&pair.0, expected).await?;
        is_sparse(&pair.1, expected).await?;
        inputs[0] = pair.1;
        output = Some(pair.0);
    }
    let output = output.unwrap();
    let seed = sparse(&[1, 1, 1, W], 1., device).await?;
    let result = vjp(&[(&output, &seed)], &[&x[0], &x[3], &x[5]], REJECT).await?;
    for (t, v) in result.iter().zip([0.125, 0.875, 0.75]) {
        is_sparse(t, v).await?;
    }
    let direction = sparse(&[1, 1, 1, 1], 1., device).await?;
    let tangent = jvp(&[&output], &[&x[5]], &[&direction], REJECT).await?;
    is_sparse(&tangent[0], 0.75).await?;
    let coefficients = linear(&direction, 4).await?;
    let refs = coefficients.iter().collect::<Box<[_]>>();
    let series = taylor(&[&output], &[&x[5]], &[&refs], REJECT).await?;
    assert_eq!(series.len(), 5);
    for (row, v) in series.iter().zip([1.875, 0.75, -1.5, 1., 0.]) {
        assert_eq!(row.len(), 1);
        is_sparse(&row[0], v).await?;
    }
    Ok(())
}

async fn strided_seed(shape: [usize; 4], negative_zero: bool, device: &Device) -> Result<Tensor> {
    let rows = shape[1] * shape[2];
    let mut backing = vec![19.25f32; rows * 259 + 3].into_boxed_slice();
    for row in 0..rows {
        for col in 0..W {
            backing[3 + row * 259 + col * 2] = if negative_zero {
                -0.
            } else {
                ((row * W + col) % 29) as f32 / 64. - 0.21875
            };
        }
    }
    Tensor::from_slice_on(&backing, &[backing.len()], device)
        .await?
        .view(DynLayout::strided(&shape, &[rows * 259, shape[2] * 259, 259, 2])?, 3)
}

async fn full_values_and_freshness(device: &Device) -> Result<()> {
    let h = 3;
    let shapes = [
        [1, h, W, W],
        [1, h, W, 1],
        [1, h, W, 1],
        [1, h, 1, W],
        [1, h, 1, 1],
        [1, h, 1, 1],
    ];
    let mut values = Vec::new();
    let mut before = Vec::new();
    for (i, shape) in shapes.iter().enumerate() {
        let count = shape.iter().product();
        let data_values = (0..count)
            .map(|j| match i {
                4 => 1.,
                5 => 0.25,
                _ => ((j * 13 + i * 7) % 31) as f32 / 128. - 0.1171875,
            })
            .collect::<Box<[_]>>();
        let t = data(&data_values, shape, device, 1).await?.with_grad()?;
        before.push(to_le_bytes(&t).await?);
        values.push(t);
    }
    let x: [Tensor; 6] = values.try_into().unwrap();
    let reference = eager(&x).await?;
    let actual = step(&x).await?;
    let another = step(&x).await?;
    for output in [&actual.0, &actual.1] {
        assert!(output.requires_grad());
        assert!(x.iter().all(|input| !output.shares_storage(input)));
    }
    assert!(!actual.0.shares_storage(&actual.1));
    assert!(!actual.0.shares_storage(&another.0) && !actual.1.shares_storage(&another.1));
    same(&actual.0, &reference.0).await?;
    same(&actual.1, &reference.1).await?;
    for negative_zero in [false, true] {
        let rseed = strided_seed([1, h, 1, W], negative_zero, device).await?;
        let nseed = strided_seed([1, h, W, W], negative_zero, device).await?;
        let rbefore = to_le_bytes(&rseed).await?;
        let nbefore = to_le_bytes(&nseed).await?;
        for roots in 0..3 {
            let aroots = match roots {
                0 => vec![(&actual.0, &rseed)],
                1 => vec![(&actual.1, &nseed)],
                _ => vec![(&actual.0, &rseed), (&actual.1, &nseed)],
            };
            let eroots = match roots {
                0 => vec![(&reference.0, &rseed)],
                1 => vec![(&reference.1, &nseed)],
                _ => vec![(&reference.0, &rseed), (&reference.1, &nseed)],
            };
            let a = vjp(&aroots, &x.each_ref(), REJECT).await?;
            let e = vjp(&eroots, &x.each_ref(), REJECT).await?;
            assert_eq!(a.len(), 6);
            for (a, e) in a.iter().zip(&e) {
                assert_eq!(a.dtype(), DType::F32);
                same(a, e).await?;
                assert!(x.iter().all(|input| !a.shares_storage(input)));
                assert!(!a.shares_storage(&rseed) && !a.shares_storage(&nseed));
            }
        }
        assert_eq!(to_le_bytes(&rseed).await?, rbefore);
        assert_eq!(to_le_bytes(&nseed).await?, nbefore);
    }
    for (input, bytes) in x.iter().zip(before) {
        assert_eq!(to_le_bytes(input).await?, bytes);
    }
    let seed = strided_seed([1, h, 1, W], false, device).await?;
    let first = backward(&actual.0, Some(&seed), BackwardMode::Detached).await?;
    let second = backward(&actual.0, Some(&seed), BackwardMode::Detached).await?;
    for input in &x {
        same(first.get(input)?.unwrap(), second.get(input)?.unwrap()).await?;
    }
    Ok(())
}

async fn admission_and_recording(device: &Device) -> Result<()> {
    let x = fixture(
        device,
        [1., 1., 1., 2., 1., 0.5],
        [false, false, true, false, false, false],
    )
    .await?;
    let pair = step(&x).await?;
    assert!(pair.0.requires_grad());
    assert!(!pair.1.requires_grad());
    let pair = clumsy_tensor::no_grad(step(&x)).await?;
    assert!(!pair.0.requires_grad() && !pair.1.requires_grad());
    let x = fixture(device, [1., 1., 1., 2., 1., 0.5], [true; 6]).await?;
    let pair = clumsy_tensor::no_grad(step(&x)).await?;
    assert!(!pair.0.requires_grad() && !pair.1.requires_grad());
    for dtype in [DType::BF16, DType::F64] {
        let q = x[2].detach().with_grad_dtype(dtype)?;
        let mut inputs = x.each_ref();
        inputs[2] = &q;
        assert!(super::fused_step(inputs).await?.is_none());
    }
    let strided = x[0].permute(&[0, 1, 3, 2])?;
    let mut inputs = x.each_ref();
    inputs[0] = &strided;
    assert!(super::fused_step(inputs).await?.is_none());
    if !matches!(device, Device::Cpu) {
        let key = x[1].to_device(&Device::Cpu).await?;
        assert!(super::step(&x[0], &key, &x[2], &x[3], &x[4], &x[5]).await.is_err());
    }
    clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("state", &x[0])?;
        assert!(super::fused_step(x.each_ref()).await?.is_none());
        Ok(x[0].clone())
    })
    .await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_aliases_preserve_sequential_publication() -> Result<()> {
    alias_contracts(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_derivatives_keep_seed_direction_and_coefficient_histories() -> Result<()> {
    derivative_histories(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_returned_state_is_a_selectable_cut_point() -> Result<()> {
    selected_state(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_taylor_preserves_activity_and_full_polynomial_degree() -> Result<()> {
    taylor_activity_and_degree(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_shared_parameter_recurrence_keeps_state_gradients() -> Result<()> {
    recurrence(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_full_values_strided_seeds_and_fresh_storage() -> Result<()> {
    full_values_and_freshness(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_admission_and_recording_contracts() -> Result<()> {
    admission_and_recording(&Device::Cpu).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA/HIP and matching kernel images"]
async fn native_cached_step_preserves_all_derivative_contracts() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    alias_contracts(&device).await?;
    derivative_histories(&device).await?;
    selected_state(&device).await?;
    taylor_activity_and_degree(&device).await?;
    recurrence(&device).await?;
    full_values_and_freshness(&device).await?;
    admission_and_recording(&device).await
}
