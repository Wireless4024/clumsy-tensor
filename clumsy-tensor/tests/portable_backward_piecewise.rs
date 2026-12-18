use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    GradStore,
    Result,
    Tensor,
    TensorError,
};

async fn tensor(values: &[f64], dtype: DType, device: &Device) -> Result<Tensor> {
    match dtype {
        DType::BF16 => {
            Tensor::from_slice_on(
                &values.iter().map(|&x| BF16::from_f32(x as f32)).collect::<Vec<_>>(),
                &[values.len()],
                device,
            )
            .await
        }
        DType::F32 => {
            Tensor::from_slice_on(
                &values.iter().map(|&x| x as f32).collect::<Vec<_>>(),
                &[values.len()],
                device,
            )
            .await
        }
        DType::F64 => Tensor::from_slice_on(values, &[values.len()], device).await,
        _ => unreachable!(),
    }
}

async fn view(values: &[f64], dtype: DType, step: usize, origin: usize, device: &Device) -> Result<Tensor> {
    let mut backing = vec![-97.; origin + values.len() * step + 2];
    for (i, &value) in values.iter().enumerate() {
        backing[origin + i * step] = value;
    }
    tensor(&backing, dtype, device)
        .await?
        .view(DynLayout::strided(&[values.len()], &[step])?, origin)
}

async fn values(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .as_slice::<f64>()?
        .to_vec())
}

fn round(value: f64, dtype: DType) -> f64 {
    match dtype {
        DType::BF16 => f64::from(BF16::from_f32(value as f32).to_f32()),
        DType::F32 => f64::from(value as f32),
        DType::F64 => value,
        _ => unreachable!(),
    }
}

fn exact(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
            "index {i}: {actual:?} != {expected:?}"
        );
    }
}

fn requested(value: Tensor, dtype: DType, needed: bool) -> Result<Tensor> {
    if needed {
        value.with_grad_dtype(dtype)
    } else {
        Ok(value)
    }
}

fn seed_dtype(primal: DType, destinations: &[DType], requested: u8) -> DType {
    if primal == DType::BF16
        && destinations
            .iter()
            .enumerate()
            .any(|(i, &dtype)| requested & (1 << i) != 0 && dtype == DType::F32)
    {
        DType::F32
    } else {
        primal
    }
}

async fn check_destinations(
    root: &Tensor,
    leaves: &[&Tensor],
    dtypes: &[DType],
    seed: &Tensor,
    expected: &[&[f64]],
) -> Result<()> {
    let mut store = GradStore::new();
    store.accumulate(root, Some(seed)).await?;
    let aliases = leaves
        .iter()
        .map(|leaf| store.get(leaf).map(|x| x.cloned()))
        .collect::<Result<Vec<_>>>()?;
    for (i, leaf) in leaves.iter().enumerate() {
        if !leaf.requires_grad() {
            assert!(aliases[i].is_none());
            continue;
        }
        assert_eq!(aliases[i].as_ref().unwrap().dtype(), dtypes[i]);
        exact(&values(aliases[i].as_ref().unwrap()).await?, expected[i]);
    }

    // Retain storage containing NaNs, then overwrite it with the ordinary seed.
    // The retained aliases must observe both the overwrite and subsequent Add.
    store.reset();
    let poison = view(
        &vec![f64::NAN; seed.numel()],
        seed.dtype(),
        5,
        4,
        &seed.device().to_owned(),
    )
    .await?;
    store.accumulate(root, Some(&poison)).await?;
    store.reset();
    for add in [false, true] {
        store.accumulate(root, Some(seed)).await?;
        for (i, leaf) in leaves.iter().enumerate() {
            if !leaf.requires_grad() {
                assert!(store.get(leaf)?.is_none());
                continue;
            }
            let expected = expected[i]
                .iter()
                .map(|&x| if add { round(x + x, dtypes[i]) } else { x })
                .collect::<Vec<_>>();
            exact(&values(store.get(leaf)?.unwrap()).await?, &expected);
            exact(&values(aliases[i].as_ref().unwrap()).await?, &expected);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn extrema_destinations_preserve_ties_unordered_values_and_frozen_shares() -> Result<()> {
    let device = Device::from_env()?;
    let a = [
        2.,
        -0.,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        4.,
        f64::NAN,
        1.,
        3.,
        1.,
        3.,
        -2.,
        5.,
        7.,
        2.,
        0.,
        2.,
    ];
    let b = [
        2.,
        0.,
        f64::INFINITY,
        f64::NEG_INFINITY,
        4.,
        f64::NAN,
        f64::NAN,
        3.,
        1.,
        3.,
        1.,
        -1.,
        4.,
        8.,
        3.,
        -0.,
        2.,
    ];
    let seed = [
        6.,
        -0.,
        8.,
        10.,
        12.,
        14.,
        16.,
        f64::NAN,
        f64::INFINITY,
        18.,
        20.,
        -4.,
        2.,
        22.,
        24.,
        -0.,
        26.,
    ];
    // The first seven cells are ties or unordered; the remaining cells include
    // ordered losers with NaN/Inf seeds. These expected arrays are independent
    // of the implementation's comparison/complement masks.
    let max_left = [
        3.,
        -0.,
        4.,
        5.,
        12.,
        14.,
        16.,
        0.,
        f64::INFINITY,
        0.,
        20.,
        0.,
        2.,
        0.,
        0.,
        -0.,
        13.,
    ];
    let max_right = [
        3.,
        -0.,
        4.,
        5.,
        12.,
        14.,
        16.,
        f64::NAN,
        0.,
        18.,
        0.,
        -4.,
        0.,
        22.,
        24.,
        -0.,
        13.,
    ];
    for (primal, left, right, needed) in [
        (DType::F32, DType::F32, DType::F32, 3),
        (DType::F32, DType::F32, DType::F32, 1),
        (DType::F32, DType::F32, DType::F32, 2),
        (DType::F64, DType::F64, DType::F64, 3),
        (DType::BF16, DType::BF16, DType::BF16, 3),
        (DType::BF16, DType::F32, DType::F32, 3),
        (DType::BF16, DType::F32, DType::BF16, 3),
        (DType::BF16, DType::BF16, DType::F32, 3),
        (DType::BF16, DType::BF16, DType::F32, 1),
    ] {
        let lhs = requested(view(&a, primal, 2, 1, &device).await?, left, needed & 1 != 0)?;
        let rhs = requested(view(&b, primal, 3, 2, &device).await?, right, needed & 2 != 0)?;
        let grad = view(&seed, seed_dtype(primal, &[left, right], needed), 4, 3, &device).await?;
        for maximum in [false, true] {
            let root = if maximum {
                lhs.maximum(&rhs).await?
            } else {
                lhs.minimum(&rhs).await?
            };
            let expected: [&[f64]; 2] = if maximum {
                [&max_left, &max_right]
            } else {
                [&max_right, &max_left]
            };
            check_destinations(&root, &[&lhs, &rhs], &[left, right], &grad, &expected).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn clamp_destinations_preserve_endpoint_reversed_and_nan_predicates() -> Result<()> {
    let device = Device::from_env()?;
    let x = [
        0.,
        -1.,
        1.,
        -2.,
        2.,
        0.,
        f64::NAN,
        1.,
        0.,
        2.,
        f64::NAN,
        0.,
        2.,
        0.,
        -2.,
        0.,
        3.,
    ];
    let lo = [
        -1.,
        -1.,
        -1.,
        -1.,
        -1.,
        1.,
        1.,
        1.,
        1.,
        1.,
        -1.,
        f64::NAN,
        f64::NAN,
        -1.,
        -1.,
        f64::NAN,
        -1.,
    ];
    let hi = [
        1.,
        1.,
        1.,
        1.,
        1.,
        -1.,
        -1.,
        1.,
        1.,
        1.,
        1.,
        1.,
        1.,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        1.,
    ];
    let seed = [
        1.,
        2.,
        3.,
        4.,
        5.,
        6.,
        7.,
        8.,
        f64::NAN,
        10.,
        f64::NAN,
        f64::NAN,
        13.,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        -0.,
    ];
    let dx = [1., 2., 3., 0., 0., 0., 0., 8., 0., 0., 0., 0., 0., 0., 0., 0., 0.];
    let dlo = [0., 0., 0., 4., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.];
    let dhi = [0., 0., 0., 0., 5., 6., 7., 0., 0., 10., 0., 0., 13., 0., 0., 0., -0.];
    for (primal, dtypes, needed) in [
        (DType::F32, [DType::F32; 3], 7),
        (DType::F32, [DType::F32; 3], 1),
        (DType::F32, [DType::F32; 3], 2),
        (DType::F32, [DType::F32; 3], 4),
        (DType::F64, [DType::F64; 3], 7),
        (DType::BF16, [DType::BF16; 3], 7),
        (DType::BF16, [DType::F32; 3], 7),
        (DType::BF16, [DType::BF16, DType::F32, DType::BF16], 7),
    ] {
        for strided in [false, true] {
            let steps = if strided { [2, 3, 4, 5] } else { [1; 4] };
            let x = requested(
                view(&x, primal, steps[0], 1, &device).await?,
                dtypes[0],
                needed & 1 != 0,
            )?;
            let lo = requested(
                view(&lo, primal, steps[1], 2, &device).await?,
                dtypes[1],
                needed & 2 != 0,
            )?;
            let hi = requested(
                view(&hi, primal, steps[2], 3, &device).await?,
                dtypes[2],
                needed & 4 != 0,
            )?;
            let grad = view(&seed, seed_dtype(primal, &dtypes, needed), steps[3], 4, &device).await?;
            check_destinations(
                &x.clamp(&lo, &hi).await?,
                &[&x, &lo, &hi],
                &dtypes,
                &grad,
                &[&dx, &dlo, &dhi],
            )
            .await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn clamp_external_axes_preserve_all_four_source_origins_and_mixed_destinations() -> Result<()> {
    let device = Device::from_env()?;
    async fn external(values: &[f64], dtype: DType, role: usize, device: &Device) -> Result<Tensor> {
        let dims = [2usize; 7];
        let strides: [usize; 7] = core::array::from_fn(|axis| (role + 1) * 3usize.pow(axis as u32));
        let origin = role + 1;
        let mut backing = vec![-97.; origin + strides.iter().sum::<usize>() + 2];
        for (i, &value) in values.iter().enumerate() {
            let offset: usize = (0..7).map(|axis| ((i >> (6 - axis)) & 1) * strides[axis]).sum();
            backing[origin + offset] = value;
        }
        tensor(&backing, dtype, device)
            .await?
            .view(DynLayout::strided(&dims, &strides)?, origin)
    }
    let seed = (0..128).map(|i| (i % 7 + 1) as f64).collect::<Vec<_>>();
    let x = (0..128).map(|i| [-2., 0., 2., 1.][i % 4]).collect::<Vec<_>>();
    let expected: [Vec<f64>; 3] = core::array::from_fn(|parent| {
        (0..128)
            .map(|i| {
                let winner = [1, 0, 2, 0][i % 4];
                if parent == winner { seed[i] } else { 0. }
            })
            .collect()
    });
    for (primal, dtypes) in [
        (DType::F32, [DType::F32; 3]),
        (DType::F64, [DType::F64; 3]),
        (DType::BF16, [DType::BF16; 3]),
        (DType::BF16, [DType::BF16, DType::F32, DType::BF16]),
    ] {
        let x = external(&x, primal, 0, &device).await?.with_grad_dtype(dtypes[0])?;
        let lo = external(&[-1.; 128], primal, 1, &device)
            .await?
            .with_grad_dtype(dtypes[1])?;
        let hi = external(&[1.; 128], primal, 2, &device)
            .await?
            .with_grad_dtype(dtypes[2])?;
        let seed = external(&seed, seed_dtype(primal, &dtypes, 7), 3, &device).await?;
        let root = x.clamp(&lo, &hi).await?;
        let mut store = GradStore::new();
        for accumulated in [false, false, true] {
            if !accumulated {
                store.reset();
            }
            store.accumulate(&root, Some(&seed)).await?;
            for (parent, leaf) in [&x, &lo, &hi].into_iter().enumerate() {
                let expected = expected[parent]
                    .iter()
                    .map(|&v| if accumulated { v + v } else { v })
                    .collect::<Vec<_>>();
                let result = store.get(leaf)?.unwrap();
                assert_eq!(result.dtype(), dtypes[parent]);
                exact(&values(result).await?, &expected);
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn clamp_transposed_tiles_preserve_predicates_casts_and_destination_modes() -> Result<()> {
    let device = Device::from_env()?;
    let (rows, cols) = (641, 673);
    let n = rows * cols;
    async fn column(
        values: &[f64],
        dtype: DType,
        role: usize,
        rows: usize,
        cols: usize,
        device: &Device,
    ) -> Result<Tensor> {
        let pitch = rows + role + 1;
        let origin = role + 3;
        let mut backing = vec![-97.; origin + cols * pitch + 2];
        for (i, &v) in values.iter().enumerate() {
            backing[origin + i / cols + i % cols * pitch] = v;
        }
        tensor(&backing, dtype, device)
            .await?
            .view(DynLayout::strided(&[rows, cols], &[1, pitch])?, origin)
    }
    let x = (0..n)
        .map(|i| [-2., -1., 0., 1., 2., f64::NAN, 0., 0.][i % 8])
        .collect::<Vec<_>>();
    let lo = (0..n).map(|i| if i % 8 == 6 { 2. } else { -1. }).collect::<Vec<_>>();
    let hi = (0..n)
        .map(|i| if i % 8 == 7 { f64::NAN } else { 1. })
        .collect::<Vec<_>>();
    let g = (0..n)
        .map(|i| [257., -0., f64::NAN, 1., f64::INFINITY, 2., -1.][i % 7])
        .collect::<Vec<_>>();
    let routing: [Vec<bool>; 3] = core::array::from_fn(|parent| {
        (0..n)
            .map(|i| {
                [
                    lo[i] <= x[i] && x[i] <= hi[i],
                    x[i] < lo[i] && lo[i] < hi[i],
                    hi[i] < x[i] || hi[i] < lo[i],
                ][parent]
            })
            .collect()
    });
    for (primal, dtypes) in [
        (DType::F32, [DType::F32; 3]),
        (DType::F64, [DType::F64; 3]),
        (DType::BF16, [DType::BF16; 3]),
        (DType::BF16, [DType::BF16, DType::F32, DType::BF16]),
    ] {
        let input = column(&x, primal, 0, rows, cols, &device)
            .await?
            .with_grad_dtype(dtypes[0])?;
        let lower = column(&lo, primal, 1, rows, cols, &device)
            .await?
            .with_grad_dtype(dtypes[1])?;
        let upper = column(&hi, primal, 2, rows, cols, &device)
            .await?
            .with_grad_dtype(dtypes[2])?;
        let sd = seed_dtype(primal, &dtypes, 7);
        let seed = column(&g, sd, 3, rows, cols, &device).await?;
        let initial = column(&vec![-256.; n], sd, 3, rows, cols, &device).await?;
        let poison = column(&vec![f64::NAN; n], sd, 3, rows, cols, &device).await?;
        let root = input.clamp(&lower, &upper).await?;
        let mut store = GradStore::new();
        store.accumulate(&root, Some(&poison)).await?;
        let leaves = [&input, &lower, &upper];
        let aliases = leaves.map(|leaf| store.get(leaf).unwrap().unwrap().clone());
        store.reset();
        store.accumulate(&root, Some(&initial)).await?;
        for add in [false, true] {
            if add {
                store.accumulate(&root, Some(&seed)).await?;
            }
            for parent in 0..3 {
                let expected = (0..n)
                    .map(|i| {
                        let old = if routing[parent][i] { -256. } else { 0. };
                        if add {
                            let contribution = if routing[parent][i] {
                                round(round(g[i], sd), dtypes[parent])
                            } else {
                                0.
                            };
                            round(old + contribution, dtypes[parent])
                        } else {
                            old
                        }
                    })
                    .collect::<Vec<_>>();
                exact(&values(store.get(leaves[parent])?.unwrap()).await?, &expected);
                exact(&values(&aliases[parent]).await?, &expected);
            }
        }
    }
    Ok(())
}

async fn mask(dtype: DType, device: &Device) -> Result<Tensor> {
    let selected = [
        true, false, true, false, true, true, false, true, false, true, true, false, true, false, true, false, true,
    ];
    macro_rules! make {
        ($t:ty, $nonzero:expr) => {{
            let mut backing = [0 as $t; 56];
            for (i, &selected) in selected.iter().enumerate() {
                backing[2 + i * 3] = if selected { $nonzero } else { 0 };
            }
            Tensor::from_slice_on(&backing, &[backing.len()], device).await?
        }};
    }
    let backing = match dtype {
        DType::U8 => make!(u8, 0x80),
        DType::U16 => make!(u16, 0x100),
        DType::U32 => make!(u32, 0x1_0000),
        DType::I64 => make!(i64, i64::MIN),
        _ => unreachable!(),
    };
    backing.view(DynLayout::strided(&[17], &[3])?, 2)
}

#[clumsy_compute_macros::test]
async fn where_destinations_preserve_integer_truth_and_selected_only_seed_values() -> Result<()> {
    let device = Device::from_env()?;
    let seed = [
        f64::NAN,
        f64::NAN,
        -0.,
        -0.,
        2.,
        3.,
        4.,
        5.,
        6.,
        7.,
        8.,
        9.,
        10.,
        11.,
        12.,
        13.,
        14.,
    ];
    let on_true = [
        f64::NAN,
        0.,
        -0.,
        0.,
        2.,
        3.,
        0.,
        5.,
        0.,
        7.,
        8.,
        0.,
        10.,
        0.,
        12.,
        0.,
        14.,
    ];
    let on_false = [
        0.,
        f64::NAN,
        0.,
        -0.,
        0.,
        0.,
        4.,
        0.,
        6.,
        0.,
        0.,
        9.,
        0.,
        11.,
        0.,
        13.,
        0.,
    ];
    for (mask_dtype, primal, left, right, needed) in [
        (DType::U8, DType::F32, DType::F32, DType::F32, 3),
        (DType::U16, DType::F32, DType::F32, DType::F32, 3),
        (DType::U32, DType::F32, DType::F32, DType::F32, 3),
        (DType::I64, DType::F32, DType::F32, DType::F32, 3),
        (DType::U32, DType::F32, DType::F32, DType::F32, 1),
        (DType::U32, DType::F32, DType::F32, DType::F32, 2),
        (DType::I64, DType::F64, DType::F64, DType::F64, 3),
        (DType::U8, DType::BF16, DType::BF16, DType::BF16, 3),
        (DType::U8, DType::BF16, DType::F32, DType::F32, 3),
        (DType::U16, DType::BF16, DType::BF16, DType::F32, 3),
        (DType::U32, DType::BF16, DType::F32, DType::BF16, 3),
    ] {
        let left_value = requested(view(&[2.; 17], primal, 2, 1, &device).await?, left, needed & 1 != 0)?;
        let right_value = requested(view(&[3.; 17], primal, 4, 3, &device).await?, right, needed & 2 != 0)?;
        let root = mask(mask_dtype, &device)
            .await?
            .where_cond(&left_value, &right_value)
            .await?;
        let grad = view(&seed, seed_dtype(primal, &[left, right], needed), 5, 4, &device).await?;
        check_destinations(
            &root,
            &[&left_value, &right_value],
            &[left, right],
            &grad,
            &[&on_true, &on_false],
        )
        .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn piecewise_bf16_contributions_round_before_destination_add() -> Result<()> {
    let device = Device::from_env()?;
    for operation in 0..4 {
        let x = view(&[1.; 17], DType::BF16, 2, 1, &device)
            .await?
            .with_grad_dtype(DType::BF16)?;
        let other = view(&[1.; 17], DType::BF16, 3, 2, &device)
            .await?
            .with_grad_dtype(DType::F32)?;
        let root = match operation {
            0 => x.maximum(&other).await?,
            1 => x.minimum(&other).await?,
            2 => {
                Tensor::from_slice_on(&[1u8; 17], &[17], &device)
                    .await?
                    .where_cond(&x, &other)
                    .await?
            }
            _ => {
                let lower = view(&[0.; 17], DType::BF16, 3, 2, &device)
                    .await?
                    .with_grad_dtype(DType::F32)?;
                x.clamp(&lower, &view(&[2.; 17], DType::BF16, 4, 3, &device).await?)
                    .await?
            }
        };
        let mut store = GradStore::new();
        store
            .accumulate(&x, Some(&tensor(&[-256.; 17], DType::BF16, &device).await?))
            .await?;
        let seed = if operation < 2 { 514. } else { 257. };
        store
            .accumulate(&root, Some(&view(&[seed; 17], DType::F32, 5, 4, &device).await?))
            .await?;
        // The contribution is 257 in F32, then 256 in BF16. Adding that
        // rounded contribution to -256 gives zero; delaying the cast gives 1.
        exact(&values(store.get(&x)?.unwrap()).await?, &[0.; 17]);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn piecewise_repeated_leaves_keep_each_rounded_and_zero_contribution() -> Result<()> {
    let device = Device::from_env()?;
    for (dtype, precision) in [(DType::F32, 24), (DType::F64, 53), (DType::BF16, 8)] {
        let x = view(&[1.; 17], dtype, 2, 1, &device).await?.with_grad_dtype(dtype)?;
        for maximum in [false, true] {
            let root = if maximum {
                x.maximum(&x).await?
            } else {
                x.minimum(&x).await?
            };
            let mut store = GradStore::new();
            let old = 2f64.powi(precision);
            store
                .accumulate(&x, Some(&tensor(&[old; 17], dtype, &device).await?))
                .await?;
            store
                .accumulate(&root, Some(&tensor(&[2.; 17], dtype, &device).await?))
                .await?;
            // Both separately published halves (1 and 1) round away. Combining
            // them into one contribution of 2 would change every destination.
            exact(&values(store.get(&x)?.unwrap()).await?, &[old; 17]);
        }
        let negative_zero = tensor(&[-0.; 17], dtype, &device).await?;
        for root in [
            x.clamp(&x, &x).await?,
            mask(DType::I64, &device).await?.where_cond(&x, &x).await?,
        ] {
            let gradients = backward(&root, Some(&negative_zero), BackwardMode::Detached).await?;
            // Even a rejected branch contributes +0. It is added after/before
            // the selected -0; replacing repeated arguments by an identity
            // would incorrectly retain the negative sign.
            exact(&values(gradients.get(&x)?.unwrap()).await?, &[0.; 17]);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn piecewise_seed_snapshot_and_saved_value_aliases_keep_destination_identity() -> Result<()> {
    let device = Device::from_env()?;
    for dtype in [DType::F32, DType::F64] {
        let x = tensor(&[1.; 4], dtype, &device).await?.reshape(&[2, 2])?.with_grad()?;
        let y = tensor(&[0.; 4], dtype, &device).await?.reshape(&[2, 2])?;
        let condition = Tensor::from_slice_on(&[1u8; 4], &[2, 2], &device).await?;
        let root = condition.where_cond(&x, &y).await?;
        let initial = tensor(&[1., 2., 3., 4.], dtype, &device).await?.reshape(&[2, 2])?;
        let mut store = GradStore::new();
        store.accumulate(&root, Some(&initial)).await?;
        let alias = store.get(&x)?.unwrap().clone();
        store.reset();
        store.accumulate(&root, Some(&alias.permute(&[1, 0])?)).await?;
        exact(&values(&alias).await?, &[1., 3., 2., 4.]);
        store.accumulate(&root, Some(&alias.permute(&[1, 0])?)).await?;
        exact(&values(&alias).await?, &[2., 5., 5., 8.]);

        let saved = alias.reshape(&[2, 2])?;
        for root in [
            x.maximum(&saved).await?,
            x.minimum(&saved).await?,
            x.clamp(&y, &saved).await?,
        ] {
            let error = store.accumulate(&root, None).await.unwrap_err();
            assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::AliasedMutation));
            exact(&values(&alias).await?, &[2., 5., 5., 8.]);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn piecewise_recorded_and_broadcast_boundaries_remain_explicit() -> Result<()> {
    let device = Device::from_env()?;
    let x = tensor(&[2., 1., 3.], DType::F32, &device).await?.with_grad()?;
    let y = tensor(&[2., 4., 0.], DType::F32, &device).await?.with_grad()?;
    let seed = tensor(&[6., 8., 10.], DType::F32, &device).await?.with_grad()?;
    let condition = Tensor::from_slice_on(&[1u8, 0, 1], &[3], &device).await?;
    for (root, first, second) in [
        (x.maximum(&y).await?, [3., 0., 10.], [0.5, 0., 1.]),
        (x.minimum(&y).await?, [3., 8., 0.], [0.5, 1., 0.]),
        (condition.where_cond(&x, &y).await?, [6., 0., 10.], [1., 0., 1.]),
    ] {
        let gradients = backward(&root, Some(&seed), BackwardMode::Recorded).await?;
        let dx = gradients.get(&x)?.unwrap();
        exact(&values(dx).await?, &first);
        exact(
            &values(backward(dx, None, BackwardMode::Detached).await?.get(&seed)?.unwrap()).await?,
            &second,
        );
    }
    assert!(
        backward(&x.clamp(&y, &y).await?, Some(&seed), BackwardMode::Recorded)
            .await
            .is_err()
    );
    let narrow = tensor(&[1.; 3], DType::BF16, &device).await?.with_grad()?;
    for root in [
        narrow.maximum(&narrow).await?,
        condition.where_cond(&narrow, &narrow).await?,
    ] {
        assert!(
            backward(&root, None, BackwardMode::Recorded).await.is_err(),
            "BF16 piecewise rules remain terminal-only"
        );
    }

    let a = tensor(&[1., 3.], DType::F64, &device)
        .await?
        .reshape(&[2, 1])?
        .with_grad()?;
    let b = tensor(&[2., 3., 4.], DType::F64, &device)
        .await?
        .reshape(&[1, 3])?
        .with_grad()?;
    let gradients = backward(&a.maximum(&b).await?, None, BackwardMode::Detached).await?;
    exact(&values(gradients.get(&a)?.unwrap()).await?, &[0., 1.5]);
    exact(&values(gradients.get(&b)?.unwrap()).await?, &[1., 1.5, 2.]);
    let gradients = backward(&a.minimum(&b).await?, None, BackwardMode::Detached).await?;
    exact(&values(gradients.get(&a)?.unwrap()).await?, &[3., 1.5]);
    exact(&values(gradients.get(&b)?.unwrap()).await?, &[1., 0.5, 0.]);
    let condition = Tensor::from_slice_on(&[1u16, 0, 256, 0, 1, 0], &[2, 3], &device).await?;
    let gradients = backward(&condition.where_cond(&a, &b).await?, None, BackwardMode::Detached).await?;
    exact(&values(gradients.get(&a)?.unwrap()).await?, &[2., 1.]);
    exact(&values(gradients.get(&b)?.unwrap()).await?, &[1.; 3]);
    let x = tensor(&[-2., 0., 2., -3., 1., 4.], DType::F64, &device)
        .await?
        .reshape(&[2, 3])?
        .with_grad()?;
    let lo = tensor(&[-1.], DType::F64, &device).await?.reshape(&[])?.with_grad()?;
    let hi = tensor(&[1., 2., 3.], DType::F64, &device)
        .await?
        .reshape(&[1, 3])?
        .with_grad()?;
    let gradients = backward(&x.clamp(&lo, &hi).await?, None, BackwardMode::Detached).await?;
    exact(&values(gradients.get(&x)?.unwrap()).await?, &[0., 1., 1., 0., 1., 0.]);
    exact(&values(gradients.get(&lo)?.unwrap()).await?, &[2.]);
    exact(&values(gradients.get(&hi)?.unwrap()).await?, &[0., 0., 1.]);
    Ok(())
}
