#![cfg(feature = "alloc")]
use clumsy_compute::encoding::turboquant::{
    Error,
    Mse,
};

// Independent F64 oracle: explicit nearest-centroid search, individual bit IO,
// and a matrix transpose. It does not call the production encoder/decoder.
fn reference(plan: &Mse, input: &[f32]) -> (Vec<u8>, Vec<f64>) {
    let dim = plan.dimension();
    let bits = plan.bits() as usize;
    let norm = input.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let mut codes = vec![0u8; plan.codes_len()];
    let mut indices = Vec::new();
    for row in plan.rotation().chunks_exact(dim) {
        let value = row
            .iter()
            .zip(input)
            .map(|(&r, &x)| r as f64 * x as f64 / norm)
            .sum::<f64>();
        let index = (0..plan.centroids().len())
            .min_by(|&a, &b| {
                (value - plan.centroids()[a] as f64)
                    .abs()
                    .total_cmp(&(value - plan.centroids()[b] as f64).abs())
            })
            .unwrap();
        for bit in 0..bits {
            let position = indices.len() * bits + bit;
            codes[position / 8] |= (((index >> bit) & 1) as u8) << (position % 8);
        }
        indices.push(index);
    }
    let values = (0..dim)
        .map(|column| {
            (0..dim)
                .map(|row| plan.rotation()[row * dim + column] as f64 * plan.centroids()[indices[row]] as f64)
                .sum::<f64>()
                * norm
        })
        .collect();
    (codes, values)
}

#[test]
fn finite_sphere_codebook_and_orthogonal_setup() -> Result<(), Error> {
    // A coordinate on S^2 is uniform on [-1,1], so Lloyd-Max is analytic.
    for bits in [1, 4, 8] {
        let plan = Mse::new(3, bits, 17).unwrap_or_else(|error| panic!("setup d=3 bits={bits}: {error}"));
        let count = 1usize << bits;
        for (i, &c) in plan.centroids().iter().enumerate() {
            let expected = -1. + (2 * i + 1) as f32 / count as f32;
            assert!((c - expected).abs() < 1e-7, "{bits} {i}: {c} != {expected}");
        }
    }
    // The circle has an arcsine law, including integrable endpoint singularities.
    for bits in [1, 4, 8] {
        let plan = Mse::new(2, bits, 17)?;
        for i in plan.centroids().len() / 2..plan.centroids().len() {
            let center = plan.centroids()[i] as f64;
            let left = (plan.centroids()[i - 1] as f64 + center) * 0.5;
            let right = if i + 1 == plan.centroids().len() {
                1.
            } else {
                (center + plan.centroids()[i + 1] as f64) * 0.5
            };
            let expected = ((1. - left * left).sqrt() - (1. - right * right).sqrt()) / (right.asin() - left.asin());
            assert!((center - expected).abs() < 2e-7, "circle centroid {bits}/{i}");
        }
    }
    let plan = Mse::new(128, 8, 19).unwrap_or_else(|error| panic!("setup d=128 bits=8: {error}"));
    let matrix = plan.rotation();
    for a in 0..128 {
        for b in 0..128 {
            let dot = (0..128)
                .map(|i| matrix[a * 128 + i] as f64 * matrix[b * 128 + i] as f64)
                .sum::<f64>();
            assert!(
                (dot - if a == b { 1. } else { 0. }).abs() < 2e-7,
                "orthogonality {a} {b}: {dot}"
            );
        }
    }
    // Independent adaptive Simpson integration checks the Lloyd stationary
    // centroids against the finite-d law, not the Gaussian approximation.
    for i in plan.centroids().len() / 2..plan.centroids().len() {
        let center = plan.centroids()[i] as f64;
        let left = (plan.centroids()[i - 1] as f64 + center) * 0.5;
        let right = if i + 1 == plan.centroids().len() {
            1.
        } else {
            (center + plan.centroids()[i + 1] as f64) * 0.5
        };
        let mass = integral(&|x| (1. - x * x).powf(62.5), left, right, 1e-14, 20);
        let moment = integral(&|x| x * (1. - x * x).powf(62.5), left, right, 1e-14, 20);
        assert!(
            (moment / mass - center).abs() < 2e-7,
            "centroid {i}: {} != {center}",
            moment / mass
        );
    }
    Ok(())
}

#[test]
fn packed_vectors_match_independent_oracle() -> Result<(), Error> {
    // Odd vector lengths exercise every crossing-byte and tail-bit case.
    for bits in 1..=8 {
        let plan = Mse::new(7, bits, 42)?;
        let input = [0.125, -3., 0., 7., -0.25, 1.5, -2.];
        let (expected_codes, expected_values) = reference(&plan, &input);
        let mut codes = vec![255; plan.codes_len()];
        let norm = plan.encode(&input, &mut codes)?;
        assert_eq!(codes, expected_codes, "{bits}-bit codes");
        let mut output = [0.; 7];
        plan.decode(&codes, norm, &mut output)?;
        for (actual, expected) in output.iter().zip(expected_values) {
            assert!(
                (*actual as f64 - expected).abs() < 3e-6,
                "{bits}: {actual} != {expected}"
            );
        }
        let used = (7 * bits as usize) % 8;
        if used != 0 {
            assert_eq!(codes.last().unwrap() >> used, 0);
        }
    }
    let scalar = Mse::new(1, 8, 0)?;
    let mut code = [0];
    let norm = scalar.encode(&[-3.], &mut code)?;
    let mut output = [0.];
    scalar.decode(&code, norm, &mut output)?;
    assert_eq!(output, [-3.]);
    Ok(())
}

#[test]
fn asymmetric_key_value_plans_and_validation() -> Result<(), Error> {
    let key = Mse::new(128, 8, 123)?;
    let value = Mse::new(128, 4, 321)?;
    let default_value = Mse::new(128, 8, 321)?;
    assert_eq!(key.codes_len() + size_of::<f32>(), 132);
    assert_eq!(value.codes_len() + size_of::<f32>(), 68);
    assert_eq!(key.codes_len() + default_value.codes_len() + 2 * size_of::<f32>(), 264);
    for plan in [&key, &value, &default_value] {
        let mut codes = vec![255; plan.codes_len()];
        let mut output = [1.; 128];
        let norm = plan.encode(&[0.; 128], &mut codes)?;
        assert_eq!(norm, 0.);
        assert!(codes.iter().all(|&x| x == 0));
        plan.decode(&codes, norm, &mut output)?;
        assert_eq!(output, [0.; 128]);
        let input: Vec<_> = (0..128)
            .map(|i| ((i as f32 * 0.73).sin() + 0.25 * (i as f32 * 1.37).cos()) * (1. + (i % 11) as f32))
            .collect();
        let (expected_codes, expected_values) = reference(plan, &input);
        let norm = plan.encode(&input, &mut codes)?;
        assert_eq!(codes, expected_codes);
        plan.decode(&codes, norm, &mut output)?;
        for (&a, &b) in output.iter().zip(&expected_values) {
            assert!((a as f64 - b).abs() < 1e-5);
        }
        let error = output
            .iter()
            .zip(&input)
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum::<f64>();
        let energy = input.iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
        println!(
            "TurboQuant-MSE d=128 bits={} relative_squared_error={:.8}",
            plan.bits(),
            error / energy
        );
        assert!(error / energy < if plan.bits() == 8 { 0.0001 } else { 0.02 });
        assert_eq!(plan.encode(&[0.], &mut codes), Err(Error::Length));
        assert_eq!(plan.encode(&[f32::NAN; 128], &mut codes), Err(Error::NonFinite));
        assert_eq!(plan.encode(&[f32::MAX; 128], &mut codes), Err(Error::Scale));
        assert_eq!(plan.decode(&codes, -1., &mut output), Err(Error::Scale));
        assert_eq!(plan.decode(&codes, f32::INFINITY, &mut output), Err(Error::Scale));
    }
    assert!(matches!(Mse::new(0, 4, 0), Err(Error::Dimension)));
    assert!(matches!(Mse::new(7, 0, 0), Err(Error::BitWidth)));
    assert!(matches!(Mse::new(7, 9, 0), Err(Error::BitWidth)));
    assert!(matches!(Mse::new(usize::MAX, 4, 0), Err(Error::Length)));
    Ok(())
}

fn integral(f: &impl Fn(f64) -> f64, left: f64, right: f64, tolerance: f64, depth: usize) -> f64 {
    fn segment(f: &impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
        (b - a) * (f(a) + 4. * f((a + b) * 0.5) + f(b)) / 6.
    }
    let middle = (left + right) * 0.5;
    let coarse = segment(f, left, right);
    let fine = segment(f, left, middle) + segment(f, middle, right);
    if (fine - coarse).abs() < 15. * tolerance {
        return fine + (fine - coarse) / 15.;
    }
    assert!(depth > 0, "reference integration did not converge");
    integral(f, left, middle, tolerance * 0.5, depth - 1) + integral(f, middle, right, tolerance * 0.5, depth - 1)
}
