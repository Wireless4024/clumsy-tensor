use clumsy_compute::{
    memory::Global,
    spectral::{
        self,
        Geometry,
    },
};

#[test]
fn power_unravels_transposed_batches_and_frames() {
    // Physical order is [frame, batch, bin, component].
    let src = [3., 4., 5., 12., 8., 15., 7., 24., 0., 2., 0., 3., 0., 4., 0., 5.];
    let mut output = [0.; 8];
    // SAFETY: two complete strided complex batches and a disjoint dense result.
    unsafe {
        spectral::power(
            Global::new(src.as_ptr()),
            Global::new_mut(output.as_mut_ptr()),
            2,
            2,
            2,
            [4, 2, 8, 1],
            true,
        );
    }
    assert_eq!(output, [25., 4., 169., 9., 289., 16., 625., 25.]);
}

fn twiddles(n: usize) -> Vec<f32> {
    (0..n)
        .flat_map(|k| {
            let angle = -std::f64::consts::TAU * k as f64 / n as f64;
            [angle.cos() as f32, angle.sin() as f32]
        })
        .collect()
}

// Independent quadratic F64 DFT is an oracle only, never an execution fallback.
fn dft(input: &[f32]) -> Vec<f64> {
    (0..=input.len() / 2)
        .flat_map(|frequency| {
            let mut value = [0.0f64; 2];
            for (time, &sample) in input.iter().enumerate() {
                let angle = -std::f64::consts::TAU * frequency as f64 * time as f64 / input.len() as f64;
                value[0] += f64::from(sample) * angle.cos();
                value[1] += f64::from(sample) * angle.sin();
            }
            value
        })
        .collect()
}

#[test]
fn mixed_radix_matches_independent_dft_and_preserves_guards() {
    for n in 2..=spectral::MAX_FFT_LEN {
        let Some((radices, stages)) = spectral::factors(n) else {
            continue;
        };
        let input = (0..n)
            .map(|i| (((i * 73 + 19) % 257) as f32 - 128.0) / 512.0)
            .collect::<Vec<_>>();
        let twiddles = twiddles(n);
        let length = 2 * (n / 2 + 1);
        let mut output = vec![12345.0f32; length + 2];
        let mut scratch = vec![6789.0f32; 4 * n + 2];
        // SAFETY: the guarded interior allocations cover exactly the validated
        // geometry; each read is initialized before its phase and buffers differ.
        unsafe {
            spectral::transform(
                Global::new(input.as_ptr()),
                Global::new(core::ptr::null()),
                Global::new(twiddles.as_ptr()),
                Global::new_mut(output.as_mut_ptr().add(1)),
                Global::new_mut(scratch.as_mut_ptr().add(1)),
                Geometry {
                    n_fft: n,
                    radices,
                    stages,
                    batches: 1,
                    samples: n,
                    frames: 1,
                    hop: n,
                    padding: 0,
                    reflect: false,
                    windowed: false,
                    source_strides: [0, 1],
                    window_stride: 0,
                },
            );
        }
        assert_eq!(output[0], 12345.0);
        assert_eq!(output[length + 1], 12345.0);
        assert_eq!(scratch[0], 6789.0);
        assert_eq!(scratch[4 * n + 1], 6789.0);
        for (i, (&actual, expected)) in output[1..=length].iter().zip(dft(&input)).enumerate() {
            assert!(
                (f64::from(actual) - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
                "N={n} component={i}: actual={actual}, expected={expected}"
            );
        }
        assert_eq!(output[2], 0.0, "DC is real");
        if n.is_multiple_of(2) {
            assert_eq!(output[length], 0.0, "Nyquist is real");
        }
    }
}

#[test]
fn factor_domain_has_no_prime_fallback() {
    assert_eq!(spectral::factors(400).unwrap().0[..4], [4, 4, 5, 5]);
    for n in [0, 1, 3, 7, 399, 401, 1025, usize::MAX] {
        assert!(spectral::factors(n).is_none(), "{n}");
    }
}
