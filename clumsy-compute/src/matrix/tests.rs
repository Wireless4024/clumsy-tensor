use super::*;
use crate::{
    BF16,
    FusedMulAdd,
    layout::Layout,
    memory::Global,
};
#[repr(align(16))]
struct Input<const N: usize>([BF16; N]);

#[cfg(not(clumsy_cuda))]
#[test]
fn k_packets_preserve_encodings_through_swizzled_maps() {
    use crate::layout::XorSwizzle;
    #[repr(align(16))]
    struct Bits([u16; 8192]);
    let mut storage = Bits([0; 8192]);
    for dim in [64, 128] {
        let size = 64 * dim;
        let rows = Layout::row_major::<u16>([64, dim]).then(XorSwizzle::<3, 4, 3>);
        let transposed = Layout::strided_bytes([dim, 64], [2, dim * 2]).then(XorSwizzle::<3, 4, 3>);
        for batch in 0..65536 / size {
            let value = |row: usize, k: usize| (batch * size + row * dim + k) as u16;
            for row in 0..64 {
                for k in 0..dim {
                    storage.0[rows.map([row, k]) / 2] = value(row, k);
                }
            }
            let source = Global::new(storage.0.as_ptr()).cast::<u8>();
            for outer in (0..64).step_by(16) {
                for k in (0..dim).step_by(16) {
                    // SAFETY: both maps preserve aligned 16-byte K segments,
                    // and the complete 16×16 fragment is initialized above.
                    let a = unsafe { Rdna4Half::<BF16>::load_k_packet::<false>(&source, rows, [outer, k]) };
                    let b = unsafe { Rdna4Half::<crate::F16>::load_k_packet::<true>(&source, transposed, [outer, k]) };
                    for fragment in [a, b] {
                        fragment.for_each(|lane, words| {
                            let row = outer + lane as usize % 16;
                            let first = k + 8 * (lane as usize / 16);
                            for (pair, word) in words.into_iter().enumerate() {
                                assert_eq!(word as u16, value(row, first + pair * 2));
                                assert_eq!((word >> 16) as u16, value(row, first + pair * 2 + 1));
                            }
                        });
                    }
                }
            }
        }
    }
}

#[cfg(not(clumsy_cuda))]
#[test]
fn interleaved_half_packets_preserve_all_encodings() {
    use crate::layout::XorSwizzle;
    #[repr(align(16))]
    struct Bits([u16; 4096]);
    let layout = Layout::row_major::<u16>([32, 128]).then(XorSwizzle::<2, 4, 3>);
    let mut storage = Bits([0; 4096]);
    for batch in 0..16 {
        let value = |k: usize, n: usize| (batch * 4096 + k * 128 + n) as u16;
        for k in 0..32 {
            for n in 0..128 {
                storage.0[layout.map([k, n]) / 2] = value(k, n);
            }
        }
        let source = Global::new(storage.0.as_ptr()).cast::<u8>();
        for k in [0, 16] {
            for n in [0, 64] {
                // SAFETY: the swizzled panel is complete and each four-halfword
                // packet remains contiguous and aligned to eight bytes.
                let fragments = unsafe { Rdna4Half::<crate::F16>::load_b_interleaved4(&source, layout, [k, n]) };
                for (fragment, words) in fragments.into_iter().enumerate() {
                    words.for_each(|lane, words| {
                        let row = k + 8 * (lane as usize / 16);
                        let col = n + 4 * (lane as usize % 16) + fragment;
                        for (pair, word) in words.into_iter().enumerate() {
                            assert_eq!(word as u16, value(row + pair * 2, col));
                            assert_eq!((word >> 16) as u16, value(row + pair * 2 + 1, col));
                        }
                    });
                }
            }
        }
    }
}

fn chain<E: MatrixEngine<Input = BF16>, const NT: usize, const OT: usize, const UNROLL: bool>() {
    assert_eq!(E::M, 16);
    assert_eq!(E::N * NT, 32);
    assert_eq!(E::N * OT, 16);
    assert_eq!(E::K, 16);
    let a = Input(core::array::from_fn::<_, 512, _>(|i| {
        BF16::from_f32((i as i32 % 19 - 9) as f32 / 8.0)
    }));
    let b = Input(core::array::from_fn::<_, 1024, _>(|i| {
        BF16::from_f32((i as i32 % 23 - 11) as f32 / 8.0)
    }));
    let bt = Input(core::array::from_fn::<_, 1024, _>(|i| b.0[(i % 32) * 32 + i / 32]));
    let v = Input(core::array::from_fn::<_, 512, _>(|i| {
        BF16::from_f32((i as i32 % 13 - 6) as f32 / 8.0)
    }));
    let a_mem = Global::new(a.0.as_ptr()).cast::<u8>();
    let b_mem = Global::new(b.0.as_ptr()).cast::<u8>();
    let bt_mem = Global::new(bt.0.as_ptr()).cast::<u8>();
    let v_mem = Global::new(v.0.as_ptr()).cast::<u8>();
    let a_layout = Layout::row_major::<BF16>([16, 32]);
    let b_layout = Layout::row_major::<BF16>([32, 32]);
    let bt_layout = Layout::strided_bytes([32, 32], [2, 64]);
    let v_layout = Layout::row_major::<BF16>([32, 16]);
    let mut scores = E::zero::<NT>();
    unsafe {
        E::accumulate::<NT>(
            &mut scores,
            E::load_a(&a_mem, a_layout, [0, 0]),
            E::load_b::<NT, false>(&b_mem, b_layout, [0, 0]),
        );
        E::accumulate::<NT>(
            &mut scores,
            E::load_a(&a_mem, a_layout, [0, 16]),
            E::load_b::<NT, true>(&bt_mem, bt_layout, [16, 0]),
        );
    }
    let mut expected = [[0f32; 32]; 16];
    for r in 0..16 {
        for c in 0..32 {
            for k in 0..32 {
                expected[r][c] =
                    FusedMulAdd::mul_add(a.0[r * 32 + k].to_f32(), b.0[k * 32 + c].to_f32(), expected[r][c]);
            }
        }
    }
    let mut visited = [[false; 32]; 16];
    E::for_each::<NT, UNROLL>(&scores, |[r, c], x| {
        assert!(!visited[r][c]);
        visited[r][c] = true;
        assert_eq!(x, expected[r][c]);
    });
    assert!(visited.iter().flatten().all(|x| *x));
    E::for_each_mut::<NT, UNROLL>(&mut scores, |[_, c], x| {
        if c >= 27 {
            *x = 0.0;
        }
    });
    for row in &mut expected {
        row[27..].fill(0.0);
    }
    let mut sums = E::Rows::splat_row(0.0);
    let mut maxima = E::Rows::splat_row(f32::NEG_INFINITY);
    E::fold_rows::<NT>(&mut sums, &scores, |a, b| a + b);
    E::fold_rows::<NT>(&mut maxima, &scores, |a, b| a.max(b));
    unsafe {
        E::reduce_rows(&mut sums, |a, b| a + b);
        E::reduce_rows(&mut maxima, |a, b| a.max(b));
    }
    let mut rows_seen = [false; 16];
    E::for_each_row(sums, |r, sum| {
        assert!(!rows_seen[r]);
        rows_seen[r] = true;
        assert_eq!(sum, expected[r].iter().sum::<f32>());
    });
    assert!(rows_seen.into_iter().all(|x| x));
    E::broadcast_rows::<NT>(&mut scores, maxima, |x, m| *x -= m);
    for row in &mut expected {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for x in row {
            *x = BF16::from_f32(*x - max).to_f32();
        }
    }
    let mut output = E::zero::<OT>();
    for chunk in 0..2 {
        unsafe {
            E::accumulate::<OT>(
                &mut output,
                E::narrow::<NT>(&scores, chunk * 16),
                E::load_b::<OT, false>(&v_mem, v_layout, [chunk * 16, 0]),
            );
        }
    }
    E::for_each::<OT, UNROLL>(&output, |[r, c], x| {
        let mut reference = 0f32;
        for k in 0..32 {
            reference = FusedMulAdd::mul_add(expected[r][k], v.0[k * 16 + c].to_f32(), reference);
        }
        assert_eq!(x, reference, "row={r} column={c}");
    });
}

#[test]
fn engines_execute_the_same_tile_chain_with_native_distributions() {
    chain::<CudaBf16, 4, 2, true>();
    chain::<CudaBf16, 4, 2, false>();
    chain::<AluBf16, 2, 1, true>();
    chain::<AluBf16, 2, 1, false>();
    chain::<Rdna3Bf16, 2, 1, true>();
    chain::<Rdna3Bf16, 2, 1, false>();
    chain::<Rdna4Bf16, 2, 1, true>();
    chain::<Rdna4Bf16, 2, 1, false>();
    chain::<CdnaBf16, 2, 1, true>();
    chain::<CdnaBf16, 2, 1, false>();
}

fn transposed_fragments<E: MatrixEngine<Input = BF16>, const T: usize>() {
    assert_eq!(E::N * T, 32);
    let a = Input(core::array::from_fn::<_, 256, _>(|i| {
        BF16::from_f32((i % 16 * 16 + i / 16) as f32 / 16.0)
    }));
    let b = Input(core::array::from_fn::<_, 512, _>(|i| {
        BF16::from_f32(f32::from(i / 32 == i % 16))
    }));
    let mut product = E::zero::<T>();
    unsafe {
        E::accumulate::<T>(
            &mut product,
            E::load_a_transposed(
                &Global::new(a.0.as_ptr()).cast::<u8>(),
                Layout::strided_bytes([16, 16], [2, 32]),
                [0, 0],
            ),
            E::load_b::<T, false>(
                &Global::new(b.0.as_ptr()).cast::<u8>(),
                Layout::row_major::<BF16>([16, 32]),
                [0, 0],
            ),
        );
    }
    let mut seen = [false; 512];
    E::for_each::<T, true>(&product, |[r, c], x| {
        assert_eq!(x, (r * 16 + c % 16) as f32 / 16.0);
        let [lane, slot] = E::accumulator_slot([r, c]);
        let index = lane * (512 / E::LANES) + slot;
        assert!(!seen[index]);
        seen[index] = true;
    });
    assert!(seen.into_iter().all(|x| x));
    let mut other = E::zero::<T>();
    E::broadcast_rows::<T>(&mut other, E::load_rows(|row| row as f32), |x, row| *x = row);
    E::for_each_pair_mut::<T, true>(&mut product, &other, |_, x, row| *x -= row);
    E::for_each::<T, true>(&product, |[_, c], x| assert_eq!(x, (c % 16) as f32 / 16.0));
}

#[test]
fn transposed_a_and_register_pairing_preserve_engine_coordinates() {
    transposed_fragments::<CudaBf16, 4>();
    transposed_fragments::<AluBf16, 2>();
    transposed_fragments::<Rdna3Bf16, 2>();
    transposed_fragments::<Rdna4Bf16, 2>();
    transposed_fragments::<CdnaBf16, 2>();
}

fn narrowed_store<E: MatrixEngine<Input = BF16>, const T: usize>() {
    assert_eq!(E::N * T, 32);
    let value = |row: usize, col: usize| f32::from_bits(0x3f00_0000 + ((row * 32 + col) as u32 * 0x12345));
    let mut tile = E::zero::<T>();
    E::for_each_mut::<T, true>(&mut tile, |[row, col], x| *x = value(row, col));
    let poison = BF16::from_bits(0xdead);
    let mut storage = Input([poison; 32 * 64 + 32]);
    let layout = Layout::row_major::<BF16>([32, 64]).then(crate::layout::XorSwizzle::<3, 4, 3>);
    unsafe {
        E::store_narrowed::<T, true>(
            &tile,
            &Global::new_mut(storage.0.as_mut_ptr().add(16)).cast::<u8>(),
            layout,
            [8, 16],
        );
    }
    assert!(storage.0[..16].iter().all(|x| x.to_bits() == poison.to_bits()));
    assert!(
        storage.0[16 + 32 * 64..]
            .iter()
            .all(|x| x.to_bits() == poison.to_bits())
    );
    for row in 0..32 {
        for col in 0..64 {
            let expected = if (8..24).contains(&row) && (16..48).contains(&col) {
                BF16::from_f32(value(row - 8, col - 16))
            } else {
                poison
            };
            assert_eq!(
                storage.0[16 + layout.map([row, col]) / 2].to_bits(),
                expected.to_bits(),
                "row={row} col={col}"
            );
        }
    }
}

#[test]
fn narrowed_stores_preserve_swizzled_coordinates_and_guards() {
    narrowed_store::<CudaBf16, 4>();
    narrowed_store::<AluBf16, 2>();
    narrowed_store::<Rdna3Bf16, 2>();
    narrowed_store::<Rdna4Bf16, 2>();
    narrowed_store::<CdnaBf16, 2>();
}

#[test]
fn fp8_engines_preserve_packed_loads_and_accumulator_handoff() {
    macro_rules! check {
        ($ty:ty,$engine:ty) => {{
            type E = $engine;
            #[repr(align(16))]
            struct Bytes<const N: usize>([$ty; N]);
            let a = Bytes(core::array::from_fn::<_, 512, _>(|i| {
                <$ty>::from_f32((i as i32 % 19 - 9) as f32 / 8.)
            }));
            let b = Bytes(core::array::from_fn::<_, 2048, _>(|i| {
                <$ty>::from_f32((i as i32 % 23 - 11) as f32 / 8.)
            }));
            let bt = Bytes(core::array::from_fn::<_, 2048, _>(|i| b.0[(i % 32) * 64 + i / 32]));
            let v = Bytes(core::array::from_fn::<_, 1024, _>(|i| {
                <$ty>::from_f32((i as i32 % 13 - 6) as f32 / 8.)
            }));
            let a_mem = Global::new(a.0.as_ptr()).cast::<u8>();
            let b_mem = Global::new(b.0.as_ptr()).cast::<u8>();
            let bt_mem = Global::new(bt.0.as_ptr()).cast::<u8>();
            let v_mem = Global::new(v.0.as_ptr()).cast::<u8>();
            let a_layout = Layout::row_major::<$ty>([16, 32]);
            let b_layout = Layout::row_major::<$ty>([32, 64]);
            let bt_layout = Layout::strided_bytes([32, 64], [1, 32]);
            let v_layout = Layout::row_major::<$ty>([64, 16]);
            for transposed in [false, true] {
                let mut scores = E::zero::<8>();
                unsafe {
                    E::accumulate::<8>(
                        &mut scores,
                        E::load_a(&a_mem, a_layout, [0, 0]),
                        if transposed {
                            E::load_b::<8, true>(&bt_mem, bt_layout, [0, 0])
                        } else {
                            E::load_b::<8, false>(&b_mem, b_layout, [0, 0])
                        },
                    );
                }
                let mut expected = [[0f32; 64]; 16];
                for r in 0..16 {
                    for c in 0..64 {
                        for k in 0..32 {
                            expected[r][c] = FusedMulAdd::mul_add(
                                a.0[r * 32 + k].to_f32(),
                                b.0[k * 64 + c].to_f32(),
                                expected[r][c],
                            );
                        }
                    }
                }
                E::for_each::<8, true>(&scores, |[r, c], x| assert_eq!(x, expected[r][c]));
                let mut narrowed = Bytes([<$ty>::from_f32(0.0); 16 * 64]);
                unsafe {
                    E::store_narrowed::<8, true>(
                        &scores,
                        &Global::new_mut(narrowed.0.as_mut_ptr()).cast::<u8>(),
                        Layout::row_major::<$ty>([16, 64]),
                        [0, 0],
                    );
                }
                for r in 0..16 {
                    for c in 0..64 {
                        assert_eq!(
                            narrowed.0[r * 64 + c].to_bits(),
                            <$ty>::from_f32_saturating(expected[r][c]).to_bits()
                        );
                    }
                }
                let mut sums = <E as MatrixEngine>::Rows::splat_row(0.);
                E::fold_rows::<8>(&mut sums, &scores, |a, b| a + b);
                unsafe {
                    E::reduce_rows(&mut sums, |a, b| a + b);
                }
                E::for_each_row(sums, |r, sum| assert_eq!(sum, expected[r].iter().sum::<f32>()));
                let mut output = E::zero::<2>();
                for chunk in 0..2 {
                    unsafe {
                        E::accumulate::<2>(
                            &mut output,
                            E::narrow::<8>(&scores, chunk * 32),
                            E::load_b::<2, false>(&v_mem, v_layout, [chunk * 32, 0]),
                        );
                    }
                }
                E::for_each::<2, true>(&output, |[r, c], x| {
                    let mut reference = 0f32;
                    for k in 0..64 {
                        reference = FusedMulAdd::mul_add(
                            <$ty>::from_f32_saturating(expected[r][k]).to_f32(),
                            v.0[k * 16 + c].to_f32(),
                            reference,
                        );
                    }
                    assert_eq!(x, reference, "row={r} column={c}");
                });
            }
        }};
    }
    check!(crate::F8E4M3FN, Fp8E4M3Engine);
    check!(crate::F8E5M2, Fp8E5M2Engine);
}
