use super::*;
use clumsy_compute::F8E5M2;
use flash::fp8::{
    Adjoint,
    Pages,
    Scaled,
    clumsy_flash_fp8_backward,
};

fn fit(v: &[f32]) -> f32 {
    let peak = v.iter().map(|x| x.abs()).fold(0f32, f32::max);
    if peak == 0. { 1. } else { peak / 448. }
}
fn byte(v: f32) -> f32 {
    E4::from_f32_saturating(v).to_f32()
}

pub(super) fn subnormal_append(runner: &mut impl Runner) {
    use clumsy_compute::encoding::{
        Encode,
        Fp8Header,
        ScaledF8E4M3FN,
    };
    // Rounding peak / 448 to one F32 ULP at zero gives a normalized peak of 512.
    let peak = f32::from_bits(512);
    let mut a = Arena::default();
    let slots = a.add(&[0u32]);
    let input = [peak, -peak].map(|x| a.add(&[x]));
    let cache = [(); 2].map(|_| a.add(&[0x55u8; 32]));
    runner.batch(&mut a.0, |device, b| unsafe {
        let append = fp8::AppendArgs {
            input: input.map(|r| fp8::Input {
                data: r.input(b).cast(),
                scale: Global::new(core::ptr::null()),
                strides: [1; 3],
                kind: 1,
            }),
            cache: cache.map(|r| r.output(b)),
            peaks: Global::new_mut(core::ptr::null_mut()),
            slots: slots.input(b),
            page_bytes: 32,
            tokens: 1,
            block_size: 1,
            heads: 1,
            dim: 1,
        };
        for entry in append.entries() {
            device.submit(entry, append);
        }
    });
    let header = Fp8Header::from_abs_max(peak, E4::MAX.to_f32());
    for (src, dst) in input.into_iter().zip(cache) {
        let mut expected = ScaledF8E4M3FN::default();
        unsafe {
            ScaledF8E4M3FN::encode_into(
                &Global::new(&header),
                &Global::from(src.get(&a)),
                &Global::new_mut(&mut expected),
            )
            .unwrap();
        }
        assert_eq!(&dst.get(&a)[..4], &header.scale.to_le_bytes());
        assert_eq!(dst.get(&a)[16], expected.0.to_bits());
    }
}

// A 64-key page with two full 64-channel V strips. Diagonal logits of 128
// make each query select its own row, exposing both row and channel shuffles.
pub(super) fn full_panel(runner: &mut impl Runner) {
    const D: usize = 128;
    let mut a = Arena::default();
    let tiles = a.add(&[0u32, 64, 0, 0, 0, 64]);
    let table = a.add(&[0u32]);
    let one = a.add(&[1f32]);
    let mut k = vec![0u8; 16 + 64 * D];
    k[..4].copy_from_slice(&1f32.to_le_bytes());
    let mut v = k.clone();
    for r in 0..64 {
        k[16 + r * D + r] = E4::from_f32(32.).to_bits();
        for c in 0..D {
            v[16 + r * D + c] = E4::from_f32(((r * 7 + c) % 17) as f32 - 8.).to_bits();
        }
    }
    let pages = [a.add(&k), a.add(&v)];
    let out = a.add(&vec![BF16::from_f32(99.); 64 * D]);
    runner.batch(&mut a.0, |device, b| unsafe {
        let kv = pages.map(|r| Pages {
            bytes: r.input(b),
            page_bytes: k.len() as u64,
            offset: 0,
        });
        let q = kv[0].bytes.offset_elements(16).cast();
        let input = Attention {
            tokens: 64,
            max_len: 64,
            block_size: 64,
            ..attention(D, q, kv, table.input(b), tiles.input(b))
        };
        let saved = Scaled {
            work: Forward {
                input,
                output: out.output(b),
                partial: Global::new_mut(core::ptr::null_mut()),
                lse: Global::new_mut(core::ptr::null_mut()),
                splits: 1,
                grouped: 0,
            },
            query_scale: one.input(b),
        };
        device.submit(saved.entry(), saved);
    });
    for (i, &x) in out.get(&a).iter().enumerate() {
        assert_eq!(x, BF16::from_f32(E4::from_bits(v[16 + i]).to_f32()), "cell {i}");
    }
}

// Two grouped query heads see the same physical row 129 times, across
// both forward and backward panel boundaries. The entire dV must land in
// that one row, not in 129 logical rows or separate query-head buffers.
pub(super) fn aliased_decode(runner: &mut impl Runner) {
    let mut a = Arena::default();
    let tiles = a.add(&[0u32, 1, 0, 128, 0, 129]);
    let table = a.add(&[0u32; 129]);
    let one = a.add(&[1f32]);
    let x = a.add(&[1., 2.].map(E4::from_f32));
    let mut bytes = [0u8; 32];
    bytes[..4].copy_from_slice(&1f32.to_le_bytes());
    bytes[16] = E4::from_f32(2.).to_bits();
    let page = a.add(&bytes);
    let out = [(); 2].map(|_| a.add(&[BF16::default(); 2]));
    let lse = a.add(&[0f32; 2]);
    let partial = a.add(&[0f32; 4]);
    let logs = a.add(&[0f32; 4]);
    let delta = a.add(&[2f32, 4.]);
    let dq = a.add(&[99f32; 2]);
    let dk = a.add(&[0f32]);
    let dv = a.add(&[0f32]);
    runner.batch(&mut a.0, |device, b| unsafe {
        let kv = Pages {
            bytes: page.input(b),
            page_bytes: 32,
            offset: 0,
        };
        let input = Attention {
            heads: 2,
            max_len: 129,
            ..attention(1, x.input(b), [kv; 2], table.input(b), tiles.input(b))
        };
        let mut saved = Scaled {
            work: Forward {
                input,
                output: out[0].output(b),
                partial: partial.output(b),
                lse: lse.output(b),
                splits: 1,
                grouped: 1,
            },
            query_scale: one.input(b),
        };
        device.submit(saved.entry(), saved);
        device.submit(
            clumsy_flash_fp8_backward::TYPED,
            Adjoint {
                saved,
                grad: x.input(b),
                grad_scale: one.input(b),
                delta: delta.input(b),
                dq: dq.output(b),
                dk: dk.output(b),
                dv: dv.output(b),
            },
        );
        saved.work.splits = 2;
        saved.work.lse = logs.output(b);
        device.submit(saved.entry(), saved);
        device.submit(
            flash::clumsy_flash_combine_bf16::TYPED,
            flash::Combine {
                partial: partial.input(b),
                lse: logs.input(b),
                output: out[1].output(b),
                final_lse: Global::new_mut(core::ptr::null_mut()),
                rows: 2,
                dim: 1,
                splits: 2,
            },
        );
    });
    for o in out {
        assert_eq!(o.get(&a), &[BF16::from_f32(2.); 2]);
    }
    for (i, &value) in lse.get(&a).iter().enumerate() {
        close(value, (i + 1) as f32 * 0.25 + 129f32.ln());
    }
    assert_eq!(dq.get(&a), &[0.; 2]);
    assert_eq!(dk.get(&a), &[0.]);
    close(dv.get(&a)[0], 3.);
}

pub(super) fn scaled(runner: &mut impl Runner, paged: bool, d: usize) {
    let mut a = Arena::default();
    let order = if paged { [2u32, 3, 0] } else { [0, 1, 2] };
    let slots = a.add(&order);
    let tables = a.add(&[1u32, 0]);
    let tiles = a.add(&[0u32, 2, 0, 1, 0, 3]);
    let size = if paged { 2 } else { 3 };
    let stride = (16 + size * d).next_multiple_of(16);
    let rows = |data: [[f32; 3]; 3]| {
        let mut v = vec![0f32; 3 * d];
        for (i, [x, y, z]) in data.into_iter().enumerate() {
            v[i * d] = x;
            v[i * d + 1] = y;
            v[i * d + d - 1] = z;
        }
        v
    };
    let k = rows([[1.75, 1., 0.5], [7., -1., 0.25], [-1., 3.5, -1.]]);
    let v = rows([[0.75, 3.5, 2.], [-2., 1., -3.], [3., 0.125, 1.]]);
    let q = rows([[1., -2., 0.5], [0.5, 1., -1.], [0.; 3]]);
    let g = rows([[2., 0.5, 1.5], [-1., 2., 1.], [0.; 3]]);
    let (qs, gs) = (0.5, 0.25);
    let scales = a.add(&[qs, gs]);
    let query = a.add(&q.iter().map(|&x| E4::from_f32(x)).collect::<Vec<_>>());
    let grad = a.add(&g.iter().map(|&x| E4::from_f32(x)).collect::<Vec<_>>());
    let dy = a.add(&g.iter().map(|&x| x * gs).collect::<Vec<_>>());
    let dense_k = a.add(&k);
    let dense_v = a.add(&v.iter().copied().map(BF16::from_f32).collect::<Vec<_>>());
    let enc_k = a.add(&k.iter().map(|&x| F8E5M2::from_f32(x * 2.)).collect::<Vec<_>>());
    let enc_v = a.add(&v.iter().map(|&x| E4::from_f32(x * 2.)).collect::<Vec<_>>());
    let cache = [(); 2].map(|_| a.add(&vec![0x55u8; 2 * stride]));
    let peaks = a.add(&[f32::NAN; 12]);
    let out = a.add(&vec![BF16::from_f32(99.); 2 * d]);
    let lse = a.add(&[0f32; 2]);
    let delta = a.add(&[0f32; 2]);
    let dq = a.add(&vec![77f32; 2 * d]);
    let dk = a.add(&vec![0f32; 4 * d]);
    let dv = a.add(&vec![0f32; 4 * d]);
    let strides = [d as u64, d as u64, 1];
    runner.batch(&mut a.0, |device, b| unsafe {
        let scale = if paged {
            scales.input(b)
        } else {
            Global::new(core::ptr::null())
        };
        // Initialize the page with a single token, then append a larger K
        // (requantize prefix) and smaller V (retain old scale) across pages.
        let ranges: &[(usize, u32)] = if paged { &[(0, 1), (1, 2)] } else { &[(0, 3)] };
        for &(t, tokens) in ranges {
            let input = [0, 1].map(|part| {
                let (data, kind) = match (paged, part) {
                    (false, 0) => (dense_k.input(b).cast(), 1),
                    (false, _) => (dense_v.input(b).cast(), 0),
                    (true, 0) => (enc_k.input(b).offset_elements(t * d).cast(), 3),
                    (true, _) => (enc_v.input(b).offset_elements(t * d).cast(), 2),
                };
                fp8::Input {
                    data,
                    scale,
                    strides,
                    kind,
                }
            });
            let append = fp8::AppendArgs {
                peaks: if tokens == 1 {
                    Global::new_mut(core::ptr::null_mut())
                } else {
                    peaks.output(b)
                },
                input,
                cache: cache.map(|r| r.output(b)),
                slots: slots.input(b).offset_elements(t),
                page_bytes: stride as u64,
                tokens,
                block_size: size as u32,
                heads: 1,
                dim: d as u32,
            };
            for entry in append.entries() {
                device.submit(entry, append);
            }
        }
        let pages = cache.map(|r| Pages {
            bytes: r.input(b),
            page_bytes: if paged { stride as u64 } else { 0 },
            offset: 0,
        });
        let input = Attention {
            tokens: 2,
            max_len: 3,
            block_size: if paged { 2 } else { 0 },
            ..attention(d, query.input(b), pages, tables.input(b), tiles.input(b))
        };
        let saved = Scaled {
            work: Forward {
                input,
                output: out.output(b),
                partial: Global::new_mut(core::ptr::null_mut()),
                lse: lse.output(b),
                splits: 1,
                grouped: 0,
            },
            query_scale: scales.input(b),
        };
        device.submit(saved.entry(), saved);
        device.submit(
            flash::clumsy_flash_prepare_f32::TYPED,
            flash::Prepare {
                output: out.input(b),
                grad: dy.input(b),
                delta: delta.output(b),
                dq: Global::new_mut(core::ptr::null_mut()),
                rows: 2,
                dim: d as u32,
            },
        );
        let adjoint = Adjoint {
            saved,
            grad: grad.input(b),
            grad_scale: scales.input(b).offset_elements(1),
            delta: delta.input(b),
            dq: dq.output(b),
            dk: dk.output(b),
            dv: dv.output(b),
        };
        let mut invalid = adjoint;
        invalid.saved.work.splits = 2;
        assert!(clumsy_flash_fp8_backward::TYPED.admission().unwrap()(&invalid).is_err());
        device.submit(clumsy_flash_fp8_backward::TYPED, adjoint);
    });
    let mut factors = [[0.; 3]; 2];
    let mut raw = [vec![0.; 3 * d], vec![0.; 3 * d]];
    for (part, src) in [&k, &v].into_iter().enumerate() {
        let bytes = cache[part].get(&a);
        let initial = 3. * fit(&src[..d]);
        let grown = initial.max(fit(&src[d..2 * d]));
        for (i, slot) in order.into_iter().enumerate() {
            let header = slot as usize / size * stride;
            let scale = if !paged {
                fit(src)
            } else if i < 2 {
                grown
            } else {
                3. * fit(&src[2 * d..])
            };
            factors[part][i] = scale;
            assert_eq!(&bytes[header..header + 4], &scale.to_le_bytes());
            assert_eq!(&bytes[header + 4..header + 16], &[0; 12]);
            for c in 0..d {
                let x = src[i * d + c];
                let code = if paged && i == 0 {
                    byte(byte(x / initial) * (initial / scale))
                } else {
                    byte(x / scale)
                };
                raw[part][i * d + c] = code;
                assert_eq!(
                    E4::from_bits(bytes[header + 16 + slot as usize % size * d + c]).to_f32(),
                    code
                );
            }
        }
        if paged {
            assert!(bytes[16 + d..stride].iter().all(|&x| x == 0x55));
        }
    }
    // Scalar oracle: denominator sees full P. PV, dQ, dK and dV each
    // have different scaling domains, not a single quantized probability.
    let [ks, vs] = factors;
    let [k, v] = raw;
    let mut p = [[0.; 3]; 2];
    let mut ds = [[0.; 3]; 2];
    for r in 0..2 {
        let dot = |x: &[f32], y: &[f32], j: usize| (0..d).map(|c| x[r * d + c] * y[j * d + c]).sum::<f32>();
        let score = [0, 1, 2].map(|j| {
            if j <= r + 1 {
                dot(&q, &k, j) * qs * ks[j] * 0.125
            } else {
                f32::NEG_INFINITY
            }
        });
        let max = score.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let mass = score.map(|x| (x - max).exp());
        let sum = mass.iter().sum::<f32>();
        close(lse.get(&a)[r], max + sum.ln());
        let pv = [0, 1, 2].map(|j| mass[j] * vs[j]);
        let ps = fit(&pv);
        let mut delta_ref = 0.;
        for c in 0..d {
            let y = (0..3).map(|j| byte(pv[j] / ps) * v[j * d + c]).sum::<f32>() * ps / sum;
            let expected = BF16::from_f32(y);
            assert_eq!(out.get(&a)[r * d + c], expected, "FP8 row={r} col={c} D={d}");
            delta_ref += expected.to_f32() * g[r * d + c] * gs;
        }
        close(delta.get(&a)[r], delta_ref);
        p[r] = mass.map(|x| x / sum);
        ds[r] = [0, 1, 2].map(|j| p[r][j] * 0.125 * (dot(&g, &v, j) * gs * vs[j] - delta_ref));
        let weighted = [0, 1, 2].map(|j| ds[r][j] * ks[j]);
        let scale = fit(&weighted);
        for c in 0..d {
            let expected = (0..3).map(|j| byte(weighted[j] / scale) * k[j * d + c]).sum::<f32>() * scale;
            close(dq.get(&a)[r * d + c], expected);
        }
    }
    for (j, slot) in order.into_iter().enumerate() {
        for (matrix, src, factor, dst) in [(&ds, &q, qs, dk), (&p, &g, gs, dv)] {
            let scale = fit(&[matrix[0][j], matrix[1][j]]);
            for c in 0..d {
                let expected =
                    (0..2).map(|r| byte(matrix[r][j] / scale) * src[r * d + c]).sum::<f32>() * scale * factor;
                close(dst.get(&a)[slot as usize * d + c], expected);
            }
        }
    }
}
