//! The same launch sequences and scalar oracles run against CPU and supplied images.
#[path = "cache/scaled.rs"]
mod scaled;
use super::fixture::Launch;
use clumsy_compute::{
    BF16,
    F8E4M3FN as E4,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
};
use clumsy_kernels_nn::{
    cache::*,
    flash::{
        self,
        Attention,
        Forward,
    },
};
use scaled::scaled;

pub trait Runner: Launch {
    fn batch(&mut self, words: &mut [u32], run: impl FnOnce(&mut Self, *mut u32));
}

// Keep each launch chain in a single allocation. Offsets, not host pointers,
// survive reallocation while building the inputs and rebinding on device.
#[derive(Default)]
struct Arena(Vec<u32>);
#[derive(Clone, Copy)]
struct Region<T>(usize, usize, core::marker::PhantomData<T>);

impl Arena {
    fn add<T: MemoryValue>(&mut self, values: &[T]) -> Region<T> {
        assert!(align_of::<T>() <= 4);
        let start = self.0.len().next_multiple_of(4);
        self.0.resize(start + size_of_val(values).div_ceil(4), 0);
        // SAFETY: initialized POD values, with sufficient alignment and space.
        unsafe {
            core::ptr::copy_nonoverlapping(values.as_ptr(), self.0.as_mut_ptr().add(start).cast(), values.len());
        }
        Region(start, values.len(), core::marker::PhantomData)
    }
}
impl<T> Region<T> {
    fn input(self, base: *mut u32) -> Global<T> {
        Global::new(base.wrapping_add(self.0).cast())
    }
    fn output(self, base: *mut u32) -> Global<T, ReadWrite> {
        Global::new_mut(base.wrapping_add(self.0).cast())
    }
    fn get(self, arena: &Arena) -> &[T] {
        // SAFETY: fixture regions are read back at their original type; kernels
        // only ever write bytes or numeric types supporting every bit pattern.
        unsafe { core::slice::from_raw_parts(arena.0.as_ptr().add(self.0).cast(), self.1) }
    }
}

pub fn cases(runner: &mut impl Runner, tf32: bool) {
    dense(runner);
    packed_products::<31, 68>(runner);
    packed_products::<35, 67>(runner);
    full_precision::<67>(runner, false);
    full_precision::<128>(runner, true);
    #[cfg(feature = "ggml")]
    {
        q8::<65>(runner, 1);
        // Two nine-block rows cross a workgroup boundary and leave idle teams.
        q8::<264>(runner, 2);
        // One 128-key panel straddling pages vs two panels sharing wide outputs.
        q8_panels::<64>(runner);
        q8_panels::<256>(runner);
    }
    turbo::<35>(runner, false, 3);
    turbo::<64>(runner, false, 8);
    if tf32 {
        turbo::<35>(runner, true, 3);
    }

    scaled::subnormal_append(runner);
    scaled::full_panel(runner);
    scaled(runner, false, 7);
    scaled(runner, false, 64);
    scaled(runner, true, 64);
    scaled(runner, true, 67);
    scaled(runner, true, 257);
    scaled::aliased_decode(runner);
}

fn close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= 3e-5 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

fn two_key(scores: [f32; 2], values: [f32; 2]) -> f32 {
    let max = scores[0].max(scores[1]);
    let p = scores.map(|x| (x - max).exp());
    let rounded = p.map(|x| BF16::from_f32(x).to_f32());
    (rounded[0] * values[0] + rounded[1] * values[1]) / (p[0] + p[1])
}

#[cfg(feature = "ggml")]
fn q8<const D: usize>(runner: &mut impl Runner, batch: usize) {
    use clumsy_compute::encoding::{
        Encode,
        Q8_0,
        empty,
    };
    let blocks = D.div_ceil(32);
    let mut a = Arena::default();
    let table = a.add(&[2u32, 0]);
    let tiles = a.add(&[0u32, 1, 0, 1, 0, 2]);
    let mut q = [BF16::default(); D];
    q[0] = BF16::from_f32(1.);
    q[D - 1] = BF16::from_f32(0.5);
    let query = a.add(&q);
    let inputs = [3usize, 7].map(|seed| {
        (0..2 * D)
            .map(|i| BF16::from_f32(((i * seed % 29) as f32 - 12.) / 4.))
            .collect::<Vec<_>>()
    });
    // K is token-major, V is channel-major. The last fragment may be partial.
    let values: Vec<_> = (0..D).flat_map(|i| [inputs[1][i], inputs[1][D + i]]).collect();
    let input = [a.add(&inputs[0]), a.add(&values)];
    let bytes = [(); 2].map(|_| a.add(&vec![0xa5u8; 3 * blocks * 34]));
    let output = a.add(&[BF16::default(); D]);
    runner.batch(&mut a.0, |device, b| unsafe {
        for t in (0..2).step_by(batch) {
            device.submit(
                q8::clumsy_cache_q8::TYPED,
                Append {
                    input: [
                        input[0].input(b).offset_elements(t * D),
                        input[1].input(b).offset_elements(t),
                    ],
                    cache: bytes.map(|r| r.output(b)),
                    slots: table.input(b).offset_elements(t),
                    strides: [[D as u64, 0, 1], [1, 0, 2]],
                    tokens: batch as u32,
                    heads: 1,
                    dim: D as u32,
                },
            );
        }
        let work = Forward {
            input: attention(
                D,
                query.input(b),
                bytes.map(|r| q8::Blocks { bytes: r.input(b) }),
                table.input(b),
                tiles.input(b),
            ),
            output: output.output(b),
            partial: Global::new_mut(core::ptr::null_mut()),
            lse: Global::new_mut(core::ptr::null_mut()),
            splits: 1,
            grouped: 1,
        };
        device.submit(work.entry(), work);
    });
    let mut decoded = [[[0.; D]; 2]; 2];
    for part in 0..2 {
        let payload = bytes[part].get(&a);
        assert!(payload[blocks * 34..2 * blocks * 34].iter().all(|&x| x == 0xa5));
        for (t, slot) in [2, 0].into_iter().enumerate() {
            for block in 0..blocks {
                let mut x = [BF16::default(); 32];
                let first = block * 32;
                let n = 32.min(D - first);
                x[..n].copy_from_slice(&inputs[part][t * D + first..t * D + first + n]);
                let mut expected = Q8_0::default();
                unsafe {
                    Q8_0::encode_into(&empty(), &Global::from(&x), &Global::new_mut(&mut expected)).unwrap();
                }
                let at = (slot * blocks + block) * 34;
                assert_eq!(&payload[at..at + 2], &expected.scale.to_bits().to_le_bytes());
                assert_eq!(&payload[at + 2..at + 34], &expected.codes.map(|c| c as u8));
                for i in 0..n {
                    decoded[part][t][first + i] =
                        BF16::from_f32(expected.scale.to_f32() * expected.codes[i] as f32).to_f32();
                }
            }
        }
    }
    let scores = decoded[0].map(|k| (k[0] + 0.5 * k[D - 1]) * 0.125);
    for (d, &x) in output.get(&a).iter().enumerate() {
        let wanted = two_key(scores, decoded[1].map(|v| v[d]));
        assert_eq!(x, BF16::from_f32(wanted));
    }
}

#[cfg(feature = "ggml")]
fn q8_panels<const D: usize>(runner: &mut impl Runner) {
    use clumsy_compute::{
        F16,
        encoding::Q8_0,
    };
    let blocks = D / 32;
    let mut a = Arena::default();
    let tiles = a.add(&[0u32, 64, 0, 64, 0, 128]);
    let table = a.add(&[1u32, 0]);
    let mut q = vec![BF16::default(); 64 * D];
    let mut k = vec![Q8_0::default(); 128 * blocks];
    // Each query selects one visible key with logit 128; all other mass
    // underflows. Alternate pages so both keeping and rescaling O matter.
    let slot = |r: usize| r + (r % 2) * 64;
    for r in 0..64 {
        let c = r * 5 % D;
        q[r * D + c] = BF16::from_f32(16.);
        let block = &mut k[slot(r) * blocks + c / 32];
        block.scale = F16::from_f32(1.);
        block.codes[c % 32] = 64;
    }
    let v: Vec<_> = (0..128 * blocks)
        .map(|i| Q8_0 {
            scale: F16::from_f32((1 + i % 7) as f32 / 10.),
            codes: core::array::from_fn(|j| (((i * 13 + j) % 251) as i16 - 125) as i8),
        })
        .collect();
    let query = a.add(&q);
    let pages = [a.add(&k), a.add(&v)];
    let out = a.add(&vec![BF16::from_f32(f32::NAN); 64 * D]);
    let lse = a.add(&[f32::NAN; 64]);
    runner.batch(&mut a.0, |device, b| unsafe {
        let kv = pages.map(|r| q8::Blocks {
            bytes: r.input(b).cast(),
        });
        let work = Forward {
            input: Attention {
                tokens: 64,
                max_len: 128,
                block_size: 64,
                ..attention(D, query.input(b), kv, table.input(b), tiles.input(b))
            },
            output: out.output(b),
            partial: Global::new_mut(core::ptr::null_mut()),
            lse: lse.output(b),
            splits: 1,
            grouped: 0,
        };
        device.submit(work.entry(), work);
    });
    for (r, row) in out.get(&a).as_chunks::<D>().0.iter().enumerate() {
        close(lse.get(&a)[r], 128.);
        for (c, &x) in row.iter().enumerate() {
            let block = v[slot(r) * blocks + c / 32];
            assert_eq!(
                x,
                BF16::from_f32(block.scale.to_f32() * block.codes[c % 32] as f32),
                "({r},{c})"
            );
        }
    }
}

fn turbo<const D: usize>(runner: &mut impl Runner, tf32: bool, key_bits: u32) {
    use turboquant::*;
    let bits = [key_bits, 3];
    let mut a = Arena::default();
    // Exercise both a sparse append and a full rotation batch with a
    // nonzero vector in its tail. FA reads the first and last append.
    let tokens = if key_bits == 8 { 17 } else { 2 };
    let slots = a.add(&(2..=tokens as u32).chain([0]).collect::<Vec<_>>());
    let table = a.add(&[2u32, 0]);
    let tiles = a.add(&[0u32, 1, 0, 1, 0, 2]);
    // Two different signed permutation bases, both nonsymmetric. Their
    // one-hot projections make the packed codes independent of FMA order.
    let params = [1usize, 2].map(|shift| {
        let mut p = vec![0f32; D * D];
        for i in 0..D {
            p[i * D + (i + shift) % D] = 1.;
        }
        if bits[shift - 1] == 8 {
            // The 8-bit table spans two loads per work-item and must not
            // alias the separate 3-bit table used for V.
            p.extend((-128..128).map(|i| i as f32 / 64.));
        } else {
            p.extend([-1., -0.75, -0.5, -0.25, 0., 0.25, 0.5, 1.]);
        }
        a.add(&p)
    });
    let mut k = vec![BF16::default(); tokens * D];
    k[0] = BF16::from_f32(1.);
    let last = (tokens - 1) * D;
    k[last] = BF16::from_f32(-2.);
    let mut v = vec![BF16::default(); tokens * D];
    v[1] = BF16::from_f32(1.5);
    v[last + 4] = BF16::from_f32(3.);
    let input = [a.add(&k), a.add(&v)];
    let codes = bits.map(|width| a.add(&vec![0xa5u8; (tokens + 1) * (D * width as usize).div_ceil(8)]));
    let norms = [(); 2].map(|_| a.add(&vec![-1f32; tokens + 1]));
    let query = a.add(&[0f32; D]);
    let basis = a.add(&[0f32; D]);
    let partial = a.add(&vec![0f32; 2 * D]);
    let lse = a.add(&[0f32; 2]);
    let output = a.add(&[BF16::default(); D]);
    let strides = [D as u64, 0, 1];
    let splits = if tf32 { 2 } else { 1 };
    runner.batch(&mut a.0, |device, b| unsafe {
        device.submit(
            clumsy_cache_turboquant::TYPED,
            AppendArgs {
                input: input.map(|r| r.input(b)),
                codes: codes.map(|r| r.output(b)),
                norms: norms.map(|r| r.output(b)),
                parameters: params.map(|r| r.input(b)),
                slots: slots.input(b),
                strides: [strides; 2],
                bits,
                tokens: tokens as u32,
                heads: 1,
                dim: D as u32,
            },
        );
        device.submit(
            if tf32 {
                clumsy_rotate_query_tf32::TYPED
            } else {
                clumsy_rotate_query::TYPED
            },
            TransformArgs {
                input: input[0].input(b),
                rotation: params[0].input(b),
                output: query.output(b),
                strides,
                len: D as u64,
                heads: 1,
                dim: D as u32,
            },
        );
        let kv = [0, 1].map(|i| Basis {
            codes: codes[i].input(b),
            norms: norms[i].input(b),
            centroids: params[i].input(b).offset_elements(D * D),
            bits: bits[i],
        });
        let work = Forward {
            input: attention(D, query.input(b), kv, table.input(b), tiles.input(b)),
            output: basis.output(b),
            partial: partial.output(b),
            lse: lse.output(b),
            splits,
            grouped: 0,
        };
        device.submit(work.entry(), work);
        if splits > 1 {
            device.submit(
                flash::clumsy_flash_combine_basis::TYPED,
                flash::Combine {
                    partial: partial.input(b),
                    lse: lse.input(b),
                    output: basis.output(b),
                    final_lse: Global::new_mut(core::ptr::null_mut()),
                    rows: 1,
                    dim: D as u32,
                    splits,
                },
            );
        }
        device.submit(
            if tf32 {
                clumsy_rotate_output_tf32::TYPED
            } else {
                clumsy_rotate_output::TYPED
            },
            TransformArgs {
                input: basis.input(b),
                rotation: params[1].input(b),
                output: output.output(b),
                strides,
                len: D as u64,
                heads: 1,
                dim: D as u32,
            },
        );
    });
    assert_eq!(norms[0].get(&a)[..3], [2., -1., 1.]);
    assert_eq!(norms[1].get(&a)[..3], [3., -1., 1.5]);
    for d in 0..D {
        let y = two_key([0.125, -0.25], [v[d].to_f32(), v[last + d].to_f32()]);
        close(basis.get(&a)[(d + D - 2) % D], y);
        assert_eq!(output.get(&a)[d], BF16::from_f32(y));
    }
}

// A table change inside a tile, then a tile boundary inside a sequence.
// Poison masked weights: AV cannot read ahead through the causal tail.
fn packed_products<const T: usize, const D: usize>(runner: &mut impl Runner) {
    const N: usize = 65;
    let mut a = Arena::default();
    let position = |i: usize| if i < 16 { (0, 49 + i) } else { (10, i + 1) };
    let queries = a.add(
        &(0..T)
            .flat_map(|i| {
                let (t, p) = position(i);
                [t as u32, p as u32]
            })
            .collect::<Vec<_>>(),
    );
    let table = a.add(&(0u32..20).rev().collect::<Vec<_>>());
    let data: Vec<_> = (0..140 * D).map(|i| (i % 17) as f32 - 8.).collect();
    let cache = a.add(&data);
    let q = a.add(&[1f32; D]);
    let scores = a.add(&vec![f32::NAN; T * N]);
    let weights = a.add(
        &(0..T * N)
            .map(|i| if i % N <= position(i / N).1 { 0.125f32 } else { f32::NAN })
            .collect::<Vec<_>>(),
    );
    let out = a.add(&vec![f32::NAN; T * D]);
    runner.batch(&mut a.0, |device, b| unsafe {
        let p = Paged {
            input: q.input(b),
            cache: cache.input(b),
            tables: table.input(b),
            queries: queries.input(b),
            output: scores.output(b),
            query_strides: [0, 0, 1],
            tokens: T as u32,
            heads: 1,
            kv_heads: 1,
            dim: D as u32,
            block_size: 7,
            max_len: N as u32,
            scale: 0.5,
        };
        device.submit(clumsy_cache_qk::TYPED, p);
        device.submit(
            clumsy_cache_av::TYPED,
            Paged {
                input: weights.input(b),
                output: out.output(b),
                ..p
            },
        );
    });
    for i in 0..T {
        let (table, pos) = position(i);
        let base = |j: usize| ((19 - table - j / 7) * 7 + j % 7) * D;
        for j in 0..N {
            let expected = if j > pos {
                f32::NEG_INFINITY
            } else {
                data[base(j)..][..D].iter().sum::<f32>() * 0.5
            };
            assert_eq!(scores.get(&a)[i * N + j], expected);
        }
        for c in 0..D {
            assert_eq!(
                out.get(&a)[i * D + c],
                (0..=pos).map(|j| data[base(j) + c] * 0.125).sum::<f32>()
            );
        }
    }
}

// Cross a register-tile boundary once with query tokens, once with GQA
// heads. Use non-BF16 operands and a split with no keys.
fn full_precision<const D: usize>(runner: &mut impl Runner, grouped: bool) {
    const ROWS: usize = 33;
    const N: usize = 70;
    let (tokens, heads, stride, splits) = if grouped { (1, ROWS, 1, 4) } else { (ROWS, 1, 2, 1) };
    let mut a = Arena::default();
    let position = if grouped { 65 } else { 33 };
    let slot = |j: usize| if grouped { j } else { (9 - j / 7) * 7 + j % 7 };
    let table = a.add(&(0..10u32).rev().collect::<Vec<_>>());
    let tiles = a.add(&[0, tokens as u32, 0, position, 0, N as u32]);
    let values = |n: usize, k: usize| (0..n).map(|i| ((i * k % 101) as f32 - 50.) / 61.).collect::<Vec<_>>();
    let q = values(ROWS * D * stride, 17);
    let k = values(N * D, 21);
    let mut v = values(N * D, 13);
    if !grouped {
        // Staged for later queries in the same tile. Zero times NaN is not a mask.
        v[slot(51) * D] = f32::NAN;
    }
    let query = a.add(&q);
    let key = a.add(&k);
    let value = a.add(&v);
    let out = a.add(&vec![f32::NAN; ROWS * D]);
    let logs = a.add(&[f32::NAN; ROWS]);
    let partial = a.add(&vec![f32::NAN; splits * ROWS * D]);
    let lse = a.add(&vec![f32::NAN; splits * ROWS]);
    runner.batch(&mut a.0, |device, b| unsafe {
        let work = Forward {
            input: Attention {
                query: query.input(b),
                key: key.input(b),
                value: value.input(b),
                tables: table.input(b),
                tiles: tiles.input(b),
                query_strides: [(heads * D * stride) as u64, (D * stride) as u64, stride as u64],
                key_strides: [D as u64, 0, 1],
                value_strides: [D as u64, 0, 1],
                tokens: tokens as u32,
                heads: heads as u32,
                kv_heads: 1,
                tile_count: 1,
                dim: D as u32,
                block_size: if grouped { 0 } else { 7 },
                max_len: N as u32,
                scale: 0.17,
                causal: 1,
                window: 0,
                masked: 0,
            },
            output: out.output(b),
            lse: if grouped { lse } else { logs }.output(b),
            partial: partial.output(b),
            splits: splits as u32,
            grouped: u32::from(grouped),
        };
        device.submit(work.entry(), work);
        if grouped {
            device.submit(
                flash::clumsy_flash_combine_basis::TYPED,
                flash::Combine {
                    partial: partial.input(b),
                    lse: lse.input(b),
                    output: out.output(b),
                    final_lse: logs.output(b),
                    rows: ROWS as u64,
                    dim: D as u32,
                    splits: splits as u32,
                },
            );
        }
    });
    for i in 0..ROWS {
        let last = position as usize + i / heads;
        let scores = (0..=last)
            .map(|j| {
                (0..D)
                    .map(|d| q[(i * D + d) * stride] * k[slot(j) * D + d])
                    .sum::<f32>()
                    * 0.17
            })
            .collect::<Vec<_>>();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights = scores.iter().map(|x| (x - max).exp()).collect::<Vec<_>>();
        let sum = weights.iter().sum::<f32>();
        close(logs.get(&a)[i], max + sum.ln());
        for d in 0..D {
            let expected = weights
                .iter()
                .enumerate()
                .map(|(j, w)| w * v[slot(j) * D + d])
                .sum::<f32>()
                / sum;
            let actual = out.get(&a)[i * D + d];
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                close(actual, expected);
            }
        }
    }
}

fn dense(runner: &mut impl Runner) {
    const D: usize = 513;
    let mut a = Arena::default();
    let slots = a.add(&[2u32, 3, 0]);
    let tables = a.add(&[99u32, 1, 0]);
    let queries = a.add(&[1u32, 0, 1, 1, 1, 2]);
    let data: Vec<_> = (0..3 * D).map(|i| (i % 13) as f32 / 7. + (i / D) as f32).collect();
    let k = a.add(&data.iter().flat_map(|&v| [v, -99.]).collect::<Vec<_>>());
    let v = a.add(&data);
    let narrowed: Vec<_> = data.iter().copied().map(BF16::from_f32).collect();
    let bf = a.add(&narrowed);
    let cache = [(); 2].map(|_| a.add(&[-77f32; 4 * D]));
    let halves = [(); 4].map(|_| a.add(&[BF16::from_f32(-77.); 4 * D]));
    let mut q = [0f32; 4 * D];
    q[0] = 1.;
    q[4 * D - 2] = 2.;
    let query = a.add(&q);
    let scores = a.add(&[99f32; 18]);
    let weights = a.add(&[
        1f32, 0., 0., 1., 0., 0., 0.5, 0.5, 0., 0.5, 0.5, 0., 0.25, 0.25, 0.5, 0.25, 0.25, 0.5,
    ]);
    let output = a.add(&[99f32; 6 * D]);
    runner.batch(&mut a.0, |device, b| unsafe {
        let append = Append {
            input: [k.input(b), v.input(b)],
            cache: cache.map(|r| r.output(b)),
            slots: slots.input(b),
            strides: [[(D * 2) as u64, 0, 2], [D as u64, 0, 1]],
            tokens: 3,
            heads: 1,
            dim: D as u32,
        };
        device.submit(clumsy_cache_f32::TYPED, append);
        device.submit(
            clumsy_cache_narrow::TYPED,
            Append {
                input: append.input,
                cache: [halves[0].output(b), halves[1].output(b)],
                slots: append.slots,
                strides: append.strides,
                tokens: append.tokens,
                heads: append.heads,
                dim: append.dim,
            },
        );
        device.submit(
            clumsy_cache_bf16::TYPED,
            Append {
                input: [bf.input(b); 2],
                cache: [halves[2].output(b), halves[3].output(b)],
                strides: [[D as u64, 0, 1]; 2],
                slots: append.slots,
                tokens: append.tokens,
                heads: append.heads,
                dim: append.dim,
            },
        );
        let p = Paged {
            input: query.input(b),
            cache: cache[0].input(b),
            tables: tables.input(b),
            queries: queries.input(b),
            output: scores.output(b),
            query_strides: [0, (D * 2) as u64, 2],
            tokens: 3,
            heads: 2,
            kv_heads: 1,
            dim: D as u32,
            block_size: 2,
            max_len: 3,
            scale: 0.5,
        };
        device.submit(clumsy_cache_qk::TYPED, p);
        device.submit(
            clumsy_cache_av::TYPED,
            Paged {
                input: weights.input(b),
                cache: cache[1].input(b),
                output: output.output(b),
                ..p
            },
        );
    });
    for r in halves {
        for (i, &slot) in [2, 3, 0].iter().enumerate() {
            assert_eq!(&r.get(&a)[slot * D..(slot + 1) * D], &narrowed[i * D..(i + 1) * D]);
        }
        assert!(r.get(&a)[D..2 * D].iter().all(|x| x.to_f32() == -77.));
    }
    for row in 0..6 {
        for j in 0..3 {
            let wanted = if j > row / 2 {
                f32::NEG_INFINITY
            } else if row % 2 == 0 {
                data[j * D] * 0.5
            } else {
                data[j * D + D - 1]
            };
            assert_eq!(scores.get(&a)[row * 3 + j], wanted);
        }
        for d in 0..D {
            close(
                output.get(&a)[row * D + d],
                (0..3).map(|j| weights.get(&a)[row * 3 + j] * data[j * D + d]).sum(),
            );
        }
    }
}

fn attention<T, S>(
    dim: usize,
    query: Global<T>,
    kv: [S; 2],
    table: Global<u32>,
    tiles: Global<u32>,
) -> Attention<T, S> {
    let strides = [dim as u64, dim as u64, 1];
    let [key, value] = kv;
    Attention {
        query,
        key,
        value,
        tables: table,
        tiles,
        query_strides: strides,
        key_strides: strides,
        value_strides: strides,
        tokens: 1,
        tile_count: 1,
        heads: 1,
        kv_heads: 1,
        dim: dim as u32,
        block_size: 1,
        max_len: 2,
        scale: 0.125,
        causal: 1,
        window: 0,
        masked: 0,
    }
}
