//! The same saved tiles, cotangents and independent row oracle on CPU and native images.
use clumsy_compute::{
    BF16,
    TypedKernel,
    memory::Global,
};
use clumsy_kernels_nn::flash::*;

pub trait Launch {
    /// # Safety
    /// The packet matches the entry and all input and output allocations
    /// satisfy its safety requirements through completion of this launch.
    unsafe fn submit<A>(&mut self, entry: TypedKernel<A>, packet: A);
}

pub struct Case {
    pub meta: Box<[u32]>,
    data: Box<[BF16]>,
    input: Attention,
    slots: usize,
    table_len: usize,
    groups: u32,
    splits: u32,
    grouped: bool,
    requested: u32,
    schedule: Schedule,
    offsets: [usize; 5],
}

enum Schedule {
    Compact,
    Resident,
    Dense,
}

impl Case {
    fn new(
        dim: u32,
        heads: u32,
        kv_heads: u32,
        slots: usize,
        page: u32,
        table: &[u32],
        tiles: &[[u32; 6]],
        groups: &[[u32; 2]],
        strided: bool,
    ) -> Self {
        let tokens: u32 = tiles.iter().map(|t| t[1]).sum();
        let max_len = tiles.iter().map(|t| t[5]).max().unwrap();
        let d = dim as usize;
        let n = tokens as usize * heads as usize * d;
        let kv = slots * kv_heads as usize * d;
        let mut data = Vec::new();
        let mut operand = |elements: usize, period: usize, denom: f32| {
            let begin = data.len();
            data.extend((0..elements).map(|i| BF16::from_f32(((i % period) as f32 - (period / 2) as f32) / denom)));
            begin
        };
        let q = operand(if strided { 2 * n } else { n }, 13, 8.);
        let k = operand(kv, 11, 8.);
        let v = operand(if strided { 3 * kv } else { kv }, 7, 4.);
        let g = operand(n, 5, 7.);
        let out = data.len();
        data.resize(out + 2 * n + 2 * kv + 4, BF16::from_f32(99.));
        let d64 = dim as u64;
        let input = Attention {
            query: Global::new(core::ptr::null()),
            key: Global::new(core::ptr::null()),
            value: Global::new(core::ptr::null()),
            tables: Global::new(core::ptr::null()),
            tiles: Global::new(core::ptr::null()),
            query_strides: if strided {
                [2 * d64, 2 * d64 * tokens as u64, 2]
            } else {
                [d64 * heads as u64, d64, 1]
            },
            key_strides: [d64 * kv_heads as u64, d64, 1],
            value_strides: if strided {
                [3 * d64 * kv_heads as u64, 3 * d64, 3]
            } else {
                [d64 * kv_heads as u64, d64, 1]
            },
            tokens,
            tile_count: tiles.len() as u32,
            heads,
            kv_heads,
            dim,
            block_size: page,
            max_len,
            scale: 1. / (dim as f32).sqrt(),
            causal: 1,
            window: 0,
            masked: 0,
        };
        let mut meta = table.to_vec();
        meta.extend_from_slice(tiles.as_flattened());
        meta.extend_from_slice(groups.as_flattened());
        Self {
            input,
            meta: meta.into_boxed_slice(),
            data: data.into_boxed_slice(),
            slots,
            table_len: table.len(),
            groups: groups.len() as u32,
            splits: 1,
            grouped: false,
            requested: 7,
            schedule: Schedule::Compact,
            offsets: [q, k, v, g, out],
        }
    }

    fn work(&self) -> Box<[f32]> {
        let a = &self.input;
        let rows = a.tokens as usize * a.heads as usize;
        let n = rows * a.dim as usize;
        let expanded = self.slots * a.heads as usize * a.dim as usize;
        let extra = if self.splits == 1 {
            0
        } else {
            (rows + n) * self.splits as usize
        };
        let mut work = vec![f32::NAN; 2 * rows + n + 2 * expanded + extra];
        if !matches!(self.schedule, Schedule::Dense) {
            work[2 * rows + n..2 * rows + n + 2 * expanded].fill(0.);
        }
        work.into_boxed_slice()
    }

    /// # Safety
    /// `data`, `meta` and `work` point to the three fixture allocations, on
    /// the same device, and stay owned through the ordered launches.
    pub unsafe fn run(&self, device: &mut impl Launch, data: *mut BF16, meta: *const u32, work: *mut f32) {
        let [q, k, v, g, out] = self.offsets;
        let a = Attention {
            query: Global::new(data.wrapping_add(q)),
            key: Global::new(data.wrapping_add(k)),
            value: Global::new(data.wrapping_add(v)),
            tables: Global::new(if self.table_len == 0 { core::ptr::null() } else { meta }),
            tiles: Global::new(meta.wrapping_add(self.table_len)),
            ..self.input
        };
        let rows = a.tokens as usize * a.heads as usize;
        let n = rows * a.dim as usize;
        let kv = self.slots * a.kv_heads as usize * a.dim as usize;
        let expanded = self.slots * a.heads as usize * a.dim as usize;
        let delta = work.wrapping_add(rows);
        let dq = delta.wrapping_add(rows);
        let dk = dq.wrapping_add(n);
        let dv = dk.wrapping_add(expanded);
        let partial = dv.wrapping_add(expanded);
        let split_lse = partial.wrapping_add(n * self.splits as usize);
        let output = data.wrapping_add(out);
        let grad = Global::new(data.wrapping_add(g));
        let fwd = Forward {
            input: a,
            output: Global::new_mut(output),
            partial: Global::new_mut(partial),
            lse: Global::new_mut(if self.splits == 1 { work } else { split_lse }),
            splits: self.splits,
            grouped: self.grouped.into(),
        };
        unsafe {
            device.submit(fwd.entry(), fwd);
            if self.splits > 1 {
                device.submit(
                    clumsy_flash_combine_bf16::TYPED,
                    Combine {
                        partial: Global::new(partial),
                        lse: Global::new(split_lse),
                        output: fwd.output,
                        final_lse: Global::new_mut(work),
                        rows: rows as u64,
                        dim: a.dim,
                        splits: self.splits,
                    },
                );
            }
            if self.requested == 0 {
                return;
            }
            let destination = |bit, ptr| {
                Global::new_mut(if self.requested & bit != 0 {
                    ptr
                } else {
                    core::ptr::null_mut()
                })
            };
            device.submit(
                clumsy_flash_prepare::TYPED,
                Prepare {
                    output: Global::new(output),
                    grad,
                    delta: Global::new_mut(delta),
                    dq: destination(1, dq),
                    rows: rows as u64,
                    dim: a.dim,
                },
            );
            let backward = Backward {
                input: a,
                groups: Global::new(meta.wrapping_add(self.table_len + 6 * a.tile_count as usize)),
                group_count: self.groups,
                grad,
                lse: Global::new(work),
                delta: Global::new(delta),
                dq: destination(1, dq),
                dk: destination(2, dk),
                dv: destination(4, dv),
                requested: self.requested,
            };
            let group = a.heads / a.kv_heads;
            let dense = matches!(self.schedule, Schedule::Dense);
            match self.schedule {
                Schedule::Compact => device.submit(backward.entry(), backward),
                Schedule::Resident => device.submit(clumsy_flash_backward_resident::TYPED, backward),
                Schedule::Dense => {
                    let packet = DenseBackward {
                        input: a,
                        grad,
                        lse: backward.lse,
                        delta: backward.delta,
                        dq: backward.dq,
                        dk: Global::new_mut(if group == 1 {
                            output.wrapping_add(2 * n)
                        } else {
                            dk.cast()
                        }),
                        dv: Global::new_mut(if group == 1 {
                            output.wrapping_add(3 * n)
                        } else {
                            dv.cast()
                        }),
                    };
                    device.submit(packet.entry(), packet);
                }
            }
            for (bit, src, offset, len, count, scale) in [
                (1, dq, n, n, 1, a.scale),
                (2, dk, 2 * n, kv, group, a.scale),
                (4, dv, 2 * n + kv, kv, group, 1.),
            ] {
                let output = Global::new_mut(output.wrapping_add(offset));
                let rows = (len / a.dim as usize) as u64;
                if dense && bit != 1 {
                    if count > 1 {
                        device.submit(
                            clumsy_flash_finalize_bf16::TYPED,
                            Finalize {
                                source: Global::new(src.cast()),
                                output,
                                rows,
                                dim: a.dim,
                                group: count,
                                scale: 1.,
                            },
                        );
                    }
                } else if self.requested & bit != 0 {
                    device.submit(
                        clumsy_flash_finalize::TYPED,
                        Finalize {
                            source: Global::new(src),
                            output,
                            rows,
                            dim: a.dim,
                            group: count,
                            scale,
                        },
                    );
                }
            }
        }
    }

    fn verify(&self, data: &[BF16], work: &[f32]) {
        let a = self.input;
        let [q, k, v, g, out] = self.offsets;
        assert_eq!(self.data[..out], data[..out]);
        let (dim, heads, kv_heads) = (a.dim as usize, a.heads as usize, a.kv_heads as usize);
        let group = heads / kv_heads;
        let n = a.tokens as usize * heads * dim;
        let kv = self.slots * kv_heads * dim;
        let bf = |x| BF16::from_f32(x).to_f32();
        let load = |base: usize, strides: [u64; 3], t: usize, h: usize, d: usize| {
            self.data[base + t * strides[0] as usize + h * strides[1] as usize + d * strides[2] as usize].to_f32()
        };
        let mut dq = vec![0f32; n];
        let mut dk = vec![0f32; kv * group];
        let mut dv = dk.clone();
        let check = |name: &str, i: usize, x: f32, y: f32| {
            assert!(
                x == y || (x - y).abs() <= 3e-5 + 3e-5 * y.abs(),
                "{name}[{i}] D={dim} page={} splits={}: {x} != {y}",
                a.block_size,
                self.splits
            )
        };
        let tiles = self.meta[self.table_len..].as_chunks::<6>().0;
        for &[token, count, table, pos, first, end] in &tiles[..a.tile_count as usize] {
            for r in 0..count {
                let t = (token + r) as usize;
                for h in 0..heads {
                    let row = t * heads + h;
                    let qi = |d| load(q, a.query_strides, t, h, d);
                    let ki = |slot, d| load(k, a.key_strides, slot, h / group, d);
                    let vi = |slot, d| load(v, a.value_strides, slot, h / group, d);
                    let go = |d: usize| self.data[g + row * dim + d].to_f32();
                    let mut scores = Vec::new();
                    for key in first..end {
                        if (a.causal != 0 && key > pos + r) || (a.window != 0 && key + a.window <= pos + r) {
                            continue;
                        }
                        let slot = if let Some(page) = core::num::NonZeroU32::new(a.block_size) {
                            self.meta[(table + key / page) as usize] * a.block_size + key % page
                        } else {
                            key - first
                        } as usize;
                        let dot = (0..dim).map(|d| qi(d) * ki(slot, d)).sum::<f32>();
                        scores.push((key, slot, dot * a.scale));
                    }
                    let max = scores.iter().map(|x| x.2).fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = scores.iter().map(|x| (x.2 - max).exp()).sum();
                    let lse = if scores.is_empty() {
                        f32::INFINITY
                    } else {
                        max + sum.ln()
                    };
                    check("lse", row, work[row], lse);
                    let mut delta = 0.;
                    for d in 0..dim {
                        let y = scores
                            .iter()
                            .map(|&(key, slot, score)| {
                                // Before the V product only, round relative to the maximum
                                // seen by this panel, then express it at the final maximum.
                                let width = if dim <= 64 && !(a.masked != 0 && a.causal == 0) {
                                    128
                                } else {
                                    64
                                };
                                let origin = scores
                                    .iter()
                                    .filter(|s| {
                                        if self.splits > 1 {
                                            s.0 / width == key / width
                                        } else if a.masked != 0 && a.causal == 0 {
                                            s.0 / width <= key / width
                                        } else {
                                            s.0 / width >= key / width
                                        }
                                    })
                                    .map(|s| s.2)
                                    .fold(f32::NEG_INFINITY, f32::max);
                                bf((score - origin).exp()) * (origin - max).exp() * vi(slot, d)
                            })
                            .sum::<f32>();
                        let expected = if sum == 0. { 0. } else { bf(y / sum) };
                        let i = row * dim + d;
                        check("out", i, data[out + i].to_f32(), expected);
                        delta += go(d) * expected;
                    }
                    for (_, slot, score) in scores {
                        let prob = (score - lse).exp();
                        let dp = (0..dim).map(|d| go(d) * vi(slot, d)).sum::<f32>();
                        let ds = bf((if a.masked != 0 { bf(prob) } else { prob }) * (dp - delta));
                        for d in 0..dim {
                            let j = (slot * heads + h) * dim + d;
                            dq[row * dim + d] += ds * ki(slot, d);
                            dk[j] += ds * qi(d);
                            dv[j] += bf(prob) * go(d);
                        }
                    }
                }
            }
        }
        for (bit, name, start, values, len, count, scale) in [
            (1, "dq", n, dq, n, 1, a.scale),
            (2, "dk", 2 * n, dk, kv, group, a.scale),
            (4, "dv", 2 * n + kv, dv, kv, group, 1.),
        ] {
            for i in 0..len {
                let want = if self.requested & bit == 0 {
                    99.
                } else {
                    bf((0..count)
                        .map(|h| bf(values[(i / dim * count + h) * dim + i % dim] * scale))
                        .sum())
                };
                check(name, i, data[out + start + i].to_f32(), want);
            }
        }
        assert!(data[out + 2 * n + 2 * kv..].iter().all(|x| x.to_f32() == 99.));
    }
}

pub fn cases(resident: bool, mut run: impl FnMut(&Case, &mut [BF16], &mut [f32])) {
    let mut verify = |case: &Case| {
        let mut data = case.data.clone();
        let mut work = case.work();
        run(case, &mut data, &mut work);
        case.verify(&data, &work);
    };
    let mut check = |mut c: Case| {
        verify(&c);
        if resident && matches!(c.input.dim, 64 | 128) {
            c.schedule = Schedule::Resident;
            verify(&c);
        }
    };
    check(Case::new(4, 4, 2, 3, 0, &[], &[[0, 3, 0, 0, 0, 3]], &[[0, 1]], false));
    // Different sequences alias the same prefix; the last pages are private.
    let mut shared = Case::new(
        17,
        3,
        1,
        9,
        3,
        &[2, 0, 2, 1],
        &[[0, 2, 0, 3, 0, 5], [2, 1, 2, 3, 0, 4]],
        &[[0, 1], [1, 2]],
        true,
    );
    shared.input.window = 4;
    shared.input.masked = 1;
    check(shared);
    let mut prefix = Case::new(65, 1, 1, 5, 0, &[], &[[0, 3, 0, 2, 3, 8]], &[[0, 1]], true);
    prefix.requested = 3;
    check(prefix);
    let mut tail = Case::new(
        64,
        1,
        1,
        66,
        0,
        &[],
        &[[0, 64, 0, 0, 0, 66], [64, 2, 0, 64, 0, 66]],
        &[[0, 2]],
        false,
    );
    tail.input.window = 5;
    check(tail);
    // Two query tiles reuse one paged panel, including a physical alias
    // across its 64-key halves. A third needs a different visible prefix.
    let mut reuse = Case::new(
        64,
        1,
        1,
        64,
        64,
        &[0, 0],
        &[[0, 1, 0, 32, 0, 128], [1, 1, 0, 127, 0, 128], [2, 1, 0, 128, 0, 128]],
        &[[0, 3]],
        true,
    );
    reuse.requested = 6;
    check(reuse);
    // The window hides key 0 only from the second row. The next page is
    // fully visible to both rows; the last one has only five live keys.
    let mut padding = Case::new(
        48,
        1,
        1,
        192,
        64,
        &[2, 0, 1],
        &[[0, 2, 0, 131, 0, 133]],
        &[[0, 1]],
        false,
    );
    padding.input.window = 132;
    padding.input.causal = 0;
    padding.input.masked = 1;
    check(padding);
    let mut split = Case::new(128, 1, 1, 128, 64, &[1, 0], &[[0, 1, 0, 69, 0, 70]], &[[0, 1]], false);
    split.splits = 2;
    check(split);
    // A complete query tile sees the entire first page, then a causal
    // triangle on the second. Both channel halves share the row statistics.
    check(Case::new(
        128,
        1,
        1,
        128,
        64,
        &[1, 0],
        &[[0, 64, 0, 64, 0, 128]],
        &[[0, 1]],
        false,
    ));
    let mut decode = Case::new(
        32,
        4,
        2,
        140,
        14,
        &[7, 3, 6, 1, 5, 4, 0, 9, 2, 8],
        &[[0, 1, 0, 138, 0, 139]],
        &[[0, 1]],
        false,
    );
    decode.grouped = true;
    decode.splits = 3;
    decode.requested = 4;
    check(decode);
    // The second 128-channel strip has only 17 live columns, and both
    // query tiles contribute to the same aliased first and last page.
    check(Case::new(
        145,
        2,
        1,
        4,
        2,
        &[0, 1, 0],
        &[[0, 2, 0, 2, 0, 6], [2, 1, 0, 5, 0, 6]],
        &[[0, 2]],
        true,
    ));
    let mut wide = Case::new(512, 1, 1, 3, 0, &[], &[[0, 1, 0, 0, 0, 3]], &[[0, 1]], false);
    wide.input.causal = 0;
    wide.input.masked = 1;
    check(wide);
    // Independent row oracle, including rounding before the head sum and
    // the second output slice for 512 channels.
    for dim in [128, 256, 512] {
        if dim == 128 && !resident {
            continue;
        }
        let mut gqa = Case::new(dim, 4, 2, 5, 0, &[], &[[0, 5, 0, 0, 0, 5]], &[[0, 1]], true);
        gqa.schedule = Schedule::Dense;
        verify(&gqa);
    }
    // Hold the saved forward fixed across multiple panels: panel-wise BF16
    // rounding can differ from the row oracle. Test final and grouped stores.
    for (dim, kv_heads, reference) in [(128, 2, Schedule::Resident), (512, 1, Schedule::Compact)] {
        if dim == 128 && !resident {
            continue;
        }
        let mut dense = Case::new(
            dim,
            2,
            kv_heads,
            131,
            0,
            &[],
            &[[0, 64, 0, 0, 0, 131], [64, 64, 0, 64, 0, 131], [128, 3, 0, 128, 0, 131]],
            &[[0, 3]],
            true,
        );
        let mut expected = dense.data.clone();
        dense.schedule = reference;
        run(&dense, &mut expected, &mut dense.work());
        let mut actual = dense.data.clone();
        dense.schedule = Schedule::Dense;
        run(&dense, &mut actual, &mut dense.work());
        for (i, (&x, &y)) in actual.iter().zip(&expected).enumerate() {
            let (x, y) = (x.to_f32(), y.to_f32());
            assert!(
                (x - y).abs() <= 3e-5 + 3e-5 * y.abs(),
                "dense D={dim} [{i}]: {x} != {y}"
            );
        }
    }
}
