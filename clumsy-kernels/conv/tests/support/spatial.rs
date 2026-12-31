//! Small exact-value coordinate fixtures shared by owning CPU and native tests.
use clumsy_compute::{
    DynLayout,
    TypedKernel,
    memory::{
        Global,
        ReadWrite,
    },
};
use clumsy_kernels_conv::{
    Conv2dConfig,
    ConvTranspose2dConfig,
    Patch2dConfig,
    Pool2dConfig,
    PreparedColumns,
    PreparedConv2d,
    PreparedConvTranspose2d,
    PreparedPool2d,
    PreparedResize2d,
    Resize2dMode,
    arguments::{
        Conv1dArgs,
        Conv2dArgs,
        ConvTranspose1dArgs,
        ConvTranspose2dArgs,
    },
    backward::{
        ConvBackwardArgs,
        Input,
        Weight,
    },
    bicubic::BicubicArgs,
    columns::{
        ColumnsArgs,
        Fold,
        Unfold,
    },
    pool::{
        Average,
        Maximum,
        Pool2dArgs,
    },
    pool_backward::{
        PoolBackwardArgs,
        Tangent,
    },
    resize::{
        Bilinear,
        Nearest,
        Resize2dArgs,
    },
    resize_backward::ResizeBackwardArgs,
};

const PREFIX: usize = 32;

pub trait Runner {
    type Error;
    fn case<A>(
        &mut self,
        name: &str,
        kernel: TypedKernel<A>,
        work: u64,
        initial: &[Vec<u8>],
        expected: &[u8],
        bind: impl Fn(&[usize]) -> A,
    ) -> Result<(), Self::Error>;
}

fn wrap<T: Copy>(values: &[T]) -> Vec<u8> {
    // Only primitive scalar fixtures call this helper; their bytes are initialized.
    let data = unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) };
    let mut out = vec![0x53; PREFIX + data.len() + 17];
    out[PREFIX..PREFIX + data.len()].copy_from_slice(data);
    out
}
fn source<T>(p: &[usize], slot: usize) -> Global<T> {
    Global::new((p[slot] + PREFIX) as *const T)
}
fn output(p: &[usize]) -> Global<f32, ReadWrite> {
    Global::new_mut((p[p.len() - 1] + PREFIX) as *mut f32)
}
fn submit<R: Runner, A>(
    r: &mut R,
    name: &str,
    kernel: TypedKernel<A>,
    mut inputs: Vec<Vec<u8>>,
    wanted: &[f32],
    bind: impl Fn(&[usize]) -> A,
) -> Result<(), R::Error> {
    let initial = vec![0xa7; PREFIX + size_of_val(wanted) + 17];
    let mut expected = initial.clone();
    let wrapped = wrap(wanted);
    expected[PREFIX..PREFIX + size_of_val(wanted)].copy_from_slice(&wrapped[PREFIX..PREFIX + size_of_val(wanted)]);
    inputs.push(initial);
    r.case(name, kernel, wanted.len() as u64, &inputs, &expected, bind)
}
fn physical(s: [usize; 4], [b, c, y, x]: [usize; 4]) -> usize {
    b * s[0] + c * s[1] + y * s[2] + x * s[3]
}
fn dense(shape: [usize; 4], [b, c, y, x]: [usize; 4]) -> usize {
    ((b * shape[1] + c) * shape[2] + y) * shape[3] + x
}
fn values(shape: [usize; 4], strides: [usize; 4], modulus: usize, shift: f32) -> Vec<f32> {
    for axis in 0..4 {
        assert!(
            shape[axis] <= 1 || !strides[axis].is_multiple_of(modulus),
            "fixture axis must change values"
        );
    }
    let span = DynLayout::strided(&shape, &strides).unwrap().span_elements();
    (0..span).map(|i| (i % modulus) as f32 - shift).collect()
}

pub fn pointwise<R: Runner>(r: &mut R) -> Result<(), R::Error> {
    use clumsy_compute::BF16;
    use clumsy_kernels_conv::{
        PreparedConv1d,
        exports,
    };
    // Same strided plane in both ranks. Exercise a second tile on each
    // output axis and a K tail, with products exact in any F32 sum order.
    let (cin, cout, h, w) = (65, 33, 5, 7);
    let positions = h * w;
    let pitch = 2 * positions + 1;
    let x = (0..cin * pitch)
        .map(|i| BF16::from_f32((i % 17) as f32 - 8.))
        .collect::<Vec<_>>();
    let weight = (0..cout * (cin + 1))
        .map(|i| BF16::from_f32((i % 13) as f32 - 6.))
        .collect::<Vec<_>>();
    let wanted = (0..cout * positions)
        .map(|i| {
            let (row, col) = (i / positions, i % positions);
            BF16::from_f32(
                (0..cin)
                    .map(|k| weight[row * (cin + 1) + k].to_f32() * x[k * pitch + 2 * col].to_f32())
                    .sum(),
            )
        })
        .collect::<Vec<_>>();
    let data = [wrap(&x), wrap(&weight), wrap(&vec![BF16::from_f32(999.); wanted.len()])];
    let len = wanted.len() as u64;
    let expected = wrap(&wanted);
    let one = PreparedConv1d::new(
        &DynLayout::strided(&[1, cin, positions], &[0, pitch, 2]).unwrap(),
        &DynLayout::strided(&[cout, cin, 1], &[cin + 1, 1, 0]).unwrap(),
        Default::default(),
    )
    .unwrap();
    let two = PreparedConv2d::new(
        &DynLayout::strided(&[1, cin, h, w], &[0, pitch, 2 * w, 2]).unwrap(),
        &DynLayout::strided(&[cout, cin, 1, 1], &[cin + 1, 1, 0, 0]).unwrap(),
        Default::default(),
    )
    .unwrap();
    let ptr = |p: &[usize], i: usize| (p[i] + PREFIX) as *mut BF16;
    r.case(
        "pointwise1d",
        exports::clumsy_conv1d_bf16::TYPED,
        len,
        &data,
        &expected,
        |p| one.bind(ptr(p, 0), ptr(p, 1), ptr(p, 2)),
    )?;
    r.case(
        "pointwise2d",
        exports::clumsy_conv2d_bf16::TYPED,
        len,
        &data,
        &expected,
        |p| two.bind(ptr(p, 0), ptr(p, 1), ptr(p, 2)),
    )
}

pub fn convolutions<R: Runner>(r: &mut R) -> Result<(), R::Error> {
    for transposed in [false, true] {
        for flat in [false, true] {
            let shape = [2, 4, if flat { 1 } else { 4 }, 5];
            let kernel = [if flat { 1 } else { 2 }, 2];
            let stride = [if flat { 1 } else { 2 }, 2];
            let dilation = [1, 2];
            let padding = [[if flat { 0 } else { 1 }, 0], [1, 1]];
            let wshape = if transposed {
                [4, 3, kernel[0], kernel[1]]
            } else {
                [6, 2, kernel[0], kernel[1]]
            };
            let ss = [211, 1, if flat { 0 } else { 37 }, 6];
            let ws = [1, 71, if flat { 0 } else { 17 }, 5];
            let sl = DynLayout::strided(&shape, &ss).unwrap();
            let wl = DynLayout::strided(&wshape, &ws).unwrap();
            let ordinary = PreparedConv2d::new(
                &sl,
                &wl,
                Conv2dConfig {
                    groups: 2,
                    stride,
                    dilation,
                    padding,
                },
            );
            let transpose = PreparedConvTranspose2d::new(
                &sl,
                &wl,
                ConvTranspose2dConfig {
                    groups: 2,
                    stride,
                    dilation,
                    padding,
                    output_padding: [0, 1],
                },
            );
            let layout = if transposed {
                transpose.as_ref().unwrap().output_layout()
            } else {
                ordinary.as_ref().unwrap().output_layout()
            };
            let os = [layout.dim(0), layout.dim(1), layout.dim(2), layout.dim(3)];
            let gs = [313, 1, if flat { 0 } else { 53 }, 7];
            let x = values(shape, ss, 7, 0.);
            let w = values(wshape, ws, 7, 0.);
            let g = values(os, gs, 4, 1.);
            let mut forward = vec![0f32; layout.numel()];
            let mut dx = vec![0f32; sl.numel()];
            let mut dw = vec![0f32; wl.numel()];
            // Enumerate forward terms and scatter their two adjoint contributions.
            // Small integer operands make both production accumulation orders exact.
            if transposed {
                for b in 0..2 {
                    for ci in 0..4 {
                        for iy in 0..shape[2] {
                            for ix in 0..shape[3] {
                                for ky in 0..kernel[0] {
                                    for kx in 0..kernel[1] {
                                        let oy = (iy * stride[0] + ky * dilation[0]) as isize - padding[0][0] as isize;
                                        let ox = (ix * stride[1] + kx * dilation[1]) as isize - padding[1][0] as isize;
                                        if oy < 0 || ox < 0 || oy >= os[2] as isize || ox >= os[3] as isize {
                                            continue;
                                        }
                                        for local in 0..3 {
                                            let co = ci / 2 * 3 + local;
                                            let sc = [b, ci, iy, ix];
                                            let wc = [ci, local, ky, kx];
                                            let gc = [b, co, oy as usize, ox as usize];
                                            let xv = x[physical(ss, sc)];
                                            let wv = w[physical(ws, wc)];
                                            let gv = g[physical(gs, gc)];
                                            forward[dense(os, gc)] += xv * wv;
                                            dx[dense(shape, sc)] += gv * wv;
                                            dw[dense(wshape, wc)] += xv * gv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for b in 0..2 {
                    for co in 0..6 {
                        for oy in 0..os[2] {
                            for ox in 0..os[3] {
                                for ky in 0..kernel[0] {
                                    for kx in 0..kernel[1] {
                                        let iy = (oy * stride[0] + ky * dilation[0]) as isize - padding[0][0] as isize;
                                        let ix = (ox * stride[1] + kx * dilation[1]) as isize - padding[1][0] as isize;
                                        if iy < 0 || ix < 0 || iy >= shape[2] as isize || ix >= shape[3] as isize {
                                            continue;
                                        }
                                        for local in 0..2 {
                                            let ci = co / 3 * 2 + local;
                                            let sc = [b, ci, iy as usize, ix as usize];
                                            let wc = [co, local, ky, kx];
                                            let gc = [b, co, oy, ox];
                                            let xv = x[physical(ss, sc)];
                                            let wv = w[physical(ws, wc)];
                                            let gv = g[physical(gs, gc)];
                                            forward[dense(os, gc)] += xv * wv;
                                            dx[dense(shape, sc)] += gv * wv;
                                            dw[dense(wshape, wc)] += xv * gv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let name = format!("conv/transposed={transposed}/flat={flat}");
            if flat {
                if transposed {
                    submit(
                        r,
                        &name,
                        <ConvTranspose1dArgs<f32> as clumsy_compute::Entry>::KERNEL,
                        vec![wrap(&x), wrap(&w)],
                        &forward,
                        |p| ConvTranspose1dArgs {
                            source: source(p, 0),
                            weight: source(p, 1),
                            output: output(p),
                            len: forward.len() as u64,
                            input_length: shape[3] as u64,
                            output_length: os[3] as u64,
                            input_channels_per_group: 2,
                            output_channels: 6,
                            output_channels_per_group: 3,
                            kernel_length: 2,
                            stride: 2,
                            dilation: 2,
                            padding_left: 1,
                            source_strides: [ss[0] as u64, ss[1] as u64, ss[3] as u64],
                            weight_strides: [ws[0] as u64, ws[1] as u64, ws[3] as u64],
                        },
                    )?;
                } else {
                    submit(
                        r,
                        &name,
                        <Conv1dArgs<f32> as clumsy_compute::Entry>::KERNEL,
                        vec![wrap(&x), wrap(&w)],
                        &forward,
                        |p| Conv1dArgs {
                            source: source(p, 0),
                            weight: source(p, 1),
                            output: output(p),
                            len: forward.len() as u64,
                            input_length: shape[3] as u64,
                            output_length: os[3] as u64,
                            input_channels_per_group: 2,
                            output_channels: 6,
                            output_channels_per_group: 3,
                            kernel_length: 2,
                            stride: 2,
                            dilation: 2,
                            padding_left: 1,
                            source_strides: [ss[0] as u64, ss[1] as u64, ss[3] as u64],
                            weight_strides: [ws[0] as u64, ws[1] as u64, ws[3] as u64],
                        },
                    )?;
                }
            } else if transposed {
                submit(
                    r,
                    &name,
                    <ConvTranspose2dArgs<f32> as clumsy_compute::Entry>::KERNEL,
                    vec![wrap(&x), wrap(&w)],
                    &forward,
                    |p| {
                        transpose.as_ref().unwrap().bind(
                            (p[0] + PREFIX) as *const f32,
                            (p[1] + PREFIX) as *const f32,
                            (p[2] + PREFIX) as *mut f32,
                        )
                    },
                )?;
            } else {
                submit(
                    r,
                    &name,
                    <Conv2dArgs<f32> as clumsy_compute::Entry>::KERNEL,
                    vec![wrap(&x), wrap(&w)],
                    &forward,
                    |p| {
                        ordinary.as_ref().unwrap().bind(
                            (p[0] + PREFIX) as *const f32,
                            (p[1] + PREFIX) as *const f32,
                            (p[2] + PREFIX) as *mut f32,
                        )
                    },
                )?;
            }
            for (input, wanted) in [(true, &dx), (false, &dw)] {
                let entry = if input {
                    <ConvBackwardArgs<f32> as clumsy_compute::Entry<Input>>::KERNEL
                } else {
                    <ConvBackwardArgs<f32> as clumsy_compute::Entry<Weight>>::KERNEL
                };
                submit(
                    r,
                    &format!("{name}/input_gradient={input}"),
                    entry,
                    vec![wrap(&x), wrap(&w), wrap(&g)],
                    wanted,
                    |p| ConvBackwardArgs {
                        source: source(p, 0),
                        weight: source(p, 1),
                        gradient: source(p, 2),
                        output: output(p),
                        len: wanted.len() as u64,
                        batch: 2,
                        input_channels: 4,
                        output_channels: 6,
                        groups: 2,
                        input_size: [shape[2] as u64, shape[3] as u64],
                        output_size: [os[2] as u64, os[3] as u64],
                        kernel_size: kernel.map(|n| n as u64),
                        stride: stride.map(|n| n as u64),
                        dilation: dilation.map(|n| n as u64),
                        padding_before: padding.map(|p| p[0] as u64),
                        source_strides: ss.map(|s| s as u64),
                        weight_strides: ws.map(|s| s as u64),
                        gradient_strides: gs.map(|s| s as u64),
                        transposed: u32::from(transposed),
                        reserved: 0,
                    },
                )?;
            }
        }
    }
    tiled_weight_gradient(r)
}

// Two full channel groups, clipped dilated taps and a short final strip. The
// unit between the large terms is lost before cancellation, even across strips.
fn tiled_weight_gradient<R: Runner>(r: &mut R) -> Result<(), R::Error> {
    let mut x = vec![0f32; 16 * 70];
    let mut g = vec![0f32; 16 * 105];
    let mut dw = vec![0f32; 16 * 8 * 3];
    for c in 0..16 {
        x[c * 70 + 60] = 268_435_456.;
        x[c * 70 + 62] = 1.;
        x[c * 70 + 64] = -268_435_456.;
        x[c * 70 + 66] = (c + 1) as f32;
        for i in 0..35 {
            g[c * 105 + 3 * i] = (c + 1) as f32;
        }
    }
    for co in 0..16 {
        for local in 0..8 {
            let ci = co / 8 * 8 + local;
            // Only the middle and right taps reach the survivor at x=33.
            let survivor = ((ci + 1) * (co + 1)) as f32;
            let start = (co * 8 + local) * 3;
            dw[start..start + 3].copy_from_slice(&[0., survivor, survivor]);
        }
    }
    submit(
        r,
        "conv/ordered_weight_tile",
        <ConvBackwardArgs<f32> as clumsy_compute::Entry<Weight>>::KERNEL,
        vec![wrap(&x), wrap(&vec![f32::NAN; dw.len()]), wrap(&g)],
        &dw,
        |p| ConvBackwardArgs {
            source: source(p, 0),
            weight: source(p, 1),
            gradient: source(p, 2),
            output: output(p),
            len: dw.len() as u64,
            batch: 1,
            input_channels: 16,
            output_channels: 16,
            groups: 2,
            input_size: [1, 35],
            output_size: [1, 35],
            kernel_size: [1, 3],
            stride: [1, 1],
            dilation: [1, 2],
            padding_before: [0, 2],
            source_strides: [1120, 70, 0, 2],
            weight_strides: [24, 3, 0, 1],
            gradient_strides: [1680, 105, 0, 3],
            transposed: 0,
            reserved: 0,
        },
    )
}

pub fn columns<R: Runner>(r: &mut R) -> Result<(), R::Error> {
    let shape = [2, 2, 3, 4];
    let ss = [67, 1, 17, 3];
    let x = values(shape, ss, 19, 0.);
    let config = Patch2dConfig::new([2, 2]);
    let unfold = PreparedColumns::unfold2d(&DynLayout::strided(&shape, &ss).unwrap(), config).unwrap();
    let mut wanted = Vec::new();
    for b in 0..2 {
        for c in 0..2 {
            for ky in 0..2 {
                for kx in 0..2 {
                    for y in 0..2 {
                        for xp in 0..3 {
                            wanted.push(x[physical(ss, [b, c, y + ky, xp + kx])]);
                        }
                    }
                }
            }
        }
    }
    submit(
        r,
        "columns/unfold",
        <ColumnsArgs<f32> as clumsy_compute::Entry<Unfold>>::KERNEL,
        vec![wrap(&x)],
        &wanted,
        |p| unfold.bind((p[0] + PREFIX) as *const f32, (p[1] + PREFIX) as *mut f32),
    )?;
    let cs = [113, 11, 1];
    let layout = DynLayout::strided(&[2, 8, 6], &cs).unwrap();
    let cols = (0..layout.span_elements())
        .map(|i| (i % 7) as f32 - 3.)
        .collect::<Vec<_>>();
    let fold = PreparedColumns::fold2d(&layout, [3, 4], config).unwrap();
    let mut wanted = vec![0.; 48];
    for b in 0..2 {
        for c in 0..2 {
            for ky in 0..2 {
                for kx in 0..2 {
                    for y in 0..2 {
                        for xp in 0..3 {
                            wanted[dense(shape, [b, c, y + ky, xp + kx])] +=
                                cols[b * cs[0] + (c * 4 + ky * 2 + kx) * cs[1] + (y * 3 + xp) * cs[2]];
                        }
                    }
                }
            }
        }
    }
    submit(
        r,
        "columns/fold",
        <ColumnsArgs<f32> as clumsy_compute::Entry<Fold>>::KERNEL,
        vec![wrap(&cols)],
        &wanted,
        |p| fold.bind((p[0] + PREFIX) as *const f32, (p[1] + PREFIX) as *mut f32),
    )
}

pub fn pooling<R: Runner>(r: &mut R) -> Result<(), R::Error> {
    let shape = [2, 2, 3, 4];
    let os = [2, 2, 2, 3];
    let ss = [67, 1, 17, 3];
    let gs = [47, 1, 13, 4];
    let vs = [83, 1, 19, 4];
    let x = values(shape, ss, 19, 8.);
    let g = values(os, gs, 3, 1.);
    let v = values(shape, vs, 11, 5.);
    let prepared = PreparedPool2d::new(
        &DynLayout::strided(&shape, &ss).unwrap(),
        Pool2dConfig {
            kernel: [2, 2],
            stride: [1, 1],
        },
    )
    .unwrap();
    let mut average = Vec::new();
    let mut maximum = Vec::new();
    let mut tangent = Vec::new();
    let mut da = vec![0.; 48];
    let mut dm = vec![0.; 48];
    for b in 0..2 {
        for c in 0..2 {
            for y in 0..2 {
                for xp in 0..3 {
                    let mut sum = 0.;
                    let mut best = x[physical(ss, [b, c, y, xp])];
                    let mut winner = [0, 0];
                    for ky in 0..2 {
                        for kx in 0..2 {
                            let value = x[physical(ss, [b, c, y + ky, xp + kx])];
                            sum += value;
                            if value > best {
                                best = value;
                                winner = [ky, kx];
                            }
                        }
                    }
                    average.push(sum / 4.);
                    maximum.push(best);
                    tangent.push(v[physical(vs, [b, c, y + winner[0], xp + winner[1]])]);
                    let seed = g[physical(gs, [b, c, y, xp])];
                    for ky in 0..2 {
                        for kx in 0..2 {
                            da[dense(shape, [b, c, y + ky, xp + kx])] += seed / 4.;
                        }
                    }
                    dm[dense(shape, [b, c, y + winner[0], xp + winner[1]])] += seed;
                }
            }
        }
    }
    for (name, entry, wanted) in [
        (
            "pool/average",
            <Pool2dArgs<f32> as clumsy_compute::Entry<Average>>::KERNEL,
            &average,
        ),
        (
            "pool/maximum",
            <Pool2dArgs<f32> as clumsy_compute::Entry<Maximum>>::KERNEL,
            &maximum,
        ),
    ] {
        submit(r, name, entry, vec![wrap(&x)], wanted, |p| {
            prepared.bind((p[0] + PREFIX) as *const f32, (p[1] + PREFIX) as *mut f32)
        })?;
    }
    for (name, entry, wanted, gradient, strides) in [
        (
            "pool/average_adjoint",
            <PoolBackwardArgs<f32> as clumsy_compute::Entry<Average>>::KERNEL,
            &da,
            &g,
            gs,
        ),
        (
            "pool/maximum_adjoint",
            <PoolBackwardArgs<f32> as clumsy_compute::Entry<Maximum>>::KERNEL,
            &dm,
            &g,
            gs,
        ),
        (
            "pool/maximum_tangent",
            <PoolBackwardArgs<f32> as clumsy_compute::Entry<Tangent>>::KERNEL,
            &tangent,
            &v,
            vs,
        ),
    ] {
        submit(r, name, entry, vec![wrap(&x), wrap(gradient)], wanted, |p| {
            PoolBackwardArgs {
                source: source(p, 0),
                gradient: source(p, 1),
                output: output(p),
                len: wanted.len() as u64,
                input_size: [3, 4],
                output_size: [2, 3],
                channels: 2,
                kernel: [2, 2],
                stride: [1, 1],
                source_strides: ss.map(|n| n as u64),
                gradient_strides: strides.map(|n| n as u64),
            }
        })?;
    }
    for (name, x, want) in [
        ("pool/last_nan", [f32::NAN, 5., f32::NAN, 5.], 30.),
        ("pool/first_tie", [5.; 4], 10.),
    ] {
        submit(
            r,
            name,
            <PoolBackwardArgs<f32> as clumsy_compute::Entry<Tangent>>::KERNEL,
            vec![wrap(&x), wrap(&[10f32, 20., 30., 40.])],
            &[want],
            |p| PoolBackwardArgs {
                source: source(p, 0),
                gradient: source(p, 1),
                output: output(p),
                len: 1,
                input_size: [2, 2],
                output_size: [1, 1],
                channels: 1,
                kernel: [2, 2],
                stride: [1, 1],
                source_strides: [4, 4, 2, 1],
                gradient_strides: [4, 4, 2, 1],
            },
        )?;
    }
    Ok(())
}

fn coordinate(position: usize, input: usize, out: usize, align: bool) -> (usize, usize, f32) {
    let at = if align {
        if out == 1 {
            0.
        } else {
            position as f64 * (input - 1) as f64 / (out - 1) as f64
        }
    } else {
        (position as f64 + 0.5) * input as f64 / out as f64 - 0.5
    };
    let at = at.max(0.).min((input - 1) as f64);
    let lo = at.floor() as usize;
    (lo, (lo + 1).min(input - 1), (at - lo as f64) as f32)
}
pub fn resizing<R: Runner>(r: &mut R) -> Result<(), R::Error> {
    for (name, input, size, mode) in [
        ("resize/nearest", [2, 3], [5, 7], Resize2dMode::Nearest),
        (
            "resize/bilinear_corners",
            [2, 2],
            [3, 3],
            Resize2dMode::Bilinear { align_corners: true },
        ),
        (
            "resize/bilinear_half",
            [2, 2],
            [4, 4],
            Resize2dMode::Bilinear { align_corners: false },
        ),
        (
            "resize/bilinear_identity",
            [2, 2],
            [2, 2],
            Resize2dMode::Bilinear { align_corners: false },
        ),
    ] {
        let shape = [2, 2, input[0], input[1]];
        let ss = [191, 1, 31, 4];
        let x = values(shape, ss, 17, 0.);
        let prepared = PreparedResize2d::new(&DynLayout::strided(&shape, &ss).unwrap(), size, mode).unwrap();
        let mut wanted = Vec::new();
        for b in 0..2 {
            for c in 0..2 {
                for y in 0..size[0] {
                    for xp in 0..size[1] {
                        let value = match mode {
                            Resize2dMode::Nearest => {
                                x[physical(ss, [b, c, y * input[0] / size[0], xp * input[1] / size[1]])]
                            }
                            Resize2dMode::Bilinear { align_corners } => {
                                let (y0, y1, ty) = coordinate(y, input[0], size[0], align_corners);
                                let (x0, x1, tx) = coordinate(xp, input[1], size[1], align_corners);
                                let top =
                                    (1. - tx) * x[physical(ss, [b, c, y0, x0])] + tx * x[physical(ss, [b, c, y0, x1])];
                                let bottom =
                                    (1. - tx) * x[physical(ss, [b, c, y1, x0])] + tx * x[physical(ss, [b, c, y1, x1])];
                                (1. - ty) * top + ty * bottom
                            }
                        };
                        wanted.push(value);
                    }
                }
            }
        }
        let entry = match mode {
            Resize2dMode::Nearest => <Resize2dArgs<f32> as clumsy_compute::Entry<Nearest>>::KERNEL,
            _ => <Resize2dArgs<f32> as clumsy_compute::Entry<Bilinear>>::KERNEL,
        };
        submit(r, name, entry, vec![wrap(&x)], &wanted, |p| {
            prepared.bind((p[0] + PREFIX) as *const f32, (p[1] + PREFIX) as *mut f32)
        })?;
    }
    for (name, size, bilinear, align) in [
        ("resize/nearest_adjoint", [3, 5], false, false),
        ("resize/bilinear_half_adjoint", [4, 6], true, false),
        ("resize/bilinear_corners_adjoint", [3, 5], true, true),
        ("resize/bilinear_identity_adjoint", [2, 3], true, false),
        ("resize/empty_output_adjoint", [0, 4], true, false),
    ] {
        let gs = [103, 1, 23, 4];
        let g = values([2, 2, size[0], size[1]], gs, 5, 2.);
        let mut wanted = vec![0.; 24];
        for b in 0..2 {
            for c in 0..2 {
                for y in 0..size[0] {
                    for x in 0..size[1] {
                        let value = g[physical(gs, [b, c, y, x])];
                        if !bilinear {
                            wanted[dense([2, 2, 2, 3], [b, c, y * 2 / size[0], x * 3 / size[1]])] += value;
                        } else {
                            let (y0, y1, ty) = coordinate(y, 2, size[0], align);
                            let (x0, x1, tx) = coordinate(x, 3, size[1], align);
                            for (iy, wy) in [(y0, 1. - ty), (y1, ty)] {
                                for (ix, wx) in [(x0, 1. - tx), (x1, tx)] {
                                    wanted[dense([2, 2, 2, 3], [b, c, iy, ix])] += wy * wx * value;
                                }
                            }
                        }
                    }
                }
            }
        }
        let entry = if bilinear {
            <ResizeBackwardArgs<f32> as clumsy_compute::Entry<Bilinear>>::KERNEL
        } else {
            <ResizeBackwardArgs<f32> as clumsy_compute::Entry<Nearest>>::KERNEL
        };
        submit(r, name, entry, vec![wrap(&g)], &wanted, |p| ResizeBackwardArgs {
            gradient: if size.contains(&0) {
                Global::new(core::ptr::null())
            } else {
                source(p, 0)
            },
            output: output(p),
            len: 24,
            input_size: [2, 3],
            output_size: size.map(|n| n as u64),
            channels: 2,
            gradient_strides: gs.map(|n| n as u64),
            align_corners: u32::from(align),
            reserved: 0,
        })?;
    }
    Ok(())
}

pub fn bicubic<R: Runner>(r: &mut R) -> Result<(), R::Error> {
    let ss = [101, 1, 17, 3];
    let x = values([2, 2, 3, 4], ss, 13, 0.);
    let offsets = [0u64, 1, 3, 3, 5];
    let indices = [2u64, 0, 1, 2, 0];
    let coefficients = [1f32, 0.25, 0.75, -0.5, 1.5];
    for axis in [2, 3] {
        let shape = if axis == 2 { [2, 2, 4, 4] } else { [2, 2, 3, 4] };
        let mut wanted = Vec::new();
        for b in 0..shape[0] {
            for c in 0..shape[1] {
                for y in 0..shape[2] {
                    for xp in 0..shape[3] {
                        let row = if axis == 2 { y } else { xp };
                        let mut sum = 0.;
                        for tap in offsets[row] as usize..offsets[row + 1] as usize {
                            let mut at = [b, c, y, xp];
                            at[axis] = indices[tap] as usize;
                            sum += x[physical(ss, at)] * coefficients[tap];
                        }
                        wanted.push(sum);
                    }
                }
            }
        }
        submit(
            r,
            &format!("bicubic/axis={axis}"),
            <BicubicArgs<f32, f32> as clumsy_compute::Entry>::KERNEL,
            vec![wrap(&x), wrap(&offsets), wrap(&indices), wrap(&coefficients)],
            &wanted,
            |p| BicubicArgs {
                source: source(p, 0),
                output: output(p),
                offsets: source(p, 1),
                indices: source(p, 2),
                coefficients: source(p, 3),
                len: wanted.len() as u64,
                dims: shape.map(|n| n as u64),
                source_strides: ss.map(|n| n as u64),
                axis: axis as u32,
                precision: 0,
            },
        )?;
    }
    Ok(())
}
