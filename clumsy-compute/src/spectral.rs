//! Bounded real-input Fourier transforms with the same Stockham stages on
//! CPU, CUDA and HIP. Complex values are adjacent real/imaginary F32 elements.
//! The caller owns framing, twiddle constants, checked geometry and scratch.
use crate::{
    execution,
    memory::{
        Memory,
        ReadWrite,
    },
    workgroup::{
        self,
        Workgroup,
    },
};

pub const MAX_FFT_LEN: usize = 1024;
pub const MAX_STAGES: usize = 10;
pub const WORKGROUP_SIZE: usize = 128;

/// Factor a bounded transform into radix-four, radix-five and radix-two stages.
/// Unsupported prime factors have no direct-DFT fallback.
pub fn factors(n: usize) -> Option<([u32; MAX_STAGES], usize)> {
    if !(2..=MAX_FFT_LEN).contains(&n) {
        return None;
    }
    let mut remaining = n;
    let mut result = [0; MAX_STAGES];
    let mut count = 0;
    for radix in [4, 5, 2] {
        while remaining.is_multiple_of(radix) {
            if count == MAX_STAGES {
                return None;
            }
            result[count] = radix as u32;
            count += 1;
            remaining /= radix;
        }
    }
    (remaining == 1).then_some((result, count))
}

#[inline(always)]
fn add(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline(always)]
fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// Forward radix DFT after each input's stage rotation. These identities apply
/// to complex intermediates; the upper outputs are not conjugate shortcuts.
#[inline(always)]
fn butterfly<const RADIX: u32>(x: [[f32; 2]; 5]) -> [[f32; 2]; 5] {
    let mut y = [[0.0; 2]; 5];
    if RADIX == 2 {
        y[0] = add(x[0], x[1]);
        y[1] = sub(x[0], x[1]);
    } else if RADIX == 4 {
        let a = add(x[0], x[2]);
        let b = sub(x[0], x[2]);
        let c = add(x[1], x[3]);
        let d = sub(x[1], x[3]);
        y[0] = add(a, c);
        y[1] = [b[0] + d[1], b[1] - d[0]];
        y[2] = sub(a, c);
        y[3] = [b[0] - d[1], b[1] + d[0]];
    } else {
        // Rounded F32 cos/sin of 2*pi/5 and 4*pi/5.
        const C1: f32 = 0.309_017;
        const C2: f32 = -0.809_017;
        const S1: f32 = 0.951_056_54;
        const S2: f32 = 0.587_785_24;
        let a = add(x[1], x[4]);
        let b = sub(x[1], x[4]);
        let c = add(x[2], x[3]);
        let d = sub(x[2], x[3]);
        let u = [(x[0][0] + C1 * a[0]) + C2 * c[0], (x[0][1] + C1 * a[1]) + C2 * c[1]];
        let v = [(x[0][0] + C2 * a[0]) + C1 * c[0], (x[0][1] + C2 * a[1]) + C1 * c[1]];
        let p = [S1 * b[0] + S2 * d[0], S1 * b[1] + S2 * d[1]];
        let q = [S2 * b[0] - S1 * d[0], S2 * b[1] - S1 * d[1]];
        y[0] = add(add(x[0], a), c);
        y[1] = [u[0] + p[1], u[1] - p[0]];
        y[2] = [v[0] + q[1], v[1] - q[0]];
        y[3] = [v[0] - q[1], v[1] + q[0]];
        y[4] = [u[0] - p[1], u[1] + p[0]];
    }
    y
}

#[inline(always)]
unsafe fn stage<const RADIX: u32>(
    workers: &mut Workgroup<(), WORKGROUP_SIZE>,
    scratch: impl Memory<f32, Access = ReadWrite>,
    twiddles: impl Memory<f32>,
    n_fft: u32,
    width: u32,
    offsets: (u32, u32),
    outputs: u32,
) {
    // Every validated stage consumes a prefix of the FFT's radix product.
    // Its positive length cannot exceed the bounded transform length.
    unsafe { core::hint::assert_unchecked(width > 0 && width <= MAX_FFT_LEN as u32 / RADIX) };
    let length = width * RADIX;
    let input_stride = n_fft / RADIX;
    let twiddle_stride = n_fft / length;
    workers.phase::<WORKGROUP_SIZE>(
        #[inline(always)]
        |work_item, _| {
            let mut at = work_item.index;
            while at < input_stride {
                let inner = at % width;
                let first = (at / width) * length + inner;
                let mut inputs = [[0.0_f32; 2]; 5];
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for p in 0..RADIX {
                    let input = offsets.0 + 2 * (at + p * input_stride);
                    let a = scratch.get(input as usize);
                    let b = scratch.get((input + 1) as usize);
                    // p < RADIX and inner < width bound the complex twiddle index
                    // by n_fft; the scalar offset is below 2*n_fft.
                    // Identity rotations need neither table loads nor products.
                    inputs[p as usize] = if p == 0 || inner == 0 {
                        [a, b]
                    } else {
                        let twiddle = 2 * p * inner * twiddle_stride;
                        let c = twiddles.get(twiddle as usize);
                        let d = twiddles.get((twiddle + 1) as usize);
                        [a * c - b * d, a * d + b * c]
                    };
                }
                let values = butterfly::<RADIX>(inputs);
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for q in 0..RADIX {
                    let output = first + q * width;
                    if output < outputs {
                        scratch.set((offsets.1 + 2 * output) as usize, values[q as usize][0]);
                        scratch.set((offsets.1 + 2 * output + 1) as usize, values[q as usize][1]);
                    }
                }
                at += WORKGROUP_SIZE as u32;
            }
        },
    );
}

/// Host-validated framing. Strides count F32 elements and source origins have
/// already been applied. Output is dense `[batch, frequency, frame, complex]`.
#[derive(Clone, Copy)]
pub struct Geometry {
    pub n_fft: usize,
    pub radices: [u32; MAX_STAGES],
    pub stages: usize,
    pub batches: usize,
    pub samples: usize,
    pub frames: usize,
    pub hop: usize,
    pub padding: usize,
    pub reflect: bool,
    pub windowed: bool,
    pub source_strides: [usize; 2],
    pub window_stride: usize,
}

/// # Safety
/// `geometry.radices[..geometry.stages]` is an in-bounds prefix of factors,
/// each 2, 4 or 5, whose product is `n_fft` in 2..=MAX_FFT_LEN. All products,
/// frame coordinates, strides and offsets fit usize and retained allocations.
/// Source covers `[batches,samples]`; window covers `n_fft` strided values when
/// windowed; twiddles holds `n_fft` pairs `(cos(-2*pi*k/N),sin(-2*pi*k/N))`.
/// Output exclusively covers `batches*(n_fft/2+1)*frames*2` F32 values.
/// Scratch exclusively covers `4*n_fft` F32 values and aliases no operand.
/// Reflection requires positive samples and padding < samples; frame geometry
/// permits at most one reflection on either side. Native launches have exactly
/// WORKGROUP_SIZE convergent work items, unit Y/Z axes, and correctly sized shared scratch.
#[inline(always)]
pub unsafe fn transform(
    source: impl Memory<f32>,
    window: impl Memory<f32>,
    twiddles: impl Memory<f32>,
    output: impl Memory<f32, Access = ReadWrite>,
    scratch: impl Memory<f32, Access = ReadWrite>,
    geometry: Geometry,
) {
    let g = geometry;
    let work = g.batches * g.frames;
    let bins = g.n_fft / 2 + 1;
    let mut row = execution::workgroup_id_x() as usize;
    let row_stride = execution::num_workgroups_x() as usize;
    let mut workers = Workgroup::<(), WORKGROUP_SIZE>::new(());
    while row < work {
        // The unsafe geometry contract bounds the active radix sequence.
        unsafe { core::hint::assert_unchecked(g.stages <= MAX_STAGES) };
        // A nonempty product cannot have a zero factor. Empty frame sets
        // skip the loop and do not impose a nonzero-frames precondition.
        unsafe { core::hint::assert_unchecked(g.frames != 0) };
        let batch = row / g.frames;
        let frame = row % g.frames;
        workers.phase::<WORKGROUP_SIZE>(
            #[inline(always)]
            |work_item, _| {
                let mut at = work_item.index as usize;
                while at < g.n_fft {
                    let coordinate = frame * g.hop + at;
                    let index = if coordinate < g.padding {
                        if g.reflect { Some(g.padding - coordinate) } else { None }
                    } else {
                        let index = coordinate - g.padding;
                        if index < g.samples {
                            Some(index)
                        } else if g.reflect {
                            Some(g.samples - 2 - (index - g.samples))
                        } else {
                            None
                        }
                    };
                    let value = index.map_or(0.0, |index| {
                        source.get(batch * g.source_strides[0] + index * g.source_strides[1])
                    });
                    let value = if g.windowed {
                        value * window.get(at * g.window_stride)
                    } else {
                        value
                    };
                    scratch.set(2 * at, value);
                    scratch.set(2 * at + 1, 0.0);
                    at += WORKGROUP_SIZE;
                }
            },
        );
        workgroup::shared_barrier();

        // FFT-local coordinates and both scratch halves are bounded by 4*1024.
        // Framing and global storage offsets retain their full usize width.
        let n_fft = g.n_fft as u32;
        let mut width = 1_u32;
        let mut input_offset = 0_u32;
        let mut output_offset = 2 * n_fft;
        for stage in 0..g.stages {
            let radix = g.radices[stage];
            let length = width * radix;
            // Only the final stage can discard the unpublished frequencies;
            // every earlier stage supplies inputs to the retained half.
            let outputs = if stage + 1 == g.stages { bins as u32 } else { n_fft };
            let offsets = (input_offset, output_offset);
            match radix {
                2 => self::stage::<2>(&mut workers, scratch, twiddles, n_fft, width, offsets, outputs),
                4 => self::stage::<4>(&mut workers, scratch, twiddles, n_fft, width, offsets, outputs),
                5 => self::stage::<5>(&mut workers, scratch, twiddles, n_fft, width, offsets, outputs),
                // The validated geometry contains only the supported radices.
                _ => unsafe { core::hint::unreachable_unchecked() },
            }
            workgroup::shared_barrier();
            core::mem::swap(&mut input_offset, &mut output_offset);
            width = length;
        }
        workers.phase::<WORKGROUP_SIZE>(
            #[inline(always)]
            |work_item, _| {
                // Adjacent workers publish both components of one bin together.
                let mut at = work_item.index as usize;
                while at < 2 * bins {
                    let frequency = at / 2;
                    let component = at % 2;
                    let destination = 2 * ((batch * bins + frequency) * g.frames + frame) + component;
                    let value = if component == 1
                        && (frequency == 0 || (g.n_fft.is_multiple_of(2) && frequency == g.n_fft / 2))
                    {
                        0.0
                    } else {
                        scratch.get(input_offset as usize + at)
                    };
                    output.set(destination, value);
                    at += WORKGROUP_SIZE;
                }
            },
        );
        // A grid-stride workgroup may reuse its scratch for another frame.
        workgroup::shared_barrier();
        row += row_stride;
    }
}

/// # Safety
/// Source is a readable strided `[batch,frequency,frame,2]` view, with its origin
/// already applied. Output covers `batches*bins*frames` exclusive F32 values and
/// aliases no source. Counts and addressed offsets fit usize and allocations.
/// Native launch Y/Z axes are one. `squared` selects power after the rounded
/// magnitude; false publishes the magnitude itself.
#[inline(always)]
pub unsafe fn power(
    source: impl Memory<f32>,
    output: impl Memory<f32, Access = ReadWrite>,
    batches: usize,
    bins: usize,
    frames: usize,
    strides: [usize; 4],
    squared: bool,
) {
    // A zero extent makes the whole view empty even when earlier extents
    // would overflow if multiplied before reaching that zero.
    if batches == 0 || bins == 0 || frames == 0 {
        return;
    }
    let count = batches * bins * frames;
    let mut at = execution::global_id_x();
    let step = execution::global_size_x();
    while at < count {
        let frame = at % frames;
        let row = at / frames;
        let frequency = row % bins;
        let batch = row / bins;
        let index = batch * strides[0] + frequency * strides[1] + frame * strides[2];
        // Match complex abs followed by square, including its intermediate
        // F32 rounding; a direct sum of squares has a different contract.
        let magnitude = crate::math::hypot_f32(source.get(index), source.get(index + strides[3]));
        output.set(at, if squared { magnitude * magnitude } else { magnitude });
        at += step;
    }
}
