//! Fixed-header E4M3FN page append. One subgroup owns a page/operand, fitting the
//! incoming range once and requantizing the valid prefix only when its scale grows.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    PlanResult,
};
use clumsy_compute::memory::{
    Global,
    ReadWrite,
};
#[cfg(not(clumsy_spirv))]
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    memory::Memory,
    row,
};

/// Fit an E4M3 scale. An empty range needs no page growth, but needs a unit
/// scale when the result is used as a divisor.
#[cfg(not(clumsy_spirv))]
#[inline(always)]
pub(super) fn scale_from_peak(peak: f32, zero_scale: f32) -> f32 {
    if peak == 0. {
        zero_scale
    } else {
        (peak / 448.).max(f32::from_bits(1))
    }
}

/// Readable projections. Encoded pointers address payloads, not their headers;
/// scale is null for dense BF16/F32, or points to the fixed decode multiplier.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Input {
    pub data: Global<u8>,
    pub scale: Global<f32>,
    pub strides: [u64; 3],
    pub kind: u32,
}
#[cfg(not(clumsy_spirv))]
impl Input {
    #[inline(always)]
    unsafe fn raw(self, token: usize, head: usize, col: usize) -> Global<u8> {
        let index = token * self.strides[0] as usize + head * self.strides[1] as usize + col * self.strides[2] as usize;
        self.data.offset_elements(
            index
                * match self.kind {
                    0 => 2,
                    1 => 4,
                    _ => 1,
                },
        )
    }
    #[inline(always)]
    unsafe fn decode_scale(self) -> f32 {
        if self.scale.as_ptr().is_null() {
            1.
        } else {
            unsafe { self.scale.load::<f32>() }
        }
    }
    #[inline(always)]
    unsafe fn value(self, token: usize, head: usize, col: usize) -> f32 {
        let data = unsafe { self.raw(token, head, col) };
        unsafe {
            match self.kind {
                0 => data.cast::<BF16>().load::<BF16>().to_f32(),
                1 => data.cast::<f32>().load::<f32>(),
                2 => data.cast::<F8E4M3FN>().load::<F8E4M3FN>().to_f32(),
                _ => data.cast::<F8E5M2>().load::<F8E5M2>().to_f32(),
            }
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct AppendArgs {
    pub input: [Input; 2],
    pub cache: [Global<u8, ReadWrite>; 2],
    pub slots: Global<u32>,
    pub page_bytes: u64,
    pub tokens: u32,
    pub block_size: u32,
    pub heads: u32,
    pub dim: u32,
}
#[clumsy_compute::kernel(plan)]
fn plan(args: &AppendArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    row::plan(2 * u64::from(args.tokens), context)
}
#[clumsy_compute::kernel(launch=plan, shader_exclude="FP8 page append requires a trap on nonfinite input")]
/// # Safety
/// Each touched page has one contiguous run of incoming rows, in increasing slot
/// order. All touched pages are private provisional versions. Existing rows before
/// the run contain valid E4M3FN payloads and a finite positive decode scale. Inputs
/// are finite and all declared regions/strides are in range. Complete subgroups launch.
pub unsafe fn clumsy_fp8_kv_append(args: AppendArgs) {
    let width = args.heads as usize * args.dim as usize;
    let size = args.block_size as usize;
    unsafe {
        row::each_row(2 * args.tokens as usize, size * width, || {
            |index, row| {
                let part = index / args.tokens as usize;
                let token = index % args.tokens as usize;
                let slot = args.slots.get(token) as usize;
                let page = slot / size;
                let first = slot % size;
                if token > 0 && args.slots.get(token - 1) as usize / size == page {
                    return;
                }
                let mut count = 1;
                while token + count < args.tokens as usize
                    && count < size - first
                    && args.slots.get(token + count) as usize == slot + count
                {
                    count += 1;
                }
                // Both walks index the old prefix and incoming run from zero;
                // columns beyond their larger extent have no work in either.
                let row = row.prefix(first.max(count) * width);
                let source = args.input[part];
                let source_scale = source.decode_scale();
                let header = args.cache[part].offset_elements(page * args.page_bytes as usize);
                let payload = header.offset_elements(16);
                let old = if first == 0 {
                    1.
                } else {
                    header.cast::<f32>().load::<f32>()
                };
                let peaks = row.fold(
                    row::Value::splat(()),
                    (0f32, 0f32),
                    #[inline(always)]
                    |(previous, incoming), i, _| {
                        let previous = if i < first * width {
                            previous.max(payload.cast::<F8E4M3FN>().get(i).to_f32().abs())
                        } else {
                            previous
                        };
                        let incoming = if i < count * width {
                            let col = i % width;
                            let value =
                                source.value(token + i / width, col / args.dim as usize, col % args.dim as usize)
                                    * source_scale;
                            assert!(value.is_finite(), "nonfinite FP8 KV input");
                            incoming.max(value.abs())
                        } else {
                            incoming
                        };
                        (previous, incoming)
                    },
                );
                let previous = row.combine(
                    peaks.map(
                        #[inline(always)]
                        |p| p.0,
                    ),
                    #[inline(always)]
                    |a, b| a.max(b),
                );
                let incoming = row.combine(
                    peaks.map(
                        #[inline(always)]
                        |p| p.1,
                    ),
                    #[inline(always)]
                    |a, b| a.max(b),
                );
                let scales = previous.zip(
                    incoming,
                    #[inline(always)]
                    |previous, incoming| {
                        let required = scale_from_peak(incoming, 0.);
                        // Reserve initial range headroom for single-row initialization, before
                        // a page's range is known. Multi-row prefill and later growth fit tightly.
                        let scale = if previous > 0. {
                            old.max(required)
                        } else if required == 0. {
                            1.
                        } else if count == 1 && first + count < size {
                            required * 3.
                        } else {
                            required
                        };
                        (scale, old / scale, source_scale / scale)
                    },
                );
                row.for_each(
                    scales,
                    #[inline(always)]
                    |i, (scale, ratio, input_ratio)| {
                        if i < first * width && scale != old {
                            let target = payload.cast::<F8E4M3FN>();
                            let value = target.get(i).to_f32();
                            if value != 0. {
                                target.set(i, F8E4M3FN::from_f32(value * ratio));
                            }
                        }
                        if i < count * width {
                            let col = i % width;
                            let token = token + i / width;
                            let head = col / args.dim as usize;
                            let channel = col % args.dim as usize;
                            let bits = if source.kind == 2 && source_scale == scale {
                                source.raw(token, head, channel).load::<u8>()
                            } else {
                                let value = source.value(token, head, channel);
                                let normalized = if source.kind < 2 {
                                    value / scale
                                } else if value == 0. {
                                    value
                                } else {
                                    value * input_ratio
                                };
                                F8E4M3FN::from_f32(normalized).to_bits()
                            };
                            payload.set(first * width + i, bits);
                        }
                    },
                );
                scales.for_each(
                    #[inline(always)]
                    |lane, (scale, _, _)| {
                        if lane == 0 {
                            header.cast::<f32>().store(scale);
                            header.offset_elements(4).cast::<u32>().store([0u32; 3]);
                        }
                    },
                );
            }
        });
    }
}
