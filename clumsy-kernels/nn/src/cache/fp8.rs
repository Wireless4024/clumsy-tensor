//! Fixed-header E4M3FN page append. Compute independent token peaks before
//! publishing rows in parallel. A single token needs no intermediate storage.
use super::*;
use clumsy_compute::{
    F8E4M3FN,
    F8E5M2,
};

/// Fit an E4M3 scale. An empty range needs no page growth, but needs a unit
/// scale when the result is used as a divisor.
#[inline(always)]
pub(crate) fn scale_from_peak(peak: f32, zero_scale: f32) -> f32 {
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
    /// 0 BF16, 1 F32, 2 E4M3FN, 3 E5M2. Strides count source elements.
    pub kind: u32,
}
impl Input {
    // Natural BF16 rows can move a whole 16-byte packet per lane. Other views
    // keep their independent head and channel strides, including partial rows.
    #[inline(always)]
    fn packets(self, token: usize, dim: usize, width: usize) -> Option<Global<BF16>> {
        if self.kind != 0 || self.strides[2] != 1 || self.strides[1] != dim as u64 || !width.is_multiple_of(8) {
            return None;
        }
        let p = self
            .data
            .cast::<BF16>()
            .offset_elements(token * self.strides[0] as usize);
        (p.as_ptr() as usize).is_multiple_of(16).then_some(p)
    }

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
    /// Private scratch, four F32 values per token. May be null for one token.
    pub peaks: Global<f32, ReadWrite>,
    pub slots: Global<u32>,
    pub page_bytes: u64,
    pub tokens: u32,
    pub block_size: u32,
    pub heads: u32,
    pub dim: u32,
}
#[clumsy_compute::kernel(plan)]
fn admit(a: &AppendArgs) -> Result<u64, LaunchError> {
    elements(a.tokens, a.heads, a.dim)?;
    let payload = elements(a.block_size, a.heads, a.dim)?;
    if a.block_size == 0
        || a.dim > 512
        || (a.tokens > 1 && a.peaks.as_ptr().is_null())
        || a.page_bytes < payload + 16
        || !a.page_bytes.is_multiple_of(4)
        || a.input
            .iter()
            .any(|x| x.kind > 3 || x.scale.as_ptr().is_null() != (x.kind < 2))
    {
        return Err(LaunchError::InvalidWork("invalid FP8 cache or projection"));
    }
    Ok(2 * u64::from(a.tokens))
}
#[clumsy_compute::kernel(plan)]
fn plan(a: &AppendArgs, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    row::plan(admit(a)?, ctx)
}
impl AppendArgs {
    /// Submit these entries in order with the same packet and private workspace.
    #[cfg(clumsy_host)]
    pub fn entries(&self) -> impl Iterator<Item = clumsy_compute::TypedKernel<Self>> {
        Self::entries_for(self.tokens)
    }
    #[cfg(clumsy_host)]
    pub fn entries_for(tokens: u32) -> impl Iterator<Item = clumsy_compute::TypedKernel<Self>> {
        (tokens > 1)
            .then_some(clumsy_cache_fp8_fit::TYPED)
            .into_iter()
            .chain(core::iter::once(clumsy_cache_fp8::TYPED))
    }

    #[inline(always)]
    unsafe fn fit(self, part: usize, token: usize, row: row::Row) -> Value<(f32, f32)> {
        let width = self.heads as usize * self.dim as usize;
        let source = self.input[part];
        let scale = unsafe { source.decode_scale() };
        let dim = self.dim as usize;
        unsafe {
            let peak = if let Some(p) = source.packets(token, dim, width) {
                row.prefix(width / 8).reduce(
                    Value::splat(()),
                    0f32,
                    |i, _| {
                        let x = p.offset_elements(i * 8).load_aligned::<[BF16; 8]>();
                        let mut peak = 0f32;
                        for value in x {
                            let v = value.to_f32();
                            assert!(v.is_finite(), "nonfinite FP8 KV input");
                            peak = peak.max(v.abs());
                        }
                        peak
                    },
                    f32::max,
                )
            } else {
                row.prefix(width).reduce(
                    Value::splat(()),
                    0f32,
                    |i, _| {
                        let x = source.value(token, i / dim, i % dim) * scale;
                        assert!(x.is_finite(), "nonfinite FP8 KV input");
                        x.abs()
                    },
                    f32::max,
                )
            };
            let slot = self.slots.get(token) as usize;
            let size = self.block_size as usize;
            let first = slot % size;
            let mut old = Value::splat(0f32);
            if first != 0 && (token == 0 || self.slots.get(token - 1) as usize != slot - 1) {
                let header = self.cache[part].offset_elements(slot / size * self.page_bytes as usize);
                let previous = header.cast::<f32>().load::<f32>();
                // An all-zero prefix does not constrain the new scale. No need to
                // decode the entire prefix to establish that it contains a nonzero.
                let found = Value::from_fn(|lane| {
                    let mut i = lane as usize;
                    while i < first * width {
                        if header.get(16 + i) & 0x7f != 0 {
                            return previous;
                        }
                        i += clumsy_compute::subgroup::DEFAULT_LANES;
                    }
                    0.
                });
                old = row.combine(found, f32::max);
            }
            peak.zip(old, |peak, old| (peak, old))
        }
    }
}

#[clumsy_compute::kernel(launch=plan, admit=admit)]
/// # Safety
/// As for [`clumsy_cache_fp8`]. Run before publication for multi-token appends.
pub unsafe fn clumsy_cache_fp8_fit(a: AppendArgs) {
    if a.tokens <= 1 {
        return;
    }
    let tokens = a.tokens as usize;
    let width = a.heads as usize * a.dim as usize;
    unsafe {
        row::each_row(2 * tokens, width, || {
            |index, row| {
                a.fit(index / tokens, index % tokens, row)
                    .for_each(|lane, (peak, old)| {
                        if lane == 0 {
                            a.peaks.set(2 * index, peak);
                            a.peaks.set(2 * index + 1, old);
                        }
                    });
            }
        });
    }
}

#[clumsy_compute::kernel(launch=plan, admit=admit)]
/// # Safety
/// Each touched page has one contiguous run of incoming rows, in increasing slot
/// order. All touched pages are private provisional versions. Existing rows before
/// the run contain valid E4M3FN payloads and a finite positive decode scale. Inputs
/// and scales are finite. All addresses fit usize, headers are F32 aligned, inputs,
/// workspace and writable regions are disjoint. Complete subgroups launch. Use
/// [`AppendArgs::entries`] to publish only after all token peaks are available.
pub unsafe fn clumsy_cache_fp8(a: AppendArgs) {
    let tokens = a.tokens as usize;
    let dim = a.dim as usize;
    let width = a.heads as usize * dim;
    let size = a.block_size as usize;
    unsafe {
        row::each_row(2 * tokens, size * width, || {
            |index, row| {
                let part = index / tokens;
                let token = index % tokens;
                let slot = a.slots.get(token) as usize;
                let page = slot / size;
                let at = slot % size;
                let first = at == 0 || token == 0 || a.slots.get(token - 1) as usize != slot - 1;
                let singleton =
                    first && at + 1 < size && (token + 1 == tokens || a.slots.get(token + 1) as usize != slot + 1);
                let header = a.cache[part].offset_elements(page * a.page_bytes as usize);
                let payload = header.offset_elements(16);
                let source = a.input[part];
                let source_scale = source.decode_scale();
                let peaks = if tokens == 1 {
                    a.fit(part, token, row)
                } else {
                    // Runs can start inside a page. Bound the search by both ends of
                    // this page, then exclude adjacent runs by physical slot.
                    let start = token.saturating_sub(at);
                    let end = tokens.min(token + size - at);
                    let partial = row
                        .prefix(end - start)
                        .fold(Value::splat(()), (0f32, 0f32), |(peak, old), i, _| {
                            let j = start + i;
                            if (a.slots.get(j) as usize).wrapping_sub(slot - at) < size {
                                let p = 2 * (part * tokens + j);
                                (peak.max(a.peaks.get(p)), old.max(a.peaks.get(p + 1)))
                            } else {
                                (peak, old)
                            }
                        });
                    let peak = row.combine(partial.map(|v| v.0), f32::max);
                    let old = row.combine(partial.map(|v| v.1), f32::max);
                    peak.zip(old, |peak, old| (peak, old))
                };
                let scales = peaks.map(|(peak, old)| {
                    let required = scale_from_peak(peak, 0.);
                    // Reserve headroom only when initializing with a single row.
                    let scale = if old > 0. {
                        old.max(required)
                    } else if required == 0. {
                        1.
                    } else if singleton {
                        required * 3.
                    } else {
                        required
                    };
                    (scale, old, source_scale / scale)
                });
                if first {
                    scales.for_each(|lane, (scale, old, _)| {
                        if old > 0. && scale != old {
                            let target = payload.cast::<F8E4M3FN>();
                            let ratio = old / scale;
                            let mut i = lane as usize;
                            while i < at * width {
                                let value = target.get(i).to_f32();
                                if value != 0. {
                                    target.set(i, F8E4M3FN::from_f32_saturating(value * ratio));
                                }
                                i += clumsy_compute::subgroup::DEFAULT_LANES;
                            }
                        }
                        if lane == 0 {
                            header.cast::<f32>().store(scale);
                            header.offset_elements(4).cast::<u32>().store([0u32; 3]);
                        }
                    });
                }
                if let Some(p) = source.packets(token, dim, width) {
                    row.prefix(width / 8).for_each(scales, |i, (scale, _, _)| {
                        let x = p.offset_elements(i * 8).load_aligned::<[BF16; 8]>();
                        let bits = x.map(|v| F8E4M3FN::from_f32_saturating(v.to_f32() / scale).to_bits());
                        let out = payload.offset_elements(at * width + i * 8);
                        out.store_aligned([bits[0], bits[1], bits[2], bits[3]]);
                        out.offset_elements(4)
                            .store_aligned([bits[4], bits[5], bits[6], bits[7]]);
                    });
                    return;
                }
                row.prefix(width).for_each(scales, |i, (scale, _, input_ratio)| {
                    let head = i / dim;
                    let channel = i % dim;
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
                        // A subnormal fitted scale can round down enough to overshoot 448.
                        F8E4M3FN::from_f32_saturating(normalized).to_bits()
                    };
                    payload.set(at * width + i, bits);
                });
            }
        });
    }
}
