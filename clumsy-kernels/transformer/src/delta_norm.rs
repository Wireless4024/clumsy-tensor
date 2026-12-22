//! DeltaNet query/key normalization and gated output RMS normalization.
use clumsy_compute::{
    BF16,
    math::STRICT_MATH,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
    ops::{
        Policy,
        Rsqrt,
        Silu,
        UnaryOp,
    },
    row,
    subgroup::SubgroupValue,
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct DeltaNormArgs {
    pub input: Global<BF16>,
    pub output: Global<f32, ReadWrite>,
    pub tokens: u32,
    pub heads: u32,
}

#[clumsy_compute::kernel(plan)]
fn admit(args: &DeltaNormArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    // One logical subgroup per token/head pair on the shader path.
    (u64::from(args.tokens) * u64::from(args.heads))
        .checked_mul(32)
        .ok_or(clumsy_compute::launch::LaunchError::ArithmeticOverflow)
}

#[clumsy_compute::kernel(plan)]
fn plan(
    args: &DeltaNormArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    row::plan(admit(args)? / 32, context)
}

// The aligned F32 column sum and 128-wide RMSNorm both reduce four
// consecutive squares per lane, then combine lanes at descending distances.
#[inline(always)]
unsafe fn row_squares(input: Global<BF16>, src: usize) -> (SubgroupValue<[f32; 4]>, SubgroupValue<f32>) {
    let values = SubgroupValue::<[f32; 4]>::from_fn(|lane| {
        let offset = src + (lane as usize % 32) * 4;
        core::array::from_fn(|i| input.get(offset + i).to_f32())
    });
    let mask = SubgroupValue::splat(SubgroupValue::<f32>::FULL_MASK);
    let mut sum = values.map(|[w, x, y, z]| ((w * w + x * x) + y * y) + z * z);
    for d in [16, 8, 4, 2, 1] {
        sum = sum + sum.shuffle_down::<32>(mask, SubgroupValue::splat(d));
    }
    (values, sum.shuffle::<32>(mask, SubgroupValue::splat(0)))
}

/// Normalize a query or key row and transpose to head-major order.
/// # Safety
/// Input and disjoint output hold `tokens * heads * 128` contiguous elements,
/// in token-major and head-major order respectively. Their sizes fit `usize`.
#[clumsy_compute::kernel(launch=plan, admit=admit, shader_workgroup=[32,1,1])]
pub unsafe fn clumsy_delta_norm128_bf16_f32(a: DeltaNormArgs) {
    let n = a.tokens as usize;
    if n == 0 {
        return;
    }
    let h = a.heads as usize;
    row::each_row(n * h, 128, || {
        |out, _| {
            let src = (out % n * h + out / n) * 128;
            let (vals, sum) = row_squares(a.input, src);
            let inv = sum.map(|s| Rsqrt::default().scalar(s + 1e-6f32));
            vals.zip(inv, |v, inv| v.map(|x| x * inv)).for_each(|lane, v| {
                if lane < 32 {
                    for (i, x) in v.into_iter().enumerate() {
                        a.output.set(out * 128 + lane as usize * 4 + i, x);
                    }
                }
            });
        }
    });
}

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct DeltaGatedNormArgs {
    pub input: Global<BF16>,
    pub weight: Global<f32>,
    pub gate: Global<BF16>,
    pub output: Global<BF16, ReadWrite>,
    pub rows: u32,
    pub epsilon: f32,
    pub silu: Silu,
}

#[clumsy_compute::kernel(plan)]
fn gated_admit(args: &DeltaGatedNormArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(u64::from(args.rows) * 32)
}

#[clumsy_compute::kernel(plan)]
fn gated_plan(
    args: &DeltaGatedNormArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    row::plan(gated_admit(args)? / 32, context)
}

/// Apply the output head's RMS normalization, affine scale and SiLU gate.
/// # Safety
/// Input and gate cover `rows * 128` initialized BF16 values, weight covers
/// 128 initialized F32 values, and output covers `rows * 128` disjoint,
/// exclusively writable BF16 values. Extents fit `usize`. Launch complete
/// subgroups along X as required by `row::each_row`.
#[clumsy_compute::kernel(launch=gated_plan, admit=gated_admit, shader_workgroup=[32,1,1])]
pub unsafe fn clumsy_delta_gated_norm128_bf16(a: DeltaGatedNormArgs) {
    row::each_row(a.rows as usize, 128, || {
        let weights = SubgroupValue::<[BF16; 4]>::from_fn(|lane| {
            let col = (lane as usize % 32) * 4;
            core::array::from_fn(|i| BF16::from_f32(a.weight.get(col + i)))
        });
        move |row, _| {
            let base = row * 128;
            let (values, sum) = row_squares(a.input, base);
            let normalized = values.zip(sum, |v, s| {
                let inv = Rsqrt(Policy::Full).scalar(s / 128.0 + a.epsilon);
                v.map(|x| BF16::from_f32(x * inv))
            });
            // The affine product rounds to BF16 before the F32 gate multiply.
            normalized
                .zip(weights, |v, w| core::array::from_fn::<_, 4, _>(|i| w[i] * v[i]))
                .for_each(|lane, scaled| {
                    if lane < 32 {
                        for (i, x) in scaled.into_iter().enumerate() {
                            let index = base + lane as usize * 4 + i;
                            let gate = a.silu.scalar(a.gate.get(index).to_f32());
                            a.output.set(index, BF16::from_f32(x.to_f32() * gate));
                        }
                    }
                });
        }
    });
}

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct DeltaNormBackwardArgs {
    pub input: Global<BF16>,
    pub gradient: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub tokens: u32,
    pub heads: u32,
}

#[clumsy_compute::kernel(plan)]
fn backward_plan(
    args: &DeltaNormBackwardArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    row::plan(u64::from(args.tokens) * u64::from(args.heads), context)
}

/// First-order F32 adjoint, recomputing the forward statistics from the saved BF16 input.
/// Both sums use the aligned eager column tree; the gradient dot also retains its positive-zero slot
/// initialization. Default arithmetic rounds the half-scaled inverse, its product with the row dot,
/// and the division before doubling the square contribution. Strict math instead retains the owning
/// recipes' literal order. Ordinary F32 operations preserve the separate eager scalar-kernel stages;
/// algebraic helper fusion would cancel the half and double across division.
/// # Safety
/// All buffers cover `tokens * heads * 128` initialized readable or exclusively writable elements.
/// Input and output are token-major, gradient is head-major; output is disjoint from both inputs.
/// Extents fit usize. Launch with complete native subgroups as selected by the row planner.
#[clumsy_compute::kernel(launch=backward_plan, shader_workgroup=[32,1,1])]
pub unsafe fn clumsy_delta_norm128_bf16_f32_backward(a: DeltaNormBackwardArgs) {
    let n = a.tokens as usize;
    if n == 0 {
        return;
    }
    let h = a.heads as usize;
    row::each_row(n * h, 128, || {
        |out, _| {
            let src = (out % n * h + out / n) * 128;
            let values = SubgroupValue::<[f32; 4]>::from_fn(|lane| {
                let offset = src + (lane as usize % 32) * 4;
                core::array::from_fn::<_, 4, _>(|i| a.input.get(offset + i).to_f32())
            });
            let gradients = SubgroupValue::<[f32; 4]>::from_fn(|lane| {
                let offset = out * 128 + (lane as usize % 32) * 4;
                core::array::from_fn::<_, 4, _>(|i| a.gradient.get(offset + i))
            });
            let mut sum = values.map(|[w, x, y, z]| ((w * w + x * x) + y * y) + z * z);
            let mut dot = values.zip(gradients, |v, g| {
                let p = core::array::from_fn::<_, 4, _>(|i| 0f32 + g[i] * v[i]);
                ((p[0] + p[1]) + p[2]) + p[3]
            });
            let mask = SubgroupValue::splat(SubgroupValue::<f32>::FULL_MASK);
            for distance in [16, 8, 4, 2, 1] {
                sum = sum + sum.shuffle_down::<32>(mask, SubgroupValue::splat(distance));
                dot = dot + dot.shuffle_down::<32>(mask, SubgroupValue::splat(distance));
            }
            let sum = sum.shuffle::<32>(mask, SubgroupValue::splat(0));
            let dot = dot.shuffle::<32>(mask, SubgroupValue::splat(0));
            let stats = sum.zip(dot, |sum, dr| {
                let u = sum + 1e-6f32;
                let r = Rsqrt::default().scalar(u);
                let numerator = if STRICT_MATH {
                    (-0.5f32 * dr) * r
                } else {
                    let half_inverse = r * -0.5f32;
                    half_inverse * dr
                };
                (r, numerator / u)
            });
            values
                .zip(gradients.zip(stats, |g, (r, du)| (g, r, du)), |v, (g, r, du)| {
                    core::array::from_fn::<_, 4, _>(|i| {
                        let direct = g[i] * r;
                        let indirect = if STRICT_MATH {
                            du * (2f32 * v[i])
                        } else {
                            let doubled = du + du;
                            v[i] * doubled
                        };
                        direct + indirect
                    })
                })
                .for_each(|lane, values| {
                    if lane < 32 {
                        for (i, value) in values.into_iter().enumerate() {
                            a.output.set(src + lane as usize * 4 + i, value);
                        }
                    }
                });
        }
    });
}
