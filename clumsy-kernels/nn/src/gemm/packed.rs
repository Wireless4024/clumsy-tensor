//! F32 accumulation over packet-aligned 16-bit inputs. Both direct
//! products and split K stage B along its contiguous axis.
use super::*;

// CUDA overlaps K64 transfers on small tiles. The larger accumulators
// leave less room for outstanding copies. HIP divides two small K16 BT
// panels between waves; on 64², K16 gives every lane a whole A packet.
pub(super) const fn panels(cuda: bool, bt: bool, rows: usize, cols: usize) -> Panels {
    Panels {
        rows,
        cols,
        depth: match (cuda, rows) {
            (true, SMALL) => 64,
            (false, LARGE) => 16,
            (false, SMALL) if bt && cols == SMALL => 16,
            _ => 32,
        },
        stages: match (cuda, rows) {
            (false, _) => 1,
            (true, TALL) => 2,
            _ => 3,
        },
    }
}

#[clumsy_compute::kernel(plan)]
pub(super) fn eligible<T: MemoryValue, D>(args: &GemmArgs<T, T, D>, parts: u32, p: Panels, bt_words: bool) -> bool {
    let [k, n] = args.rhs_strides;
    if p.rows == TALL && (k != 1 || !args.m.is_multiple_of(TALL as u32) || !args.n.is_multiple_of(TALL as u32)) {
        return false;
    }
    let (rhs, bytes) = if k == 1 {
        ([n, k], if bt_words { 4 } else { 16 })
    } else if !bt_words && args.n.is_multiple_of(2) {
        ([k, n], 4)
    } else {
        return false;
    };
    // Group whole K16 steps without moving a term between partial sums.
    packed_inputs(args, p, rhs, bytes) && (args.k / p.depth as u32).is_multiple_of(parts)
}

#[clumsy_compute::kernel(plan)]
pub(super) fn plan<P: Packet, const M: usize>(
    a: &P,
    cols: usize,
    context: &clumsy_compute::launch::LaunchContext<'_>,
    accepts: impl FnOnce(Panels) -> bool,
) -> clumsy_compute::launch::PlanResult {
    let args = a.matrix();
    let p = panels(context.gpu.backend == Backend::Cuda, args.rhs_strides[0] == 1, M, cols);
    let jobs = jobs(args, p)?
        .checked_mul(u64::from(a.parts()))
        .ok_or(clumsy_compute::launch::LaunchError::ArithmeticOverflow)?;
    if jobs != 0 {
        if !accepts(p) {
            return Err(clumsy_compute::launch::LaunchError::InvalidWork(
                "packed products require aligned inputs and compatible partitions",
            ));
        }
        native_lanes(context.gpu)?;
    }
    plan_tile::<P::Input>(jobs, p, WORKGROUP_SIZE, context)
}

#[clumsy_compute::kernel(plan)]
fn direct_eligible<T: MemoryValue, D>(args: &GemmArgs<T, T, D>, p: Panels, bt_only: bool) -> bool {
    if bt_only && p.rows != TALL {
        // The BT squares can finish one short K panel after the packet loop.
        let [k, n] = args.rhs_strides;
        packet_layout(args, p, [n, k], 4)
    } else {
        eligible(args, 1, p, false)
    }
}

#[clumsy_compute::kernel(plan)]
fn square<P: Packet, const M: usize, const BT_ONLY: bool>(
    args: &P,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    plan::<P, M>(args, M, context, |p| direct_eligible(args.matrix(), p, BT_ONLY))
}

// Specialize the layout and copy width outside the loop. CPU emulates
// HIP depths, which also divide the corresponding CUDA panels.
macro_rules! run {
    ($a:ident, $ty:ty, $side:ident, bt_only = $bt_only:literal) => {{
        if $bt_only {
            const DEPTH: u32 = packed::panels(cfg!(clumsy_cuda), true, $side, $side).depth as u32;
            let matrix = Packet::matrix(&$a);
            if matrix.k.is_multiple_of(DEPTH) && matrix.rhs_strides[1].is_multiple_of(8) {
                packed::run!($a, $ty, $side, $side, true, Identity::default());
            } else {
                packed::run!($a, $ty, $side, $side, true, Identity::masked_words());
            }
        } else {
            packed::run!($a, $ty, $side, $side);
        }
    }};
    ($a:ident, $ty:ty, $rows:ident, $cols:ident) => {{
        let matrix = Packet::matrix(&$a);
        if matrix.rhs_strides[0] == 1 {
            packed::run!($a, $ty, $rows, $cols, true, Identity::default());
        } else if (matrix.n | matrix.rhs_strides[0]).is_multiple_of(8) {
            packed::run!($a, $ty, $rows, $cols, false, Identity::default());
        } else {
            packed::run!($a, $ty, $rows, $cols, false, Identity::words());
        }
    }};
    ($a:ident, $ty:ty, $rows:ident, $cols:ident, $bt:literal, $rhs:expr) => {{
        const P: Panels = packed::panels(cfg!(clumsy_cuda), $bt, $rows, $cols);
        const SIZE: usize = P.elements();
        type Step =
            Registers<clumsy_compute::nn::tile::mma::Mma<$ty, f32, $bt>, { P.rows / SMALL }, { P.cols / SMALL }>;
        LaunchShared::<$ty>::first(SIZE).with_scratch::<SIZE>(
            #[inline(always)]
            |left| {
                let right = left.offset_elements(P.rows * P.depth * P.stages);
                product::<
                    Step,
                    _,
                    _,
                    _,
                    _,
                    _,
                    $rows,
                    $cols,
                    { P.depth },
                    WORKGROUP_SIZE,
                    { P.stages },
                    true,
                    { $rows == TALL },
                >(
                    *Packet::matrix(&$a),
                    Packet::parts(&$a),
                    left,
                    right,
                    (Identity::default(), $rhs),
                    Accumulate,
                    epilogue::Finish::<f32>::epilogue::<Step>($a),
                );
            },
        );
    }};
}
pub(super) use run;

macro_rules! direct {
    ($name:ident, $ty:ty, $packet:ty, bt_only = $bt_only:literal) => {
        paste::paste! {
            /// # Safety
            /// As [`product`] with packed panels and the exact views admitted by the plan.
            #[clumsy_compute::kernel(launch = square::<$packet, SMALL, $bt_only>, max_threads = WORKGROUP_SIZE,
                target_registers_per_thread = 128)]
            pub unsafe fn [<clumsy_gemm_ $name _packed_32x32>](a: $packet) {
                // SAFETY: the plan checks alignment and the unit stride in copy order.
                unsafe { run!(a, $ty, SMALL, bt_only = $bt_only); }
            }

            /// # Safety
            /// As [`product`] with packed panels and the exact views admitted by the plan.
            // Keeping F32 results live through the packed store needs more than
            // the 168-register budget of the 16-bit output entries on SM89.
            #[clumsy_compute::kernel(launch = square::<$packet, LARGE, $bt_only>, max_threads = WORKGROUP_SIZE,
                target_registers_per_thread = if size_of::<<$packet as Packet>::Output>() == 4 { 256 } else { 168 })]
            pub unsafe fn [<clumsy_gemm_ $name _packed_64x64>](a: $packet) {
                // SAFETY: the plan checks alignment and the unit stride in copy order.
                unsafe { run!(a, $ty, LARGE, bt_only = $bt_only); }
            }

            /// # Safety
            /// As [`product`] with complete 128×128 tiles and packed K-major B.
            // Like 128×256 on 256 threads, this tile needs 128 accumulators
            // per thread before operands. Let the allocator choose the rest.
            #[clumsy_compute::kernel(launch = square::<$packet, TALL, $bt_only>, max_threads = WORKGROUP_SIZE)]
            pub unsafe fn [<clumsy_gemm_ $name _bt_128x128>](a: $packet) {
                // SAFETY: the plan admits only whole, packet-aligned inputs.
                unsafe { run!(a, $ty, TALL, TALL, true, Identity::default()); }
            }

            #[cfg(clumsy_host)]
            pub fn [<has_ $name>]<E>(mut exported: impl FnMut(&str) -> Result<bool, E>) -> Result<bool, E> {
                Ok(exported([<clumsy_gemm_ $name _packed_32x32>]::TYPED.name())?
                    && exported([<clumsy_gemm_ $name _packed_64x64>]::TYPED.name())?
                    && exported([<clumsy_gemm_ $name _bt_128x128>]::TYPED.name())?)
            }

            #[cfg(clumsy_host)]
            pub(super) fn [<$name _tiles>](a: &GemmArgs<$ty, $ty, <$packet as Packet>::Output>, image: &HalfImage)
                -> impl Iterator<Item = clumsy_compute::TypedKernel<$packet>>
            {
                use clumsy_compute::ops::NumericalPolicy;
                let fits = |side| {
                    let p = panels(image.gpu.backend == Backend::Cuda, a.rhs_strides[0] == 1, side, side);
                    image.[<packed_ $name>] && (!$bt_only || matches!(NumericalPolicy::default(), NumericalPolicy::Fast))
                        && direct_eligible(a, p, $bt_only)
                };
                // The masked 64² tile trades reuse against both the smaller
                // packet grid and the unmasked BT square. Try it from either side.
                [
                    fits(LARGE).then_some([<clumsy_gemm_ $name _packed_64x64>]::TYPED),
                    fits(TALL).then_some([<clumsy_gemm_ $name _bt_128x128>]::TYPED),
                    fits(SMALL).then_some([<clumsy_gemm_ $name _packed_32x32>]::TYPED),
                ].into_iter().flatten()
            }

            #[cfg(clumsy_host)]
            pub(super) fn $name(
                args: &GemmArgs<$ty, $ty, <$packet as Packet>::Output>,
                image: Option<&HalfImage>,
                tile: HalfTile,
                bt_grids: u64,
            ) -> Option<clumsy_compute::TypedKernel<$packet>> {
                use clumsy_compute::ops::NumericalPolicy;

                let gpu = image.map(|i| &i.gpu);
                if matches!(tile, HalfTile::Small | HalfTile::Large) && image.is_none_or(|i| i.[<packed_ $name>]) {
                    let cuda = gpu.is_some_and(|g| g.backend == Backend::Cuda);
                    let bt = args.rhs_strides[0] == 1;
                    let fits = |side| direct_eligible(args, panels(cuda, bt, side, side), $bt_only);
                    // Doubling the side halves both input streams. The CUDA
                    // copies can pay off at half an SM grid; synchronous
                    // WMMA needs at least a full grid of physical CUs.
                    let enough = |side| image.is_none_or(|i| {
                        let units = u64::from(i.gpu.compute_unit_count);
                        let groups = args.len / (side * side) as u64;
                        let minimum = if cuda && matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
                            units.div_ceil(2)
                        } else {
                            bt_grids * units
                        };
                        units != 0 && groups >= minimum
                    });
                    if bt && enough(TALL) && fits(TALL) {
                        return Some([<clumsy_gemm_ $name _bt_128x128>]::TYPED);
                    }
                    let large = if $bt_only { enough(LARGE) } else { matches!(tile, HalfTile::Large) };
                    if large && fits(LARGE) {
                        return Some([<clumsy_gemm_ $name _packed_64x64>]::TYPED);
                    }
                    if fits(SMALL) {
                        return Some([<clumsy_gemm_ $name _packed_32x32>]::TYPED);
                    }
                }
                None
            }
        }
    };
}

#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32", clumsy_gfx12_wave32_wmma))]
direct!(bf16, BF16, Bf16Args, bt_only = false);
#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32", clumsy_gfx12_wave32_wmma))]
direct!(bf16_f32, BF16, GemmArgs<BF16, BF16, f32>, bt_only = true);
#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_f16_f32", clumsy_gfx12_wave32_wmma))]
direct!(f16, F16, GemmArgs<F16>, bt_only = false);
