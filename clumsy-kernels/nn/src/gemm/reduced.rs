//! Packet-staged TF32 and F16 accumulation, keeping B in its contiguous direction.
use super::*;
use clumsy_compute::nn::tile::mma::Mma;

// The two-warp strip streams K64. Otherwise amortize synchronization over
// twice as many K bytes on small tiles as on the register-heavy ones.
// One TF32 128² fragment alone holds 128 words per lane; leave space for
// its operands by keeping only one outstanding copy group on that tile.
const fn panels<T>(rows: usize, cols: usize) -> Panels {
    Panels {
        rows,
        cols,
        depth: if rows == SMALL && cols == NARROW {
            64
        } else if rows <= SMALL {
            128 / size_of::<T>()
        } else {
            64 / size_of::<T>()
        },
        stages: if cols == TALL && size_of::<T>() == 4 { 2 } else { 3 },
    }
}

// Masking both inputs on the TF32 K64 strip nearly doubles its time.
// Keep the edge checks on a single warp for TF32 and two for F16.
const fn full<T>(p: Panels) -> bool {
    p.cols != NARROW || (p.rows == SMALL && size_of::<T>() == 4)
}

#[clumsy_compute::kernel(plan)]
fn eligible<T: MemoryValue>(args: &GemmArgs<T>, panels: Panels) -> bool {
    let [k, n] = args.rhs_strides;
    let rhs = if k == 1 { [n, k] } else { [k, n] };
    // The edge worker zero-fills rows and whole B packets. Only the
    // largest square requires K-major B.
    (!full::<T>(panels) || (args.m.is_multiple_of(panels.rows as u32) && args.n.is_multiple_of(panels.cols as u32)))
        && (panels.cols != TALL || k == 1)
        && (k == 1 || args.n.is_multiple_of(16 / size_of::<T>() as u32))
        && packed_inputs(args, panels, rhs, 16)
}

#[clumsy_compute::kernel(plan)]
fn plan<T: MemoryValue, const M: usize, const N: usize, const WIDTH: usize>(
    args: &GemmArgs<T>,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    let panels = panels::<T>(M, N);
    let jobs = jobs(args, panels)?;
    if jobs != 0 {
        if !eligible(args, panels) {
            return Err(clumsy_compute::launch::LaunchError::InvalidWork(
                "incomplete or misaligned packed matrix tile",
            ));
        }
        native_lanes(context.gpu)?;
    }
    plan_tile::<T>(jobs, panels, WIDTH, context)
}

macro_rules! entry {
    ($name:ident, $ty:ty, $m:ident, $n:ident, $r:literal, $c:literal, $width:literal $(, $registers:literal)?) => {
        /// # Safety
        /// As [`product`] with packed panels. Use the launch plan's exact views even on CPU.
        #[clumsy_compute::kernel(launch = plan::<$ty, $m, $n, $width>, max_threads = $width,
            $(target_registers_per_thread = $registers,)?)]
        pub unsafe fn $name(args: GemmArgs<$ty>) {
            const PANELS: Panels = panels::<$ty>($m, $n);
            const SIZE: usize = PANELS.elements();
            // SAFETY: all A slots precede all B slots. The plan checks both
            // views in copy order, keeping a complete packet in every row.
            unsafe {
                LaunchShared::<$ty>::first(SIZE).with_scratch::<SIZE>(
                    #[inline(always)]
                    |a| {
                        let b = a.offset_elements(PANELS.stages * $m * PANELS.depth);
                        macro_rules! run {
                            ($bt:literal) => {
                                product::<
                                    Registers<Mma<$ty, $ty, $bt>, $r, $c>,
                                    _,
                                    _,
                                    _,
                                    _,
                                    _,
                                    $m,
                                    $n,
                                    { PANELS.depth },
                                    $width,
                                    { PANELS.stages },
                                    true,
                                    { full::<$ty>(PANELS) },
                                >(
                                    args,
                                    1,
                                    a,
                                    b,
                                    (Identity::default(), Identity::default()),
                                    Accumulate,
                                    clumsy_compute::nn::tile::Store,
                                )
                            };
                        }
                        if $n == TALL || args.rhs_strides[0] == 1 {
                            run!(true)
                        } else {
                            run!(false)
                        }
                    },
                );
            }
        }
    };
}

// Once K-contiguous B is eligible, compare reuse with the extra SM passes.
// TF32's tall fragment costs twice as many accumulator registers as F16's.
// Conversely, a short half reduction cannot amortize the 128² epilogue.
#[cfg(clumsy_host)]
fn preferred<T>(args: &GemmArgs<T>, gpu: Option<&Gpu>, p: Panels) -> bool {
    let Some(gpu) = gpu else { return true };
    if p.cols == NARROW {
        return true;
    }
    let groups = args.len / (p.rows * p.cols) as u64;
    if groups < MIN_TILES {
        return false;
    }
    if p.rows != TALL || args.rhs_strides[0] != 1 {
        return true;
    }
    let units = vector::units(Some(gpu));
    if p.cols == TALL {
        well_filled(groups, units) && (size_of::<T>() == 4 || args.k >= 512 && groups >= units)
    } else {
        size_of::<T>() == 2 || prefer_tall_over_square(args.len, units)
    }
}

macro_rules! tiles {
    ($name:ident, $ty:ty; $($suffix:ident: $m:ident, $n:ident, $r:literal, $c:literal, $width:literal $(, $registers:literal)?);+ $(;)?) => {
        paste::paste! {
            $(entry!([<clumsy_gemm_ $name $suffix>], $ty, $m, $n, $r, $c, $width $(, $registers)?);)+

            /// All packet variants of this mode share one image capability.
            #[cfg(clumsy_host)]
            pub fn [<has_ $name>]<E>(mut exported: impl FnMut(&str) -> Result<bool, E>) -> Result<bool, E> {
                Ok($(exported([<clumsy_gemm_ $name $suffix>]::TYPED.name())?)&&+)
            }

            #[cfg(clumsy_host)]
            pub(super) fn [<$name _tiles>](args: &GemmArgs<$ty>, packed: bool)
                -> impl Iterator<Item = clumsy_compute::TypedKernel<GemmArgs<$ty>>>
            {
                [panel_offsets_fit(args, Panels::new(SMALL, SMALL, false))
                        .then_some([<clumsy_gemm_ $name _32x32>]::TYPED),
                    $( (packed && eligible(args, panels::<$ty>($m, $n)))
                    .then_some([<clumsy_gemm_ $name $suffix>]::TYPED), )+
                ].into_iter().flatten()
            }

            #[cfg(clumsy_host)]
            pub(super) fn $name(args: &GemmArgs<$ty>, gpu: Option<&Gpu>) -> clumsy_compute::TypedKernel<GemmArgs<$ty>> {
                // A short grid favors smaller packets, not a gather. An odd count
                // of full K panels can rule out every deeper, smaller tile.
                let mut choice = [<clumsy_gemm_ $name _32x32>]::TYPED;
                $({
                    let p = panels::<$ty>($m, $n);
                    if eligible(args, p) {
                        choice = [<clumsy_gemm_ $name $suffix>]::TYPED;
                        if preferred(args, gpu, p) {
                            return choice;
                        }
                    }
                })+
                choice
            }
        }
    };
}

macro_rules! family {
    ($name:ident, $ty:ty $(, $edge:ident)?) => {
        // Output dimensions, register reuse (M,N), threads, optional registers.
        // Leave room for large accumulator sets and for the operands that
        // the one- or two-warp tiles keep live across the reduction.
        tiles!($name, $ty;
            _bt_128x128: TALL, TALL, 4, 4, 128;
            _128x64: TALL, LARGE, 4, 2, 128;
            _64x64: LARGE, LARGE, 2, 2, 128, 128;
            _packed_32x32: SMALL, SMALL, 1, 1, 128, 128;
            _32x16: SMALL, NARROW, 1, 1, 64;
            $($edge: NARROW, NARROW, 1, 1, 32;)?
        );
    };
}

#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_f16_f16"))]
family!(f16_acc16, F16);
#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k8_tf32"))]
family!(tf32, f32, _16x16);
