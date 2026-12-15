//! Const-shape GEMM dispatch. Export wrappers fix the shape; it is never a
//! device argument. Memory handles are nonowning Copy views passed by value.
use super::{
    Dense,
    alu,
    arithmetic::AluMath,
};
use crate::memory::{
    LAUNCH_SHARED_ALIGN,
    LaunchShared,
    Memory,
    ReadWrite,
};
use core::marker::{
    ConstParamTy,
    PhantomData,
};

/// Compiled tile presets. Each engine implements only its supported presets.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ConstParamTy)]
pub enum Shape {
    Compact,
    Wide,
    Large,
    Deep,
}
impl Shape {
    /// Native NVIDIA MMA dimensions; K panels retain their storage width.
    pub const fn shape<T>(self) -> [usize; 3] {
        let [m, n] = match self {
            Self::Compact => [64, 64],
            Self::Wide | Self::Deep => [64, 128],
            Self::Large => [128, 128],
        };
        let bytes = match self {
            Self::Deep => 128,
            _ => 64,
        };
        [m, n, bytes / size_of::<T>()]
    }
    /// Native MMA's three operand stages, including both matrices.
    pub const fn shared_bytes<T>(self) -> usize {
        self.stage_bytes::<T>() * 3
    }
    const fn stage_bytes<T>(self) -> usize {
        let [m, n, k] = self.shape::<T>();
        (m + n) * k * size_of::<T>()
    }
}

pub struct Alu;
/// Shared tiled MMA execution. Atoms use native instructions when available,
/// otherwise portable software arithmetic. Automatic selection is separate.
pub struct Mma<const STAGES: usize = 3, const M_TAIL: bool = false>;

/// Tile, workspace and cooperative geometry of the current compilation target.
///
/// Host builds expose the same metadata using the CPU emulation's cooperative
/// width. For a loaded device image, ask its concrete [`TypedKernel::plan`](crate::TypedKernel::plan)
/// with the runtime GPU and function resources for launch geometry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GemmRequirements {
    pub tile: [usize; 3],
    /// This entry zero-fills an incomplete M tile and masks its output stores.
    pub m_tail: bool,
    /// Compiled workgroup size. Subgroup-dependent workers can have a
    /// different extent in a device image than this host build reports.
    pub workgroup_size: [u32; 3],
    pub stages: usize,
    pub shared_bytes: usize,
    pub shared_align: usize,
}

/// Configuration for the current compilation target, also available on the
/// host without enabling native execution. Its [`GemmRequirements::workgroup_size`]
/// describes the compiled worker; runtime planning uses the loaded GPU's
/// subgroup size and function limits.
pub struct GemmConfig<E, T, const SHAPE: Shape>(PhantomData<(E, T)>);
impl<T> GemmConfig<Alu, T, { Shape::Wide }> {
    pub const SHARED: LaunchShared<T> = LaunchShared::first(alu::shared_elements::<T>());
    pub const REQUIREMENTS: GemmRequirements = GemmRequirements {
        tile: [alu::BM, alu::BN, alu::panel_k::<T>()],
        m_tail: true,
        workgroup_size: [alu::WORKGROUP_SIZE as u32, 1, 1],
        stages: 1,
        shared_bytes: Self::SHARED.end(),
        shared_align: LAUNCH_SHARED_ALIGN,
    };
}
impl<T, const SHAPE: Shape, const STAGES: usize, const M_TAIL: bool> GemmConfig<Mma<STAGES, M_TAIL>, T, SHAPE> {
    pub const SHARED: LaunchShared<u32> = LaunchShared::first(SHAPE.stage_bytes::<T>() / 4 * STAGES);
    pub const REQUIREMENTS: GemmRequirements = GemmRequirements {
        tile: SHAPE.shape::<T>(),
        m_tail: M_TAIL,
        workgroup_size: [4 * crate::subgroup::DEFAULT_LANES as u32, 1, 1],
        stages: STAGES,
        shared_bytes: Self::SHARED.end(),
        shared_align: LAUNCH_SHARED_ALIGN,
    };
    pub const SUBGROUPS: usize = 4;
    pub const SUBGROUPS_N: usize = 2;
    pub const MR: usize = Self::REQUIREMENTS.tile[0] / (Self::SUBGROUPS / Self::SUBGROUPS_N * 16);
    pub const NR: usize = Self::REQUIREMENTS.tile[1] / (Self::SUBGROUPS_N * 8);
}

/// Borrowed matrices and a by-value workspace, with explicit arithmetic M.
/// MMA counts tiles in the view's `Dense::Dim`; the logical tile count must fit.
/// Construction does not access storage; dispatch has the unsafe contract.
/// On a GPU, the configured workspace is private to one workgroup and resides in
/// workgroup-shared memory; use the configuration's `SHARED` region. CPU invocation
/// uses an exclusive local allocation of the same extent and alignment.
pub struct GemmWork<'a, M, A, S> {
    args: &'a A,
    scratch: S,
    math: PhantomData<M>,
}
impl<'a, M, A, S> GemmWork<'a, M, A, S> {
    pub const fn new(args: &'a A, scratch: S) -> Self {
        Self {
            args,
            scratch,
            math: PhantomData,
        }
    }
}

/// Implementation hook. Bounds belong to each engine's concrete invocation.
pub trait GemmInvocation<E, const SHAPE: Shape> {
    /// # Safety
    /// The complete matrix, workspace, target and participation requirements
    /// of this implementation hold. Cloned handles do not grant exclusivity.
    unsafe fn invoke(self);
}

pub struct GemmDispatch<E>(PhantomData<E>);
impl<E> GemmDispatch<E> {
    /// The only explicit method parameter is the enum const; invocation types
    /// are inferred. No runtime shape selector is part of the call.
    /// # Safety
    /// Satisfy the selected invocation's input/output and scratch contracts.
    /// GPU traversal is one-dimensional: `grid = [positive_x,1,1]`. Cooperative
    /// calls are uniform within a workgroup (same matrix view and scratch region),
    /// with exactly the selected configuration's workgroup dimensions.
    /// ```compile_fail
    /// #![feature(adt_const_params)]
    /// use clumsy_compute::nn::gemm::{Dense,GemmWork,GemmDispatch,Alu,Shape,arithmetic::Widen};
    /// fn unimplemented_alu_shape<A:Dense<f32,Dim=u64>>(args:&A,scratch:*mut f32) {
    ///     unsafe {GemmDispatch::<Alu>::dispatch::<{Shape::Compact}>(
    ///         GemmWork::<Widen<f32,f32>,_,_>::new(args,scratch));}
    /// }
    /// ```
    #[inline(always)]
    pub unsafe fn dispatch<const SHAPE: Shape>(work: impl GemmInvocation<E, SHAPE>) {
        unsafe {
            work.invoke();
        }
    }
}

impl GemmDispatch<Alu> {
    /// Stage row-major B when eligible, otherwise use the reference worker.
    /// Request scratch only for a tiled worker; reference launches reserve none.
    ///
    /// # Safety
    /// The matrix satisfies `reference::map_alu`. For an admitted tile the
    /// provider supplies 16-aligned, exclusive `GemmConfig<Alu, Storage, Wide>::SHARED`
    /// storage through completion. Its launch and participation must satisfy `alu::run`.
    #[inline(always)]
    pub unsafe fn wide<M: AluMath, S: Memory<M::Storage, Access = ReadWrite>>(
        args: &impl Dense<M::Storage, Dim = u64>,
        scratch: impl FnOnce() -> S,
    ) where
        M::Storage: alu::TileStorage,
    {
        unsafe { Self::select_wide::<M, false, _>(args, scratch) };
    }

    /// Stage either dense B orientation when eligible, otherwise use the reference worker.
    /// # Safety
    /// As for [`Self::wide`], including providing scratch for either tile layout.
    #[inline(always)]
    pub unsafe fn wide_transposed<M: AluMath, S: Memory<M::Storage, Access = ReadWrite>>(
        args: &impl Dense<M::Storage, Dim = u64>,
        scratch: impl FnOnce() -> S,
    ) where
        M::Storage: alu::TileStorage,
    {
        unsafe { Self::select_wide::<M, true, _>(args, scratch) };
    }

    /// The F16-storage, F32-accumulator specialization of [`Self::wide_transposed`].
    /// # Safety
    /// As for [`Self::wide_transposed`].
    #[inline(always)]
    pub unsafe fn wide_f16_f32<S: Memory<crate::F16, Access = ReadWrite>>(
        args: &impl Dense<crate::F16, Dim = u64>,
        scratch: impl FnOnce() -> S,
    ) {
        unsafe { Self::wide_transposed::<super::arithmetic::Widen<crate::F16, f32>, _>(args, scratch) };
    }

    #[inline(always)]
    unsafe fn select_wide<M: AluMath, const ALLOW_BT: bool, S: Memory<M::Storage, Access = ReadWrite>>(
        args: &impl Dense<M::Storage, Dim = u64>,
        scratch: impl FnOnce() -> S,
    ) where
        M::Storage: alu::TileStorage,
    {
        let transposed = ALLOW_BT && alu::tiled::<true, _>(args);
        if transposed || alu::tiled::<false, _>(args) {
            let scratch = scratch();
            if transposed {
                unsafe { alu::run::<M, _, true>(args, scratch) };
            } else {
                unsafe { alu::run::<M, _, false>(args, scratch) };
            }
        } else {
            unsafe { super::reference::map_alu::<M>(args) };
        }
    }
}

impl<M: AluMath, A: Dense<M::Storage, Dim = u64>, S: Memory<M::Storage, Access = ReadWrite>>
    GemmInvocation<Alu, { Shape::Wide }> for GemmWork<'_, M, A, S>
where
    M::Storage: alu::TileStorage,
{
    /// # Safety
    /// Matrix extents/strides and nonaliasing satisfy reference::map_alu.
    /// Tiled inputs require exclusive, 16-aligned
    /// `GemmConfig<Alu,Storage,Wide>::SHARED` storage on every target.
    /// GPU calls also require `workgroup_size=[256,1,1]`, `workgroup_count=[positive_x,1,1]` and
    /// uniform cooperative invocation. Only the non-tiled path permits unused
    /// null scratch.
    #[inline(always)]
    unsafe fn invoke(self) {
        unsafe { GemmDispatch::<Alu>::wide::<M, _>(self.args, || self.scratch) };
    }
}

mod matrix {
    use super::super::mma::{
        DenseTf32,
        TileIndex,
        product::{
            AtomProduct,
            AtomStaging,
        },
    };
    use super::*;
    use crate::{
        memory::AsyncCopyTarget,
        mma::{
            FloatMma,
            MmaAtom,
        },
    };

    // Concrete atoms keep K expressions concrete without generic_const_exprs.
    trait Worker<A, S, const SHAPE: Shape, const STAGES: usize>: MmaAtom {
        unsafe fn run<const M_TAIL: bool>(args: &A, scratch: S);
    }
    macro_rules! worker {
        ($atom:ty,$storage:ty,$shape:ident,$stages:literal $(,$native:ident $(<$interleave:literal>)?)? $(=> $staging:ident)?) => {
            impl<A, S> Worker<A, S, { Shape::$shape }, $stages> for $atom
            where
                A: Dense<$storage, Dim: TileIndex>,
                S: Memory<u32, Access = ReadWrite>,
                <S::Rebind<u8> as Memory<u8>>::Rebind<u8>: AsyncCopyTarget<
                        <<A::LhsMemory as Memory<$storage>>::Rebind<u8> as Memory<u8>>::Rebind<u8>,
                    > + AsyncCopyTarget<<<A::RhsMemory as Memory<$storage>>::Rebind<u8> as Memory<u8>>::Rebind<u8>>,
            {
                #[inline(always)]
                unsafe fn run<const M_TAIL: bool>(args: &A, scratch: S) {
                    type C = GemmConfig<Mma<$stages>, $storage, { Shape::$shape }>;
                    type Tile = crate::nn::gemm::MmaGemm<
                        $atom,
                        { C::SUBGROUPS },
                        { C::SUBGROUPS_N },
                        { C::MR },
                        { C::NR },
                        { C::REQUIREMENTS.tile[2] },
                        { C::REQUIREMENTS.stages },
                    >;
                    const {
                        assert!(
                            Tile::M == C::REQUIREMENTS.tile[0]
                                && Tile::N == C::REQUIREMENTS.tile[1]
                                && Tile::WORKGROUP_SIZE == C::REQUIREMENTS.workgroup_size[0] as usize
                                && Tile::SHARED_BYTES == C::SHARED.end()
                        );
                    }
                    #[cfg(clumsy_hip)]
                    if $stages == 1 {
                        // The invocation contract fixes the one-dimensional workgroup.
                        // Bound the reconstructed copy rank, including mbcnt's lane,
                        // so every lane's complete-panel transactions need no guard.
                        unsafe {
                            crate::device_assume!(
                                crate::execution::local_id_y() == 0
                                    && crate::execution::local_id_z() == 0
                                    && crate::execution::local_id_x() < C::REQUIREMENTS.workgroup_size[0]
                                    && crate::subgroup::lane_id() < crate::subgroup::DEFAULT_LANES as u32,
                                "GemmDispatch::single_stage_workgroup_size"
                            );
                        }
                    }
                    $(
                        // The host emulates the whole RDNA subgroup. A shader invocation
                        // owns one lane and needs the distributed atom product below.
                        #[cfg(any(clumsy_host, clumsy_hip))]
                        {
                            #[cfg(clumsy_hip)]
                            let native = <$atom>::NATIVE;
                            #[cfg(clumsy_host)]
                            let native = true;
                            if native {
                                const { assert!(C::NR.is_multiple_of(2)); }
                                // Global inputs are immutable and output is private to this tile.
                                // Only the LDS panels need publication and protection from reuse.
                                return unsafe { Tile::run::<true, M_TAIL, _, _, _>(args, scratch, crate::nn::gemm::mma::product::$native::<{ C::MR }, { C::NR / 2 } $(, $interleave)?>) };
                            }
                        }
                    )?
                    let product = AtomProduct::<Self, { C::MR }, { C::NR } $(, { AtomStaging::$staging })?>(crate::mma::TiledMma::new());
                    unsafe { Tile::run::<true, M_TAIL, _, _, _>(args, scratch, product) };
                }
            }
        };
    }
    macro_rules! shapes {
        ($atom:ty,$storage:ty $(,$($native:tt)+)?) => {
            worker!($atom, $storage, Compact, 3 $(,$($native)+)?);
            worker!($atom, $storage, Wide, 3 $(,$($native)+)?);
            worker!($atom, $storage, Large, 3 $(,$($native)+)?);
            worker!($atom, $storage, Deep, 3 $(,$($native)+)?);
        };
    }
    worker!(DenseTf32, f32, Compact, 3);
    worker!(DenseTf32, f32, Wide, 3 => WideB);
    worker!(DenseTf32, f32, Large, 3 => GroupM);
    worker!(DenseTf32, f32, Deep, 3);
    worker!(FloatMma<crate::F16,f32>,crate::F16,Compact,3);
    worker!(FloatMma<crate::F16,f32>,crate::F16,Wide,3 => HalfWideBPreoffset);
    worker!(FloatMma<crate::F16,f32>,crate::F16,Large,3 => HalfWideBGrouped);
    worker!(FloatMma<crate::F16,f32>,crate::F16,Deep,3 => HalfWideBPreoffset);
    worker!(FloatMma<crate::F16,crate::F16>,crate::F16,Compact,3);
    worker!(FloatMma<crate::F16,crate::F16>,crate::F16,Wide,3 => HalfWideBPreoffset);
    worker!(FloatMma<crate::F16,crate::F16>,crate::F16,Large,3 => HalfWideBGrouped);
    worker!(FloatMma<crate::F16,crate::F16>,crate::F16,Deep,3 => HalfWideBPreoffset);
    worker!(FloatMma<crate::BF16,f32>,crate::BF16,Compact,3,HalfProduct<false>);
    worker!(FloatMma<crate::BF16,f32>,crate::BF16,Wide,3,HalfProduct<false> => HalfWideBPreoffset);
    worker!(FloatMma<crate::BF16,f32>,crate::BF16,Large,3,HalfProduct<false> => HalfWideBGrouped);
    worker!(FloatMma<crate::BF16,f32>,crate::BF16,Deep,3,HalfProduct<false> => HalfWideBPreoffset);
    #[cfg(not(clumsy_cuda))]
    worker!(FloatMma<crate::BF16,f32>,crate::BF16,Wide,1,HalfProduct<true>);
    #[cfg(not(clumsy_cuda))]
    worker!(FloatMma<crate::F16,f32>,crate::F16,Wide,1,HalfProduct<true>);
    mod fp8 {
        use super::*;
        macro_rules! fp8 {
            ($s:ty) => {
                worker!(FloatMma<$s,f32>, $s, Compact, 3);
                worker!(FloatMma<$s,f32>, $s, Wide, 3, Fp8Product);
                worker!(FloatMma<$s,f32>, $s, Large, 3);
                worker!(FloatMma<$s,f32>, $s, Deep, 3);
                shapes!(FloatMma<$s,crate::F16>, $s);
            };
        }
        fp8!(crate::F8E4M3FN);
        fp8!(crate::F8E5M2);
    }

    impl<I, A, S, const SHAPE: Shape, const STAGES: usize, const M_TAIL: bool>
        GemmInvocation<Mma<STAGES, M_TAIL>, SHAPE> for GemmWork<'_, I, A, S>
    where
        I: Worker<A, S, SHAPE, STAGES>,
    {
        /// # Safety
        /// Aligned N/K panels and complete M tiles unless M_TAIL is enabled,
        /// accessible inputs, exclusive output/scratch,
        /// with scratch in workgroup-shared memory on GPU as documented on `GemmWork`,
        /// and exactly the configured convergent workgroup on native targets. A u32
        /// coordinate invocation must satisfy the bounds documented on `GemmWork`.
        #[inline(always)]
        unsafe fn invoke(self) {
            unsafe {
                I::run::<M_TAIL>(self.args, self.scratch);
            }
        }
    }
}
