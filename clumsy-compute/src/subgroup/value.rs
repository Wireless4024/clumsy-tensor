//! Distributed values: one optional lane value on a GPU, LANES on the CPU.
//! Algorithms operate on this type, never on a CPU-specific reduction tree.
use super::slot::Slot;
use super::{
    Collected,
    LaneMask,
    ShuffleValue,
    SubgroupWidth,
    Width,
};

/// PTX shuffle source calculation. See `SubgroupValue::shuffle_control`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShuffleMode {
    Index,
    Up,
    Down,
    Xor,
}

#[cfg_attr(clumsy_cuda, path = "collective/nvptx.rs")]
#[cfg_attr(clumsy_hip, path = "collective/amdgpu.rs")]
#[cfg_attr(clumsy_spirv, path = "collective/spirv.rs")]
#[cfg_attr(clumsy_host, path = "collective/cpu.rs")]
mod collective;

#[derive(Clone, Copy)]
enum Vote {
    Any,
    All,
    Uniform,
}
#[cfg(not(clumsy_cuda))]
impl Vote {
    #[inline(always)]
    fn evaluate(self, votes: u64, mask: u64) -> bool {
        match self {
            Self::Any => votes != 0,
            Self::All => votes == mask,
            Self::Uniform => votes == 0 || votes == mask,
        }
    }
}

#[cfg(any(not(clumsy_cuda), target_feature = "sm_80"))]
#[derive(Clone, Copy)]
enum Reduction {
    Add,
    Min,
    Max,
    UMin,
    UMax,
    And,
    Or,
    Xor,
}
#[cfg(not(clumsy_cuda))]
impl Reduction {
    #[inline(always)]
    fn combine(self, a: u32, b: u32) -> u32 {
        match self {
            Self::Add => a.wrapping_add(b),
            Self::Min => (a as i32).min(b as i32) as u32,
            Self::Max => (a as i32).max(b as i32) as u32,
            Self::UMin => a.min(b),
            Self::UMax => a.max(b),
            Self::And => a & b,
            Self::Or => a | b,
            Self::Xor => a ^ b,
        }
    }
}

cfg_if::cfg_if! {
    if #[cfg(not(clumsy_host))] { type LaneStorage<T,const LANES:usize> = Slot<T>; }
    else { type LaneStorage<T,const LANES:usize> = [Slot<T>;LANES]; }
}

/// One value per participating lane. GPUs store only the calling lane;
/// the CPU stores all LANES values and evaluates each elementary operation over them.
/// An inactive lane has no value: mapping and stores skip it, and a collective
/// cannot read it. No allocation, host threads, scheduler, or test runner exists.
///
/// Closures in from_fn/map/zip/for_each are lane-local. They must not contain
/// collectives or depend on another lane's side effects. Put cross-lane operations
/// on SubgroupValue itself. Ordinary Rust control flow around collectives must be
/// uniform within every participant group; lane-varying choices use restrict/select.
/// A complete CPU call represents one logical subgroup, not a workgroup or grid launch.
/// This is a local computation value, NOT a host/device wire ABI: its physical
/// representations differ. Never transmute it into launch parameters.
/// Omitted LANES uses DEFAULT_LANES: the AMD build's wave selection, 32 elsewhere. Explicit widths
/// are unchanged. Width<32> uses u32 masks, Width<64> uses u64 masks. NVIDIA and the shader
/// target support only 32. An AMD kernel must be compiled in the matching native wave mode.
/// Width does not itself select the hardware mode.
///
/// # Shader entries
/// A shader entry asks more than uniform control flow within a group: every
/// invocation of its workgroup reaches every collective, in the same order
/// and taking the same steps, whether or not its lane holds a value. The
/// portable record exchanges through workgroup memory between workgroup
/// barriers. An idle logical subgroup holds no values instead of returning
/// early or branching around a collective.
///
/// # Examples
/// Invalid subgroup widths and unsupported native reductions fail to compile:
/// ```compile_fail
/// use clumsy_compute::subgroup::SubgroupValue;
/// unsafe { SubgroupValue::<_,32>::splat(1u32).shuffle::<3>(SubgroupValue::splat(u32::MAX), SubgroupValue::splat(1)); }
/// ```
/// ```compile_fail
/// use clumsy_compute::subgroup::SubgroupValue;
/// unsafe { SubgroupValue::<_,32>::splat(1f32).reduce_add(SubgroupValue::<_,32>::splat(u32::MAX)); }
/// ```
/// ```compile_fail
/// use clumsy_compute::subgroup::SubgroupValue;
/// SubgroupValue::<_,32>::splat(true).ballot(SubgroupValue::splat(u32::MAX));
/// ```
///
/// ```
/// use clumsy_compute::{memory::Global, subgroup::{SubgroupValue, FULL_MASK}};
/// // This exact tree is also compiled in the GPU fixtures.
/// let mut sums = SubgroupValue::<_,32>::from_fn(|lane| lane + 1);
/// for distance in [16, 8, 4, 2, 1] {
///     let peers = unsafe { sums.shuffle_xor::<32>(SubgroupValue::splat(FULL_MASK),
///         SubgroupValue::splat(distance)) };
///     sums = sums + peers;
/// }
/// let mut result = 0;
/// unsafe { sums.write_lane(Global::from(&raw mut result), 0); }
/// assert_eq!(result, 528);
/// ```
#[derive(Clone, Copy, Debug)]
#[must_use = "a subgroup value must be consumed or explicitly stored"]
pub struct SubgroupValue<T: Copy, const LANES: usize = { super::DEFAULT_LANES }>
where
    Width<LANES>: SubgroupWidth,
{
    values: LaneStorage<T, LANES>,
}

impl<T: Copy, const LANES: usize> SubgroupValue<T, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    pub const LANES: usize = LANES;
    pub const FULL_MASK: LaneMask<LANES> = Width::<LANES>::FULL_MASK;
    #[inline(always)]
    fn from_slots(mut f: impl FnMut(u32) -> Slot<T>) -> Self {
        cfg_if::cfg_if! {
            if #[cfg(not(clumsy_host))] {
                Self { values: f(super::lane_id()) }
            }
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_host)] {
                Self { values: core::array::from_fn(|lane| f(lane as u32)) }
            }
        }
    }
    // Only the current lane is addressed on GPUs; peer access uses instructions.
    #[inline(always)]
    fn slot(&self, lane: u32) -> Slot<T> {
        cfg_if::cfg_if! {
            if #[cfg(not(clumsy_host))] {
                { let _ = lane; self.values }
            }
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_host)] {
                self.values[lane as usize]
            }
        }
    }
    // Validate physical membership once on CPU. On devices map_slots keeps the
    // convergent instruction inside the executing lane's original domain. A
    // shader record that exchanges through workgroup memory brackets that
    // domain with a rendezvous of the whole workgroup, which a lane without a
    // value takes part in too.
    #[inline(always)]
    fn collective<U: Copy>(
        self,
        members: SubgroupValue<LaneMask<LANES>, LANES>,
        op: impl Fn(u32, T, u64) -> U,
    ) -> SubgroupValue<U, LANES>
    where
        T: Collected,
    {
        #[cfg(clumsy_host)]
        self.check_groups(&members);
        // SAFETY: the caller of every collective upholds the shader record's
        // contract: each invocation of the workgroup reaches this call.
        #[cfg(clumsy_spirv)]
        unsafe {
            super::native::open(self.values.get().map(Collected::words), size_of::<T>() > 4)
        };
        let results = self.map_slots(
            #[inline(always)]
            |lane, value| {
                let mask = Width::<LANES>::mask_bits(members.slot(lane).expect("missing subgroup membership mask"));
                op(lane, value, mask)
            },
        );
        // SAFETY: as for the opening call.
        #[cfg(clumsy_spirv)]
        unsafe {
            super::native::close()
        };
        results
    }
    // Preserve the domain outside the callback's control flow, including when
    // it contains a native collective. Reconstructing Option tags loses that
    // invariant across convergent calls and loop-carried payloads in LLVM.
    #[inline(always)]
    fn map_slots<U: Copy>(self, f: impl Fn(u32, T) -> U) -> SubgroupValue<U, LANES> {
        SubgroupValue::from_slots(
            #[inline(always)]
            |lane| {
                self.slot(lane).map(
                    #[inline(always)]
                    |value| f(lane, value),
                )
            },
        )
    }
    /// Evaluate one lane-local value. CPU calls f for lanes 0..LANES; each GPU
    /// work-item calls it once for its physical lane. Use from_mask or from_prefix for partial subgroups.
    #[inline(always)]
    pub fn from_fn(f: impl Fn(u32) -> T) -> Self {
        super::check_native::<LANES>();
        Self::from_slots(
            #[inline(always)]
            |lane| Slot::new(f(lane)),
        )
    }
    /// Evaluate f for the first ACTIVE lanes of the native extent.
    /// A full compile-time domain uses unconditional construction; a smaller
    /// domain leaves the remaining lanes inactive without changing native width.
    #[inline(always)]
    pub fn from_prefix<const ACTIVE: usize>(f: impl Fn(u32) -> T) -> Self {
        const {
            assert!(ACTIVE <= LANES);
        }
        if ACTIVE == LANES {
            Self::from_fn(f)
        } else {
            Self::from_mask(
                Width::<LANES>::mask_from_bits(const { ((1u128 << ACTIVE) - 1) as u64 }),
                f,
            )
        }
    }
    /// Evaluate f only for named lanes. The mask is a common physical-lane domain,
    /// not a hardware active-mask query. GPU callers must supply the actual domain.
    #[inline(always)]
    pub fn from_mask(executing: LaneMask<LANES>, f: impl Fn(u32) -> T) -> Self {
        super::check_native::<LANES>();
        let executing = Width::<LANES>::mask_bits(executing);
        // A shader subgroup has 32 lanes, and a shader need not have wider integers.
        #[cfg(clumsy_spirv)]
        let executing = executing as u32;
        Self::from_slots(
            #[inline(always)]
            |lane| {
                if executing & (1 << lane) != 0 {
                    Slot::new(f(lane))
                } else {
                    Slot::empty()
                }
            },
        )
    }
    #[inline(always)]
    pub fn splat(value: T) -> Self {
        Self::from_fn(
            #[inline(always)]
            |_| value,
        )
    }
    /// Repeat a value in the first ACTIVE lanes, retaining the native extent.
    #[inline(always)]
    pub fn splat_prefix<const ACTIVE: usize>(value: T) -> Self {
        Self::from_prefix::<ACTIVE>(
            #[inline(always)]
            |_| value,
        )
    }
    #[inline(always)]
    pub fn map<U: Copy>(self, f: impl Fn(T) -> U) -> SubgroupValue<U, LANES> {
        self.map_slots(
            #[inline(always)]
            |_, value| f(value),
        )
    }
    /// Combine matching executing domains. Restrict operands explicitly first
    /// when their domains differ; a missing value is not an implicit zero.
    #[inline(always)]
    pub fn zip<U: Copy, V: Copy>(
        self,
        other: SubgroupValue<U, LANES>,
        f: impl Fn(T, U) -> V,
    ) -> SubgroupValue<V, LANES> {
        SubgroupValue::from_slots(
            #[inline(always)]
            |lane| self.slot(lane).zip(other.slot(lane), &f),
        )
    }
    /// Retain lanes with a true predicate. A predicate must exist at each live
    /// input lane; restricted-out values never execute later maps/collectives.
    #[inline(always)]
    pub fn restrict(self, predicate: SubgroupValue<bool, LANES>) -> Self {
        Self::from_slots(
            #[inline(always)]
            |lane| self.slot(lane).restrict(predicate.slot(lane)),
        )
    }
    /// Run a lane-local terminal operation only for live values. Cross-lane
    /// memory dependencies require explicit phases and synchronization, not
    /// reliance on the CPU's sequential iteration order.
    /// A generic callback is not necessarily inlined transitively. For large
    /// fragment/epilogue closures, inspect native calls and local arrays as well
    /// as register spills; see [callback
    /// boundaries](crate::workgroup::WorkgroupValue#code-generation-and-callback-boundaries).
    #[inline(always)]
    pub fn for_each(self, mut f: impl FnMut(u32, T)) {
        cfg_if::cfg_if! {
            if #[cfg(not(clumsy_host))] {
                if let Some(value) = self.values.get() { f(super::lane_id(), value); }
            }
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_host)] {
                for (lane, slot) in self.values.iter().enumerate() { if let Some(value) = slot.get() { f(lane as u32, value); } }
            }
        }
    }
    /// Mutate live lane-local state in place. The callback must not perform
    /// cross-lane collectives; collect peers before entering this phase.
    #[inline(always)]
    pub fn for_each_mut(&mut self, mut f: impl FnMut(u32, &mut T)) {
        cfg_if::cfg_if! {
            if #[cfg(not(clumsy_host))] {
                self.values.with_mut(#[inline(always)] |value|f(super::lane_id(), value));
            } else {
                for (lane, slot) in self.values.iter_mut().enumerate() { slot.with_mut(#[inline(always)] |value|f(lane as u32, value)); }
            }
        }
    }
    /// Mutate lane-local state using an operand with the same executing domain.
    /// This has the same phase/collective restrictions as for_each_mut.
    /// NVPTX and AMDGPU check domain equality only under debug assertions; an
    /// executing lane whose operand has no value panics on every target.
    #[inline(always)]
    pub fn zip_mut<U: Copy>(&mut self, other: SubgroupValue<U, LANES>, mut f: impl FnMut(u32, &mut T, U)) {
        cfg_if::cfg_if! {
            if #[cfg(not(clumsy_host))] {
                crate::device_assert!(self.values.active() == other.values.active(), "SubgroupValue::zip_mut");
                self.values.with_mut(#[inline(always)] |value|f(super::lane_id(), value, other.values.expect("subgroup operand has no value")));
            } else {
                for (lane, slot) in self.values.iter_mut().enumerate() {
                    assert!(slot.active() == other.values[lane].active(), "subgroup operands have different executing lanes");
                    slot.with_mut(#[inline(always)] |value|f(lane as u32, value, other.values[lane].expect("subgroup operand has no value")));
                }
            }
        }
    }
    /// Store one selected lane, not all lanes to the same destination.
    /// Uses the destination's Memory store contract; raw writable pointers and
    /// descriptor-backed handles share this operation. T must be a MemoryValue.
    /// # Safety
    /// The selected lane must execute this call with a valid, aligned writable
    /// destination satisfying Memory::store, including its GPU transfer alignment.
    /// Other subgroups/work-items must not conflict. No memory allocation,
    /// initialization of other elements, or synchronization is implied.
    #[inline(always)]
    pub unsafe fn write_lane(self, output: impl crate::memory::Memory<T, Access: crate::memory::Writable>, lane: u32)
    where
        T: crate::memory::MemoryValue,
    {
        assert!(lane < LANES as u32, "invalid selected subgroup lane");
        cfg_if::cfg_if! {
            if #[cfg(not(clumsy_host))] {
                if super::lane_id() != lane { return; }
            }
        }
        unsafe {
            output.store(self.slot(lane).expect("selected subgroup lane has no value"));
        }
    }
    cfg_if::cfg_if! {
        if #[cfg(clumsy_host)] {
            #[inline(always)]
            fn check_groups(&self, members: &SubgroupValue<LaneMask<LANES>,LANES>) {
        let mut checked = 0u64;
        for lane in 0..LANES {
            if self.values[lane].is_none() || checked & (1 << lane) != 0 { continue; }
            let mask_value = members.values[lane].expect("missing subgroup membership mask");
            let mask = Width::<LANES>::mask_bits(mask_value);
            assert!(mask & (1 << lane) != 0, "caller lane {lane} is absent from member mask {mask:#x}");
            let mut remaining = mask;
            while remaining != 0 {
                let peer = remaining.trailing_zeros() as usize; remaining &= remaining - 1;
                assert!(self.values[peer].is_some(), "member lane {peer} does not execute the collective");
                assert_eq!(members.values[peer].get(), Some(mask_value), "inconsistent membership for lanes {lane}/{peer}");
            }
            // All members are live and agree, so this group needs no further checks.
            checked |= mask;
        }
    }
        }
    }
}
impl<const LANES: usize> SubgroupValue<bool, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    /// Choose lane-wise, reading only the selected operand at each live predicate.
    /// Missing selected values panic instead of becoming usable inactive results.
    #[inline(always)]
    pub fn select<T: Copy>(self, yes: SubgroupValue<T, LANES>, no: SubgroupValue<T, LANES>) -> SubgroupValue<T, LANES> {
        SubgroupValue::from_slots(
            #[inline(always)]
            |lane| {
                self.slot(lane).map(
                    #[inline(always)]
                    |p| if p { yes.slot(lane) } else { no.slot(lane) }.expect("selected subgroup operand has no value"),
                )
            },
        )
    }
}

// Full PTX segment/clamp calculation, separate from source participation checks.
// https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-shfl-sync
cfg_if::cfg_if! {
    if #[cfg(not(clumsy_cuda))] {
        fn source(lane: u32, operand: u32, control: u32, mode: ShuffleMode) -> (u32, bool) {
    let b = (operand & 31) as i32; let segment = (control >> 8) & 31;
    let min = lane & segment; let max = min | ((control & 31) & !segment);
    let (peer, valid) = match mode {
        ShuffleMode::Index => { let p = min | ((b as u32) & !segment); (p as i32, p <= max) },
        ShuffleMode::Up => { let p = lane as i32 - b; (p, p >= max as i32) },
        ShuffleMode::Down => { let p = lane + b as u32; (p as i32, p <= max) },
        ShuffleMode::Xor => { let p = lane ^ b as u32; (p as i32, p <= max) },
    };
    (if valid { peer as u32 } else { lane }, valid)
}
    }
}
#[cfg(not(clumsy_cuda))]
#[inline(always)]
fn portable_source<const LANES: usize, const W: u32>(lane: u32, operand: u32, mode: ShuffleMode) -> u32 {
    let b = operand & (LANES as u32 - 1);
    let base = lane & !(W - 1);
    let max = base + W - 1;
    match mode {
        ShuffleMode::Index => base | (b & (W - 1)),
        ShuffleMode::Up => {
            if b <= lane - base {
                lane - b
            } else {
                lane
            }
        }
        ShuffleMode::Down => {
            if b <= max - lane {
                lane + b
            } else {
                lane
            }
        }
        ShuffleMode::Xor => {
            let peer = lane ^ b;
            if peer <= max { peer } else { lane }
        }
    }
}
macro_rules! shuffle_method {
    ($name:ident, $mode:ident) => {
        /// Shuffle with power-of-two shuffle segments; masks and source operands may vary
        /// per lane. Scalar/common operands use SubgroupValue::splat.
        /// # Safety
        /// Every named lane must execute with the same mask/mode and a live named
        /// source. AMD members must execute convergently, and a shader entry keeps
        /// the [workgroup rule](SubgroupValue#shader-entries). W is a power of two no
        /// greater than LANES; source operands wrap to the native lane extent.
        /// XOR retains the PTX rule permitting an earlier segment when b>=W.
        #[inline(always)]
        pub unsafe fn $name<const W: u32>(
            self,
            members: SubgroupValue<LaneMask<LANES>, LANES>,
            operand: SubgroupValue<u32, LANES>,
        ) -> Self {
            const {
                super::width::check_segment::<LANES, W>();
            }
            self.collective(
                members,
                #[inline(always)]
                |lane, value, mask| {
                    let b = operand.slot(lane).expect("missing subgroup source operand");
                    unsafe { collective::shuffle::<T, LANES, W>(&self, lane, value, mask, b, ShuffleMode::$mode) }
                },
            )
        }
    };
}
impl<T: ShuffleValue> SubgroupValue<T, 32> {
    /// Full PTX b/c source controls plus the instruction's in-range predicate.
    /// It is NOT a source-participation predicate. Controls are masked to their
    /// PTX fields; out-of-range sources select self, inactive sources are errors.
    /// # Safety
    /// All lanes named in each membership mask must execute this typed operation
    /// with the same mode and mask. The portable domain excludes exited members.
    /// Different disjoint groups may use different masks; b/c can vary by lane.
    /// Every selected source must be a live member of the same group. CPU checks
    /// these invariants; CUDA follows PTX (SM70+ for divergent disjoint groups).
    /// A shader entry keeps the [workgroup rule](SubgroupValue#shader-entries).
    /// AMD32 implements the same source controls with convergent native exchange.
    /// This is register exchange, not a memory barrier or a workgroup collective.
    #[inline(always)]
    pub unsafe fn shuffle_control(
        self,
        members: SubgroupValue<LaneMask<32>, 32>,
        operand: SubgroupValue<u32, 32>,
        control: SubgroupValue<u32, 32>,
        mode: ShuffleMode,
    ) -> (Self, SubgroupValue<bool, 32>) {
        let pairs = self.collective(
            members,
            #[inline(always)]
            |lane, value, mask| {
                let b = operand.slot(lane).expect("missing subgroup source operand");
                let c = control.slot(lane).expect("missing subgroup clamp operand");
                unsafe { collective::control(&self, lane, value, mask, b, c, mode) }
            },
        );
        (
            pairs.map(
                #[inline(always)]
                |p| p.0,
            ),
            pairs.map(
                #[inline(always)]
                |p| p.1,
            ),
        )
    }
}
macro_rules! shuffle_fold_method {
    ($name:ident,$shuffle:ident) => {
        /// Fold shuffle peers from offset until zero, using next for each step.
        /// Combine current value first and peer second.
        /// Each step retains the executing domain. Zero performs no shuffle.
        /// The caller chooses the tree; floating-point operations are not reordered.
        /// Down-shuffle out-of-range peers retain self, so only appropriate group
        /// leaders hold a complete reduction. No result broadcast is added.
        /// # Safety
        /// Every named lane must supply the same offsets and obey the selected
        /// shuffle's membership/source contract at every step. In a shader
        /// entry every invocation of the workgroup supplies them, lanes without
        /// a value included, as the [workgroup rule](SubgroupValue#shader-entries)
        /// requires. The combine and next callbacks must not perform collectives.
        #[inline(always)]
        pub unsafe fn $name<const W: u32>(
            mut self,
            members: SubgroupValue<LaneMask<LANES>, LANES>,
            mut offset: u32,
            next: impl Fn(u32) -> u32,
            combine: impl Fn(T, T) -> T,
        ) -> Self {
            const {
                super::width::check_segment::<LANES, W>();
            }
            while offset != 0 {
                let peer = unsafe { self.$shuffle::<W>(members, SubgroupValue::splat(offset)) };
                self.zip_mut(
                    peer,
                    #[inline(always)]
                    |_, value, peer| *value = combine(*value, peer),
                );
                offset = next(offset);
            }
            self
        }
    };
}
impl<T: ShuffleValue, const LANES: usize> SubgroupValue<T, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    shuffle_method!(shuffle, Index);
    shuffle_method!(shuffle_up, Up);
    shuffle_method!(shuffle_down, Down);
    shuffle_method!(shuffle_xor, Xor);
    shuffle_fold_method!(fold_shuffle_down, shuffle_down);
    shuffle_fold_method!(fold_shuffle_xor, shuffle_xor);

    /// Complete-wave ascending XOR tree with a result only in lane zero.
    /// The caller must supply a full domain and converge through every step.
    #[cfg(clumsy_hip)]
    #[inline(always)]
    pub(crate) unsafe fn fold_first(self, combine: impl Fn(T, T) -> T) -> Self {
        super::check_native::<LANES>();
        let value = self.values.expect("first-lane reduction requires every lane");
        let result = unsafe { super::native::fold_first::<LANES, T>(value, combine) };
        Self {
            values: if super::lane_id() == 0 {
                Slot::new(result)
            } else {
                Slot::empty()
            },
        }
    }

    /// Bitwise matching, including distinct signed zeros and exact NaN payloads.
    /// Requires SM70+ on CUDA. Returns a lane-varying membership mask.
    /// # Safety
    /// Every named lane must execute with an agreeing mask. AMD members must
    /// execute convergently, and a shader entry keeps the
    /// [workgroup rule](SubgroupValue#shader-entries); the CPU validates the
    /// membership contract.
    #[inline(always)]
    pub unsafe fn match_any(
        self,
        members: SubgroupValue<LaneMask<LANES>, LANES>,
    ) -> SubgroupValue<LaneMask<LANES>, LANES> {
        self.collective(
            members,
            #[inline(always)]
            |_, value, mask| Width::<LANES>::mask_from_bits(unsafe { collective::match_any(&self, value, mask) }),
        )
    }
    /// Returns (member mask, true) only when all group values match bitwise;
    /// otherwise (0, false). Requires SM70+ on CUDA.
    /// # Safety
    /// The same group/execution contract as match_any applies.
    #[inline(always)]
    pub unsafe fn match_all(
        self,
        members: SubgroupValue<LaneMask<LANES>, LANES>,
    ) -> (SubgroupValue<LaneMask<LANES>, LANES>, SubgroupValue<bool, LANES>) {
        let pairs = self.collective(
            members,
            #[inline(always)]
            |_, value, mask| {
                let (bits, all) = unsafe { collective::match_all(&self, value, mask) };
                (Width::<LANES>::mask_from_bits(bits), all)
            },
        );
        (
            pairs.map(
                #[inline(always)]
                |p| p.0,
            ),
            pairs.map(
                #[inline(always)]
                |p| p.1,
            ),
        )
    }
}
macro_rules! vote_method {
    ($name:ident, $op:ident) => {
        /// Group predicate reduction. Results are uniform within each group,
        /// not necessarily across the whole physical subgroup.
        /// # Safety
        /// ballot's execution and group contract applies.
        #[inline(always)]
        pub unsafe fn $name(self, members: SubgroupValue<LaneMask<LANES>, LANES>) -> SubgroupValue<bool, LANES> {
            self.collective(
                members,
                #[inline(always)]
                |_, value, mask| unsafe { collective::vote(&self, value, mask, Vote::$op) },
            )
        }
    };
}
impl<const LANES: usize> SubgroupValue<bool, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    /// Collect predicate bits at logical subgroup lane positions. The masks
    /// stay in a `SubgroupValue` so independently executing groups compose.
    /// # Safety
    /// Every named member must execute the same collective, agreeing on its mask.
    /// No exited members are modeled. CPU validates membership; GPUs require it.
    /// AMD members must execute convergently at the same native collective, and
    /// a shader entry keeps the [workgroup rule](SubgroupValue#shader-entries).
    /// Does not order memory. Scalar host subgroup::ballot is not used.
    #[inline(always)]
    pub unsafe fn ballot(
        self,
        members: SubgroupValue<LaneMask<LANES>, LANES>,
    ) -> SubgroupValue<LaneMask<LANES>, LANES> {
        self.collective(
            members,
            #[inline(always)]
            |_, value, mask| Width::<LANES>::mask_from_bits(unsafe { collective::ballot(&self, value, mask) }),
        )
    }
    vote_method!(any, Any);
    vote_method!(all, All);
    vote_method!(uniform, Uniform);
}
impl<const LANES: usize> SubgroupValue<u32, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    /// Lane IDs as varying values, not the scalar host lane_id() query.
    #[inline(always)]
    pub fn lanes() -> Self {
        Self::from_fn(
            #[inline(always)]
            |lane| lane,
        )
    }
}
impl<const LANES: usize> SubgroupValue<LaneMask<LANES>, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    /// The mask that names every lane, held by every lane: the members argument
    /// of a collective that spans the whole subgroup.
    #[inline(always)]
    pub fn full_mask() -> Self {
        Self::splat(Width::<LANES>::FULL_MASK)
    }
    /// Deterministic lowest member and per-lane leader predicate. This explicitly
    /// defines the leader instead of claiming native elect.sync chooses the same
    /// unspecified lane. Works on SM89 without an SM90 instruction.
    /// # Safety
    /// The membership masks in self must describe its executing domains exactly.
    #[inline(always)]
    pub unsafe fn elect_first(self) -> (SubgroupValue<u32, LANES>, SubgroupValue<bool, LANES>) {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_host)] {
                self.check_groups(&self);
            }
        }
        let pairs = SubgroupValue::from_slots(
            #[inline(always)]
            |lane| {
                self.slot(lane).map(
                    #[inline(always)]
                    |m| {
                        let bits = Width::<LANES>::mask_bits(m);
                        // A shader subgroup has 32 lanes, and a shader need not have wider integers.
                        #[cfg(clumsy_spirv)]
                        let bits = bits as u32;
                        let first = bits.trailing_zeros();
                        (first, first == lane)
                    },
                )
            },
        );
        (
            pairs.map(
                #[inline(always)]
                |p| p.0,
            ),
            pairs.map(
                #[inline(always)]
                |p| p.1,
            ),
        )
    }
    /// Memory-ordering barrier for each group named in self. CPU phases have
    /// already completed and this validates membership only; it cannot detect
    /// GPU races or emulate the hardware scheduler. Never use inside a lane closure.
    /// # Safety
    /// Every named lane must execute this sync with an agreeing mask. Memory
    /// lifetimes and aliasing remain caller obligations. Not a workgroup barrier.
    /// AMD requires convergent members; the native barrier does not reconverge
    /// missing members from divergent paths. Release/acquire fences order memory.
    #[inline(always)]
    pub unsafe fn sync(self) {
        unsafe { collective::sync(self) }
    }
}
#[allow(
    unused_macros,
    reason = "SM80-only native reductions; CPU retains the reference implementation"
)]
macro_rules! reduce_methods {
    ($t:ty, $min:ident, $max:ident) => {
        impl<const LANES:usize> SubgroupValue<$t,LANES> where Width<LANES>:SubgroupWidth {
            reduce_methods!(@method reduce_add, Add);
            reduce_methods!(@method reduce_min, $min);
            reduce_methods!(@method reduce_max, $max);
            reduce_methods!(@method reduce_and, And);
            reduce_methods!(@method reduce_or, Or);
            reduce_methods!(@method reduce_xor, Xor);
        }
    };
    (@method $name:ident, $op:ident) => {
        /// 32-bit integer group reduction. SM80+ uses redux; AMD uses a sequence
        /// of native broadcasts over the executing wave. Add wraps at 32 bits.
        /// There is no implicit floating-point tree substitution.
        /// # Safety
        /// The same execution/membership contract as ballot applies.
        #[inline(always)]
        pub unsafe fn $name(self, members: SubgroupValue<LaneMask<LANES>,LANES>) -> Self {
            self.collective(members, #[inline(always)] |lane,value,mask| unsafe {collective::reduce(&self,lane,value,mask,Reduction::$op)})
        }
    };
}
cfg_if::cfg_if! {
    if #[cfg(any(not(clumsy_cuda),target_feature="sm_80"))] {
        reduce_methods!(u32, UMin, UMax); reduce_methods!(i32, Min, Max);
    }
}

macro_rules! binary_operator {
    ($trait:ident, $method:ident) => {
        impl<T: Copy + core::ops::$trait<U>, U: Copy, const LANES: usize> core::ops::$trait<SubgroupValue<U, LANES>>
            for SubgroupValue<T, LANES>
        where
            Width<LANES>: SubgroupWidth,
            <T as core::ops::$trait<U>>::Output: Copy,
        {
            type Output = SubgroupValue<<T as core::ops::$trait<U>>::Output, LANES>;
            #[inline(always)]
            fn $method(self, rhs: SubgroupValue<U, LANES>) -> Self::Output {
                self.zip(
                    rhs,
                    #[inline(always)]
                    |a, b| a.$method(b),
                )
            }
        }
    };
}
binary_operator!(Add, add);
binary_operator!(Sub, sub);
binary_operator!(Mul, mul);
binary_operator!(BitAnd, bitand);
binary_operator!(BitOr, bitor);
binary_operator!(BitXor, bitxor);
impl<T: Copy + core::ops::Not, const LANES: usize> core::ops::Not for SubgroupValue<T, LANES>
where
    Width<LANES>: SubgroupWidth,
    T::Output: Copy,
{
    type Output = SubgroupValue<T::Output, LANES>;
    #[inline(always)]
    fn not(self) -> Self::Output {
        self.map(
            #[inline(always)]
            |v| !v,
        )
    }
}
