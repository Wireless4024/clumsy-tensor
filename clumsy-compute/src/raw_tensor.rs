//! Nonowning tensor views over the existing Memory and element Layout contracts.
//!
//! Construction moves a handle and layout, not tensor values. All accesses are
//! unsafe: a descriptor does not prove initialization, lifetime, alignment, shape
//! agreement or nonoverlap. Memory controls access permission and address space;
//! no new pointer hierarchy, allocator or autograd state lives here. An explicit
//! unsafe indexed() borrow supplies the reference-based indexing contract.
//!
//! One traversal owns IO and work distribution; operations own scalar/vector values.
//! CPU uses its existing unaligned/SIMD path; GPU targets use grid-stride
//! workers. GPU packet IO needs a whole-run alignment and width proof;
//! otherwise pointwise mapping uses scalar IO.
//!
//! ```
//! use clumsy_compute::{RawTensor, Contiguous, ops::Add};
//! let a = [1u32, 2, 3, 4, 5]; let b = [10u32; 5]; let mut output = [0u32; 5];
//! let a = RawTensor::from_raw_parts(a.as_ptr(), Contiguous::new(5));
//! let b = RawTensor::from_raw_parts(b.as_ptr(), Contiguous::new(5));
//! let out = RawTensor::from_raw_parts_mut(output.as_mut_ptr(), Contiguous::new(5));
//! unsafe { a.map2(&b, &out, &Add); }
//! assert_eq!(output, [11, 12, 13, 14, 15]);
//! unsafe { out.generate(|i| i as u32); }
//! assert_eq!(output, [0, 1, 2, 3, 4]);
//! ```
//! ```compile_fail
//! use clumsy_compute::{RawTensor, Contiguous};
//! let values = [0u32; 4];
//! let out = RawTensor::from_raw_parts(values.as_ptr(), Contiguous::new(4));
//! unsafe { out.fill(3); } // Read-only Memory cannot write.
//! ```
use crate::{
    Contiguous,
    Layout,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
        Writable,
    },
};
use core::marker::PhantomData;

pub(crate) mod mapping;
pub use mapping::{
    InlineSchedule,
    MapWork,
    plan_inline_strided,
    plan_strided,
};
mod collection;
pub use collection::{
    RawTensorCollection,
    TensorStrides,
};
mod indexing;
pub use indexing::BorrowedRawTensor;

/// A Copy handle and its element-stride layout. No heap allocation or backend dispatch.
/// Layout offsets are relative to the supplied effective memory position.
#[repr(C)]
pub struct RawTensor<T, L: Layout, M: Memory<T> = Global<T>> {
    memory: M,
    layout: L,
    element: PhantomData<fn(T) -> T>,
}
impl<T, L: Layout, M: Memory<T>> Clone for RawTensor<T, L, M> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, L: Layout, M: Memory<T>> Copy for RawTensor<T, L, M> {}
impl<T, L: Layout, M: Memory<T>> RawTensor<T, L, M> {
    /// Describe memory without accessing it or validating a future unsafe access.
    #[inline(always)]
    pub const fn new(memory: M, layout: L) -> Self {
        Self {
            memory,
            layout,
            element: PhantomData,
        }
    }
    pub fn memory(&self) -> &M {
        &self.memory
    }
    pub fn layout(&self) -> &L {
        &self.layout
    }
    pub fn numel(&self) -> usize {
        self.layout.numel()
    }
    pub fn is_empty(&self) -> bool {
        self.numel() == 0
    }
    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        self.memory.as_ptr()
    }
    #[inline(always)]
    pub fn as_mut_ptr(&self) -> *mut T
    where
        M::Access: Writable,
    {
        self.memory.as_mut_ptr()
    }
    pub fn into_parts(self) -> (M, L) {
        (self.memory, self.layout)
    }
    pub fn read_only(self) -> RawTensor<T, L, M::ReadOnly> {
        RawTensor::new(self.memory.read_only(), self.layout)
    }

    /// Read a logical element as an owned value, never a reference into memory.
    /// # Safety
    /// Valid layout/count, index in range and offset fits usize. The selected
    /// element satisfies Memory::load's initialization, alignment and access rules.
    pub unsafe fn read(&self, index: usize) -> T
    where
        T: MemoryValue,
    {
        let [at] = crate::element::offsets_unchecked(
            index,
            &self.layout,
            #[inline(always)]
            |axis| [self.layout.stride_unchecked(axis)],
        );
        self.memory.get(at)
    }
    /// Write one element without reading its old contents.
    /// # Safety
    /// Valid layout/count and in-range index; the selected offset fits usize and
    /// satisfies Memory::store's writable extent, alignment and alias obligations.
    pub unsafe fn write(&self, index: usize, value: T)
    where
        T: MemoryValue,
        M::Access: Writable,
    {
        let [at] = crate::element::offsets_unchecked(
            index,
            &self.layout,
            #[inline(always)]
            |axis| [self.layout.stride_unchecked(axis)],
        );
        self.memory.set(at, value);
    }
}
impl<T, L: Layout> RawTensor<T, L> {
    pub const fn from_raw_parts(pointer: *const T, layout: L) -> Self {
        Self::new(Global::new(pointer), layout)
    }
}
impl<T, L: Layout> RawTensor<T, L, Global<T, ReadWrite>> {
    pub const fn from_raw_parts_mut(pointer: *mut T, layout: L) -> Self {
        Self::new(Global::new_mut(pointer), layout)
    }
}

impl<T: MemoryValue, L: Layout, M: Memory<T>> RawTensor<T, L, M> {
    /// Bit-preserving logical copy into dense output; never reads the destination.
    /// Each worker copies its selected elements through Memory::copy_to, without
    /// materializing T or changing the scalar traversal's work distribution.
    /// # Safety
    /// map_scalar's complete shape, memory, execution and disjointness contract.
    /// This is not memmove; exact identity is a caller-handled no-op.
    #[inline(always)]
    pub unsafe fn copy_to(&self, output: &RawTensor<T, Contiguous, impl Memory<T, Access: Writable>>) {
        crate::device_assume!(self.numel() == output.numel(), "RawTensor::map_count");
        mapping::copy(&self.memory, &output.memory, &self.layout);
    }
    /// Deferred flat binary mapping with byte cursors, without layout projection
    /// or packing. Planning inspects the count and runtime facts only.
    /// # Execution safety
    /// map2_scalar's contracts apply and both inputs are contiguous.
    #[inline(always)]
    pub fn map2_contiguous<U: MemoryValue, R: Layout, B: MemoryValue>(
        self,
        rhs: RawTensor<B, R, impl Memory<B>>,
        output: RawTensor<U, Contiguous, impl Memory<U, Access: Writable>>,
        op: impl crate::ops::BinaryOp<T, B, Output = U>,
    ) -> impl crate::work::LazyWork<Output = ()> {
        let numel = self.numel();
        let policy = crate::work::MapPolicy::Contiguous {
            input_bytes: size_of::<T>(),
            output_bytes: size_of::<U>(),
        };
        crate::work::LazyFnWork::new(
            #[inline(always)]
            move || unsafe {
                crate::device_assume!(numel == rhs.numel() && numel == output.numel(), "RawTensor::map_count");
                let mut scratch = core::mem::MaybeUninit::uninit();
                let scratch = scratch.as_mut_ptr();
                // Equal-width inputs share a byte cursor; differing widths use typed element offsets.
                if size_of::<T>() == size_of::<B>() {
                    mapping::linear_bytes(
                        numel,
                        size_of::<T>(),
                        size_of::<U>(),
                        #[inline(always)]
                        |at, [a, b]| {
                            op.scalar_into(
                                self.memory.offset_by(a),
                                rhs.memory.offset_by(b),
                                output.memory.offset_by(at),
                                scratch,
                            );
                        },
                    );
                } else {
                    mapping::linear(
                        numel,
                        #[inline(always)]
                        |i| {
                            op.scalar_into(
                                self.memory.offset_elements(i),
                                rhs.memory.offset_elements(i),
                                output.memory.offset_elements(i),
                                scratch,
                            );
                        },
                    );
                }
            },
            move |context: &crate::launch::LaunchContext<'_>| policy.plan(numel as u64, context),
        )
    }
    /// Deferred general strided binary mapping with usize storage offsets.
    /// Rank and count have no inline-metadata or signed-32-bit restriction.
    /// # Execution safety
    /// map2_scalar's complete shape, memory and execution contracts apply.
    #[inline(always)]
    pub fn map2_strided<U: MemoryValue, R: Layout, B: MemoryValue>(
        self,
        rhs: RawTensor<B, R, impl Memory<B>>,
        output: RawTensor<U, Contiguous, impl Memory<U, Access: Writable>>,
        op: impl crate::ops::BinaryOp<T, B, Output = U>,
    ) -> impl crate::work::LazyWork<Output = ()> {
        let numel = self.numel();
        let policy = crate::work::MapPolicy::Strided {
            rank: self.layout.rank(),
        };
        crate::work::LazyFnWork::new(
            #[inline(always)]
            move || unsafe {
                mapping::check_shapes(&self.layout, &rhs.layout);
                crate::device_assume!(numel == output.numel(), "RawTensor::map_count");
                let mut scratch = core::mem::MaybeUninit::uninit();
                let scratch = scratch.as_mut_ptr();
                mapping::scalar_bounded(
                    &self.layout,
                    #[inline(always)]
                    |axis| [self.layout.stride_unchecked(axis), rhs.layout.stride_unchecked(axis)],
                    #[inline(always)]
                    |at, [a, b]| {
                        op.scalar_into(
                            self.memory.offset_elements(a),
                            rhs.memory.offset_elements(b),
                            output.memory.offset_elements(at),
                            scratch,
                        );
                    },
                );
            },
            move |context: &crate::launch::LaunchContext<'_>| policy.plan(numel as u64, context),
        )
    }
    /// Deferred inline-strided mapping with a selected shared traversal schedule.
    /// Construction moves descriptors only; launch_plan does not access tensor values.
    /// CPU execution maps the calling thread's share row by row in index order,
    /// whatever the schedule.
    ///
    /// # Execution safety
    /// Before LazyWork::execute, map2_scalar's memory and shape contracts hold.
    /// Rank is at most six; count and nonempty dimensions fit positive i32.
    /// The supplied planes equal element::prepare_divisor for every active axis.
    /// Input strides/offsets retain usize width. CUDA/HIP use the returned
    /// schedule's geometry; fixed tiles require their full coverage grid.
    /// Shaders stride over tiles and permit a cap; the final counter advance
    /// must fit u32. CPU invokes once per share of its launch.
    #[inline(always)]
    pub fn map2_inline_strided<U: MemoryValue, R: Layout, B: MemoryValue>(
        self,
        rhs: RawTensor<B, R, impl Memory<B>>,
        output: RawTensor<U, Contiguous, impl Memory<U, Access: Writable>>,
        divisors: [&[u32; 6]; 2],
        schedule: InlineSchedule,
        op: impl crate::ops::BinaryOp<T, B, Output = U>,
    ) -> impl crate::work::LazyWork<Output = ()> {
        let lhs_layout = self.layout;
        let rhs_layout = rhs.layout;
        output.generate_inline_strided_into::<2, 0, usize>(
            lhs_layout,
            #[inline(always)]
            move |axis| unsafe { [lhs_layout.stride_unchecked(axis), rhs_layout.stride_unchecked(axis)] },
            divisors,
            schedule,
            #[inline(always)]
            move |[a, b], destination| unsafe {
                let mut scratch = core::mem::MaybeUninit::uninit();
                op.scalar_into(
                    self.memory.offset_elements(a),
                    rhs.memory.offset_elements(b),
                    destination,
                    scratch.as_mut_ptr(),
                );
            },
        )
    }
}

impl<T: MemoryValue, M: Memory<T, Access: Writable>> RawTensor<T, Contiguous, M> {
    /// Deferred inline-strided generation from N independently projected inputs.
    /// The callback owns input reads, allowing mixed types and selected-only IO.
    /// RANK == 0 uses the domain rank; a nonzero RANK specializes its projection.
    /// Construction and planning do not read tensor values or execute the callback.
    /// Pass a constant schedule through the inlined call chain, not a runtime
    /// selector or opaque callback. Native grid-stride planning defaults to four
    /// blocks per SM; plan_inline_strided accepts a caller's device-specific cap.
    ///
    /// # Execution safety
    /// The domain count equals this dense output's count. Its rank is at most six,
    /// and its count/dimensions fit positive i32 (empty work is allowed).
    /// Divisors and offset arithmetic satisfy element::prepared_offsets for O.
    /// The callback's input reads and this output satisfy generate's storage and
    /// independence contracts. Native GPU execution uses the selected schedule's
    /// geometry; CPU invokes once per share of its launch. The final grid-stride
    /// counter advance must fit u32; the returned plan preserves this bound.
    #[inline(always)]
    pub fn generate_inline_strided<const N: usize, const RANK: usize, O>(
        self,
        domain: impl Layout,
        strides: impl Fn(usize) -> [O; N],
        divisors: [&[u32; 6]; 2],
        schedule: InlineSchedule,
        value: impl Fn([O; N]) -> T,
    ) -> impl crate::work::LazyWork<Output = ()>
    where
        O: Copy + Default + TryFrom<u32> + core::ops::AddAssign + core::ops::Mul<Output = O>,
    {
        self.generate_inline_strided_into::<N, RANK, O>(
            domain,
            strides,
            divisors,
            schedule,
            #[inline(always)]
            move |offsets, destination| unsafe {
                destination.store(value(offsets));
            },
        )
    }
    /// Inline-strided generation without materializing an output value.
    /// generate_inline_strided's execution contract applies; each callback must
    /// initialize its destination and must not access other destinations.
    #[inline(always)]
    pub fn generate_inline_strided_into<const N: usize, const RANK: usize, O>(
        self,
        domain: impl Layout,
        strides: impl Fn(usize) -> [O; N],
        divisors: [&[u32; 6]; 2],
        schedule: InlineSchedule,
        op: impl Fn([O; N], M),
    ) -> impl crate::work::LazyWork<Output = ()>
    where
        O: Copy + Default + TryFrom<u32> + core::ops::AddAssign + core::ops::Mul<Output = O>,
    {
        mapping::inline_strided::<N, RANK, O>(
            domain,
            strides,
            divisors,
            schedule,
            #[inline(always)]
            move |at, offsets| {
                op(offsets, self.memory.offset_elements(at));
            },
        )
    }
    /// Visit each dense output destination without materializing its value.
    /// # Safety
    /// generate's storage/execution contract applies. Each callback initializes
    /// its destination before returning and must not access other destinations.
    #[inline(always)]
    pub unsafe fn generate_into(&self, op: impl Fn(usize, M)) {
        mapping::generate_into(&self.memory, self.numel(), op);
    }
    /// Generate one value per logical position, without a dummy input or old-value
    /// read. The closure receives a logical index, not a byte/storage offset.
    /// # Safety
    /// Output covers numel writable T elements with no conflicting accesses.
    /// GPU uses a nonzero one-dimensional stride; CPU invokes once per share of
    /// its launch. The closure permits independent execution. All extents and
    /// final increments fit usize.
    #[inline(always)]
    pub unsafe fn generate(&self, op: impl Fn(usize) -> T) {
        mapping::generate(&self.memory, self.numel(), op);
    }
    /// Fill through the same output-only traversal, preserving value bits.
    /// # Safety
    /// generate's output and execution requirements apply.
    #[inline(always)]
    pub unsafe fn fill(&self, value: T) {
        self.generate(
            #[inline(always)]
            |_| value,
        );
    }
}

// Each row describes the public methods and extra operands for one arity.
// The methods keep projection, IO selection and scheduling in mapping.
macro_rules! mapping_methods {
    (
        $arity:literal, $operation:ident => $mapper:ident;
        map: $map:ident, scalar: $scalar:ident [$($scalar_attr:meta),*],
        into: $into:ident, work: $work:ident => $work_error:literal;
        inputs: [$($input:ident: $layout:ident => $offset:ident),*];
        packets: $packets:tt
    ) => {
        impl<T: MemoryValue, L: Layout, M: Memory<T>> RawTensor<T, L, M> {
            /// Explicit scalar mapping, also available for types without SIMD support.
            /// All input coordinates are decoded together, with independent strides.
            /// # Safety
            /// Inputs have the same logical shape and describe the full output count.
            /// Each selected T is readable; output covers that many writable U values,
            /// disjoint from inputs/metadata. Read-only inputs may overlap each other.
            /// All element and byte extents fit usize/isize; GPU accesses are naturally
            /// aligned. One-dimensional GPU grid-stride workers use identical descriptors;
            /// CPU invokes once per share of its launch, with those same descriptors.
            /// The callback permits independent, race-free evaluations.
            /// Empty work touches no payload. No implicit broadcasting or dtype conversion.
            $(#[$scalar_attr])*
            pub unsafe fn $scalar<U: MemoryValue, $($layout: Layout),*>(
                &self,
                $($input: &RawTensor<T, $layout, impl Memory<T>>,)*
                output: &RawTensor<U, Contiguous, impl Memory<U, Access: Writable>>,
                op: impl Fn(T $(, mapping_methods!(@element $input, T))*) -> U,
            ) {
                $(mapping::check_shapes(&self.layout, &$input.layout);)*
                crate::device_assume!(self.numel() == output.numel(), "RawTensor::map_count");
                mapping::scalar_bytes(
                    &self.layout,
                    #[inline(always)]
                    |axis| [self.layout.stride_unchecked(axis), $($input.layout.stride_unchecked(axis)),*],
                    size_of::<T>(),
                    size_of::<U>(),
                    #[inline(always)]
                    |at, [a, $($offset),*]| {
                        output.memory.set(at, op(self.memory.get(a) $(, $input.memory.get($offset))*));
                    },
                );
            }

            /// Scalar traversal retaining the named operation's destination-writing hook.
            /// Reuse one caller-owned workspace across this worker's sequential elements.
            /// The caller may select uniform configuration before invoking the traversal.
            /// # Safety
            /// map_scalar and scalar_into's contracts apply to every input. Scratch is
            /// exclusive to this worker, disjoint from tensors/metadata, and live throughout.
            /// This is not collective execution; no peer synchronization is inserted.
            #[inline(always)]
            pub unsafe fn $into<U: MemoryValue, $($layout: Layout,)* O: crate::ops::$operation<T, Output = U>>(
                &self,
                $($input: &RawTensor<T, $layout, impl Memory<T>>,)*
                output: &RawTensor<U, Contiguous, impl Memory<U, Access: Writable>>,
                op: &O,
                scratch: impl Memory<O::Scratch, Access = ReadWrite>,
            ) {
                $(mapping::check_shapes(&self.layout, &$input.layout);)*
                crate::device_assume!(self.numel() == output.numel(), "RawTensor::map_count");
                mapping::scalar_bytes(
                    &self.layout,
                    #[inline(always)]
                    |axis| [self.layout.stride_unchecked(axis), $($input.layout.stride_unchecked(axis)),*],
                    size_of::<T>(),
                    size_of::<U>(),
                    #[inline(always)]
                    |at, [a, $($offset),*]| {
                        op.scalar_into(
                            self.memory.offset_by(a),
                            $($input.memory.offset_by($offset),)*
                            output.memory.offset_by(at),
                            scratch,
                        );
                    },
                );
            }

            /// Checked GPU work from host-readable layout and handle alignment facts.
            /// Inputs share a shape but may use independent memory-handle types.
            /// No numerical input/output is read. The result is not an allocation proof.
            pub fn $work<U: MemoryValue, $($layout: Layout),*>(
                &self,
                $($input: &RawTensor<T, $layout, impl Memory<T>>,)*
                output: &RawTensor<U, Contiguous, impl Memory<U, Access: Writable>>,
            ) -> Result<MapWork, crate::launch::LaunchError> {
                if $(!self.layout.is_same_shape(&$input.layout) ||)* self.numel() != output.numel() {
                    return Err(crate::launch::LaunchError::InvalidWork($work_error));
                }
                mapping::typed_work::<T, U, $arity>(
                    &self.layout,
                    #[inline(always)]
                    |axis| [self.layout.stride(axis), $($input.layout.stride(axis)),*],
                )?
                .for_memories::<T, U>(&[&self.memory, $(&$input.memory),*], &output.memory)
            }

            /// Scalar/packet mapping using the shared IO-selection/traversal core.
            /// Read-only broadcast axes must already be explicitly expanded with zero strides.
            /// The operation's configuration is selected once before the traversal.
            /// COMPLEX operations keep packet IO with non-unrolled default lane arithmetic.
            /// # Safety
            /// map_scalar's complete requirements apply to all inputs. Operation vectors
            /// preserve scalar semantics and output lane count, independently of byte width.
            #[inline(always)]
            pub unsafe fn $map<U, $($layout: Layout),*>(
                &self,
                $($input: &RawTensor<T, $layout, impl Memory<T>>,)*
                output: &RawTensor<U, Contiguous, impl Memory<U, Access: Writable>>,
                op: &impl crate::ops::$operation<T, Output = U>,
            )
            where
                U: MemoryValue,
            {
                $(mapping::check_shapes(&self.layout, &$input.layout);)*
                crate::device_assume!(self.numel() == output.numel(), "RawTensor::map_count");
                op.unswitch(
                    #[inline(always)]
                    |op| unsafe {
                        mapping::$mapper::<T, U, false>(
                            op,
                            &self.memory,
                            $(&$input.memory,)*
                            &output.memory,
                            &self.layout,
                            #[inline(always)]
                            |axis| [self.layout.stride_unchecked(axis), $($input.layout.stride_unchecked(axis)),*],
                        )
                    },
                );
            }
        }
        mapping_methods!(@packets $packets, $operation, $mapper, $map, $work;
            [$($input: $layout),*]);
    };
    (@element $input:ident, $element:ty) => { $element };
    (@packets [], $($rest:tt)*) => {};
    (@packets [$packets:ident], $operation:ident, $mapper:ident, $map:ident, $work:ident;
        [$($input:ident: $layout:ident),*]) => {
        impl<T: MemoryValue, L: Layout, M: Memory<T>> RawTensor<T, L, M> {
            #[doc = concat!("Packet traversal after ", stringify!($work), " has established the GPU IO proof.")]
            /// Uses the same mapper without repeating the proof in every GPU work item.
            /// CPU checks the proof before fixed-width traversal and otherwise keeps
            /// adaptive packet widths and scalar fallbacks, independently of COMPLEX.
            /// # Safety
            #[doc = concat!("All ", stringify!($map), " requirements apply. On GPU, ", stringify!($work))]
            /// for these exact effective pointers, layouts and dtypes must accept packets:
            /// equal element widths, aligned dense output and aligned consecutive input
            /// runs or scalar broadcasts. Complete packets and scalar tails fit the views.
            /// Do not reuse a proof after changing pointers, shapes, strides or dtypes.
            #[inline(always)]
            pub unsafe fn $packets<U, $($layout: Layout),*>(
                &self,
                $($input: &RawTensor<T, $layout, impl Memory<T>>,)*
                output: &RawTensor<U, Contiguous, impl Memory<U, Access: Writable>>,
                op: &impl crate::ops::$operation<T, Output = U>,
            )
            where
                T: crate::PacketElement,
                U: crate::PacketElement,
            {
                op.unswitch(
                    #[inline(always)]
                    |op| unsafe {
                        mapping::$mapper::<T, U, true>(
                            op,
                            &self.memory,
                            $(&$input.memory,)*
                            &output.memory,
                            &self.layout,
                            #[inline(always)]
                            |axis| [self.layout.stride_unchecked(axis), $($input.layout.stride_unchecked(axis)),*],
                        )
                    },
                );
            }
        }
    };
}

// Mapping accepts every MemoryValue. Only preselected packet methods add the
// target's vector bounds; scalar specialization remains available to ordinary maps.
mapping_methods! {
    1, UnaryOp => map1;
    map: map, scalar: map_scalar [inline(always)], into: map_into,
    work: map_work => "mapping output count differs";
    inputs: []; packets: [map_packets]
}
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
impl<T: MemoryValue, M: Memory<T>> RawTensor<T, Contiguous, M> {
    /// The contiguous CPU traversal of [`Self::map`] after `UnaryOp::unswitch`.
    /// A parallel launcher can set the worker share around just this traversal,
    /// without exposing a partial domain to the operation's configuration code.
    /// # Safety
    /// [`Self::map`]'s requirements apply. `op` is the selected operation.
    #[inline(always)]
    pub unsafe fn map_selected<U: MemoryValue>(
        &self,
        output: &RawTensor<U, Contiguous, impl Memory<U, Access: Writable>>,
        op: &impl crate::ops::UnaryOp<T, Output = U>,
    ) {
        crate::device_assume!(self.numel() == output.numel(), "RawTensor::map_count");
        // SAFETY: the same layout and memory contract as map, with unit stride.
        unsafe { mapping::map1::<T, U, false>(op, &self.memory, &output.memory, &self.layout, |_| [1]) }
    }
}
mapping_methods! {
    2, BinaryOp => map2;
    map: map2, scalar: map2_scalar [], into: map2_into,
    work: map2_work => "mapping shapes or output count differ";
    inputs: [rhs: R => b]; packets: [map2_packets]
}
mapping_methods! {
    3, TernaryOp => map3;
    map: map3, scalar: map3_scalar [], into: map3_into,
    work: map3_work => "mapping shapes or output count differ";
    inputs: [rhs: R => b, third: S => c]; packets: []
}
impl<I: MemoryValue, L: Layout, M: Memory<I>> RawTensor<I, L, M> {
    /// Conditional selection with independent mask/value types and input layouts.
    /// Only the selected branch is read; packets group output stores, not inputs.
    /// # Safety
    /// All inputs have the same logical shape, with explicit broadcast strides.
    /// Masks and selected values are initialized and in bounds. Unselected values
    /// need not be initialized. Output is dense, disjoint from inputs and metadata,
    /// and covers numel values. Metadata, arithmetic and execution satisfy map's
    /// requirements; input handles already include their independent origins.
    #[inline(always)]
    pub unsafe fn select<T, R: Layout, S: Layout>(
        &self,
        on_true: &RawTensor<T, R, impl Memory<T>>,
        on_false: &RawTensor<T, S, impl Memory<T>>,
        output: &RawTensor<T, Contiguous, impl Memory<T, Access: Writable>>,
        selected: impl Fn(I) -> bool,
    ) where
        T: crate::PacketElement,
    {
        mapping::check_shapes(&self.layout, &on_true.layout);
        mapping::check_shapes(&self.layout, &on_false.layout);
        crate::device_assume!(self.numel() == output.numel(), "RawTensor::select_count");
        mapping::select(
            &self.memory,
            &on_true.memory,
            &on_false.memory,
            &output.memory,
            &self.layout,
            #[inline(always)]
            |axis| {
                [
                    self.layout.stride_unchecked(axis),
                    on_true.layout.stride_unchecked(axis),
                    on_false.layout.stride_unchecked(axis),
                ]
            },
            selected,
        );
    }
}
