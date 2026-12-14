#![cfg(feature = "alloc")]
#![feature(specialization)]
#![allow(incomplete_features)]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    Strided,
    ops::Identity,
};
use clumsy_compute::{
    Contiguous,
    DType,
    ExpansionBase,
    FloatExpansion,
    FloatExpansion32,
    FloatExpansion64,
    FusedMulAdd,
    RawTensor,
    Simd128,
    Simd256,
    Simd512,
    memory::{
        Access,
        Global,
        Memory,
        MemoryCapabilities,
        MemoryInfo,
        MemoryValue,
        OrdinaryAccess,
        ReadOnly,
        ReadWrite,
        Writable,
    },
    ops::{
        Add,
        BinaryOp,
        Div,
        Fma,
        Mul,
        Policy,
        Rounding,
        Sub,
        TernaryOp,
        UAdd,
        UDiv,
        UnaryOp,
    },
};
use core::{
    alloc::Layout,
    cell::Cell,
    mem::MaybeUninit,
};
use stack_memory::Buffer;

// Exercises descriptor-style IO: arithmetic must not escape to a native pointer.
struct Opaque<T, A: Access = ReadWrite, const MAX: usize = { usize::MAX }>(Global<T, A>);
impl<T, A: Access, const MAX: usize> Copy for Opaque<T, A, MAX> {}
impl<T, A: Access, const MAX: usize> Clone for Opaque<T, A, MAX> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, A: Access, const MAX: usize> MemoryInfo for Opaque<T, A, MAX> {
    fn capabilities(&self) -> MemoryCapabilities {
        MemoryCapabilities::NONE
    }
    fn is_aligned_by(&self, bytes: usize) -> bool {
        self.0.is_aligned_by(bytes)
    }
    fn dtype(&self) -> Option<DType> {
        self.0.dtype()
    }
    fn element_layout(&self) -> Layout {
        self.0.element_layout()
    }
}
impl<T, A: Access, const MAX: usize> Memory<T> for Opaque<T, A, MAX> {
    const CAPABILITIES: MemoryCapabilities = MemoryCapabilities::NONE;
    type Access = A;
    type Rebind<U> = Opaque<U, A, MAX>;
    type ReadOnly = Opaque<T, A::ReadOnly, MAX>;
    type ReadWrite = Opaque<T, ReadWrite, MAX>;
    fn read_only(self) -> Self::ReadOnly {
        Opaque(self.0.read_only())
    }
    unsafe fn read_write(self) -> Self::ReadWrite
    where
        A: OrdinaryAccess,
    {
        Opaque(unsafe { self.0.read_write() })
    }
    fn as_ptr(&self) -> *const T {
        panic!("scratch arithmetic must use Memory IO")
    }
    fn offset_elements(self, elements: usize) -> Self {
        Self(self.0.offset_elements(elements))
    }
    unsafe fn offset_bytes(self, bytes: usize) -> Self {
        Self(unsafe { self.0.offset_bytes(bytes) })
    }
    fn cast<U>(self) -> Self::Rebind<U> {
        Opaque(self.0.cast())
    }
    unsafe fn load_aligned<V: MemoryValue>(&self) -> V {
        assert!(size_of::<V>() <= MAX, "whole-value load");
        unsafe { self.0.load_aligned() }
    }
    unsafe fn store_aligned<V: MemoryValue>(&self, value: V)
    where
        A: Writable,
    {
        assert!(size_of::<V>() <= MAX, "whole-value store");
        unsafe {
            self.0.store_aligned(value);
        }
    }
}
fn same<T: ExpansionBase, const N: usize>(got: FloatExpansion<T, N>, expected: FloatExpansion<T, N>)
where
    T::Bits: Eq,
{
    for (a, b) in got.limbs.into_iter().zip(expected.limbs) {
        assert!(a.to_bits() == b.to_bits());
    }
}
fn guarded<S>(owner: &mut Buffer<S, 3>) -> Opaque<S> {
    let memory = owner.memory();
    let bytes = memory.cast::<u8>();
    for i in 0..size_of::<S>() {
        unsafe {
            bytes.set(i, 0xa5u8);
            bytes.set(2 * size_of::<S>() + i, 0x5au8);
        }
    }
    Opaque(memory.offset_elements(1))
}
fn guards<S>(owner: &mut Buffer<S, 3>) {
    let bytes = owner.memory().cast::<u8>();
    for i in 0..size_of::<S>() {
        assert_eq!(unsafe { bytes.get(i) }, 0xa5);
        assert_eq!(unsafe { bytes.get(2 * size_of::<S>() + i) }, 0x5a);
    }
}
fn binary<T: ExpansionBase, const N: usize, O: BinaryOp<FloatExpansion<T, N>, Output = FloatExpansion<T, N>>>(
    op: O,
    a: FloatExpansion<T, N>,
    b: FloatExpansion<T, N>,
) where
    T::Bits: Eq,
{
    let mut owner = Buffer::<O::Scratch, 3>::new();
    let scratch = guarded(&mut owner);
    same(unsafe { op.scalar_with_scratch(a, b, scratch) }, op.scalar(a, b));
    same(unsafe { op.scalar_with_scratch(b, a, scratch) }, op.scalar(b, a));
    guards(&mut owner);
}
fn cases<T: ExpansionBase, const N: usize>(tiny: T)
where
    T::Bits: Eq,
{
    let a = FloatExpansion {
        limbs: core::array::from_fn(|i| {
            if i == 0 {
                T::ONE
            } else if i == 1 {
                tiny
            } else {
                T::ZERO
            }
        }),
    };
    let b = FloatExpansion::<T, N>::from(T::ONE + T::ONE);
    binary(Add, a, b);
    binary(Sub, a, b);
    binary(Mul, a, b);
    binary(Div(Policy::Full, Rounding::Default), a, b);
    let c = FloatExpansion::<T, N>::from(T::NEG_ONE);
    let mut owner = Buffer::<<Fma as TernaryOp<FloatExpansion<T, N>>>::Scratch, 3>::new();
    let scratch = guarded(&mut owner);
    for policy in [Policy::Full, Policy::Approx] {
        same(
            unsafe { Fma(policy).scalar_with_scratch(a, a, c, scratch) },
            a.mul_add_full(a, c),
        );
        let zero = FloatExpansion::<T, N>::from(T::ZERO);
        same(
            unsafe { Fma(policy).scalar_with_scratch(zero, zero, zero, scratch) },
            zero,
        );
    }
    guards(&mut owner);
    let mut normalization_storage = Buffer::<[T; N], 1>::new();
    let normalization = Opaque::<_>(normalization_storage.memory());
    let raw = FloatExpansion {
        limbs: core::array::from_fn(|i| a.limbs[N - 1 - i]),
    };
    same(unsafe { raw.normalized_with_scratch(normalization) }, raw.normalized());
    same(unsafe { a.normalized_with_scratch(normalization) }, a.normalized());
    let bound = UAdd(b);
    let mut scratch_storage =
        Buffer::<<UAdd<FloatExpansion<T, N>> as UnaryOp<FloatExpansion<T, N>>>::Scratch, 1>::new();
    let scratch = Opaque::<_>(scratch_storage.memory());
    same(unsafe { bound.scalar_with_scratch(a, scratch) }, a + b);
}
#[test]
fn expansion_uses_uninitialized_and_dirty_pointerless_workspace_with_guards() {
    cases::<f32, 1>(2.0f32.powi(-30));
    cases::<f32, 2>(2.0f32.powi(-30));
    cases::<f32, 3>(2.0f32.powi(-30));
    cases::<f32, 4>(2.0f32.powi(-30));
    cases::<f32, 17>(2.0f32.powi(-30));
    cases::<f64, 1>(2.0f64.powi(-60));
    cases::<f64, 2>(2.0f64.powi(-60));
    cases::<f64, 3>(2.0f64.powi(-60));
    cases::<f64, 4>(2.0f64.powi(-60));
    cases::<f64, 17>(2.0f64.powi(-60));
}
#[test]
fn external_fma_preserves_the_product_tail_through_cancellation() {
    let tiny = 2.0f64.powi(-60);
    let a = FloatExpansion64 { limbs: [1.0, tiny] };
    let c = FloatExpansion64 {
        limbs: [-1.0, -2.0 * tiny],
    };
    let mut scratch_storage = Buffer::<<Fma as TernaryOp<FloatExpansion64<2>>>::Scratch, 1>::new();
    let scratch = Opaque::<_>(scratch_storage.memory());
    for policy in [Policy::Full, Policy::Approx] {
        assert_eq!(
            unsafe { Fma(policy).scalar_with_scratch(a, a, c, scratch) }.limbs,
            [tiny * tiny, 0.0]
        );
    }
    assert_eq!((a * a + c).limbs, [0.0, 0.0]);
}
#[test]
fn primitive_workspace_is_zero_sized_and_local_storage_needs_no_owner() {
    assert_eq!(size_of::<<Add as BinaryOp<f32>>::Scratch>(), 0);
    assert_eq!(size_of::<<Fma as TernaryOp<f64>>::Scratch>(), 0);
    assert_eq!(size_of::<<Add as BinaryOp<FloatExpansion64<128>>>::Scratch>(), 2048);
    let mut empty = MaybeUninit::<<Add as BinaryOp<f32>>::Scratch>::uninit();
    assert_eq!(unsafe { Add.scalar_with_scratch(2.0, 3.0, empty.as_mut_ptr()) }, 5.0);
    let mut scratch = MaybeUninit::<<Mul as BinaryOp<FloatExpansion32<4>>>::Scratch>::uninit();
    let a = FloatExpansion32::<4>::from(1.0 + f32::EPSILON);
    let b = FloatExpansion32::<4>::from(1.0 - f32::EPSILON);
    assert_eq!(
        unsafe { Mul.scalar_with_scratch(a, b, scratch.as_mut_ptr()) }.limbs,
        [1.0, -f32::EPSILON * f32::EPSILON, 0.0, 0.0]
    );
}

// A test operation whose algorithm exists only on memory. All decimal limbs,
// including the stored scale word, contribute to an independently checked sum.
// The four-byte IO limit makes an accidental whole-decimal fallback fail.
#[repr(C)]
struct IntoWorkspace {
    sum: u32,
    words: u32,
}
struct MemorySum {
    scalar: Cell<usize>,
    into: Cell<usize>,
}
impl MemorySum {
    fn new() -> Self {
        Self {
            scalar: Cell::new(0),
            into: Cell::new(0),
        }
    }
}
unsafe fn sum_words<const N: usize>(
    value: impl Memory<BigDecimal<N>>,
    scratch: impl Memory<IntoWorkspace, Access = ReadWrite>,
) -> u32 {
    let words = value.cast::<u32>();
    let state = scratch.cast::<u32>();
    unsafe {
        state.store(0u32);
        state.set(1, 0u32);
        for i in 0..N + 1 {
            let sum = state.load::<u32>().wrapping_add(words.get(i));
            state.store(sum);
            state.set(1, i as u32 + 1);
        }
        state.load()
    }
}
macro_rules! memory_sum {($trait:ident;$($arg:ident),+) => {
    impl<const N:usize> $trait<BigDecimal<N>> for MemorySum {
        type Output=u32;type Scratch=IntoWorkspace;
        fn scalar(&self,$($arg:BigDecimal<N>),+)->u32 {
            self.scalar.set(self.scalar.get()+1);
            <Self as $trait<BigDecimal<N>>>::scalar_from_into(self,$($arg),+)
        }
        unsafe fn scalar_with_scratch<M:Memory<IntoWorkspace,Access=ReadWrite>>(
            &self,$($arg:BigDecimal<N>,)+scratch:M)->u32 {
            unsafe {<Self as $trait<BigDecimal<N>>>::scalar_from_into_with_scratch(self,$($arg,)+scratch)}
        }
        unsafe fn scalar_into<A:Writable>(&self,$($arg:impl Memory<BigDecimal<N>>,)+
            output:impl Memory<u32,Access=A>,scratch:impl Memory<IntoWorkspace,Access=ReadWrite>) {
            self.into.set(self.into.get()+1);
            let mut sum=0u32;
            $(sum=sum.wrapping_add(unsafe {sum_words($arg,scratch)});)+
            unsafe {output.store(sum);}
        }
    }
};}
memory_sum!(UnaryOp;a);
memory_sum!(BinaryOp;a,b);
memory_sum!(TernaryOp;a,b,c);

fn destination_mapping<const N: usize>() {
    let mut values_storage = Buffer::<BigDecimal<N>, 32>::new();
    let values = values_storage.memory();
    let mut expected = [0u32; 32];
    for i in 0..32 {
        let limbs: [u32; N] = core::array::from_fn(|j| (i as u32 + 1).wrapping_mul(0x1020_3041).wrapping_add(j as u32));
        let scale = (i as i32).wrapping_mul(-17);
        expected[i] = limbs.iter().fold(scale as u32, |a, &b| a.wrapping_add(b));
        unsafe {
            values.set(i, BigDecimal::from_parts(BigInteger { limbs }, scale));
        }
    }
    let input = RawTensor::new(
        Opaque::<_, ReadOnly, 4>(values.read_only()),
        Strided::new([3, 5], [7, 1]),
    );
    let broadcast = RawTensor::new(
        Opaque::<_, ReadOnly, 4>(values.offset_elements(2).read_only()),
        Strided::new([3, 5], [0, 0]),
    );
    let mut backing_storage = Buffer::<u32, 17>::new();
    let backing = backing_storage.memory();
    unsafe {
        backing.store(0xa5a5a5a5u32);
        backing.set(16, 0x5a5a5a5au32);
    }
    let output = RawTensor::new(
        Opaque::<_, ReadWrite, 4>(backing.offset_elements(1)),
        Contiguous::new(15),
    );
    let mut owner = Buffer::<IntoWorkspace, 3>::new();
    let scratch = guarded(&mut owner);
    let op = MemorySum::new();
    for arity in 1..=3 {
        unsafe {
            match arity {
                1 => input.map_into(&output, &op, scratch),
                2 => input.map2_into(&broadcast, &output, &op, scratch),
                _ => input.map3_into(&broadcast, &input, &output, &op, scratch),
            }
        }
        for at in 0..15 {
            let a = expected[(at / 5) * 7 + at % 5];
            let want = match arity {
                1 => a,
                2 => a.wrapping_add(expected[2]),
                _ => a.wrapping_add(expected[2]).wrapping_add(a),
            };
            assert_eq!(unsafe { backing.get(at + 1) }, want);
        }
    }
    assert_eq!((op.scalar.get(), op.into.get()), (0, 45));
    // Adaptive mapping's scalar leaves must also retain the named override.
    unsafe {
        input.map(&output, &op);
        input.map2(&broadcast, &output, &op);
        input.map3(&broadcast, &input, &output, &op);
    }
    assert_eq!((op.scalar.get(), op.into.get()), (0, 90));
    let value = unsafe { values.load::<BigDecimal<N>>() };
    assert_eq!(UnaryOp::scalar(&op, value), expected[0]);
    assert_eq!(BinaryOp::scalar(&op, value, value), expected[0].wrapping_mul(2));
    assert_eq!(TernaryOp::scalar(&op, value, value, value), expected[0].wrapping_mul(3));
    assert_eq!((op.scalar.get(), op.into.get()), (3, 93));
    assert_eq!(
        unsafe { UnaryOp::scalar_with_scratch(&op, value, scratch) },
        expected[0]
    );
    assert_eq!(unsafe { backing.load::<u32>() }, 0xa5a5a5a5);
    assert_eq!(unsafe { backing.get(16) }, 0x5a5a5a5a);
    for i in 0..32 {
        assert_eq!(unsafe { sum_words(values.offset_elements(i), scratch) }, expected[i]);
    }
    guards(&mut owner);
}
#[test]
fn destination_mapping_uses_limb_io_and_reuses_dirty_external_scratch() {
    destination_mapping::<3>();
    destination_mapping::<15>();
}

#[test]
fn scalar_owned_fallback_preserves_mixed_types_workspace_and_bound_policy() {
    let a = 3u32;
    let b = 7u16;
    let mut output = MaybeUninit::<u64>::uninit();
    let mut empty = MaybeUninit::<()>::uninit();
    let mixed = |a: u32, b: u16| u64::from(a) * 100 + u64::from(b);
    unsafe {
        mixed.scalar_into(&raw const a, &raw const b, output.as_mut_ptr(), empty.as_mut_ptr());
    }
    assert_eq!(unsafe { output.assume_init() }, 307);
    // Copy-only operations remain valid without MemoryValue or a static lifetime.
    #[derive(Clone, Copy)]
    struct Borrowed<'a>(&'a u32);
    assert_eq!((|x: Borrowed<'_>| *x.0).scalar(Borrowed(&a)), 3);
    let op = Observe::new();
    let mut owner = Buffer::<Workspace, 3>::new();
    let scratch = guarded(&mut owner);
    let x = 2.0f32;
    let y = 4.0f32;
    let mut out_storage = Buffer::<f32, 1>::new();
    let out = Opaque::<_>(out_storage.memory());
    unsafe {
        op.scalar_into(&raw const x, &raw const y, out, scratch.0);
    }
    assert_eq!(unsafe { out.load::<f32>() }, 6.0);
    assert_eq!((op.scalar.get(), op.scratch.get()), (0, 1));
    guards(&mut owner);
    for value in [1.0f64, f64::MIN_POSITIVE, 1.23456789012345] {
        let op = UDiv(7.0f64);
        let mut out_storage = Buffer::<f64, 1>::new();
        let out = Opaque::<_>(out_storage.memory());
        unsafe {
            op.scalar_into(&raw const value, out, empty.as_mut_ptr());
        }
        assert_eq!(unsafe { out.load::<f64>() }.to_bits(), op.scalar(value).to_bits());
    }
}

struct AlignedIdentity;
impl UnaryOp<BigDecimal<3>> for AlignedIdentity {
    type Output = BigDecimal<3>;
    fn scalar(&self, value: Self::Output) -> Self::Output {
        self.scalar_from_into(value)
    }
    unsafe fn scalar_into<A: Writable>(
        &self,
        value: impl Memory<Self::Output>,
        output: impl Memory<Self::Output, Access = A>,
        scratch: impl Memory<(), Access = ReadWrite>,
    ) {
        assert!(value.is_aligned_by(16));
        assert!(output.is_aligned_by(16));
        unsafe {
            Identity.scalar_into(value, output, scratch);
        }
    }
}
#[test]
fn local_value_adapter_obeys_transfer_alignment_and_identity_preserves_decimal_bits() {
    let value = BigDecimal::<3>::from_parts(BigInteger { limbs: [0, 0, 0] }, i32::MIN);
    assert_eq!(AlignedIdentity.scalar(value).scale(), i32::MIN);
    fn check<const N: usize>() {
        let mut input_storage = Buffer::<BigDecimal<N>, 1>::new();
        let input = input_storage.memory();
        let value = BigDecimal::from_parts(BigInteger { limbs: [u32::MAX; N] }, i32::MAX);
        unsafe {
            input.store(value);
        }
        let mut owner = Buffer::<BigDecimal<N>, 3>::new();
        let output = guarded(&mut owner);
        let mut scratch = MaybeUninit::<()>::uninit();
        unsafe {
            Identity.scalar_into(Opaque::<_, ReadOnly>(input.read_only()), output, scratch.as_mut_ptr());
        }
        let words = output.cast::<u32>();
        for i in 0..N {
            assert_eq!(unsafe { words.get(i) }, u32::MAX);
        }
        assert_eq!(unsafe { words.cast::<i32>().get(N) }, i32::MAX);
        guards(&mut owner);
    }
    check::<3>();
    check::<15>();
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct RefNumber(u32);
unsafe impl MemoryValue for RefNumber {}
impl core::ops::Add for RefNumber {
    type Output = Self;
    fn add(self, _: Self) -> Self {
        panic!("value add bypassed the memory override")
    }
}
impl core::ops::Div for RefNumber {
    type Output = Self;
    fn div(self, _: Self) -> Self {
        panic!("value div bypassed the memory override")
    }
}
impl core::ops::Not for RefNumber {
    type Output = Self;
    fn not(self) -> Self {
        panic!("value not bypassed the memory override")
    }
}
impl FusedMulAdd for RefNumber {
    fn mul_add_full(self, _: Self, _: Self) -> Self {
        panic!("value fma bypassed the memory override")
    }
}
macro_rules! memory_number {($trait:ident,$op:ty;$($arg:ident),+ => $value:expr) => {
    impl $trait<RefNumber> for $op {
        type Scratch=IntoWorkspace;
        fn scalar(&self,$($arg:RefNumber),+)->RefNumber {
            <Self as $trait<RefNumber>>::scalar_from_into(self,$($arg),+)
        }
        unsafe fn scalar_with_scratch<M:Memory<IntoWorkspace,Access=ReadWrite>>(
            &self,$($arg:RefNumber,)+scratch:M)->RefNumber {
            unsafe {<Self as $trait<RefNumber>>::scalar_from_into_with_scratch(self,$($arg,)+scratch)}
        }
        unsafe fn scalar_into<A:Writable>(&self,$($arg:impl Memory<RefNumber>,)+
            output:impl Memory<RefNumber,Access=A>,scratch:impl Memory<IntoWorkspace,Access=ReadWrite>) {
            $(let $arg=unsafe {$arg.cast::<u32>().load::<u32>()};)+
            let word=scratch.cast::<u32>();
            unsafe {word.store($value);output.cast::<u32>().store(word.load::<u32>());}
        }
    }
};}
memory_number!(BinaryOp,Add;a,b=>a+b);
memory_number!(BinaryOp,Div;a,b=>a/b);
memory_number!(TernaryOp,Fma;a,b,c=>a*b+c);
memory_number!(UnaryOp,clumsy_compute::ops::Not;a=>!a);
#[test]
fn blanket_operations_allow_memory_owned_specializations_and_stack_adapters() {
    let a = RefNumber(12);
    let b = RefNumber(3);
    let c = RefNumber(5);
    assert_eq!(Add.scalar(a, b), RefNumber(15));
    assert_eq!(Div::default().scalar(a, b), RefNumber(4));
    assert_eq!(Fma::default().scalar(a, b, c), RefNumber(41));
    assert_eq!(clumsy_compute::ops::Not.scalar(a), RefNumber(!12));
    let mut owner = Buffer::<IntoWorkspace, 3>::new();
    let scratch = guarded(&mut owner);
    let mut out_storage = Buffer::<RefNumber, 1>::new();
    let out = Opaque::<_, ReadWrite, 4>(out_storage.memory());
    unsafe {
        Add.scalar_into(&raw const a, &raw const b, out, scratch);
    }
    assert_eq!(unsafe { out.load::<RefNumber>() }, RefNumber(15));
    assert_eq!(
        unsafe { Div::default().scalar_with_scratch(a, b, scratch) },
        RefNumber(4)
    );
    guards(&mut owner);
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct ScalarNumber(u32);
unsafe impl MemoryValue for ScalarNumber {}
impl core::ops::Add for ScalarNumber {
    type Output = Self;
    fn add(self, _: Self) -> Self {
        panic!("scalar-only add override bypassed")
    }
}
impl core::ops::Div for ScalarNumber {
    type Output = Self;
    fn div(self, _: Self) -> Self {
        panic!("scalar-only div override bypassed")
    }
}
impl core::ops::Not for ScalarNumber {
    type Output = Self;
    fn not(self) -> Self {
        panic!("scalar-only not override bypassed")
    }
}
impl FusedMulAdd for ScalarNumber {
    fn mul_add_full(self, _: Self, _: Self) -> Self {
        panic!("scalar-only fma override bypassed")
    }
}
impl BinaryOp<ScalarNumber> for Add {
    fn scalar(&self, a: ScalarNumber, b: ScalarNumber) -> ScalarNumber {
        ScalarNumber(a.0 + b.0)
    }
}
impl BinaryOp<ScalarNumber> for Div {
    fn scalar(&self, a: ScalarNumber, b: ScalarNumber) -> ScalarNumber {
        ScalarNumber(a.0 / b.0)
    }
}
impl UnaryOp<ScalarNumber> for clumsy_compute::ops::Not {
    fn scalar(&self, a: ScalarNumber) -> ScalarNumber {
        ScalarNumber(!a.0)
    }
}
impl TernaryOp<ScalarNumber> for Fma {
    fn scalar(&self, a: ScalarNumber, b: ScalarNumber, c: ScalarNumber) -> ScalarNumber {
        ScalarNumber(a.0 * b.0 + c.0)
    }
}
#[test]
fn zero_workspace_destination_fallback_retains_scalar_only_specializations() {
    let a = ScalarNumber(12);
    let b = ScalarNumber(3);
    let c = ScalarNumber(5);
    let mut output = MaybeUninit::<ScalarNumber>::uninit();
    let mut scratch = MaybeUninit::<()>::uninit();
    unsafe {
        Add.scalar_into(&raw const a, &raw const b, output.as_mut_ptr(), scratch.as_mut_ptr());
        assert_eq!(output.assume_init(), ScalarNumber(15));
        Div::default().scalar_into(&raw const a, &raw const b, output.as_mut_ptr(), scratch.as_mut_ptr());
        assert_eq!(output.assume_init(), ScalarNumber(4));
        Fma::default().scalar_into(
            &raw const a,
            &raw const b,
            &raw const c,
            output.as_mut_ptr(),
            scratch.as_mut_ptr(),
        );
        assert_eq!(output.assume_init(), ScalarNumber(41));
        clumsy_compute::ops::Not.scalar_into(&raw const a, output.as_mut_ptr(), scratch.as_mut_ptr());
        assert_eq!(output.assume_init(), ScalarNumber(!12));
    }
}

struct PacketAndInto {
    packets: Cell<usize>,
    into: Cell<usize>,
}
impl BinaryOp<f32> for PacketAndInto {
    type Output = f32;
    fn scalar(&self, _: f32, _: f32) -> f32 {
        panic!("packet/tail dispatch reached scalar")
    }
    fn vector128(&self, a: Simd128<f32>, b: Simd128<f32>) -> [f32; 4] {
        self.packets.set(self.packets.get() + 1);
        let a = a.into_buffer();
        let b = b.into_buffer();
        core::array::from_fn(|i| a[i] + b[i])
    }
    unsafe fn scalar_into<A: Writable>(
        &self,
        a: impl Memory<f32>,
        b: impl Memory<f32>,
        output: impl Memory<f32, Access = A>,
        _: impl Memory<(), Access = ReadWrite>,
    ) {
        self.into.set(self.into.get() + 1);
        unsafe {
            output.store(a.load::<f32>() + b.load::<f32>());
        }
    }
}
#[test]
fn adaptive_packets_keep_the_override_and_scalar_tails_use_destination_io() {
    #[repr(align(64))]
    struct Aligned([f32; 64]);
    let a = Aligned([1.0; 64]);
    let b = Aligned([2.0; 64]);
    let mut result = Aligned([-99.0; 64]);
    for n in [17, 31] {
        let op = PacketAndInto {
            packets: Cell::new(0),
            into: Cell::new(0),
        };
        let lhs = RawTensor::from_raw_parts(a.0.as_ptr(), Contiguous::new(n));
        let rhs = RawTensor::from_raw_parts(b.0.as_ptr(), Contiguous::new(n));
        let output = RawTensor::from_raw_parts_mut(result.0.as_mut_ptr(), Contiguous::new(n));
        unsafe {
            lhs.map2(&rhs, &output, &op);
        }
        assert!(op.packets.get() > 0);
        assert!(op.into.get() > 0);
        assert_eq!(op.packets.get() * 4 + op.into.get(), n);
        assert_eq!(&result.0[..n], vec![3.0; n]);
        assert_eq!(result.0[63], -99.0);
    }
}

// Neither the operation nor its scratch is Copy. Counters observe the selected
// entry point and storage identity; numerical output is independent of them.
struct Workspace {
    value: f32,
}
struct Observe {
    scalar: Cell<usize>,
    scratch: Cell<usize>,
    address: Cell<usize>,
}
impl Observe {
    fn new() -> Self {
        Self {
            scalar: Cell::new(0),
            scratch: Cell::new(0),
            address: Cell::new(0),
        }
    }
    fn reset(&self) {
        self.scalar.set(0);
        self.scratch.set(0);
        self.address.set(0);
    }
}
impl BinaryOp<f32> for Observe {
    type Output = f32;
    type Scratch = Workspace;
    const COMPLEX: bool = true;
    fn scalar(&self, a: f32, b: f32) -> f32 {
        self.scalar.set(self.scalar.get() + 1);
        a + b
    }
    unsafe fn scalar_with_scratch<M: Memory<Workspace, Access = ReadWrite>>(&self, a: f32, b: f32, scratch: M) -> f32 {
        let address = scratch.as_ptr() as usize;
        if self.scratch.get() == 0 {
            self.address.set(address);
        } else {
            assert_eq!(self.address.get(), address);
        }
        self.scratch.set(self.scratch.get() + 1);
        let word = scratch.cast::<f32>();
        unsafe {
            word.store(a + b);
            word.load()
        }
    }
}
#[test]
fn every_packet_width_reuses_one_workspace_without_scalar_fallback() {
    let op = Observe::new();
    assert_eq!(op.vector128(Simd128::splat(1.0), Simd128::splat(2.0)), [3.0; 4]);
    assert_eq!((op.scalar.get(), op.scratch.get()), (0, 4));
    op.reset();
    assert_eq!(op.vector256(Simd256::splat(1.0), Simd256::splat(2.0)), [3.0; 8]);
    assert_eq!((op.scalar.get(), op.scratch.get()), (0, 8));
    op.reset();
    assert_eq!(op.vector512(Simd512::splat(1.0), Simd512::splat(2.0)), [3.0; 16]);
    assert_eq!((op.scalar.get(), op.scratch.get()), (0, 16));
    op.reset();
    let mut backing = Workspace { value: f32::NAN };
    let pointer = &raw mut backing;
    assert_eq!(
        unsafe { op.vector512_with_scratch(Simd512::splat(4.0), Simd512::splat(5.0), pointer) },
        [9.0; 16]
    );
    assert_eq!((op.scalar.get(), op.scratch.get()), (0, 16));
    assert_eq!(op.address.get(), pointer as usize);
    assert_eq!(backing.value, 9.0);
}
#[test]
fn expansion_scalar_loops_reuse_workspace_without_packet_storage() {
    type E = FloatExpansion32<3>;
    let tiny = 2.0f32.powi(-30);
    let a = E {
        limbs: [1.0, tiny, 0.0],
    };
    let c = E {
        limbs: [-1.0, -2.0 * tiny, 0.0],
    };
    let expected = E {
        limbs: [tiny * tiny, 0.0, 0.0],
    };
    let zero = E::from(0.0);
    let fma = Fma(Policy::Full);
    let mut scratch_storage = Buffer::<<Fma as TernaryOp<E>>::Scratch, 1>::new();
    let scratch = Opaque::<_>(scratch_storage.memory());
    for (lhs, rhs, addend, result) in [
        (a, a, c, expected),
        (zero, a, c, c),
        (a, zero, zero, zero),
        (a, a, c, expected),
    ] {
        same(unsafe { fma.scalar_with_scratch(lhs, rhs, addend, scratch) }, result);
    }
    type D = FloatExpansion64<128>;
    let mut add_storage = Buffer::<<Add as BinaryOp<D>>::Scratch, 1>::new();
    let add = Opaque::<_>(add_storage.memory());
    let one = D::from(1.0);
    for exponent in [60, 100, 200] {
        let tiny = D::from(2.0f64.powi(-exponent));
        let mut expected = D::from(1.0);
        expected.limbs[1] = tiny.limbs[0];
        let result = unsafe { Add.scalar_with_scratch(one, tiny, add) };
        same(result, expected);
        same(unsafe { UAdd(-one).scalar_with_scratch(result, add) }, tiny);
    }
}
#[test]
fn expansion_division_still_rejects_integer_rounding() {
    type E = FloatExpansion64<2>;
    let a = E::from(1.0);
    let b = E::from(2.0);
    let mut backing = MaybeUninit::<<Div as BinaryOp<E>>::Scratch>::uninit();
    let pointer = backing.as_mut_ptr();
    assert!(
        std::panic::catch_unwind(|| unsafe { Div(Policy::Full, Rounding::Ceil).scalar_with_scratch(a, b, pointer) })
            .is_err()
    );
}
