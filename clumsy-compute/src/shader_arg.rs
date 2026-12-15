//! Shader argument format of kernel packets.
//!
//! A shader entry takes no arguments, so a packet reaches it through storage
//! buffers. The metadata buffer holds the packet's bytes in the host's
//! `repr(C)` layout; the entry reads them back with [`ShaderArg::decode`] and calls
//! the kernel with the rebuilt packet. [`ShaderArg::encode`] writes the same bytes
//! on the host.
//!
//! - **Bindings.** Each [`Global`] field takes the next storage binding in field order, nested packets included; the
//!   metadata buffer takes the binding after the last one. A shader binding must be a constant, so the field position,
//!   not the packet data, selects it.
//! - **Offsets.** Field offsets are the host's, and the host must be a 64-bit target. `Global` keeps eight bytes on the
//!   32-bit shader donor, and the leaf types here have the same size and alignment there as on a 64-bit host, so
//!   `offset_of!` agrees on both sides. A 32-bit host lays out `Global` and 64-bit integers differently; encoding a
//!   `Global` there fails at build time. `usize` and raw pointer fields have no shader argument form.
//! - **Values.** A `Global` field holds the byte offset of its view within its binding, which the host stores as the
//!   handle's address. Values the shader cannot represent make [`ShaderArg::decode`] return `None`: a `Global` offset
//!   that is misaligned for its element or 2^31 or more, and an ordinary 64-bit integer outside the 32-bit range. The
//!   entry then returns without running the kernel.
//! - **Extents.** The donor's `isize` is 32 bits, so its optimizer may assume no access lies 2^31 bytes or more past a
//!   view's base. Decode checks the base offset only; the host must also keep each view's offset plus the span the
//!   kernel accesses below 2^31 bytes.
//!
//! `#[derive(ShaderArg)]` implements the trait for a `repr(C)` struct, with named
//! or positional fields, whose field types all implement it. The derived bounds name every field
//! type, so a packet with a field outside the shader argument format has no
//! implementation rather than a compile error.
//!
//! Mark a `u64` field with `#[shader_arg(full_width)]` when its full bit pattern is
//! data, such as a random seed, stream or logical sample offset. It decodes both
//! words without the ordinary dimension check, retaining the host field type and
//! byte layout. The artifact builder still validates the arithmetic that consumes
//! those bits; the annotation does not grant a shader wider operations.
use crate::memory::{
    Global,
    Memory,
    NoAlias,
    ReadOnly,
    ReadWrite,
};
use core::marker::PhantomData;

/// A value with a byte form that the shader entry can rebuild.
pub trait ShaderArg: Sized {
    /// Storage bindings the value's `Global` fields take, in field order.
    const BINDINGS: u32;

    /// Rebuild the value encoded at `byte`; its first `Global` field takes `binding`.
    /// `None` when the words there encode no value with a shader form: decoding
    /// validates them, and builds the value's handles without accessing the
    /// memory they name. A host can therefore ask whether any bytes decode,
    /// through a source whose bindings hold no buffers ([`ShaderForm::decodes`]).
    ///
    /// # Safety
    /// The words of the value's `size_of::<Self>()` bytes at `byte` lie inside
    /// `source`'s packet. The value's handles are accessed only where the
    /// bindings from `binding` hold the buffers they name, as the consuming
    /// kernel requires. Each decoded [`NoAlias`] input also retains its contract
    /// throughout every consuming kernel invocation, including device completion.
    /// Representation validation does not establish buffer disjointness or
    /// synchronization; unused decoded handles need not name accessible storage.
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, binding: u32) -> Option<Self>;

    /// Write the value's bytes at `byte`. Padding bytes keep their contents.
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32);
}

/// The bytes and buffers a [`ShaderArg::decode`] reads.
pub trait ShaderArgSource {
    /// The packet word at a four-byte-aligned `byte`.
    ///
    /// # Safety
    /// The word lies inside the encoded packet.
    unsafe fn word(&self, byte: u32) -> u32;

    /// Read-only view `offset` bytes into storage `binding`. Building the view
    /// accesses nothing.
    ///
    /// # Safety
    /// The view is read only where the binding holds a buffer it may read.
    unsafe fn storage<T>(&self, binding: u32, offset: u32) -> Global<T>;

    /// Writable view `offset` bytes into storage `binding`. Building the view
    /// accesses nothing.
    ///
    /// # Safety
    /// The view is accessed only where the binding holds a buffer it may write.
    unsafe fn storage_mut<T>(&self, binding: u32, offset: u32) -> Global<T, ReadWrite>;
}

/// The bytes a [`ShaderArg::encode`] writes.
pub trait ShaderArgSink {
    fn write(&mut self, byte: u32, bytes: &[u8]);

    /// A `Global` field at `byte` whose view starts `offset` bytes into its
    /// binding. Views arrive in binding order, so a sink that rebases them
    /// (for example onto a buffer range's start) can count them.
    fn view(&mut self, byte: u32, offset: u64) {
        self.write(byte, &offset.to_le_bytes());
    }
}

/// A packet type's shader argument form, erased so that a kernel descriptor
/// can carry it: how a value writes its bytes, whether an entry can rebuild
/// it from them and how many views it names. A host launcher uses it to hand
/// a packet to a device that takes bytes and bindings instead of addresses.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub struct ShaderForm<A> {
    encode: fn(&A, &mut dyn ShaderArgSink),
    decodes: fn(&[u8]) -> bool,
    views: u32,
}
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
impl<A> Copy for ShaderForm<A> {}
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
impl<A> Clone for ShaderForm<A> {
    fn clone(&self) -> Self {
        *self
    }
}
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
impl<A: ShaderArg> ShaderForm<A> {
    pub const fn of() -> Self {
        fn erased<A: ShaderArg>(args: &A, sink: &mut dyn ShaderArgSink) {
            args.encode(sink, 0);
        }
        fn decodes<A: ShaderArg>(packet: &[u8]) -> bool {
            /// Packet words on the host. A view is rebuilt as its offset and
            /// never dereferenced.
            struct Words<'a>(&'a [u8]);
            impl ShaderArgSource for Words<'_> {
                unsafe fn word(&self, byte: u32) -> u32 {
                    u32::from_le_bytes(*self.0[byte as usize..].first_chunk().expect("a whole packet word"))
                }
                unsafe fn storage<T>(&self, _: u32, offset: u32) -> Global<T> {
                    Global::new(core::ptr::without_provenance(offset as usize))
                }
                unsafe fn storage_mut<T>(&self, _: u32, offset: u32) -> Global<T, ReadWrite> {
                    Global::new_mut(core::ptr::without_provenance_mut(offset as usize))
                }
            }
            // SAFETY: the length check keeps every word of the value inside
            // the slice, whose contents decode validates. `Words` hands out
            // offsets that nothing reads through: the rebuilt value is
            // forgotten, not used or dropped.
            packet.len() >= size_of::<A>().next_multiple_of(4)
                && unsafe { A::decode(&Words(packet), 0, 0) }
                    .map(core::mem::forget)
                    .is_some()
        }
        Self {
            encode: erased::<A>,
            decodes: decodes::<A>,
            views: A::BINDINGS,
        }
    }
}
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
impl<A> ShaderForm<A> {
    /// Storage bindings the packet's views take, in field order.
    pub const fn views(&self) -> u32 {
        self.views
    }
    /// Write `args` at byte zero of `sink`; each view reaches [`ShaderArgSink::view`]
    /// with the handle's address, in binding order.
    pub fn encode(&self, args: &A, sink: &mut dyn ShaderArgSink) {
        (self.encode)(args, sink)
    }
    /// Whether an entry rebuilds a value from `packet`, its whole words with
    /// each view field holding the view's byte offset in its binding. An
    /// entry returns without running its kernel when this is false, so a
    /// launcher checks first.
    pub fn decodes(&self, packet: &[u8]) -> bool {
        (self.decodes)(packet)
    }
    /// [`Self::decodes`] without the packet type, for a launch description
    /// that outlives it.
    pub const fn decoder(&self) -> fn(&[u8]) -> bool {
        self.decodes
    }
}

/// Selects a packet's [`ShaderForm`] for `#[kernel]`, which sees only the
/// packet's tokens: the inherent constant exists when the packet implements
/// [`ShaderArg`] and otherwise the trait's `None` is found. Packets encode on
/// 64-bit hosts only, so other hosts always find `None`.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
#[doc(hidden)]
pub mod __form {
    use super::*;

    pub struct Probe<A>(PhantomData<A>);
    #[cfg(target_pointer_width = "64")]
    impl<A: ShaderArg> Probe<A> {
        pub const FORM: Option<ShaderForm<A>> = Some(ShaderForm::of());
    }
    pub trait Formless<A> {
        const FORM: Option<ShaderForm<A>> = None;
    }
    impl<A> Formless<A> for Probe<A> {}
}

/// Writes inside the slice; a write past its end panics.
impl ShaderArgSink for [u8] {
    fn write(&mut self, byte: u32, bytes: &[u8]) {
        self[byte as usize..][..bytes.len()].copy_from_slice(bytes);
    }
}

/// The `bits`-wide field at a naturally aligned `byte`, zero-extended. The
/// arithmetic stays in U32: the shader profile has no live narrow integers,
/// and a caller that compares the result keeps it that way.
#[inline(always)]
pub(crate) unsafe fn field<S: ShaderArgSource>(source: &S, byte: u32, bits: u32) -> u32 {
    let word = unsafe { source.word(byte & !3) } >> ((byte & 3) * 8);
    if bits == 32 { word } else { word & ((1 << bits) - 1) }
}

/// The two words of a 64-bit field, low first.
#[inline(always)]
unsafe fn words<S: ShaderArgSource>(source: &S, byte: u32) -> (u32, u32) {
    unsafe { (source.word(byte), source.word(byte + 4)) }
}

/// Read every bit of a `u64` field marked `#[shader_arg(full_width)]`.
///
/// # Safety
/// `byte` is four-byte aligned and both words lie inside the source packet.
#[doc(hidden)]
#[inline(always)]
pub unsafe fn decode_full_width_u64<S: ShaderArgSource>(source: &S, byte: u32) -> u64 {
    let (low, high) = unsafe { words(source, byte) };
    u64::from(low) | (u64::from(high) << 32)
}

/// The shader argument form of a `repr(u8)` enum: its discriminant byte. Any
/// other byte does not decode.
macro_rules! variant_shader_arg {
    ($name:ident: $($variant:ident),+) => {
        impl $crate::shader_arg::ShaderArg for $name {
            const BINDINGS: u32 = 0;
            #[inline(always)]
            unsafe fn decode<S: $crate::shader_arg::ShaderArgSource>(source: &S, byte: u32, _: u32) -> Option<Self> {
                // Compared as U32, so no narrow integer stays live on the shader.
                let value = unsafe { $crate::shader_arg::field(source, byte, 8) };
                $(if value == Self::$variant as u32 {
                    return Some(Self::$variant);
                })+
                None
            }
            #[inline(always)]
            fn encode<K: $crate::shader_arg::ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
                $crate::shader_arg::ShaderArg::encode(&(*self as u8), sink, byte);
            }
        }
    };
}
pub(crate) use variant_shader_arg;

macro_rules! scalar {
    ($($ty:ty: $bits:literal),*) => {$(
        impl ShaderArg for $ty {
            const BINDINGS: u32 = 0;
            #[inline(always)]
            unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, _: u32) -> Option<Self> {
                Some(unsafe { field(source, byte, $bits) } as $ty)
            }
            #[inline(always)]
            fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
                sink.write(byte, &self.to_le_bytes());
            }
        }
    )*};
}
scalar!(u8: 8, i8: 8, u16: 16, i16: 16, u32: 32, i32: 32);

impl ShaderArg for f32 {
    const BINDINGS: u32 = 0;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, _: u32) -> Option<Self> {
        Some(f32::from_bits(unsafe { field(source, byte, 32) }))
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        sink.write(byte, &self.to_le_bytes());
    }
}

impl ShaderArg for f64 {
    const BINDINGS: u32 = 0;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, _: u32) -> Option<Self> {
        Some(f64::from_bits(unsafe { decode_full_width_u64(source, byte) }))
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        sink.write(byte, &self.to_le_bytes());
    }
}

impl ShaderArg for bool {
    const BINDINGS: u32 = 0;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, _: u32) -> Option<Self> {
        match unsafe { field(source, byte, 8) } {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        sink.write(byte, &[*self as u8]);
    }
}

impl ShaderArg for u64 {
    const BINDINGS: u32 = 0;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, _: u32) -> Option<Self> {
        let (low, high) = unsafe { words(source, byte) };
        (high == 0).then_some(low as u64)
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        sink.write(byte, &self.to_le_bytes());
    }
}

impl ShaderArg for i64 {
    const BINDINGS: u32 = 0;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, _: u32) -> Option<Self> {
        let (low, high) = unsafe { words(source, byte) };
        // The high word must be the low word's sign extension.
        (high == ((low as i32) >> 31) as u32).then_some(low as i32 as i64)
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        sink.write(byte, &self.to_le_bytes());
    }
}

impl ShaderArg for () {
    const BINDINGS: u32 = 0;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(_: &S, _: u32, _: u32) -> Option<Self> {
        Some(())
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, _: &mut K, _: u32) {}
}

impl<T> ShaderArg for PhantomData<T> {
    const BINDINGS: u32 = 0;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(_: &S, _: u32, _: u32) -> Option<Self> {
        Some(PhantomData)
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, _: &mut K, _: u32) {}
}

impl<T: ShaderArg, const N: usize> ShaderArg for [T; N] {
    const BINDINGS: u32 = {
        assert!(N <= u32::MAX as usize);
        T::BINDINGS * N as u32
    };

    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, binding: u32) -> Option<Self> {
        const { assert!(size_of::<Self>() <= u32::MAX as usize) };
        core::array::try_from_fn(|index| unsafe {
            T::decode(
                source,
                byte + (index * size_of::<T>()) as u32,
                binding + index as u32 * T::BINDINGS,
            )
        })
    }

    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        const { assert!(size_of::<Self>() <= u32::MAX as usize) };
        for (index, value) in self.iter().enumerate() {
            value.encode(sink, byte + (index * size_of::<T>()) as u32);
        }
    }
}

/// The view's byte offset, when the shader can address it: aligned for `T` and
/// below 2^31, the donor's `isize` limit on pointer offsets.
#[inline(always)]
unsafe fn view_offset<T, S: ShaderArgSource>(source: &S, byte: u32) -> Option<u32> {
    let (offset, high) = unsafe { words(source, byte) };
    (high == 0 && offset <= i32::MAX as u32 && offset & (align_of::<T>() as u32 - 1) == 0).then_some(offset)
}

impl<T> ShaderArg for Global<T, ReadOnly> {
    const BINDINGS: u32 = 1;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, binding: u32) -> Option<Self> {
        let offset = unsafe { view_offset::<T, S>(source, byte) }?;
        Some(unsafe { source.storage(binding, offset) })
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        // A 32-bit host's `Global` is four bytes, so its packet layout differs from the donor's.
        const { assert!(size_of::<Self>() == 8, "shader packets are encoded on a 64-bit host") };
        sink.view(byte, self.as_ptr().addr() as u64);
    }
}

impl<T> ShaderArg for Global<T, ReadWrite> {
    const BINDINGS: u32 = 1;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, binding: u32) -> Option<Self> {
        let offset = unsafe { view_offset::<T, S>(source, byte) }?;
        Some(unsafe { source.storage_mut(binding, offset) })
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        // A 32-bit host's `Global` is four bytes, so its packet layout differs from the donor's.
        const { assert!(size_of::<Self>() == 8, "shader packets are encoded on a 64-bit host") };
        sink.view(byte, self.as_ptr().addr() as u64);
    }
}

impl<T> ShaderArg for Global<T, NoAlias> {
    const BINDINGS: u32 = 1;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, binding: u32) -> Option<Self> {
        let offset = unsafe { view_offset::<T, S>(source, byte) }?;
        // Decode's caller retains the input contract for every consuming invocation.
        Some(unsafe { Self::new_noalias(source.storage::<T>(binding, offset).as_ptr()) })
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        const { assert!(size_of::<Self>() == 8, "shader packets are encoded on a 64-bit host") };
        sink.view(byte, self.as_ptr().addr() as u64);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Packet bytes on the host, with each binding's views at their offsets.
    pub(crate) struct Bytes<'a>(pub(crate) &'a [u8]);
    impl ShaderArgSource for Bytes<'_> {
        unsafe fn word(&self, byte: u32) -> u32 {
            u32::from_le_bytes(self.0[byte as usize..][..4].try_into().unwrap())
        }
        unsafe fn storage<T>(&self, binding: u32, offset: u32) -> Global<T> {
            Global::new(core::ptr::without_provenance(
                ((binding as usize) << 32) | offset as usize,
            ))
        }
        unsafe fn storage_mut<T>(&self, binding: u32, offset: u32) -> Global<T, ReadWrite> {
            Global::new_mut(core::ptr::without_provenance_mut(
                ((binding as usize) << 32) | offset as usize,
            ))
        }
    }

    /// Room for the packets tested here; padding keeps its filler.
    pub(crate) fn encoded<T: ShaderArg>(value: &T) -> [u8; 128] {
        assert!(size_of::<T>() <= 128);
        let mut bytes = [0xa5; 128];
        value.encode(bytes.as_mut_slice(), 0);
        bytes
    }

    pub(crate) fn decoded<T: ShaderArg>(bytes: &[u8]) -> Option<T> {
        unsafe { T::decode(&Bytes(bytes), 0, 0) }
    }

    #[test]
    fn fixed_arrays_preserve_element_layout_and_admission() {
        let narrow = [[1_u16, 0xbeef, u16::MAX], [7, 3, 4096]];
        assert_eq!(decoded::<[[u16; 3]; 2]>(&encoded(&narrow)), Some(narrow));
        assert_eq!(decoded::<[u32; 0]>(&encoded(&[] as &[u32; 0])), Some([]));
        assert_eq!(
            decoded::<[u64; 2]>(&encoded(&[0_u64, u32::MAX as u64])),
            Some([0, u32::MAX as u64])
        );
        assert!(decoded::<[u64; 2]>(&encoded(&[0_u64, 1 << 32])).is_none());
        assert!(decoded::<[bool; 3]>(&[0, 1, 2, 0]).is_none());
    }

    #[test]
    fn double_fields_keep_every_bit() {
        for bits in [
            0_u64,
            1,
            0x8000_0000_0000_0000,
            0x3ff0_0000_0000_0001,
            0x7ff0_0000_0000_0000,
            0xfff8_1234_5678_9abc,
        ] {
            let value = f64::from_bits(bits);
            assert_eq!(decoded::<f64>(&encoded(&value)).unwrap().to_bits(), bits);
        }
    }

    #[test]
    fn fixed_arrays_keep_resource_binding_order() {
        #[repr(C)]
        #[derive(clumsy_compute::ShaderArg)]
        struct ArrayPacket {
            inputs: [Global<f32>; 2],
            output: Global<u16, ReadWrite>,
        }
        let packet = ArrayPacket {
            inputs: [
                Global::new(core::ptr::without_provenance(12)),
                Global::new(core::ptr::without_provenance(20)),
            ],
            output: Global::new_mut(core::ptr::without_provenance_mut(6)),
        };
        assert_eq!(ArrayPacket::BINDINGS, 3);
        let decoded: ArrayPacket = decoded(&encoded(&packet)).unwrap();
        assert_eq!(decoded.inputs[0].as_ptr().addr(), 12);
        assert_eq!(decoded.inputs[1].as_ptr().addr(), (1 << 32) | 20);
        assert_eq!(decoded.output.as_ptr().addr(), (2 << 32) | 6);
    }

    #[repr(C)]
    #[derive(Clone, Copy, clumsy_compute::ShaderArg)]
    struct Packet {
        input: Global<f32>,
        flag: bool,
        small: u16,
        output: Global<u16, ReadWrite>,
        len: u64,
        stride: i64,
        scale: f32,
        unit: (),
    }

    #[test]
    fn packets_round_trip_with_positional_bindings() {
        let packet = Packet {
            input: Global::new(core::ptr::without_provenance(64)),
            flag: true,
            small: 0xbeef,
            output: Global::new_mut(core::ptr::without_provenance_mut(6)),
            len: 0xffff_ffff,
            stride: -3,
            scale: -1.5,
            unit: (),
        };
        assert_eq!(Packet::BINDINGS, 2);
        let bytes = encoded(&packet);
        let decoded: Packet = decoded(&bytes).unwrap();
        // Bindings follow field order: input takes 0 and output 1.
        assert_eq!(decoded.input.as_ptr().addr(), 64);
        assert_eq!(decoded.output.as_ptr().addr(), (1 << 32) | 6);
        assert!(decoded.flag);
        assert_eq!(decoded.small, 0xbeef);
        assert_eq!(decoded.len, 0xffff_ffff);
        assert_eq!(decoded.stride, -3);
        assert_eq!(decoded.scale, -1.5);
    }

    #[test]
    fn full_width_fields_keep_bits_and_leave_dimensions_and_views_bounded() {
        #[repr(C)]
        #[derive(Clone, Copy, clumsy_compute::ShaderArg)]
        struct RandomPacket {
            input: Global<u32>,
            len: u64,
            #[shader_arg(full_width)]
            seed: u64,
            #[shader_arg(full_width)]
            cutoff: u64,
            output: Global<u32, ReadWrite>,
        }
        let packet = RandomPacket {
            input: Global::new(core::ptr::without_provenance(4)),
            len: u32::MAX as u64,
            seed: u64::MAX,
            cutoff: 1 << 32,
            output: Global::new_mut(core::ptr::without_provenance_mut(8)),
        };
        assert_eq!(RandomPacket::BINDINGS, 2);
        for seed in [0, u32::MAX as u64, 1 << 32, 1 << 63, 0x1234_5678_9abc_def0, u64::MAX] {
            let bytes = encoded(&RandomPacket { seed, ..packet });
            let back: RandomPacket = decoded(&bytes).unwrap();
            assert_eq!(back.seed, seed);
            assert_eq!(back.cutoff, 1 << 32);
            assert_eq!(back.len, u32::MAX as u64);
            assert_eq!(back.input.as_ptr().addr(), 4);
            assert_eq!(back.output.as_ptr().addr(), (1 << 32) | 8);
        }
        assert!(decoded::<RandomPacket>(&encoded(&RandomPacket { len: 1 << 32, ..packet })).is_none());
        assert!(
            decoded::<RandomPacket>(&encoded(&RandomPacket {
                input: Global::new(core::ptr::without_provenance(1 << 31)),
                ..packet
            }))
            .is_none()
        );
    }

    #[test]
    fn noalias_packet_uses_read_only_bindings_and_executes_with_overlapping_readers() {
        use core::cell::Cell;

        #[repr(C)]
        #[derive(clumsy_compute::ShaderArg)]
        struct Inputs {
            input: Global<u32, NoAlias>,
            ordinary: Global<u32>,
            output: Global<u32, ReadWrite>,
        }
        struct Source<'a> {
            packet: &'a [u8],
            input: &'a [u32],
            output: *mut u32,
            read_bindings: Cell<u32>,
            write_bindings: Cell<u32>,
        }
        impl ShaderArgSource for Source<'_> {
            unsafe fn word(&self, byte: u32) -> u32 {
                u32::from_le_bytes(self.packet[byte as usize..][..4].try_into().unwrap())
            }
            unsafe fn storage<T>(&self, binding: u32, offset: u32) -> Global<T> {
                assert!(binding < 2);
                assert_eq!(offset, 4);
                self.read_bindings.set(self.read_bindings.get() | (1 << binding));
                Global::new(unsafe { self.input.as_ptr().byte_add(offset as usize).cast() })
            }
            unsafe fn storage_mut<T>(&self, binding: u32, offset: u32) -> Global<T, ReadWrite> {
                assert_eq!(binding, 2);
                assert_eq!(offset, 4);
                self.write_bindings.set(self.write_bindings.get() | (1 << binding));
                Global::new_mut(unsafe { self.output.byte_add(offset as usize).cast() })
            }
        }
        // These host handles encode offsets; no memory is accessed through them.
        let packet = Inputs {
            input: unsafe { Global::new_noalias(core::ptr::without_provenance(4)) },
            ordinary: Global::new(core::ptr::without_provenance(4)),
            output: Global::new_mut(core::ptr::without_provenance_mut(4)),
        };
        let bytes = encoded(&packet);
        let form = ShaderForm::<Inputs>::of();
        assert_eq!(form.views(), 3);
        assert_eq!(size_of::<Inputs>(), 3 * size_of::<Global<u32>>());
        assert!(form.decodes(&bytes));
        let mut misaligned = bytes;
        misaligned[..8].copy_from_slice(&3u64.to_le_bytes());
        assert!(!form.decodes(&misaligned));

        let values = [5u32, 9, 12];
        let mut output = [99u32; 3];
        let source = Source {
            packet: &bytes,
            input: &values,
            output: output.as_mut_ptr(),
            read_bindings: Cell::new(0),
            write_bindings: Cell::new(0),
        };
        // Both input bindings read the same unchanged element. Output is disjoint.
        unsafe {
            let decoded = Inputs::decode(&source, 0, 0).unwrap();
            let input: Global<u32, NoAlias> = decoded.input.read_only();
            decoded.output.set(0, input.get(0) + decoded.ordinary.get(0));
        }
        assert_eq!(source.read_bindings.get(), 0b011);
        assert_eq!(source.write_bindings.get(), 0b100);
        assert_eq!(output, [99, 18, 99]);
        assert_eq!(values, [5, 9, 12]);
    }

    #[test]
    fn values_without_a_shader_form_do_not_decode() {
        let base = Packet {
            input: Global::new(core::ptr::without_provenance(64)),
            flag: false,
            small: 0,
            output: Global::new_mut(core::ptr::without_provenance_mut(0)),
            len: 0,
            stride: 0,
            scale: 0.,
            unit: (),
        };
        assert!(decoded::<Packet>(&encoded(&base)).is_some());
        let reject = |packet: Packet| decoded::<Packet>(&encoded(&packet)).is_none();
        assert!(reject(Packet { len: 1 << 32, ..base }));
        assert!(reject(Packet {
            stride: 1 << 31,
            ..base
        }));
        assert!(reject(Packet {
            stride: -(1 << 31) - 1,
            ..base
        }));
        assert!(!reject(Packet {
            stride: -(1 << 31),
            ..base
        }));
        assert!(reject(Packet {
            input: Global::new(core::ptr::without_provenance(1 << 31)),
            ..base
        }));
        assert!(reject(Packet {
            input: Global::new(core::ptr::without_provenance(1 << 32)),
            ..base
        }));
        assert!(reject(Packet {
            input: Global::new(core::ptr::without_provenance(66)),
            ..base
        }));
        assert!(reject(Packet {
            output: Global::new_mut(core::ptr::without_provenance_mut(3)),
            ..base
        }));
        let mut bytes = encoded(&base);
        bytes[core::mem::offset_of!(Packet, flag)] = 2;
        assert!(decoded::<Packet>(&bytes).is_none());
    }

    #[test]
    fn operation_parameters_round_trip_and_unknown_variants_do_not_decode() {
        use crate::{
            BF16,
            F16,
            ops::{
                Affine,
                Div,
                Fma,
                Policy,
                Recip,
                Round,
                RoundMode,
                Rounding,
                Rsqrt,
                Sqrt,
                backward::recipe::DerivativeExp,
            },
        };
        let div = Div(Policy::Approx, Rounding::Floor);
        assert_eq!(decoded::<Div>(&encoded(&div)), Some(div));
        for mode in [
            RoundMode::NearestEven,
            RoundMode::NearestAway,
            RoundMode::TowardZero,
            RoundMode::Up,
            RoundMode::Down,
        ] {
            assert_eq!(decoded::<Round>(&encoded(&Round(mode))), Some(Round(mode)));
        }
        for policy in [Policy::Full, Policy::Approx] {
            assert_eq!(decoded::<Sqrt>(&encoded(&Sqrt(policy))), Some(Sqrt(policy)));
            assert_eq!(decoded::<Recip>(&encoded(&Recip(policy))), Some(Recip(policy)));
            assert_eq!(decoded::<Rsqrt>(&encoded(&Rsqrt(policy))), Some(Rsqrt(policy)));
            assert_eq!(decoded::<Fma>(&encoded(&Fma(policy))), Some(Fma(policy)));
        }
        // Each field is one byte; a byte past its enum's variants does not decode.
        let mut bytes = encoded(&Div(Policy::Full, Rounding::Default));
        bytes[1] = 3;
        assert_eq!(decoded::<Div>(&bytes), None);
        bytes[..2].copy_from_slice(&[2, 0]);
        assert_eq!(decoded::<Div>(&bytes), None);
        let affine = decoded::<Affine<f32>>(&encoded(&Affine { mul: 1.5f32, add: -2. })).unwrap();
        assert_eq!((affine.mul, affine.add), (1.5, -2.));
        let half = Affine {
            mul: F16::from_bits(0x3e00),
            add: F16::from_bits(0xc000),
        };
        let half = decoded::<Affine<F16>>(&encoded(&half)).unwrap();
        assert_eq!((half.mul.to_bits(), half.add.to_bits()), (0x3e00, 0xc000));
        assert_eq!(
            decoded::<BF16>(&encoded(&BF16::from_bits(0x7fc1))).map(BF16::to_bits),
            Some(0x7fc1)
        );
        let mut bytes = encoded(&Round(RoundMode::Down));
        bytes[0] = 5;
        assert_eq!(decoded::<Round>(&bytes), None);
        // The derivative's variants skip a discriminant; the gap is no variant.
        for (byte, variant) in [
            (0, Some(DerivativeExp::NativeNegative)),
            (1, Some(DerivativeExp::Accurate)),
            (2, None),
            (3, Some(DerivativeExp::Libm)),
            (4, Some(DerivativeExp::Native)),
            (5, None),
        ] {
            let mut bytes = encoded(&DerivativeExp::Native);
            bytes[0] = byte;
            assert_eq!(decoded::<DerivativeExp>(&bytes), variant);
        }
    }

    #[test]
    fn clamp_bounds_decode_only_as_an_ordered_interval() {
        use crate::ops::Clamp;
        let clamp = Clamp::new(-1.5f32, 2.25).unwrap();
        let bytes = encoded(&clamp);
        let back = decoded::<Clamp<f32>>(&bytes).unwrap();
        assert_eq!((back.min(), back.max()), (-1.5, 2.25));
        let point = decoded::<Clamp<f32>>(&encoded(&Clamp::new(0.5f32, 0.5).unwrap())).unwrap();
        assert_eq!((point.min(), point.max()), (0.5, 0.5));
        // Bytes no constructor writes: the bounds swapped, then a NaN in each place.
        let bounds = |min: f32, max: f32| {
            let mut bytes = bytes;
            bytes[..4].copy_from_slice(&min.to_le_bytes());
            bytes[4..8].copy_from_slice(&max.to_le_bytes());
            decoded::<Clamp<f32>>(&bytes).is_some()
        };
        assert!(bounds(-1.5, 2.25));
        assert!(bounds(f32::NEG_INFINITY, f32::INFINITY));
        assert!(!bounds(2.25, -1.5));
        assert!(!bounds(f32::NAN, 2.25));
        assert!(!bounds(-1.5, f32::NAN));
    }

    #[test]
    fn inline_axes_round_trip_and_external_axes_do_not_decode() {
        use crate::element::packet::{
            Axes,
            Dividers,
        };
        let inline = Axes::<2, 4>::inline(&[5, 3], [&[2, 10]], Dividers::None);
        let bytes = encoded(&inline);
        let round_trip: Axes<2, 4> = decoded(&bytes).unwrap();
        assert_eq!(encoded(&round_trip), bytes);
        assert_eq!(round_trip.rank(), 2);
        let external = Axes::<2, 4>::external(Global::new(core::ptr::without_provenance(8)), 2);
        assert!(decoded::<Axes<2, 4>>(&encoded(&external)).is_none());
    }

    #[test]
    fn bound_axes_reserve_a_metadata_view_and_validate_the_complete_span() {
        use crate::element::packet::BoundAxes;
        #[repr(C)]
        #[derive(clumsy_compute::ShaderArg)]
        struct WithAxes {
            input: Global<u8>,
            axes: BoundAxes<4>,
            output: Global<u32, ReadWrite>,
        }
        let packet = WithAxes {
            input: Global::new(core::ptr::without_provenance(1)),
            axes: BoundAxes::external(Global::new(core::ptr::without_provenance(16)), 3),
            output: Global::new_mut(core::ptr::without_provenance_mut(4)),
        };
        assert_eq!(WithAxes::BINDINGS, 3);
        let round_trip: WithAxes = decoded(&encoded(&packet)).unwrap();
        assert!(round_trip.axes.is_indirect());
        assert_eq!(round_trip.axes.rank(), 3);
        assert_eq!(
            unsafe { round_trip.axes.external_handle() }.as_ptr().addr(),
            (1 << 32) | 16
        );
        assert_eq!(round_trip.output.as_ptr().addr(), (2 << 32) | 4);
        let accepts = |offset, rank| {
            let axes = BoundAxes::<4>::external(Global::new(core::ptr::without_provenance(offset)), rank);
            decoded::<BoundAxes<4>>(&encoded(&axes)).is_some()
        };
        assert!(accepts(0, 0));
        assert!(accepts((1 << 31) - 40, 1));
        assert!(!accepts((1 << 31) - 32, 1));
        assert!(!accepts(4, 1));
        assert!(!accepts(1 << 32, 0));
        assert!(!accepts(0, 1 << 32));
        assert!(!accepts(0, 1 << 26));
        assert!(decoded::<BoundAxes<4>>(&encoded(&BoundAxes::<4>::flat())).is_none());
    }

    #[test]
    fn shader_axis_rank_must_fit_its_inline_storage() {
        use crate::element::packet::{
            Axes,
            Dividers,
        };
        let form = ShaderForm::<Axes<4>>::of();
        for packet in [
            Axes::<4>::flat(),
            Axes::inline(&[1; 6], [&[0; 6]], Dividers::None),
            Axes::inline(&[1; 6], [&[0; 6]], Dividers::Count),
            Axes::inline(&[1; 6], [&[0; 6]], Dividers::CountAndSpans),
        ] {
            let bytes = encoded(&packet);
            assert!(form.decodes(&bytes));
            let flags = u64::from_le_bytes(bytes[..8].try_into().unwrap()) & (3 << 61);
            for rank in [7, 1 << 32, (1 << 61) - 1] {
                let mut malformed = bytes;
                malformed[..8].copy_from_slice(&(flags | rank).to_le_bytes());
                assert!(!form.decodes(&malformed), "accepted rank {rank} with flags {flags:#x}");
            }
        }
        let mut empty = encoded(&Axes::<4, 0>::flat());
        assert!(ShaderForm::<Axes<4, 0>>::of().decodes(&empty));
        empty[..8].copy_from_slice(&1u64.to_le_bytes());
        assert!(!ShaderForm::<Axes<4, 0>>::of().decodes(&empty));
    }
}
