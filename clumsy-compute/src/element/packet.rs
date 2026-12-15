//! Native strided-operand transport. Geometry selection lives here; arithmetic,
//! scheduling, metadata ownership and tensor-value loads stay with their owners.

use super::{
    Axes as AxisValues,
    MemoryAxes,
    offsets_unchecked,
    prepare_divisor,
};
use crate::memory::{
    Global,
    Memory,
};

const EXTERNAL: u64 = 1 << 63;
const NARROW: u64 = 1 << 62;
const PREPARED: u64 = 1 << 61;

/// Eligibility for the two trailing prepared-divider planes. Count-only
/// preparation retains wide input offsets; span-bounded consumers may narrow.
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum Dividers {
    None,
    Count,
    CountAndSpans,
}

#[repr(C)]
#[derive(Clone, Copy)]
union Payload<const ROWS: usize, const CAPACITY: usize> {
    inline: [[u32; CAPACITY]; ROWS],
    external: Global<u64>,
}

/// One encoding for flat, inline and external axes. Inline planes contain
/// dimensions, input element strides, then optional multipliers and shifts.
/// External words retain the caller's plane semantics; most consumers use
/// dimensions followed by strides, while indexing can carry additional bounds.
/// CAPACITY=0 keeps external-only packets to a tag and pointer. Use
/// [`BoundAxes`] when shaders must read that pointer through a storage binding.
///
/// The packet owns inline values and borrows external storage. Rebinding a
/// device metadata address never reads it on the host. A flat packet denotes
/// identity offsets, independently of the numerical decoder's scalar rank zero.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Axes<const ROWS: usize, const CAPACITY: usize = 6, const BOUND: bool = false> {
    tag: u64,
    payload: Payload<ROWS, CAPACITY>,
}

/// External-only shader packet. The metadata is a read-only view of `ROWS`
/// planes of `rank` U64 words. Binding count is a property of the field type,
/// not the runtime tag: ordinary flat/inline axes keep their zero-binding ABI.
pub type BoundAxes<const ROWS: usize> = Axes<ROWS, 0, true>;

impl<const ROWS: usize> crate::shader_arg::ShaderArg for BoundAxes<ROWS> {
    const BINDINGS: u32 = 1;

    #[inline(always)]
    unsafe fn decode<S: crate::shader_arg::ShaderArgSource>(source: &S, byte: u32, binding: u32) -> Option<Self> {
        const { assert!(ROWS > 0) };
        if unsafe { source.word(byte + 4) } != (EXTERNAL >> 32) as u32 {
            return None;
        }
        let rank = unsafe { source.word(byte) };
        let payload = byte + core::mem::offset_of!(Self, payload) as u32;
        let axes = unsafe { Global::<u64>::decode(source, payload, binding) }?;
        // Global checks the origin. Here the whole plane extent is known;
        // the caller must still supply an initialized view of that size.
        let remaining = i32::MAX as u32 - unsafe { source.word(payload) };
        if rank as usize > remaining as usize / size_of::<u64>() / ROWS {
            return None;
        }
        Some(Self::external(axes, rank as usize))
    }

    #[inline(always)]
    fn encode<K: crate::shader_arg::ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        sink.write(byte, &self.tag.to_le_bytes());
        let payload = byte + core::mem::offset_of!(Self, payload) as u32;
        if self.is_indirect() {
            unsafe { self.external_handle() }.encode(sink, payload);
        } else {
            // Keep following bindings in position even for a rejected tag.
            sink.view(payload, 0);
        }
    }
}

/// Flat and inline axes only: the external form's metadata pointer takes no
/// binding, so it has no shader form and does not decode. Both tag words are
/// read, since the flags sit in the high one. Inline rank must fit the backing
/// planes before it can become a donor-width index.
impl<const ROWS: usize, const CAPACITY: usize> crate::shader_arg::ShaderArg for Axes<ROWS, CAPACITY> {
    const BINDINGS: u32 = 0;
    #[inline(always)]
    unsafe fn decode<S: crate::shader_arg::ShaderArgSource>(source: &S, byte: u32, _: u32) -> Option<Self> {
        let tag = unsafe { source.word(byte) as u64 | (source.word(byte + 4) as u64) << 32 };
        if tag & EXTERNAL != 0 || tag & !(NARROW | PREPARED) > CAPACITY as u64 {
            return None;
        }
        let payload = byte + core::mem::offset_of!(Self, payload) as u32;
        let mut result = Self::flat();
        result.tag = tag;
        let mut row = 0;
        while row < ROWS {
            let mut column = 0;
            while column < CAPACITY {
                let at = payload + ((row * CAPACITY + column) * size_of::<u32>()) as u32;
                // SAFETY: `flat` initialized the inline view.
                unsafe { result.payload.inline[row][column] = source.word(at) };
                column += 1;
            }
            row += 1;
        }
        Some(result)
    }
    #[inline(always)]
    fn encode<K: crate::shader_arg::ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        sink.write(byte, &self.tag.to_le_bytes());
        let payload = byte + core::mem::offset_of!(Self, payload) as u32;
        if self.is_indirect() {
            // SAFETY: an indirect packet stores its metadata handle.
            let handle = unsafe { self.payload.external }.as_ptr().addr() as u64;
            // The handle takes no binding, so it is plain bytes and not a view.
            sink.write(payload, &handle.to_le_bytes());
        } else {
            // SAFETY: every constructor except `external` initializes the inline view.
            for (index, value) in unsafe { self.payload.inline }.as_flattened().iter().enumerate() {
                sink.write(payload + (index * size_of::<u32>()) as u32, &value.to_le_bytes());
            }
        }
    }
}

impl<const ROWS: usize, const CAPACITY: usize, const BOUND: bool> Axes<ROWS, CAPACITY, BOUND> {
    pub const CAPACITY: usize = CAPACITY;

    pub const fn flat() -> Self {
        // Initialize both possible extents, including CAPACITY=0 and tiny
        // inline arrays whose storage is smaller than a native pointer.
        let mut payload = Payload {
            external: Global::new(core::ptr::null()),
        };
        payload.inline = [[0; CAPACITY]; ROWS];
        Self { tag: 0, payload }
    }

    pub const fn external(axes: Global<u64>, rank: usize) -> Self {
        assert!((rank as u64) < EXTERNAL);
        let mut result = Self::flat();
        result.tag = EXTERNAL | rank as u64;
        result.payload.external = axes;
        result
    }

    pub const fn with_metadata(mut self, axes: Global<u64>) -> Self {
        if self.is_indirect() {
            self.payload.external = axes;
        }
        self
    }

    pub const fn is_contiguous(&self) -> bool {
        self.tag == 0
    }
    pub const fn is_indirect(&self) -> bool {
        self.tag & EXTERNAL != 0
    }
    pub const fn rank(&self) -> usize {
        if self.is_indirect() {
            (self.tag & !EXTERNAL) as usize
        } else {
            (self.tag & !(NARROW | PREPARED)) as usize
        }
    }

    /// Construct inline geometry and prepare dividers once, if the selected
    /// count/span policy admits it. Non-admitted geometry keeps wide decoding.
    pub const fn inline<const INPUTS: usize>(dims: &[u32], strides: [&[u32]; INPUTS], dividers: Dividers) -> Self {
        assert!(ROWS > INPUTS && dims.len() <= CAPACITY);
        assert!(matches!(dividers, Dividers::None) || ROWS == INPUTS + 3);
        let mut result = Self::flat();
        result.tag = dims.len() as u64;
        let planes = unsafe { &mut result.payload.inline };
        let mut input = 0;
        while input < INPUTS {
            assert!(strides[input].len() == dims.len());
            input += 1;
        }
        let mut count = 1u64;
        let mut spans = [0u64; INPUTS];
        let mut prepared = !dims.is_empty() && !matches!(dividers, Dividers::None);
        let mut axis = 0;
        while axis < dims.len() {
            planes[0][axis] = dims[axis];
            input = 0;
            while input < INPUTS {
                planes[input + 1][axis] = strides[input][axis];
                input += 1;
            }
            if prepared {
                // Before this step count is at most i32::MAX and each field
                // is u32, so this product fits u64 even when admission fails.
                count *= dims[axis] as u64;
                prepared = dims[axis] != 0 && count <= i32::MAX as u64;
                if matches!(dividers, Dividers::CountAndSpans) {
                    input = 0;
                    while input < INPUTS && prepared {
                        spans[input] += dims[axis].saturating_sub(1) as u64 * strides[input][axis] as u64;
                        prepared = spans[input] <= i32::MAX as u64;
                        input += 1;
                    }
                }
            }
            axis += 1;
        }
        if prepared {
            result.tag |= PREPARED;
            if matches!(dividers, Dividers::CountAndSpans) {
                result.tag |= NARROW;
            }
            axis = 0;
            while axis < dims.len() {
                let (multiplier, shift) = prepare_divisor(dims[axis]);
                planes[INPUTS + 1][axis] = multiplier;
                planes[INPUTS + 2][axis] = shift;
                axis += 1;
            }
        }
        result
    }

    /// Admit a wide, plane-major shape to fully prepared narrow indexing.
    /// Singleton axes are discarded before capacity and stride-width checks.
    /// The supplied logical count and every addressed input span must fit i32.
    pub fn try_prepared<const INPUTS: usize>(words: &[u64], rank: usize, len: usize) -> Option<Self> {
        assert!(ROWS == INPUTS + 3);
        if rank == 0 || len == 0 || len > i32::MAX as usize || words.len() != rank.checked_mul(INPUTS + 1)? {
            return None;
        }
        let mut dims = [0; CAPACITY];
        let mut strides = [[0; CAPACITY]; INPUTS];
        let mut count = 1u64;
        let mut spans = [0u64; INPUTS];
        let mut kept = 0;
        for axis in 0..rank {
            let dim = words[axis];
            if dim == 0 || dim > i32::MAX as u64 {
                return None;
            }
            count = count.checked_mul(dim)?;
            if dim == 1 {
                continue;
            }
            if kept == CAPACITY {
                return None;
            }
            dims[kept] = dim as u32;
            for input in 0..INPUTS {
                let stride = words[(input + 1) * rank + axis];
                spans[input] = spans[input].checked_add((dim - 1).checked_mul(stride)?)?;
                if spans[input] > i32::MAX as u64 {
                    return None;
                }
                strides[input][kept] = stride as u32;
            }
            kept += 1;
        }
        if count != len as u64 {
            return None;
        }
        Some(Self::inline::<INPUTS>(
            &dims[..kept],
            core::array::from_fn(|input| &strides[input][..kept]),
            Dividers::CountAndSpans,
        ))
    }

    pub const fn has_dividers(&self) -> bool {
        !self.is_indirect() && self.tag & PREPARED != 0
    }

    /// Prepared decoding whose input spans also fit i32. The proof travels in
    /// the inline tag, so sharing a packet cannot turn count-only eligibility
    /// into permission to narrow an input offset.
    pub const fn has_narrow_dividers(&self) -> bool {
        self.has_dividers() && self.tag & NARROW != 0
    }

    /// Remove prepared eligibility when a separately bound count is too wide.
    pub const fn without_dividers(mut self) -> Self {
        if !self.is_indirect() {
            self.tag &= !(NARROW | PREPARED);
        }
        self
    }

    /// Borrow fixed planes after choosing inline execution. No conditional
    /// reference is introduced into a kernel's constant parameter addresses.
    /// # Safety
    /// The packet is inline and its geometry is valid for the consuming layout.
    #[inline(always)]
    pub unsafe fn inline_planes(&self) -> &[[u32; CAPACITY]; ROWS] {
        &self.payload.inline
    }

    /// # Safety
    /// The packet uses external storage. This returns its handle without IO.
    #[inline(always)]
    pub unsafe fn external_handle(&self) -> Global<u64> {
        // Reading this union arm already requires external storage. Keep that
        // fact visible before inline payload words could become an address.
        core::hint::assert_unchecked(self.is_indirect());
        self.payload.external
    }

    /// # Safety
    /// External storage contains PLANES*rank initialized words, readable on this
    /// processor and live throughout the returned borrow. Rank zero reads none.
    #[inline(always)]
    pub unsafe fn external_planes<const PLANES: usize>(&self) -> [&[u64]; PLANES] {
        let rank = self.rank();
        if rank == 0 {
            return [&[]; PLANES];
        }
        let pointer = self.external_handle().as_ptr();
        core::array::from_fn(|plane| core::slice::from_raw_parts(pointer.add(plane * rank), rank))
    }

    /// Ordinary joint projection, with no tensor-value loads.
    /// # Safety
    /// Non-flat metadata describes len logical elements with positive dimensions
    /// and INPUTS stride planes. index is in that domain; offsets fit usize and
    /// external metadata is readable on this processor. This does not validate IO.
    #[inline(always)]
    pub unsafe fn offsets<const INPUTS: usize>(&self, index: usize, len: usize) -> [usize; INPUTS] {
        const {
            assert!(INPUTS > 0 && ROWS > INPUTS);
        }
        if self.is_contiguous() {
            return [index; INPUTS];
        }
        let rank = self.rank();
        if self.is_indirect() {
            let words = self.external_handle();
            let first = words.offset_elements(rank);
            let domain = (len, MemoryAxes::new(&words, rank), MemoryAxes::new(&first, rank));
            offsets_unchecked(index, &domain, |axis| {
                core::array::from_fn(|input| words.get((input + 1) * rank + axis) as usize)
            })
        } else {
            let planes = self.inline_planes();
            let domain = (len, (rank, &planes[0]), (rank, &planes[1]));
            offsets_unchecked(index, &domain, |axis| {
                core::array::from_fn(|input| (rank, &planes[input + 1]).get_unchecked(axis))
            })
        }
    }
}
