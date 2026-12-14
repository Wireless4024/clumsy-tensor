//! The bit writer zstd streams need: bits accumulate least-significant first in
//! a 64-bit register and flush as little-endian bytes, so the decoder, which
//! starts from the last byte, reads them in reverse. The end mark is the stream's
//! highest set bit.
//!
//! Adapted from Zstandard's `lib/common/bitstream.h` under BSD-3-Clause.
//! Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
//! See `LICENSE-ZSTD` and `THIRD_PARTY_NOTICES.md` for terms, source mapping and
//! local changes.
use clumsy_compute::memory::{
    Memory,
    Writable,
};

/// Writes into `capacity` bytes at `output`; never beyond, overflow shows in `close`.
pub struct Writer<M: Memory<u8, Access: Writable>> {
    output: M,
    container: u64,
    bit_pos: u32,
    at: usize,
    /// The last position a flush may write eight bytes from.
    end: usize,
}
impl<M: Memory<u8, Access: Writable>> Writer<M> {
    /// `capacity` must exceed eight bytes.
    #[inline(always)]
    pub fn new(output: M, capacity: usize) -> Self {
        Self {
            output,
            container: 0,
            bit_pos: 0,
            at: 0,
            end: capacity - size_of::<u64>(),
        }
    }
    /// Append the low `count` bits of `value`, at most 31; the caller keeps the
    /// register below 64 bits by flushing.
    #[inline(always)]
    pub fn add(&mut self, value: u64, count: u32) {
        debug_assert!(self.bit_pos + count < u64::BITS, "bit register overflow");
        self.container |= (value & ((1u64 << count) - 1)) << self.bit_pos;
        self.bit_pos += count;
    }
    /// Write out whole bytes; at most seven bits stay in the register.
    /// # Safety
    /// `output` addresses `capacity` writable bytes.
    #[inline(always)]
    pub unsafe fn flush(&mut self) {
        let bytes = (self.bit_pos >> 3) as usize;
        let mut byte = 0;
        while byte < size_of::<u64>() {
            self.output.set(self.at + byte, (self.container >> (8 * byte)) as u8);
            byte += 1;
        }
        self.at += bytes;
        if self.at > self.end {
            self.at = self.end;
        }
        self.bit_pos &= 7;
        self.container >>= 8 * bytes;
    }
    /// Add the end mark and flush; the stream's byte length, or zero when it did not fit.
    /// # Safety
    /// `flush`'s contract.
    #[inline(always)]
    pub unsafe fn close(mut self) -> usize {
        self.add(1, 1);
        self.flush();
        if self.at >= self.end {
            return 0;
        }
        self.at + usize::from(self.bit_pos > 0)
    }
}
