//! The canonical bytes of a plan row.
//!
//! A digest of these bytes lets coordinates compare their rows, so the bytes are a function of
//! the row alone. An integer is little-endian in a fixed width, a sequence follows its length,
//! and a variant follows a number its type assigns. Each mesh type writes itself where it is
//! defined and names every field, so a field added later cannot be left out unnoticed. A
//! storage format belongs to another module and is written here: a tag, then its element type
//! or encoding in the form that one's own crate serialises it in.

use crate::StorageFormat;

/// Collects canonical bytes.
#[derive(Default)]
pub(super) struct Sink(Vec<u8>);

impl Sink {
    pub(super) fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    pub(super) fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    pub(super) fn u32(&mut self, value: u32) {
        self.0.extend(value.to_le_bytes());
    }

    pub(super) fn u64(&mut self, value: u64) {
        self.0.extend(value.to_le_bytes());
    }

    /// A count or an index, in 64 bits whatever the width of `usize`.
    pub(super) fn size(&mut self, value: usize) {
        self.u64(value as u64);
    }

    pub(super) fn bytes(&mut self, bytes: &[u8]) {
        self.size(bytes.len());
        self.0.extend(bytes);
    }

    pub(super) fn put<T: Canon + ?Sized>(&mut self, value: &T) {
        value.canon(self);
    }

    pub(super) fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}

pub(super) trait Canon {
    fn canon(&self, out: &mut Sink);
}

impl Canon for u32 {
    fn canon(&self, out: &mut Sink) {
        out.u32(*self);
    }
}

impl Canon for usize {
    fn canon(&self, out: &mut Sink) {
        out.size(*self);
    }
}

impl<T: Canon> Canon for [T] {
    fn canon(&self, out: &mut Sink) {
        out.size(self.len());
        for item in self {
            out.put(item);
        }
    }
}

impl<T: Canon> Canon for Option<T> {
    fn canon(&self, out: &mut Sink) {
        match self {
            None => out.u8(0),
            Some(value) => {
                out.u8(1);
                out.put(value);
            }
        }
    }
}

/// An element type and an encoding are written in the form their own crate serialises them
/// in, parameters included.
impl Canon for StorageFormat {
    fn canon(&self, out: &mut Sink) {
        let form = match self {
            Self::Dense(dtype) => {
                out.u8(0);
                serde_json::to_vec(dtype)
            }
            Self::Encoded(format) => {
                out.u8(1);
                serde_json::to_vec(format)
            }
        };
        out.bytes(&form.expect("a format serialises as plain data"));
    }
}
