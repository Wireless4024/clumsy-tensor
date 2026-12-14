//! UTF-8 conversions with standard error and ownership contracts.
//!
//! The default `simd` feature validates host input with `simdutf8`. Enable `std`
//! for runtime CPU detection and owned conversions, or `alloc` for owned
//! conversions without `std`. This crate itself remains `no_std`.
//!
//! Miri, GPU targets (`nvptx64` and `amdgpu`), and builds without the
//! `simd` feature use the standard scalar conversions. Invalid host input takes
//! a scalar fallback to preserve error details and lossy replacement behavior.
//! The fallback can make malformed inputs slower than standard validation alone.

#[cfg(feature = "alloc")]
use alloc::{
    borrow::Cow,
    string::FromUtf8Error,
    string::String,
    vec::Vec,
};

/// Validates UTF-8 without copying, preserving [`core::str::Utf8Error`].
///
/// Successful output borrows the exact input slice. On invalid input, the scalar
/// validator supplies the standard error position, length, and display text.
#[inline]
pub fn from_utf8(input: &[u8]) -> Result<&str, core::str::Utf8Error> {
    #[cfg(all(
        feature = "simd",
        not(miri),
        not(any(target_arch = "nvptx64", target_arch = "amdgpu"))
    ))]
    if let Ok(text) = simdutf8::basic::from_utf8(input) {
        return Ok(text);
    }
    core::str::from_utf8(input)
}

/// Converts owned UTF-8 bytes without copying or changing their capacity.
///
/// Errors preserve the original vector in [`FromUtf8Error::into_bytes`], just
/// like [`String::from_utf8`]. Available with `alloc` or `std`.
#[cfg(feature = "alloc")]
#[inline]
pub fn from_utf8_owned(input: Vec<u8>) -> Result<String, FromUtf8Error> {
    #[cfg(all(
        feature = "simd",
        not(miri),
        not(any(target_arch = "nvptx64", target_arch = "amdgpu"))
    ))]
    if simdutf8::basic::from_utf8(&input).is_ok() {
        // SAFETY: the exact vector was just validated as UTF-8. No byte is
        // mutated between validation and transferring its allocation to String.
        return Ok(unsafe { String::from_utf8_unchecked(input) });
    }
    String::from_utf8(input)
}

/// Borrows valid UTF-8 and replaces invalid sequences exactly like
/// [`String::from_utf8_lossy`]. Available with `alloc` or `std`.
#[cfg(feature = "alloc")]
#[inline]
pub fn from_utf8_lossy(input: &[u8]) -> Cow<'_, str> {
    #[cfg(all(
        feature = "simd",
        not(miri),
        not(any(target_arch = "nvptx64", target_arch = "amdgpu"))
    ))]
    if let Ok(text) = simdutf8::basic::from_utf8(input) {
        return Cow::Borrowed(text);
    }
    String::from_utf8_lossy(input)
}
