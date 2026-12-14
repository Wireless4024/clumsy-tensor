//! Shared SIMD utilities with portable scalar fallbacks.
//!
//! [`utf8`] supplies standard-compatible borrowed, owned, and lossy UTF-8
//! conversions. [`memchr`] supplies byte and substring searches.
//! The default `simd` feature enables supported host acceleration;
//! Miri and GPU targets use scalar implementations regardless of that feature.
//! `alloc` enables allocation-backed APIs, and `std` enables host CPU detection
//! as well as `alloc`. This crate itself remains `no_std`.

#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod memchr;
pub mod utf8;
