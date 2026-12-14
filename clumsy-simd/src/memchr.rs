//! Byte and substring searches with a shared SIMD/scalar selection policy.
//!
//! These functions accept arbitrary bytes and return byte offsets, not character
//! indices. Host SIMD builds delegate to `memchr`; Miri, GPU targets, and builds
//! without `simd` use slice iterators. The scalar substring fallback is a simple
//! window search and can be slower for long needles or repetitive input.

pub use implementation::{
    count,
    memchr,
    memchr2,
    memchr3,
    memmem,
    memrchr,
    memrchr2,
    memrchr3,
};

#[cfg(all(
    feature = "simd",
    not(miri),
    not(any(target_arch = "nvptx64", target_arch = "amdgpu"))
))]
mod implementation {
    pub use ::memchr::{
        memchr,
        memchr2,
        memchr3,
        memrchr,
        memrchr2,
        memrchr3,
    };

    /// Counts occurrences of one byte without allocating.
    #[inline]
    pub fn count(needle: u8, haystack: &[u8]) -> usize {
        ::memchr::memchr_iter(needle, haystack).count()
    }

    /// Finds the first or last occurrence of a byte substring.
    pub mod memmem {
        pub use ::memchr::memmem::{
            find,
            rfind,
        };
    }
}

#[cfg(not(all(
    feature = "simd",
    not(miri),
    not(any(target_arch = "nvptx64", target_arch = "amdgpu"))
)))]
mod implementation {
    /// Returns the first position of `needle` in `haystack`.
    #[inline]
    pub fn memchr(needle: u8, haystack: &[u8]) -> Option<usize> {
        haystack.iter().position(|&byte| byte == needle)
    }

    /// Returns the last position of `needle` in `haystack`.
    #[inline]
    pub fn memrchr(needle: u8, haystack: &[u8]) -> Option<usize> {
        haystack.iter().rposition(|&byte| byte == needle)
    }

    /// Returns the first position of either needle in `haystack`.
    #[inline]
    pub fn memchr2(first: u8, second: u8, haystack: &[u8]) -> Option<usize> {
        haystack.iter().position(|&byte| byte == first || byte == second)
    }

    /// Returns the last position of either needle in `haystack`.
    #[inline]
    pub fn memrchr2(first: u8, second: u8, haystack: &[u8]) -> Option<usize> {
        haystack.iter().rposition(|&byte| byte == first || byte == second)
    }

    /// Returns the first position of any of the three needles in `haystack`.
    #[inline]
    pub fn memchr3(first: u8, second: u8, third: u8, haystack: &[u8]) -> Option<usize> {
        haystack
            .iter()
            .position(|&byte| byte == first || byte == second || byte == third)
    }

    /// Returns the last position of any of the three needles in `haystack`.
    #[inline]
    pub fn memrchr3(first: u8, second: u8, third: u8, haystack: &[u8]) -> Option<usize> {
        haystack
            .iter()
            .rposition(|&byte| byte == first || byte == second || byte == third)
    }

    /// Counts occurrences of one byte without allocating.
    #[inline]
    pub fn count(needle: u8, haystack: &[u8]) -> usize {
        haystack.iter().filter(|&&byte| byte == needle).count()
    }

    /// Finds the first or last occurrence of a byte substring.
    pub mod memmem {
        /// Returns the first matching byte offset. An empty needle matches at zero.
        #[inline]
        pub fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
            if needle.is_empty() {
                Some(0)
            } else {
                haystack.windows(needle.len()).position(|window| window == needle)
            }
        }

        /// Returns the last matching byte offset. An empty needle matches at the end.
        #[inline]
        pub fn rfind(haystack: &[u8], needle: &[u8]) -> Option<usize> {
            if needle.is_empty() {
                Some(haystack.len())
            } else {
                haystack.windows(needle.len()).rposition(|window| window == needle)
            }
        }
    }
}
