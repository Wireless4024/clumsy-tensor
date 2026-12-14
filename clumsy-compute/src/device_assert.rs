cfg_if::cfg_if! {
    if #[cfg(all(clumsy_cuda, any(feature = "panic-messages",
        all(debug_assertions, target_os = "cuda"))))] {
        unsafe extern "C" {
            #[link_name = "__assertfail"]
            fn cuda_assert_fail(
                message: *const u8,
                file: *const u8,
                line: u32,
                function: *const u8,
                char_size: usize,
            );
        }

        #[doc(hidden)]
        #[inline(always)]
        pub unsafe fn __device_assert_fail(
            message: *const u8,
            file: *const u8,
            line: u32,
            function: *const u8,
        ) {
            unsafe { cuda_assert_fail(message, file, line, function, 1) }
        }
    }
}

cfg_if::cfg_if! {
    if #[cfg(target_os = "cuda")] {
        #[doc(hidden)]
        #[inline(always)]
        pub unsafe fn __device_trap() -> ! {
            unsafe { core::arch::nvptx::trap() }
        }
    }
}

/// Checks one device-side invariant under debug assertions and does nothing
/// otherwise.
///
/// The function name is a literal because CUDA's assertion ABI stores it in the
/// generated device artifact together with the caller's expression, file, and
/// line. AMDGPU uses its panic handler. The condition is evaluated once when
/// checked. Without debug assertions it is neither evaluated nor assumed, so
/// the code after the macro must stay defined when the condition is false. Use
/// [`device_assume!`](crate::device_assume!) where an unsafe caller already
/// guarantees the condition.
#[macro_export]
macro_rules! device_assert {
    ($condition:expr, $function:literal $(,)?) => {{
        $crate::__cfg_if! {
            if #[cfg(debug_assertions)] {
                if !$condition {
                    $crate::__cfg_if! {
                        if #[cfg(target_os = "cuda")] {
                            let message = concat!(stringify!($condition), "\0").as_ptr();
                            let file = concat!(file!(), "\0").as_ptr();
                            let line = line!();
                            let function = concat!($function, "\0").as_ptr();
                            #[allow(unused_unsafe, reason = "The macro also expands inside unsafe caller scopes.")]
                            unsafe {
                                $crate::__device_assert_fail(message, file, line, function)
                            }
                        } else {
                            panic!(
                                "device assertion failed in {}: {}",
                                $function,
                                stringify!($condition)
                            );
                        }
                    }
                }
            }
        }
    }};
}

/// Marks the unsafe scope that owns a [`device_assume!`] condition.
///
/// # Safety
///
/// The condition of the surrounding [`device_assume!`] must be true.
#[doc(hidden)]
#[inline(always)]
pub const unsafe fn __device_assume_scope() {}

/// [`device_assert!`] for a condition an unsafe caller already guarantees:
/// checked under debug assertions, and assumed by NVPTX and AMDGPU otherwise.
///
/// The macro supplies no `unsafe` of its own. It expands to an unsafe operation
/// in every configuration, so it compiles only inside an unsafe scope, and that
/// scope's contract carries the condition. Other targets discard a disabled
/// assumption without evaluating the condition.
///
/// # Safety
///
/// The condition must be true. Without debug assertions on NVPTX or AMDGPU a
/// false condition passed to `core::hint::assert_unchecked` is undefined
/// behavior.
///
/// ```compile_fail,E0133
/// // No unsafe scope owns the condition.
/// clumsy_compute::device_assume!(true, "outside_unsafe");
/// ```
#[macro_export]
macro_rules! device_assume {
    ($condition:expr, $function:literal $(,)?) => {{
        $crate::__cfg_if! {
            if #[cfg(all(not(debug_assertions), any(target_arch = "nvptx64", target_arch = "amdgpu")))] {
                ::core::hint::assert_unchecked($condition);
            } else {
                $crate::__device_assume_scope();
                $crate::device_assert!($condition, $function);
            }
        }
    }};
}
