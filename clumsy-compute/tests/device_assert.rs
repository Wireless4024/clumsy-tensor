//! Caller-side cfg selection preserves host diagnostics and disabled no-op behavior.
use clumsy_compute::{
    device_assert,
    device_assume,
};

#[test]
fn assertion_condition_evaluation_matches_the_feature() {
    let calls = core::cell::Cell::new(0);
    device_assert!(
        {
            calls.set(calls.get() + 1);
            true
        },
        "condition_evaluation"
    );
    assert_eq!(calls.get(), usize::from(cfg!(debug_assertions)));
}

#[test]
fn assumption_condition_evaluation_matches_the_feature() {
    let calls = core::cell::Cell::new(0);
    // SAFETY: the condition is true.
    unsafe {
        device_assume!(
            {
                calls.set(calls.get() + 1);
                true
            },
            "assumption_evaluation"
        )
    };
    assert_eq!(calls.get(), usize::from(cfg!(debug_assertions)));
}

cfg_if::cfg_if! {
    if #[cfg(debug_assertions)] {
        #[test]
        #[should_panic(expected = "device assertion failed in failing_condition: false")]
        fn enabled_assertion_retains_the_host_diagnostic() {
            device_assert!(false, "failing_condition");
        }
        #[test]
        #[should_panic(expected = "device assertion failed in failing_assumption: false")]
        fn enabled_assumption_retains_the_host_diagnostic() {
            // SAFETY: the host checks the false condition and panics; it is never assumed.
            unsafe { device_assume!(false, "failing_assumption") };
        }
    } else {
        #[test]
        fn disabled_assertion_does_not_resolve_the_condition() {
            device_assert!(deliberately_undefined_condition(), "disabled_condition");
        }
        #[test]
        fn disabled_assumption_does_not_resolve_the_condition() {
            // SAFETY: the host discards the disabled assumption without expanding its condition.
            unsafe { device_assume!(deliberately_undefined_condition(), "disabled_assumption") };
        }
    }
}
