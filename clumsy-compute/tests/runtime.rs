//! CUDA reporting features must not replace the enclosing CPU panic runtime.
#[test]
#[should_panic(expected = "host kernel panic retains its message")]
fn kernel_panic_keeps_host_runtime_message() {
    clumsy_compute::kernel_panic("host kernel panic retains its message");
}
