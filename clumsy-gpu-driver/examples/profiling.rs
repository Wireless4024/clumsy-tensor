//! CPU-only annotation smoke: no context, kernel or profiler is required.
use clumsy_gpu_driver::profiling::{
    self,
    Span,
};
fn main() {
    profiling::range(c"driver.scope", 42, || {
        profiling::mark(c"driver.marker", 7);
        let first = Span::start(c"driver.overlap.first", 11);
        let second = Span::start(c"driver.overlap.second", 12);
        drop(first); // Deliberately not stack order.
        profiling::range(c"driver.inner", 99, || {});
        drop(second);
    });
    println!("DRIVER_PROFILING_PASS overlapping spans, nested ranges, marker");
}
