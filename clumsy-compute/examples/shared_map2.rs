//! Execute shared deferred mapping on caller-owned CPU arrays.

use clumsy_compute::{
    Contiguous,
    RawTensor,
    ops::Add,
    work::LazyWork,
};

fn main() {
    let lhs = [1u32, 2, 3, 4, 5];
    let rhs = [10u32, 20, 30, 40, 50];
    let mut output = [0u32; 5];

    let lhs_view = RawTensor::from_raw_parts(lhs.as_ptr(), Contiguous::new(lhs.len()));
    let rhs_view = RawTensor::from_raw_parts(rhs.as_ptr(), Contiguous::new(rhs.len()));
    let output_view = RawTensor::from_raw_parts_mut(output.as_mut_ptr(), Contiguous::new(output.len()));

    let work = lhs_view.map2_contiguous(rhs_view, output_view, Add);
    assert_eq!(output, [0; 5]);

    // SAFETY: The live arrays have equal contiguous shapes. Inputs are initialized,
    // output is writable and disjoint, and this CPU work executes exactly once.
    unsafe {
        work.execute();
    }

    assert_eq!(output, [11, 22, 33, 44, 55]);
    println!("SHARED_MAP2_PASS {output:?}");
}
