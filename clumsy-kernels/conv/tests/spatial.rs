#![cfg(feature = "alloc")]
#[path = "support/spatial.rs"]
mod fixtures;
use clumsy_compute::TypedKernel;

struct Cpu;
impl fixtures::Runner for Cpu {
    type Error = core::convert::Infallible;
    fn case<A>(
        &mut self,
        name: &str,
        kernel: TypedKernel<A>,
        _: u64,
        initial: &[Vec<u8>],
        expected: &[u8],
        bind: impl Fn(&[usize]) -> A,
    ) -> Result<(), Self::Error> {
        let mut buffers = initial.to_vec();
        let pointers = buffers.iter_mut().map(|v| v.as_mut_ptr() as usize).collect::<Vec<_>>();
        // Each fixture supplies disjoint live buffers, initialized inputs and
        // metadata, and a complete guarded output allocation for the entry.
        unsafe {
            kernel.dispatch(bind(&pointers));
        }
        for (slot, buffer) in buffers.iter().enumerate() {
            let wanted = if slot + 1 == buffers.len() {
                expected
            } else {
                &initial[slot]
            };
            if let Some(at) = buffer.iter().zip(wanted).position(|(a, b)| a != b) {
                panic!("{name}: buffer {slot}, byte {at}: {} != {}", buffer[at], wanted[at]);
            }
        }
        Ok(())
    }
}

#[test]
fn pointwise_channel_projection() {
    fixtures::pointwise(&mut Cpu).unwrap();
}
#[test]
fn grouped_convolution_and_both_adjoint_domains() {
    fixtures::convolutions(&mut Cpu).unwrap();
}
#[test]
fn columns_use_patch_and_image_coordinates() {
    fixtures::columns(&mut Cpu).unwrap();
}
#[test]
fn pool_primal_tangent_and_adjoints() {
    fixtures::pooling(&mut Cpu).unwrap();
}
#[test]
fn resize_sampling_and_input_adjoints() {
    fixtures::resizing(&mut Cpu).unwrap();
}
#[test]
fn bicubic_sparse_rows_preserve_both_axis_bases() {
    fixtures::bicubic(&mut Cpu).unwrap();
}
