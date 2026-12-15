use clumsy_compute::{
    element::packet::BoundAxes,
    memory::Global,
    shader_arg::ShaderArgSink,
};
use clumsy_kernels_indexing::{
    IndexOp,
    arguments::{
        IndexArgs,
        IndexKernel,
        ValidateKernel,
    },
    backward::IndexBackwardKernel,
};

#[test]
fn shader_packets_rebase_metadata_after_the_tensor_views() {
    struct Sink {
        bytes: [u8; 104],
        views: Vec<u32>,
    }
    impl ShaderArgSink for Sink {
        fn write(&mut self, byte: u32, bytes: &[u8]) {
            self.bytes.as_mut_slice().write(byte, bytes);
        }
        fn view(&mut self, byte: u32, address: u64) {
            self.views.push(byte);
            self.write(byte, &(address - 0x1000).to_le_bytes());
        }
    }
    let args = IndexArgs::<i64, u16> {
        source: Global::new(core::ptr::without_provenance(0x1002)),
        indices: Global::new(core::ptr::without_provenance(0x1008)),
        base: Global::new(core::ptr::without_provenance(0x1004)),
        output: Global::new_mut(core::ptr::without_provenance_mut(0x1006)),
        axes: BoundAxes::external(Global::new(core::ptr::without_provenance(0x1010)), 2),
        axis: 1,
        left: 3,
        source_dim: 5,
        output_dim: 7,
        right: 1,
        read_slice: 0,
        update_phase: 0,
    };
    let form = <i64 as IndexKernel<u16>>::kernel(IndexOp::ScatterAdd)
        .shader_form()
        .unwrap();
    let mut sink = Sink {
        bytes: [0; 104],
        views: Vec::new(),
    };
    form.encode(&args, &mut sink);
    assert_eq!(form.views(), 5);
    assert_eq!(sink.views, [0, 8, 16, 24, 40]);
    let expected = [2, 8, 4, 6, (1 << 63) | 2, 16, 1, 3, 5, 7, 1, 0, 0];
    assert_eq!(sink.bytes, *expected.map(u64::to_le_bytes).as_flattened());
    assert!(form.decodes(&sink.bytes));
    sink.bytes[40] = 4;
    assert!(!form.decodes(&sink.bytes));
    assert_eq!(i64::VALIDATE.shader_form().unwrap().views(), 3);
    assert_eq!(
        <u32 as IndexBackwardKernel<f32>>::BACKWARD
            .shader_form()
            .unwrap()
            .views(),
        4
    );
}
