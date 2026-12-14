//! Downstream-owned header codec used by CPU and device qualification. This is a
//! fixture, not a published quantization format. Fixed header: 36 bytes, not a
//! multiple of the 24-byte payload; the final four header bytes are padding.
use clumsy_compute::{
    F16,
    encoding::{
        Block,
        BlockError,
        Decode,
        Encode,
    },
    memory::{
        Memory,
        Writable,
    },
};
#[derive(Clone, Copy)]
#[repr(C)]
pub struct LookupBlock {
    pub codes: [u8; 24],
}
#[derive(Clone, Copy)]
#[repr(C)]
pub struct LookupParameters {
    pub table: [F16; 16],
}
impl Block for LookupBlock {
    type Parameter = LookupParameters;
    const HEADER_BYTES: usize = 36;
}
impl Decode<F16> for LookupBlock {
    const ITEMS: usize = 24;
    #[inline(always)]
    unsafe fn prepare_group(_: &impl Memory<Self>, _: &impl Memory<LookupParameters>, _: usize) {}
    #[inline(always)]
    unsafe fn read_memory(
        source: &impl Memory<Self>,
        parameters: &impl Memory<LookupParameters>,
        _: &(),
        index: usize,
    ) -> F16 {
        let code = unsafe { source.cast::<u8>().get(index) } & 15;
        unsafe { parameters.cast::<F16>().get(code as usize) }
    }
}
impl Encode<F16> for LookupBlock {
    type Scratch = [F16; 24];
    #[inline(always)]
    unsafe fn encode_into(
        parameters: &impl Memory<LookupParameters>,
        input: &impl Memory<F16>,
        output: &impl Memory<Self, Access: Writable>,
    ) -> Result<(), BlockError> {
        let table = parameters.cast::<F16>();
        let bytes = output.cast::<u8>();
        for i in 0..24 {
            let x = unsafe { input.get(i) }.to_f32();
            if !x.is_finite() {
                return Err(BlockError::NonFinite);
            }
            let mut best = 0u8;
            let mut distance = f32::INFINITY;
            for code in 0..16 {
                let value = unsafe { table.get(code) }.to_f32();
                let error = (x - value).abs();
                if error < distance {
                    distance = error;
                    best = code as u8;
                }
            }
            unsafe {
                bytes.set(i, best);
            }
        }
        Ok(())
    }
}
