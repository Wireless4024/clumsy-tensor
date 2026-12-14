//! Shared CPU/NVPTX test bodies for the public RawTensor API, not production exports.
use clumsy_compute::{
    Contiguous,
    F16,
    RawTensor,
    Strided,
    ops::{
        Add,
        Fma,
    },
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Args<T, U = T> {
    pub lhs: *const T,
    pub rhs: *const T,
    pub third: *const T,
    pub output: *mut U,
    pub dims: [usize; 2],
    pub lhs_strides: [usize; 2],
    pub rhs_strides: [usize; 2],
    pub third_strides: [usize; 2],
}

#[clumsy_compute::kernel]
/// # Safety
/// Every selected input value is readable; output covers the shape product and
/// is disjoint from inputs/metadata. Arithmetic and scalar alignment are valid.
/// CPU invokes once; CUDA uses identical views and one-dimensional workers.
pub unsafe fn raw_api_map(args: Args<f32>) {
    let lhs = RawTensor::from_raw_parts(args.lhs, Strided::new(args.dims, args.lhs_strides));
    let output = RawTensor::from_raw_parts_mut(args.output, Contiguous::new(args.dims[0] * args.dims[1]));
    lhs.map(&output, &|x: f32| -x);
}
#[clumsy_compute::kernel]
/// # Safety
/// raw_api_map's requirements apply to both independent input views.
pub unsafe fn raw_api_map2(args: Args<f32>) {
    let lhs = RawTensor::from_raw_parts(args.lhs, Strided::new(args.dims, args.lhs_strides));
    let rhs = RawTensor::from_raw_parts(args.rhs, Strided::new(args.dims, args.rhs_strides));
    let output = RawTensor::from_raw_parts_mut(args.output, Contiguous::new(args.dims[0] * args.dims[1]));
    lhs.map2(&rhs, &output, &Add);
}
#[clumsy_compute::kernel]
/// # Safety
/// raw_api_map's requirements apply to all three independent input views.
pub unsafe fn raw_api_map3(args: Args<f32>) {
    let lhs = RawTensor::from_raw_parts(args.lhs, Strided::new(args.dims, args.lhs_strides));
    let rhs = RawTensor::from_raw_parts(args.rhs, Strided::new(args.dims, args.rhs_strides));
    let third = RawTensor::from_raw_parts(args.third, Strided::new(args.dims, args.third_strides));
    let output = RawTensor::from_raw_parts_mut(args.output, Contiguous::new(args.dims[0] * args.dims[1]));
    lhs.map3(&rhs, &third, &output, &Fma::default());
}
#[clumsy_compute::kernel]
/// # Safety
/// raw_api_map's requirements with U32 inputs and one U8 output per logical point.
pub unsafe fn raw_api_narrow(args: Args<u32, u8>) {
    let lhs = RawTensor::from_raw_parts(args.lhs, Strided::new(args.dims, args.lhs_strides));
    let output = RawTensor::from_raw_parts_mut(args.output, Contiguous::new(args.dims[0] * args.dims[1]));
    lhs.map(&output, &|x: u32| x as u8);
}
#[clumsy_compute::kernel]
/// # Safety
/// raw_api_map's requirements with F16 inputs and one F32 output per logical point.
pub unsafe fn raw_api_widen(args: Args<F16, f32>) {
    let lhs = RawTensor::from_raw_parts(args.lhs, Strided::new(args.dims, args.lhs_strides));
    let output = RawTensor::from_raw_parts_mut(args.output, Contiguous::new(args.dims[0] * args.dims[1]));
    lhs.map(&output, &|x: F16| x.to_f32());
}
#[clumsy_compute::kernel]
/// # Safety
/// Output covers the shape product; other pointers are not read. Execution and
/// writable alignment requirements are the same as raw_api_map.
pub unsafe fn raw_api_generate(args: Args<u32>) {
    let output = RawTensor::from_raw_parts_mut(args.output, Contiguous::new(args.dims[0] * args.dims[1]));
    output.generate(|i| (i as u32).wrapping_mul(17));
}
