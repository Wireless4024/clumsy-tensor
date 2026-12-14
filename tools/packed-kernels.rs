//! Packed-value verification only; built independently of tensor/kernel support.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(unsafe_op_in_unsafe_fn)]
use clumsy_compute::{
    BF16x2,
    Cast,
    F4E2M1FNx2,
    F4E2M1FNx4,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2x2,
    F8E5M2x4,
    F16,
    F16x2,
    Packed,
};

// Keep oracle result serialization from materializing an array IntoIter frame.
macro_rules! store_results {
    ($pointer:expr, $values:ident; $($index:literal),+) => {{
        let pointer = $pointer;
        $(*pointer.add($index) = $values[$index];)+
    }};
}

#[inline(always)]
fn index() -> usize {
    let block: u32;
    let thread: u32;
    let size: u32;
    unsafe {
        core::arch::asm!("mov.u32 {b}, %ctaid.x; mov.u32 {t}, %tid.x; mov.u32 {s}, %ntid.x;",
        b=out(reg32) block,t=out(reg32) thread,s=out(reg32) size, options(pure, nomem, nostack));
    }
    (block * size + thread) as usize
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn packed_words(input: *const u32, output: *mut u32, count: u32) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let bits = *input.add(i);
    let h = F16x2::from_bits(bits);
    let b = BF16x2::from_bits(bits);
    let e4 = F8E4M3FNx2::from_bits(bits as u16);
    let e5 = F8E5M2x2::from_bits(bits as u16);
    let q = F4E2M1FNx2::from_bits(bits as u8);
    let e4q = F8E4M3FNx4::from_bits(bits);
    let e5q = F8E5M2x4::from_bits(bits);
    let qq = F4E2M1FNx4::from_bits(bits as u16);
    let a = e4q.conv::<[F16; 4]>();
    let c = e5q.conv::<[F16; 4]>();
    let d = qq.conv::<[F16; 4]>();
    let values = [
        F16x2::from_lanes(h.lanes()).to_bits(),
        BF16x2::from_lanes(b.lanes()).to_bits(),
        e4.map_lanes(|x| x).to_bits() as u32,
        e5.map_lanes2(e5, |x, _| x).to_bits() as u32,
        F8E4M3FNx4::from_lanes(e4q.lanes()).to_bits(),
        F8E5M2x4::from_lanes(e5q.lanes()).to_bits(),
        F4E2M1FNx2::from_lanes(q.lanes()).to_bits() as u32,
        F4E2M1FNx4::from_lanes(qq.lanes()).to_bits() as u32,
        h.conv::<F8E4M3FNx2>().to_bits() as u32,
        h.conv::<F8E5M2x2>().to_bits() as u32,
        h.conv::<F4E2M1FNx2>().to_bits() as u32,
        h.conv::<BF16x2>().to_bits(),
        b.conv::<F16x2>().to_bits(),
        b.conv::<F8E4M3FNx2>().to_bits() as u32,
        b.conv::<F8E5M2x2>().to_bits() as u32,
        b.conv::<F4E2M1FNx2>().to_bits() as u32,
        e4.conv::<F16x2>().to_bits(),
        e5.conv::<F16x2>().to_bits(),
        q.conv::<F16x2>().to_bits(),
        F16x2::from_lanes([a[0], a[1]]).to_bits(),
        F16x2::from_lanes([a[2], a[3]]).to_bits(),
        F16x2::from_lanes([c[0], c[1]]).to_bits(),
        F16x2::from_lanes([c[2], c[3]]).to_bits(),
        F16x2::from_lanes([d[0], d[1]]).to_bits(),
        F16x2::from_lanes([d[2], d[3]]).to_bits(),
        e4.conv::<F8E5M2x2>().to_bits() as u32,
        e5.conv::<F8E4M3FNx2>().to_bits() as u32,
        q.conv::<F8E4M3FNx2>().to_bits() as u32,
        e4.conv::<F4E2M1FNx2>().to_bits() as u32,
        e4q.conv::<F8E5M2x4>().to_bits(),
        e5q.conv::<F8E4M3FNx4>().to_bits(),
        e4q.conv::<F4E2M1FNx4>().to_bits() as u32,
        e5q.conv::<F4E2M1FNx4>().to_bits() as u32,
        qq.conv::<F8E4M3FNx4>().to_bits(),
        qq.conv::<F8E5M2x4>().to_bits(),
    ];
    store_results!(output.add(i * 35), values;
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34);
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn packed_f32(input: *const u32, output: *mut u32, count: u32) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let values = core::array::from_fn::<_, 4, _>(|j| f32::from_bits(*input.add(i * 4 + j)));
    let pair = [values[0], values[1]];
    let halfs = values.map(|x| x.conv::<F16>());
    let values = [
        pair.conv::<F16x2>().to_bits(),
        pair.conv::<BF16x2>().to_bits(),
        pair.conv::<F8E4M3FNx2>().to_bits() as u32,
        pair.conv::<F8E5M2x2>().to_bits() as u32,
        pair.conv::<F4E2M1FNx2>().to_bits() as u32,
        values.conv::<F8E4M3FNx4>().to_bits(),
        values.conv::<F8E5M2x4>().to_bits(),
        values.conv::<F4E2M1FNx4>().to_bits() as u32,
        halfs.conv::<F8E4M3FNx4>().to_bits(),
        halfs.conv::<F8E5M2x4>().to_bits(),
        halfs.conv::<F4E2M1FNx4>().to_bits() as u32,
    ];
    for (j, value) in values.into_iter().enumerate() {
        *output.add(i * 11 + j) = value;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn packed_f64(input: *const u64, output: *mut u32, count: u32) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let values = core::array::from_fn::<_, 4, _>(|j| f64::from_bits(*input.add(i * 4 + j)));
    let pair = [values[0], values[1]];
    let values = [
        pair.conv::<F16x2>().to_bits(),
        pair.conv::<BF16x2>().to_bits(),
        pair.conv::<F8E4M3FNx2>().to_bits() as u32,
        pair.conv::<F8E5M2x2>().to_bits() as u32,
        pair.conv::<F4E2M1FNx2>().to_bits() as u32,
        values.conv::<F8E4M3FNx4>().to_bits(),
        values.conv::<F8E5M2x4>().to_bits(),
        values.conv::<F4E2M1FNx4>().to_bits() as u32,
    ];
    for (j, value) in values.into_iter().enumerate() {
        *output.add(i * 8 + j) = value;
    }
}

// Small controls separate instruction selection from the large oracle kernels.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn pair_e4_encode(input: *const f32, output: *mut u16) {
    *output = [*input, *input.add(1)].conv::<F8E4M3FNx2>().to_bits();
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn quad_e4_encode(input: *const f32, output: *mut u32) {
    *output = [*input, *input.add(1), *input.add(2), *input.add(3)]
        .conv::<F8E4M3FNx4>()
        .to_bits();
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn pair_e4_decode(input: *const u16, output: *mut u32) {
    *output = F8E4M3FNx2::from_bits(*input).conv::<F16x2>().to_bits();
}
