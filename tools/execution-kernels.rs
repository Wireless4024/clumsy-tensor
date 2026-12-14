//! Actual coordinate/grid-stride consumers, built separately from compute without LTO.
#![no_std]
#![allow(unsafe_op_in_unsafe_fn)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, stdarch_nvptx))]
use clumsy_compute::execution as e;
#[path = "../clumsy-compute/tests/common/execution.rs"]
mod consumer;

clumsy_compute::__cfg_if! {
    if #[cfg(target_arch = "nvptx64")] {
        use core::arch::nvptx::*;
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn coordinates(out: *mut u64) {
            // Full 3D ordinal only for this fixture's disjoint output records.
            // The public linear helpers intentionally retain X-only semantics.
            let local = e::local_id_x() + e::workgroup_size_x() *
                (e::local_id_y() + e::workgroup_size_y() * e::local_id_z());
            let group = e::workgroup_id_x() as usize + e::num_workgroups_x() as usize *
                (e::workgroup_id_y() as usize + e::num_workgroups_y() as usize * e::workgroup_id_z() as usize);
            let count = e::workgroup_size_x() * e::workgroup_size_y() * e::workgroup_size_z();
            let record = out.add((group * count as usize + local as usize) * 14);
            record.write(e::local_id_x() as u64); record.add(1).write(e::local_id_y() as u64);
            record.add(2).write(e::local_id_z() as u64); record.add(3).write(e::workgroup_id_x() as u64);
            record.add(4).write(e::workgroup_id_y() as u64); record.add(5).write(e::workgroup_id_z() as u64);
            record.add(6).write(e::workgroup_size_x() as u64); record.add(7).write(e::workgroup_size_y() as u64);
            record.add(8).write(e::workgroup_size_z() as u64); record.add(9).write(e::num_workgroups_x() as u64);
            record.add(10).write(e::num_workgroups_y() as u64); record.add(11).write(e::num_workgroups_z() as u64);
            record.add(12).write(e::global_id_x() as u64); record.add(13).write(e::global_size_x() as u64);
        }

        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn index_port(out: *mut usize) {
            let i = e::global_id_x(); let stride = e::global_size_x();
            out.add(i * 2).write(i); out.add(i * 2 + 1).write(stride);
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn index_direct(out: *mut usize) {
            let i = _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize;
            let stride = _grid_dim_x() as usize * _block_dim_x() as usize;
            out.add(i * 2).write(i); out.add(i * 2 + 1).write(stride);
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn scalar_add(a: *const f32, b: *const f32, d: *mut f32, len: usize) {
            consumer::scalar_add(a, b, d, len);
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn packet_add(a: *const f32, b: *const f32, d: *mut f32, len: usize) {
            consumer::packet_add(a, b, d, len);
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn scalar_direct(a: *const f32, b: *const f32, d: *mut f32, len: usize) {
            let i = _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize;
            let stride = _grid_dim_x() as usize * _block_dim_x() as usize;
            for j in (i..len).step_by(stride) { d.add(j).write(a.add(j).read() + b.add(j).read()); }
        }
    } else {
        #[unsafe(no_mangle)] pub extern "C" fn index() -> usize { e::global_id_x() }
        #[unsafe(no_mangle)] pub extern "C" fn stride() -> usize { e::global_size_x() }
        #[unsafe(no_mangle)] pub unsafe extern "C" fn scalar_add(a: *const f32, b: *const f32, d: *mut f32, n: usize) {
            consumer::scalar_add(a, b, d, n);
        }
        #[unsafe(no_mangle)] pub unsafe extern "C" fn packet_add(a: *const f32, b: *const f32, d: *mut f32, n: usize) {
            consumer::packet_add(a, b, d, n);
        }
        #[unsafe(no_mangle)] pub unsafe extern "C" fn scalar_direct(a: *const f32, b: *const f32, d: *mut f32, n: usize) {
            for i in 0..n { d.add(i).write(a.add(i).read() + b.add(i).read()); }
        }
    }
}
