use clumsy_compute::execution::*;
#[path = "common/execution.rs"]
mod consumer;

#[test]
fn cpu_coordinates_are_one_work_item_in_one_workgroup() {
    assert_eq!([local_id_x(), local_id_y(), local_id_z()], [0; 3]);
    assert_eq!([workgroup_id_x(), workgroup_id_y(), workgroup_id_z()], [0; 3]);
    assert_eq!([workgroup_size_x(), workgroup_size_y(), workgroup_size_z()], [1; 3]);
    assert_eq!([num_workgroups_x(), num_workgroups_y(), num_workgroups_z()], [1; 3]);
    assert_eq!(global_id_x(), 0);
    assert_eq!(global_size_x(), 1);
    for len in 0..130 {
        let visited: Vec<_> = (global_id_x()..len).step_by(global_size_x()).collect();
        assert_eq!(visited, (0..len).collect::<Vec<_>>());
    }
}

#[repr(align(16))]
struct Buffer([f32; 1040]);

#[test]
fn identical_scalar_and_packet_loops_cover_cpu_data_and_tails() {
    let a = Buffer(core::array::from_fn(|i| (i as f32 - 100.0) * 0.25));
    let b = Buffer(core::array::from_fn(|i| (i as f32 + 7.0) * -0.5));
    for len in (0..130).chain([255, 256, 257, 1023, 1024, 1025]) {
        for offset in [0, 4] {
            for packet in [false, true] {
                let mut out = Buffer([-9999.0; 1040]);
                unsafe {
                    let f = if packet {
                        consumer::packet_add
                    } else {
                        consumer::scalar_add
                    };
                    f(
                        a.0.as_ptr().add(offset),
                        b.0.as_ptr().add(offset),
                        out.0.as_mut_ptr().add(offset),
                        len,
                    );
                }
                assert!(out.0[..offset].iter().all(|v| *v == -9999.0));
                for i in offset..offset + len {
                    assert_eq!(out.0[i], a.0[i] + b.0[i]);
                }
                assert!(out.0[offset + len..].iter().all(|v| *v == -9999.0));
            }
        }
    }
}

#[test]
fn empty_loops_do_not_access_null_pointers() {
    unsafe {
        consumer::scalar_add(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 0);
        consumer::packet_add(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 0);
    }
}
