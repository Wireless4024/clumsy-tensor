use alloc::{
    vec,
    vec::Vec,
};

use super::{
    Dense,
    alu,
    arithmetic::Widen,
    overlap,
};
use crate::memory::{
    Global,
    ReadWrite,
};

struct Buffer<T: Copy> {
    values: Vec<T>,
    start: usize,
    len: usize,
    guard: T,
}
impl<T: Copy + PartialEq + core::fmt::Debug> Buffer<T> {
    fn new(len: usize, offset: usize, guard: T) -> Self {
        let pad = 16 / core::mem::size_of::<T>();
        let values = vec![guard; len + 4 * pad + offset];
        let start = pad + values.as_ptr().align_offset(16) + offset;
        Self {
            values,
            start,
            len,
            guard,
        }
    }
    fn data(&self) -> &[T] {
        &self.values[self.start..self.start + self.len]
    }
    fn data_mut(&mut self) -> &mut [T] {
        &mut self.values[self.start..self.start + self.len]
    }
    fn read(&self) -> Global<T> {
        Global::new(self.values.as_ptr().wrapping_add(self.start))
    }
    fn write(&mut self) -> Global<T, ReadWrite> {
        Global::new_mut(self.values.as_mut_ptr().wrapping_add(self.start))
    }
    fn check_guards(&self) {
        for value in self.values[..self.start]
            .iter()
            .chain(&self.values[self.start + self.len..])
        {
            assert_eq!(*value, self.guard);
        }
    }
}

struct Matrix<T> {
    a: Global<T>,
    b: Global<T>,
    c: Global<T, ReadWrite>,
    m: usize,
    n: usize,
    k: usize,
    bt: bool,
}
impl<T: crate::memory::MemoryValue> Dense<T> for Matrix<T> {
    type Dim = u64;
    type LhsMemory = Global<T>;
    type RhsMemory = Global<T>;
    type OutputMemory = Global<T, ReadWrite>;
    type AxesMemory = Global<u64>;
    fn lhs(&self) -> Self::LhsMemory {
        self.a
    }
    fn rhs(&self) -> Self::RhsMemory {
        self.b
    }
    fn output(&self) -> Self::OutputMemory {
        self.c
    }
    fn len(&self) -> u64 {
        (self.m * self.n) as u64
    }
    fn m(&self) -> u64 {
        self.m as u64
    }
    fn n(&self) -> u64 {
        self.n as u64
    }
    fn k(&self) -> u64 {
        self.k as u64
    }
    fn lhs_strides(&self) -> [u64; 2] {
        [self.k as u64, 1]
    }
    fn rhs_strides(&self) -> [u64; 2] {
        if self.bt {
            [1, self.k as u64]
        } else {
            [self.n as u64, 1]
        }
    }
    fn axes(&self) -> Self::AxesMemory {
        Global::new(core::ptr::null())
    }
    fn batch_rank(&self) -> u64 {
        0
    }
}

#[test]
fn f64_shader_panels_keep_packed_scalar_edges_and_fused_k_order() {
    for (m, n, k, offset) in [
        (64, 128, 4, 0),
        (64, 128, 7, 0),
        (64, 128, 8, 0),
        (65, 131, 9, 1),
        (65, 132, 15, 0),
        (65, 132, 16, 0),
        (65, 131, 17, 1),
        (65, 132, 20, 0),
        (65, 132, 24, 1),
    ] {
        for bt in [false, true] {
            let mut a = Buffer::new(m * k, offset, 73_f64);
            let mut b = Buffer::new(n * k, offset, 79_f64);
            for row in 0..m {
                for p in 0..k {
                    a.data_mut()[row * k + p] = if row == 0 {
                        match p {
                            0 => -1.,
                            1 => 1. + f64::EPSILON,
                            _ => 0.,
                        }
                    } else {
                        ((row * 7 + p * 3) % 17) as f64 / 7. - 1.
                    };
                }
            }
            for p in 0..k {
                for col in 0..n {
                    b.data_mut()[if bt { col * k + p } else { p * n + col }] = match p {
                        0 => 1.,
                        1 => 1. - f64::EPSILON,
                        _ => ((p * 5 + col * 11) % 13) as f64 / 11. - 0.75,
                    };
                }
            }
            for panel in [8, 16] {
                let mut c = Buffer::new(m * n, offset, 83_f64);
                let mut scratch = Buffer::new(panel * (alu::a_stride::<f64>() + alu::BN), 0, 89_f64);
                let args = Matrix {
                    a: a.read(),
                    b: b.read(),
                    c: c.write(),
                    m,
                    n,
                    k,
                    bt,
                };
                assert!(if bt {
                    alu::tiled::<true, _>(&args)
                } else {
                    alu::tiled::<false, _>(&args)
                });
                // All views own the required disjoint extents. The CPU worker
                // executes every lane/phase of the exact selected panel.
                unsafe {
                    match (bt, panel) {
                        (false, 8) => alu::run_panel::<Widen<f64, f64>, _, false, 8>(&args, scratch.write()),
                        (true, 8) => alu::run_panel::<Widen<f64, f64>, _, true, 8>(&args, scratch.write()),
                        (false, 16) => alu::run_panel::<Widen<f64, f64>, _, false, 16>(&args, scratch.write()),
                        (true, 16) => alu::run_panel::<Widen<f64, f64>, _, true, 16>(&args, scratch.write()),
                        _ => unreachable!(),
                    }
                }
                for row in 0..m {
                    for col in 0..n {
                        let expected = (0..k).fold(0_f64, |sum, p| {
                            a.data()[row * k + p].mul_add(b.data()[if bt { col * k + p } else { p * n + col }], sum)
                        });
                        assert_eq!(
                            c.data()[row * n + col].to_bits(),
                            expected.to_bits(),
                            "{m}/{n}/{k} offset={offset} bt={bt} panel={panel} row={row} col={col}"
                        );
                    }
                }
                assert_eq!(c.data()[0].to_bits(), (-f64::EPSILON * f64::EPSILON).to_bits());
                a.check_guards();
                b.check_guards();
                c.check_guards();
                scratch.check_guards();
            }
        }
    }
}

#[test]
fn overlap_shader_panels_keep_all_producers_and_reuse_both_slots() {
    assert_eq!(overlap::Shape::K, 16);
    for (m, n, k) in [(64, 128, 16), (64, 128, 32), (128, 256, 48)] {
        let mut a = Buffer::new(m * k, 0, 73_f32);
        let mut b = Buffer::new(k * n, 0, 79_f32);
        for (i, value) in a.data_mut().iter_mut().enumerate() {
            *value = (i * 7 % 19) as f32 / 7. - 1.;
        }
        for (i, value) in b.data_mut().iter_mut().enumerate() {
            *value = (i * 11 % 23) as f32 / 11. - 1.;
        }
        for panel in [8, 16] {
            let mut c = Buffer::new(m * n, 0, 83_f32);
            let mut a_stage = Buffer::new(panel * 68 * 2, 0, 89_f32);
            let mut b_stage = Buffer::new(panel * 128 * 2, 0, 0xdecafbad_u32);
            let args = Matrix {
                a: a.read(),
                b: b.read(),
                c: c.write(),
                m,
                n,
                k,
                bt: false,
            };
            // Complete 64x128x16 tiles, aligned disjoint inputs/output and two
            // exact-size scratch slots. Native targets keep the K16 control.
            unsafe {
                if panel == 8 {
                    overlap::run_panel::<_, _, 8>(&args, b_stage.write(), a_stage.write());
                } else {
                    overlap::run_panel::<_, _, 16>(&args, b_stage.write(), a_stage.write());
                }
            }
            for row in 0..m {
                for col in 0..n {
                    let expected = (0..k).fold(0_f32, |sum, p| {
                        a.data()[row * k + p].mul_add(b.data()[p * n + col], sum)
                    });
                    assert_eq!(
                        c.data()[row * n + col].to_bits(),
                        expected.to_bits(),
                        "{m}/{n}/{k} panel={panel} row={row} col={col}"
                    );
                }
            }
            a.check_guards();
            b.check_guards();
            c.check_guards();
            a_stage.check_guards();
            b_stage.check_guards();
        }
    }
}
