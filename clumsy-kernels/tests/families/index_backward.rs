//! The ordered indexing adjoint in its four write modes and every index width,
//! with sentinel indices, explicit expectations and guard bytes around every buffer.
use super::*;
use clumsy_compute::memory::Global;
use clumsy_kernels::indexing::{
    arguments::IndexValue,
    backward::{
        IndexBackwardArgs,
        IndexBackwardKernel,
    },
};

fn check<I: IndexBackwardKernel<T>, T: IndexValue>(
    r: &mut Runner,
    ids: &[I],
    convert: impl Fn(f64) -> T,
) -> Result<()> {
    let ip = 16 + size_of::<I>();
    let prefix = 16 + size_of::<T>();
    for mode in 0..4 {
        let (n, g, want) = match mode {
            0 => (3, vec![1., 2., 3., 4.], vec![2., 0., 4.]),
            1 => (4, vec![10., 20., 30.], vec![30., 10., 30., 0.]),
            2 => (4, vec![10., 20., 30.], vec![0., 10., 30., 0.]),
            _ => (3, vec![10., 20., 30.], vec![0., 20., 0.]),
        };
        let g = g.into_iter().map(&convert).collect::<Vec<_>>();
        let want = want.into_iter().map(&convert).collect::<Vec<_>>();
        let mut ib = padded(ip + size_of_val(ids) + 16, 0x43);
        ib[ip..ip + size_of_val(ids)].copy_from_slice(&bytes(ids));
        let mut gb = padded(prefix + g.len() * size_of::<T>() + 16, 0x57);
        gb[prefix..prefix + g.len() * size_of::<T>()].copy_from_slice(&bytes(&g));
        let initial = padded(prefix + n * size_of::<T>() + 16, 0x71);
        let mut expected = initial.clone();
        let axes = [1, n as u64, 1, g.len() as u64, g.len() as u64, 1, 0, 1];
        let bind = |i, g, out, a| IndexBackwardArgs {
            indices: Global::new((i + ip) as *const I),
            gradient: Global::new((g + prefix) as *const T),
            output: Global::new_mut((out + prefix) as *mut T),
            axes: clumsy_compute::element::packet::Axes::external(Global::new(a as *const u64), 2),
            len: n as u64,

            axis: 1,
            index_count: 4,
            mode,
            vector_indices: 1,
        };
        unsafe {
            I::BACKWARD.dispatch(bind(
                ib.as_ptr() as usize,
                gb.as_ptr() as usize,
                expected.as_mut_ptr() as usize,
                axes.as_ptr() as usize,
            ));
        }
        r.bytes(
            &expected[prefix..prefix + n * size_of::<T>()],
            &bytes(&want),
            "index adjoint independent output",
        );
        let result = r.dispatch(
            &clumsy_kernels::INDEXING,
            I::BACKWARD,
            &[(0, ib.clone()), (1, gb.clone()), (2, initial.clone())],
            &bytes(&axes),
            &[Step { work: n as u64 }, Step { work: n as u64 }],
            |_, p, a| bind(p[0], p[1], p[2], a),
        )?;
        r.bytes(&result[0], &ib, "index adjoint indices unchanged");
        r.bytes(&result[1], &gb, "index adjoint cotangent unchanged");
        r.bytes(&expected[..prefix], &initial[..prefix], "index adjoint CPU prefix");
        r.bytes(
            &expected[prefix + n * size_of::<T>()..],
            &initial[prefix + n * size_of::<T>()..],
            "index adjoint CPU suffix",
        );
        r.bytes(&result[2], &expected, "index adjoint native values and guards");
    }
    Ok(())
}
pub fn run(r: &mut Runner) -> Result<()> {
    macro_rules! ids {($($I:ty),+) => {$(
        check::<$I,f32>(r,&[2,0,2,<$I>::MAX],|x|x as f32)?;
        check::<$I,f64>(r,&[2,0,2,<$I>::MAX],|x|x)?;
    )+};}
    ids!(u8, u16, u32, i64);
    Ok(())
}
