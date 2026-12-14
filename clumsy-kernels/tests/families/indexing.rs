//! All native indexing entries use identical CPU/device argument records.
//! Small exact values make the complete byte comparison meaningful for narrow types.
use super::transport::{
    Runner,
    Step,
};
use anyhow::Result;
use clumsy_compute::{
    BF16,
    DynLayout,
    F16,
    memory::MemoryValue,
};
use clumsy_kernels::indexing::{
    IndexOp,
    PreparedIndex,
    arguments::{
        IndexKernel,
        IndexValue,
        ValidateArgs,
        ValidateKernel,
    },
};

trait Value: MemoryValue {
    fn value(n: i64) -> Self;
}
macro_rules! values {($($ty:ty),+) => {$(impl Value for $ty {fn value(n:i64)->Self {n as Self}})+};}
values!(u8, u16, u32, i64, f32, f64);
impl Value for F16 {
    fn value(n: i64) -> Self {
        Self::from_f32(n as f32)
    }
}
impl Value for BF16 {
    fn value(n: i64) -> Self {
        Self::from_f32(n as f32)
    }
}
trait Id: Value + ValidateKernel {
    fn sentinel() -> Self;
}
macro_rules! ids {($($ty:ty),+) => {$(impl Id for $ty {fn sentinel()->Self {Self::MAX}})+};}
ids!(u8, u16, u32, i64);
fn bytes<T: MemoryValue>(v: &[T]) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)).to_vec() }
}
fn offset(layout: &DynLayout, mut at: usize) -> usize {
    let mut out = 0;
    for a in (0..layout.rank()).rev() {
        out += (at % layout.dim(a)) * layout.stride(a);
        at /= layout.dim(a);
    }
    out
}
fn guarded<T: Value>(layout: &DynLayout, seed: usize) -> Vec<T> {
    (0..layout.span_elements() + 48)
        .map(|i| T::value(((i + seed) % 17) as i64))
        .collect()
}
fn guards<T: MemoryValue>(runner: &mut Runner, actual: &[u8], initial: &[T], prefix: usize, len: usize) {
    let initial = bytes(initial);
    let first = prefix * size_of::<T>();
    let end = (prefix + len) * size_of::<T>();
    runner.bytes(&actual[..first], &initial[..first], "indexing prefix guard");
    runner.bytes(&actual[end..], &initial[end..], "indexing suffix guard");
}
fn exercise<I: Id + IndexKernel<T>, T: Value + IndexValue>(runner: &mut Runner) -> Result<()> {
    for case in 0..4 {
        for op in [
            IndexOp::IndexSelect,
            IndexOp::Gather,
            IndexOp::Scatter,
            IndexOp::ScatterAdd,
            IndexOp::IndexAdd,
        ] {
            let (source, axis) = match case {
                0 => (DynLayout::contiguous(&[2, 4, 257])?, 1),
                1 => (DynLayout::strided(&[2, 4, 3], &[1, 9, 2])?, 1),
                2 => (
                    DynLayout::strided(&[2, 1, 2, 4, 1, 2, 3], &[200, 0, 60, 13, 0, 5, 1])?,
                    3,
                ),
                _ => (DynLayout::contiguous(&[4])?, 0),
            };
            let mut out_dims = source.dims().collect::<Vec<_>>();
            out_dims[axis] = 5;
            let base = if case == 1 {
                DynLayout::strided(&out_dims, &[2, 13, 3])?
            } else {
                DynLayout::contiguous(&out_dims)?
            };
            let mut id_dims = source.dims().collect::<Vec<_>>();
            if op == IndexOp::Gather && case == 1 {
                id_dims[0] = 1;
                id_dims[2] = 2;
            }
            let indices = if op.vector_indices() {
                DynLayout::strided(&[4], &[if case == 2 { 0 } else { 2 }])?
            } else {
                let layout = DynLayout::contiguous(&id_dims)?;
                let strides = layout
                    .strides()
                    .enumerate()
                    .map(|(a, s)| if case == 2 && a == 0 { 0 } else { s * 2 })
                    .collect::<Vec<_>>();
                DynLayout::strided(&id_dims, &strides)?
            };
            let prepared = PreparedIndex::new(op, &source, &indices, op.updates().then_some(&base), axis)?;
            let prefix = 16 / size_of::<T>() + 1;
            let id_prefix = 16 / size_of::<I>() + 1;
            let src = guarded::<T>(&source, 3);
            let base_values = guarded::<T>(&base, 9);
            let mut id_values = vec![I::value(97); indices.span_elements() + 48];
            for i in 0..indices.numel() {
                id_values[id_prefix + offset(&indices, i)] = if case == 2 && op.vector_indices() {
                    I::value(1)
                } else if i % 4 == 3 {
                    I::sentinel()
                } else {
                    I::value((i % 2) as i64)
                };
            }
            let n = prepared.output_layout().numel();
            let initial = vec![T::value(37); prefix + n + 13];
            let mut cpu = initial.clone();
            let kernel = I::kernel(op);
            let args = prepared.bind(
                unsafe { src.as_ptr().add(prefix) },
                unsafe { id_values.as_ptr().add(id_prefix) },
                unsafe { base_values.as_ptr().add(prefix) },
                unsafe { cpu.as_mut_ptr().add(prefix) },
            );
            unsafe {
                kernel.dispatch(args);
            }
            guards(runner, &bytes(&cpu), &initial, prefix, n);
            let output = runner.dispatch(
                &clumsy_kernels::INDEXING,
                kernel,
                &[
                    (0, bytes(&src)),
                    (1, bytes(&id_values)),
                    (2, bytes(&base_values)),
                    (3, bytes(&initial)),
                ],
                &bytes(prepared.metadata()),
                &[Step {
                    work: prepared.work() as u64,
                }],
                |_, p, axes| {
                    prepared
                        .bind(
                            (p[0] + prefix * size_of::<T>()) as *const T,
                            (p[1] + id_prefix * size_of::<I>()) as *const I,
                            (p[2] + prefix * size_of::<T>()) as *const T,
                            (p[3] + prefix * size_of::<T>()) as *mut T,
                        )
                        .with_metadata(axes as *const u64)
                },
            )?;
            runner.bytes(&output[0], &bytes(&src), "indexing source unchanged");
            runner.bytes(&output[1], &bytes(&id_values), "indices unchanged");
            runner.bytes(&output[2], &bytes(&base_values), "indexing base unchanged");
            guards(runner, &output[3], &initial, prefix, n);
            runner.bytes(&output[3], &bytes(&cpu), kernel.name());
        }
    }
    Ok(())
}
fn validation<I: Id>(runner: &mut Runner) -> Result<()> {
    let layout = DynLayout::strided(&[2, 3], &[9, 2])?;
    let prefix = 16 / size_of::<I>() + 1;
    for bad in [false, true] {
        let mut ids = vec![I::value(97); prefix + layout.span_elements() + 13];
        for at in 0..layout.numel() {
            ids[prefix + offset(&layout, at)] = if at == 2 { I::sentinel() } else { I::value(1) };
        }
        if bad {
            ids[prefix + offset(&layout, 4)] = I::value(3);
        }
        let axes = layout
            .dims()
            .chain(layout.strides())
            .map(|n| n as u64)
            .collect::<Vec<_>>();
        let initial = [77u64; 3];
        let mut cpu = initial;
        let args = ValidateArgs::new(
            unsafe { ids.as_ptr().add(prefix) },
            unsafe { cpu.as_mut_ptr().add(1) },
            axes.as_ptr(),
            layout.rank(),
            layout.numel(),
            3,
        );
        unsafe {
            I::VALIDATE.dispatch(args);
        }
        let expected = [77, if bad { 5 } else { 0 }, 77];
        assert_eq!(cpu, expected);
        let output = runner.dispatch(
            &clumsy_kernels::INDEXING,
            I::VALIDATE,
            &[(0, bytes(&ids)), (1, bytes(&initial))],
            &bytes(&axes),
            &[Step { work: 1 }],
            |_, p, axes| {
                ValidateArgs::new(
                    (p[0] + prefix * size_of::<I>()) as *const I,
                    (p[1] + 8) as *mut u64,
                    axes as *const u64,
                    layout.rank(),
                    layout.numel(),
                    3,
                )
            },
        )?;
        runner.bytes(&output[0], &bytes(&ids), "validation indices unchanged");
        runner.bytes(&output[1], &bytes(&expected), "first bad index and guards");
    }
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    let before = runner.dispatches;
    macro_rules! cases {($($I:ty),+) => {$({
        validation::<$I>(runner)?;
        exercise::<$I,u8>(runner)?;exercise::<$I,u16>(runner)?;exercise::<$I,u32>(runner)?;exercise::<$I,i64>(runner)?;
        exercise::<$I,f32>(runner)?;exercise::<$I,f64>(runner)?;exercise::<$I,F16>(runner)?;exercise::<$I,BF16>(runner)?;
    })+};}
    cases!(u8, u16, u32, i64);
    eprintln!("indexing: {} nonempty dispatches", runner.dispatches - before);
    Ok(())
}
