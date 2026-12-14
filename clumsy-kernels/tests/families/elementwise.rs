//! Native arity extensions against the CPU dispatch of each exact typed entry.
//! Guarded, aligned CPU values; native offsets, inline/external axes and all exports.
use super::*;
use clumsy_compute::ops::*;
use clumsy_compute::{
    DynLayout,
    Scalar,
    VectorElement,
    launch::Backend,
};
use clumsy_kernels_binary::arguments::BinaryKernel;
use clumsy_kernels_ternary::WhereArgs;
use clumsy_kernels_ternary::WhereKernel;
use clumsy_kernels_unary as unary;
use clumsy_kernels_unary::UnaryKernel;

trait Value:
    Scalar + clumsy_compute::memory::MemoryValue + VectorElement<16> + VectorElement<32> + VectorElement<64>
{
    fn make(value: f64) -> Self;
    fn wide(self) -> f64;
}
macro_rules! values {($($ty:ty),+) => {$(impl Value for $ty {
    fn make(value:f64)->Self {value as Self}
    fn wide(self)->f64 {self as f64}
})+};}
values!(u8, u16, u32, i64, f32, f64);
macro_rules! narrow {($($ty:ty),+) => {$(impl Value for $ty {
    fn make(value:f64)->Self {Self::from_f32(value as f32)}
    fn wide(self)->f64 {self.to_f32() as f64}
})+};}
narrow!(F16, BF16);

fn layouts(case: usize) -> Result<(DynLayout, DynLayout)> {
    Ok(match case {
        0 => (DynLayout::contiguous(&[0])?, DynLayout::contiguous(&[0])?),
        1 => (DynLayout::contiguous(&[257])?, DynLayout::contiguous(&[257])?),
        2 => (
            DynLayout::strided(&[3, 5], &[1, 7])?,
            DynLayout::strided(&[3, 5], &[0, 2])?,
        ),
        _ => (
            DynLayout::strided(&[2; 7], &[1093, 364, 121, 59, 28, 13, 5])?,
            DynLayout::strided(&[2; 7], &[0, 127, 49, 17, 7, 3, 1])?,
        ),
    })
}
fn input<T: Value>(span: usize, shift: usize) -> Vec<T> {
    (0..span + 32)
        .map(|i| T::make(((i * 13 + shift) % 31) as f64 / 8. - 1.75))
        .collect()
}
fn guards<T: Value>(runner: &mut Runner, got: &[u8], initial: &[T], prefix: usize, len: usize, name: &str) {
    let size = size_of::<T>();
    let sentinel = bytes(initial);
    runner.bytes(
        &got[..prefix * size],
        &sentinel[..prefix * size],
        &format!("{name} prefix"),
    );
    runner.bytes(
        &got[(prefix + len) * size..],
        &sentinel[(prefix + len) * size..],
        &format!("{name} tail"),
    );
}
fn compare<T: Value>(
    runner: &mut Runner,
    got: &[u8],
    reference: (&[T], &[T]),
    prefix: usize,
    len: usize,
    tolerance: f64,
    name: &str,
) {
    let (want, initial) = reference;
    let size = size_of::<T>();
    guards(runner, got, initial, prefix, len, name);
    for (got, want) in got[prefix * size..(prefix + len) * size]
        .chunks_exact(size)
        .zip(&want[prefix..prefix + len])
    {
        let got = unsafe { got.as_ptr().cast::<T>().read_unaligned() }.wide();
        let want = want.wide();
        // Equality includes infinities and either allowed zero sign; NaN payload
        // equality is not promised by arithmetic. Conditional copying is bit-exact.
        if got == want {
            runner.comparisons += 1;
        } else {
            runner.close(got, want, tolerance * want.abs().max(1.), name);
        }
    }
}
fn binary<T: Value, U: Value, O: BinaryKernel<T, Output = U>>(runner: &mut Runner, op: O) -> Result<()> {
    for case in 0..4 {
        let (a, b) = layouts(case)?;
        let prepared = clumsy_kernels_binary::prepare(&a, &b)?;
        let len = prepared.output_layout().numel();
        let prefix = 16 / size_of::<T>() + 1;
        let out_prefix = 16 / size_of::<U>() + 1;
        let lhs = input::<T>(a.span_elements(), 3);
        let rhs = input::<T>(b.span_elements(), 9);
        let initial = vec![U::make(37.); out_prefix + len + 13];
        let mut expected = initial.clone();
        let args = prepared
            .bind(
                unsafe { lhs.as_ptr().add(prefix) },
                unsafe { rhs.as_ptr().add(prefix) },
                unsafe { expected.as_mut_ptr().add(out_prefix) },
            )
            .with_parameter(op);
        let work = prepared.work::<T>()?;
        let kernel = args.kernel_with_work(&work)?;
        unsafe {
            kernel.dispatch(args);
        }
        guards(runner, &bytes(&expected), &initial, out_prefix, len, "CPU binary");
        let output = runner.dispatch_work(
            &clumsy_kernels::BINARY,
            (kernel, &work),
            &[(0, bytes(&lhs)), (1, bytes(&rhs)), (2, bytes(&initial))],
            prepared.metadata(),
            &[Step { work: len as u64 }],
            |_, p, axes| {
                prepared
                    .bind(
                        (p[0] + prefix * size_of::<T>()) as *const T,
                        (p[1] + prefix * size_of::<T>()) as *const T,
                        (p[2] + out_prefix * size_of::<U>()) as *mut U,
                    )
                    .with_parameter(op)
                    .with_metadata(axes as *const u8)
            },
        )?;
        runner.bytes(&output[0], &bytes(&lhs), "binary lhs unchanged");
        runner.bytes(&output[1], &bytes(&rhs), "binary rhs unchanged");
        compare(
            runner,
            &output[2],
            (&expected, &initial),
            out_prefix,
            len,
            0.,
            kernel.name(),
        );
    }
    Ok(())
}
fn unary<T: Value, O: UnaryKernel<T>>(runner: &mut Runner, op: O, tolerance: f64) -> Result<()> {
    for case in 0..4 {
        let (layout, _) = layouts(case)?;
        let prepared = unary::prepare(&layout)?;
        let len = prepared.output_layout().numel();
        let prefix = 16 / size_of::<T>() + 1;
        let source = input::<T>(layout.span_elements(), 3);
        let initial = vec![T::make(37.); prefix + len + 13];
        let mut expected = initial.clone();
        let args = prepared.bind(
            unsafe { source.as_ptr().add(prefix) },
            unsafe { expected.as_mut_ptr().add(prefix) },
            op.parameter(),
        );
        let work = prepared.work::<T>()?;
        let kernel = args.kernel_for(Backend::Cuda, &op, &work)?;
        unsafe {
            kernel.dispatch(args);
        }
        guards(runner, &bytes(&expected), &initial, prefix, len, "CPU unary");
        let output = runner.dispatch_work(
            &clumsy_kernels::UNARY,
            (kernel, &work),
            &[(0, bytes(&source)), (2, bytes(&initial))],
            prepared.metadata(),
            &[Step { work: len as u64 }],
            |_, p, axes| {
                prepared
                    .bind(
                        (p[0] + prefix * size_of::<T>()) as *const T,
                        (p[1] + prefix * size_of::<T>()) as *mut T,
                        op.parameter(),
                    )
                    .with_metadata(axes as *const u8)
            },
        )?;
        runner.bytes(&output[0], &bytes(&source), "unary input unchanged");
        compare(
            runner,
            &output[1],
            (&expected, &initial),
            prefix,
            len,
            tolerance,
            kernel.name(),
        );
    }
    Ok(())
}
fn conditional<I: Value + WhereKernel<T>, T: Value>(runner: &mut Runner) -> Result<()> {
    for case in 0..4 {
        let (layout, other) = layouts(case)?;
        let len = layout.numel();
        let rank = if case < 2 { 0 } else { layout.rank() };
        let prefix = 16 / size_of::<I>() + 1;
        let value_prefix = 16 / size_of::<T>() + 1;
        let mask = (0..layout.span_elements() + 32)
            .map(|i| I::make((i % 3) as f64))
            .collect::<Vec<_>>();
        let yes = input::<T>(layout.span_elements(), 3);
        let mut no = input::<T>(other.span_elements(), 9);
        if no.len() > value_prefix + 1 {
            no[value_prefix] = T::make(-0.);
            no[value_prefix + 1] = T::make(f64::NAN);
        }
        let initial = vec![T::make(37.); value_prefix + len + 13];
        let mut expected = initial.clone();
        let axes = if rank == 0 {
            Vec::new()
        } else {
            layout
                .dims()
                .chain(layout.strides())
                .chain(layout.strides())
                .chain(other.strides())
                .map(|v| v as u64)
                .collect::<Vec<_>>()
        };
        let args = WhereArgs::new(
            unsafe { mask.as_ptr().add(prefix) },
            unsafe { yes.as_ptr().add(value_prefix) },
            unsafe { no.as_ptr().add(value_prefix) },
            unsafe { expected.as_mut_ptr().add(value_prefix) },
            len,
        )
        .with_strides(axes.as_ptr(), rank);
        let kernel = I::KERNEL;
        unsafe {
            kernel.dispatch(args);
        }
        guards(runner, &bytes(&expected), &initial, value_prefix, len, "CPU where");
        let output = runner.dispatch(
            &clumsy_kernels::TERNARY,
            kernel,
            &[
                (0, bytes(&mask)),
                (1, bytes(&yes)),
                (4, bytes(&no)),
                (2, bytes(&initial)),
            ],
            &bytes(&axes),
            &[Step { work: len as u64 }],
            |_, p, axes| {
                WhereArgs::new(
                    (p[0] + prefix * size_of::<I>()) as *const I,
                    (p[1] + value_prefix * size_of::<T>()) as *const T,
                    (p[2] + value_prefix * size_of::<T>()) as *const T,
                    (p[3] + value_prefix * size_of::<T>()) as *mut T,
                    len,
                )
                .with_strides(axes as *const u64, rank)
            },
        )?;
        runner.bytes(&output[0], &bytes(&mask), "where mask unchanged");
        runner.bytes(&output[1], &bytes(&yes), "where true unchanged");
        runner.bytes(&output[2], &bytes(&no), "where false unchanged");
        guards(runner, &output[3], &initial, value_prefix, len, "native where");
        runner.bytes(&output[3], &bytes(&expected), kernel.name());
    }
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    let before = runner.dispatches;
    macro_rules! binary_types {($($ty:ty),+) => {$({
        binary::<$ty,$ty,_>(runner,Maximum)?;binary::<$ty,$ty,_>(runner,Minimum)?;
        binary::<$ty,u8,_>(runner,Equal)?;binary::<$ty,u8,_>(runner,NotEqual)?;
        binary::<$ty,u8,_>(runner,Less)?;binary::<$ty,u8,_>(runner,LessEqual)?;
        binary::<$ty,u8,_>(runner,Greater)?;binary::<$ty,u8,_>(runner,GreaterEqual)?;
    })+};}
    binary_types!(u8, u16, u32, i64, f32, f64, F16, BF16);
    macro_rules! floats {($($ty:ty,$wide:ty,$tolerance:expr);+) => {$({
        unary::<$ty,_>(runner,Erf,$tolerance)?;unary::<$ty,_>(runner,NormCdf,$tolerance)?;
        unary::<$ty,_>(runner,Elu(1.5 as $wide),$tolerance)?;
        unary::<$ty,_>(runner,Affine {mul:<$ty as Value>::make(1.25),add:<$ty as Value>::make(0.5)},0.)?;
        unary::<$ty,_>(runner,Clamp::new(<$ty as Value>::make(-0.5),<$ty as Value>::make(0.5))?,0.)?;
    })+};}
    floats!(f32,f32,3e-6;f64,f64,4e-15;F16,f32,1e-3;BF16,f32,8e-3);
    // Integer coefficients are never converted from fractional floats. An
    // independent wrapping oracle detects identity kernels and high-bit errors.
    macro_rules! integer_affine {($($ty:ty),+) => {$({
        for case in 0..4 {
            let (layout,_)=layouts(case)?;let prepared=unary::prepare(&layout)?;let len=layout.numel();
            let prefix=16/size_of::<$ty>()+1;
            let pattern=[<$ty>::MAX,<$ty>::MIN,0,1,<$ty>::MAX-1,<$ty>::MIN+1];
            let source=(0..layout.span_elements()+32).map(|i|pattern[i%pattern.len()]).collect::<Vec<$ty>>();
            let initial=vec![37 as $ty;prefix+len+13];let mut expected=initial.clone();
            for at in 0..len {
                let mut logical=at;let mut offset=prefix;
                for axis in (0..layout.rank()).rev() {offset+=(logical%layout.dim(axis))*layout.stride(axis);logical/=layout.dim(axis);}
                expected[prefix+at]=source[offset].wrapping_mul(3).wrapping_add(7);
            }
            let op=Affine {mul:3 as $ty,add:7 as $ty};let mut cpu=initial.clone();
            let args=prepared.bind(unsafe {source.as_ptr().add(prefix)},unsafe {cpu.as_mut_ptr().add(prefix)},op);
            let work=prepared.work::<$ty>()?;let kernel=args.kernel_for(Backend::Cuda,&op,&work)?;unsafe {kernel.dispatch(args);}
            guards(runner,&bytes(&cpu),&initial,prefix,len,"CPU integer affine");runner.bytes(&bytes(&cpu),&bytes(&expected),"wrapping integer oracle");
            let output=runner.dispatch_work(&clumsy_kernels::UNARY,(kernel,&work),&[(0,bytes(&source)),(2,bytes(&initial))],prepared.metadata(),
                &[Step {work:len as u64}],|_,p,axes|prepared.bind((p[0]+prefix*size_of::<$ty>()) as *const $ty,
                    (p[1]+prefix*size_of::<$ty>()) as *mut $ty,op).with_metadata(axes as *const u8))?;
            runner.bytes(&output[0],&bytes(&source),"integer affine input unchanged");
            guards(runner,&output[1],&initial,prefix,len,"native integer affine");runner.bytes(&output[1],&bytes(&expected),kernel.name());
        }
    })+};}
    integer_affine!(u8, u16, u32, i64);
    macro_rules! masks {($($mask:ty),+) => {$({
        conditional::<$mask,u8>(runner)?;conditional::<$mask,u16>(runner)?;conditional::<$mask,u32>(runner)?;conditional::<$mask,i64>(runner)?;
        conditional::<$mask,f32>(runner)?;conditional::<$mask,f64>(runner)?;conditional::<$mask,F16>(runner)?;conditional::<$mask,BF16>(runner)?;
    })+};}
    masks!(u8, u16, u32, i64);
    eprintln!(
        "arity extension: {} nonempty dispatches over the declared extension exports",
        runner.dispatches - before
    );
    Ok(())
}
