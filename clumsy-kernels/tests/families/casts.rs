//! Data casts through native descriptors and independent logical indexing.
use super::*;
use clumsy_compute::{
    Cast,
    CastImpl,
    memory::MemoryValue,
};
use clumsy_kernels_data::cast::{
    CastArgs,
    CastKernel,
};

/// Guard bytes after every output.
const TAIL: usize = 16;

/// Whole numbers a 16-bit float rounds: halfway between two F16 or two BF16
/// values and beside those ties, around the largest finite F16, and on both
/// sides of 24 bits and beyond, where a value no longer fits an F32 and one
/// above a BF16 tie must still round up. A strided layout reads only the
/// first few, so those that decide the most come first. The last six need
/// more than 32 bits, up to the edge of each 64-bit type.
const ROUNDED: [f64; 31] = [
    2049.,
    257.,
    65520.,
    16842753.,
    1077936129.,
    4294967295.,
    2147483647.,
    65535.,
    2051.,
    4098.,
    4102.,
    259.,
    383.,
    65503.,
    65519.,
    70000.,
    16777215.,
    16777216.,
    16777217.,
    16777219.,
    16842751.,
    16842752.,
    33554431.,
    33554433.,
    2147483648.,
    1099511627777.,
    1103806595072.,
    1103806595073.,
    4629700416936869888.,
    9223372036854775808.,
    18446744073709551616.,
];

/// Whether the pair converts an integer into a 16-bit float. A source of 32
/// bits or fewer rounds through an F32, a wider one in the integer codec.
fn rounds_into_half<S: 'static, D: 'static>() -> bool {
    use core::any::TypeId;
    let source = TypeId::of::<S>();
    let integers = [
        TypeId::of::<u8>(),
        TypeId::of::<i8>(),
        TypeId::of::<u16>(),
        TypeId::of::<i16>(),
        TypeId::of::<u32>(),
        TypeId::of::<i32>(),
        TypeId::of::<u64>(),
        TypeId::of::<i64>(),
    ];
    let destination = TypeId::of::<D>();
    integers.contains(&source) && [TypeId::of::<F16>(), TypeId::of::<BF16>()].contains(&destination)
}

/// Source values with sign changes and fractions; integers and saturating
/// formats clamp them. A pair that rounds an integer into a 16-bit float takes
/// every other value from [`ROUNDED`], each first as it is and then negated.
fn values<S: MemoryValue + Copy + 'static, D: 'static>(len: usize) -> Vec<S>
where
    f64: CastImpl<S>,
{
    let rounded = rounds_into_half::<S, D>();
    (0..len)
        .map(|i| {
            let value = if rounded && i % 2 == 1 {
                let at = i / 2;
                let value = ROUNDED[at % ROUNDED.len()];
                if at / ROUNDED.len() % 2 == 1 { -value } else { value }
            } else {
                (((i * 37 + 5) % 101) as f64 - 50.) * 0.75
            };
            value.conv::<S>()
        })
        .collect()
}
fn pair<
    S: MemoryValue + Copy + CastKernel<D> + CastImpl<D> + 'static,
    D: MemoryValue + Copy + clumsy_compute::Scalar + 'static,
>(
    runner: &mut Runner,
    label: &str,
) -> Result<()>
where
    f64: CastImpl<S>,
{
    // Contiguous, a transposed view, a broadcast view, and an empty source.
    for (case, (len, axes)) in [
        (257usize, Vec::<u64>::new()),
        (15, vec![3, 5, 1, 3]),
        (12, vec![4, 3, 0, 1]),
        (0, Vec::new()),
    ]
    .into_iter()
    .enumerate()
    {
        let rank = axes.len() / 2;
        let span = if rank == 0 {
            len
        } else {
            (0..rank)
                .map(|axis| (axes[axis] as usize - 1) * axes[rank + axis] as usize)
                .sum::<usize>()
                + 1
        };
        let source: Vec<S> = values::<S, D>(span.max(1));
        let source_at = 16 + size_of::<S>();
        let output_at = 16 + size_of::<D>();
        let mut backing = padded(source_at + source.len() * size_of::<S>() + TAIL, 0x53);
        backing[source_at..source_at + source.len() * size_of::<S>()].copy_from_slice(&bytes(&source));
        let initial = padded(output_at + len * size_of::<D>() + TAIL, 0xa7);
        let mut expected = initial.clone();
        for i in 0..len {
            let mut index = i;
            let mut at = if rank == 0 { i } else { 0 };
            for axis in (0..rank).rev() {
                at += index % axes[axis] as usize * axes[rank + axis] as usize;
                index /= axes[axis] as usize;
            }
            let value: D = source[at].conv();
            let offset = output_at + i * size_of::<D>();
            expected[offset..offset + size_of::<D>()].copy_from_slice(&bytes(&[value]));
        }
        let output = runner.dispatch(
            &clumsy_kernels::DATA,
            <S as CastKernel<D>>::KERNEL,
            &[(0, backing.clone()), (2, initial)],
            &bytes(&axes),
            &[Step { work: len as u64 }],
            |_, p, metadata| {
                CastArgs::new((p[0] + source_at) as *const S, (p[1] + output_at) as *mut D, len)
                    .with_strides(metadata as *const u64, rank)
            },
        )?;
        runner.bytes(&output[0], &backing, &format!("{label}: case {case} source unchanged"));
        runner.bytes(&output[1], &expected, &format!("{label}: case {case}"));
    }
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    let mut rounded = 0;
    macro_rules! pairs {
        ($($s:ident : $S:ty => [$($d:ident : $D:ty),+ $(,)?]);+ $(;)?) => { $($(
            pair::<$S, $D>(runner, concat!(stringify!($s), " to ", stringify!($d)))?;
            rounded += usize::from(rounds_into_half::<$S, $D>());
        )+)+ };
    }
    clumsy_kernels_data::cast_pairs!(pairs);
    // Eight integer sources into two 16-bit floats.
    assert_eq!(rounded, 16, "pairs that took the rounding values");
    eprintln!(
        "cast fixture: {} dispatches so far, {rounded} pairs on rounding values",
        runner.dispatches
    );
    Ok(())
}
