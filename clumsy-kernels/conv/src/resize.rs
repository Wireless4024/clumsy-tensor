//! Independent output samples. Nearest uses exact integer floor coordinates;
//! bilinear uses working-type coordinates and explicit corner/half-pixel conventions.
//! Floating interpolation follows PyTorch; see THIRD_PARTY_NOTICES.md.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Contiguous,
    Division,
    FusedMulAdd,
    RawTensor,
    Strided,
    element::{
        Dense4,
        Strides4,
    },
    launch::LaunchError,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
};

#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct Resize2dArgs<T> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub input_size: [u64; 2],
    pub output_size: [u64; 2],
    pub channels: u64,
    pub source_strides: [u64; 4],
    pub align_corners: u32,
    /// Initialized ABI padding.
    pub reserved: u32,
    /// Prepared in each working type; casting an F64 ratio is not F32 division.
    pub scale_f32: [f32; 2],
    pub scale_f64: [f64; 2],
    pub batches: u64,
}
/// Select nearest-neighbor sampling for a resize packet.
pub struct Nearest;
pub trait LinearValue: MemoryValue {
    fn coordinate(position: usize, input: usize, output: usize, align: bool, scale: (f32, f64)) -> (usize, usize, f64) {
        coordinate_integer(position, input, output, align, scale.1)
    }
    fn interpolate(a: Self, b: Self, c: Self, d: Self, tx: f64, ty: f64) -> Self;
}
/// Select bilinear sampling for a resize packet.
pub struct Bilinear;
#[inline(always)]
fn mix32(a: f32, b: f32, t: f64) -> f32 {
    let t = t as f32;
    (1. - t).mul_add_full(a, t * b)
}
#[inline(always)]
fn mix64(a: f64, b: f64, t: f64) -> f64 {
    (1. - t).mul_add_full(a, t * b)
}
impl LinearValue for f32 {
    #[inline(always)]
    fn coordinate(p: usize, i: usize, o: usize, a: bool, s: (f32, f64)) -> (usize, usize, f64) {
        coordinate32(p, i, o, a, s.0)
    }
    #[inline(always)]
    fn interpolate(a: Self, b: Self, c: Self, d: Self, tx: f64, ty: f64) -> Self {
        mix32(mix32(a, b, tx), mix32(c, d, tx), ty)
    }
}
impl LinearValue for f64 {
    #[inline(always)]
    fn coordinate(p: usize, i: usize, o: usize, a: bool, s: (f32, f64)) -> (usize, usize, f64) {
        coordinate64(p, i, o, a, s.1)
    }
    #[inline(always)]
    fn interpolate(a: Self, b: Self, c: Self, d: Self, tx: f64, ty: f64) -> Self {
        mix64(mix64(a, b, tx), mix64(c, d, tx), ty)
    }
}
macro_rules! narrow {($($ty:ty),+) => {$(impl LinearValue for $ty {
    #[inline(always)] fn coordinate(p:usize,i:usize,o:usize,a:bool,s:(f32,f64))->(usize,usize,f64) {coordinate32(p,i,o,a,s.0)}
    #[inline(always)] fn interpolate(a:Self,b:Self,c:Self,d:Self,tx:f64,ty:f64)->Self {
        Self::from_f32(mix32(mix32(a.to_f32(),b.to_f32(),tx),mix32(c.to_f32(),d.to_f32(),tx),ty))
    }
})+};}
narrow!(clumsy_compute::F16, clumsy_compute::BF16);
// Integer interpolation retains its F64 arithmetic and endpoint conversion policy.
#[inline(always)]
fn mix_integer(a: f64, b: f64, t: f64) -> f64 {
    if t == 0. {
        a
    } else if t == 1. {
        b
    } else {
        (1. - t) * a + t * b
    }
}
macro_rules! integers {($($ty:ty),+) => {$(impl LinearValue for $ty {
    #[inline(always)] fn interpolate(a:Self,b:Self,c:Self,d:Self,tx:f64,ty:f64)->Self {
        mix_integer(mix_integer(a as f64,b as f64,tx),mix_integer(c as f64,d as f64,tx),ty) as Self
    }
})+};}
integers!(u8, u32);
fn checked<T>(args: &Resize2dArgs<T>) -> Result<(), LaunchError> {
    if args.align_corners > 1 {
        return Err(LaunchError::InvalidWork("invalid corner-alignment flag"));
    }
    if args.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    if args.len != 0
        && (args.input_size.contains(&0) || args.output_size.contains(&0) || args.channels == 0 || args.batches == 0)
    {
        return Err(LaunchError::InvalidWork("nonempty resize needs positive extents"));
    }
    Ok(())
}
/// Validate scalar metadata and return the logical work count.
pub fn nearest_admit<T>(args: &Resize2dArgs<T>) -> Result<u64, LaunchError> {
    checked(args)?;
    if args.len != 0 {
        for a in 0..2 {
            (args.output_size[a] - 1)
                .checked_mul(args.input_size[a])
                .ok_or(LaunchError::ArithmeticOverflow)?;
        }
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn nearest_plan<T>(args: &Resize2dArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(nearest_admit(args)?, context)
}
/// Validate scalar metadata and return the logical work count.
pub fn bilinear_admit<T>(args: &Resize2dArgs<T>) -> Result<u64, LaunchError> {
    checked(args)?;
    if args.len != 0
        && args
            .input_size
            .into_iter()
            .chain(args.output_size)
            .any(|n| n > (1u64 << 53))
    {
        return Err(LaunchError::InvalidWork(
            "bilinear coordinates exceed F64 integer precision",
        ));
    }
    let spatial = if args.len == 0 {
        0
    } else {
        args.output_size[0]
            .checked_mul(args.output_size[1])
            .ok_or(LaunchError::ArithmeticOverflow)?
    };
    Ok(spatial)
}
#[clumsy_compute::kernel(plan)]
pub fn bilinear_plan<T>(args: &Resize2dArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(bilinear_admit(args)?, context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`nearest`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn nearest_dispatch_checked<T: MemoryValue>(args: Resize2dArgs<T>) -> Result<(), LaunchError>
where
    Resize2dArgs<T>: clumsy_compute::Entry<Nearest>,
{
    crate::admission::dispatch(
        args,
        <Resize2dArgs<T> as clumsy_compute::Entry<Nearest>>::KERNEL,
        nearest_admit,
    )
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`bilinear`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn bilinear_dispatch_checked<T: LinearValue>(args: Resize2dArgs<T>) -> Result<(), LaunchError>
where
    Resize2dArgs<T>: clumsy_compute::Entry<Bilinear>,
{
    crate::admission::dispatch(
        args,
        <Resize2dArgs<T> as clumsy_compute::Entry<Bilinear>>::KERNEL,
        bilinear_admit,
    )
}

/// # Safety
/// PreparedResize2d's Nearest shape/coordinate contract holds and fits usize.
/// Source covers selected NCHW addresses; output has len=N*C*Hout*Wout exclusive
/// writable elements, disjoint from source. Nonempty dimensions are positive and
/// `(output_extent-1)*input_extent` fits usize. GPU addresses have T's scalar
/// alignment; CPU Memory can be unaligned. Retain allocations and native owners
/// through completion and access guards through submission. GPU Y/Z axes are one.
/// Empty output accesses no pointer; source values are copied without conversion.
#[inline(always)]
pub unsafe fn nearest<T: MemoryValue>(args: &impl Resize2dArgsView<T>) {
    if args.len() == 0 {
        return;
    }
    let size = args.output_size();
    let input = args.input_size();
    let ss = Strides4::new(args.source_strides().map(|s| s as usize));
    let dense = Dense4::new_unchecked([args.channels() as usize, size[0] as usize, size[1] as usize]);
    let [_, h, w] = dense.inner();
    RawTensor::new(args.output(), Contiguous::new(args.len() as usize)).generate(
        #[inline(always)]
        |index| {
            let [batch, channel, y, x] = dense.unravel(index);
            let iy = y * input[0] as usize / h;
            let ix = x * input[1] as usize / w;
            args.source().get(ss.offset([batch, channel, iy, ix]))
        },
    );
}
#[inline(always)]
pub(crate) fn scale(input: usize, output: usize, align: bool) -> (f32, f64) {
    if align && output <= 1 {
        return (0., 0.);
    }
    let (numerator, denominator) = if align {
        (input - 1, output - 1)
    } else {
        (input, output)
    };
    (
        (numerator as f32).div_full(denominator as f32),
        (numerator as f64).div_full(denominator as f64),
    )
}
macro_rules! coordinates {
    ($name:ident,$ty:ty,$floating:expr) => {
        #[inline(always)]
        fn $name(position: usize, input: usize, output: usize, align: bool, scale: $ty) -> (usize, usize, f64) {
            // CPU interpolation duplicates an unchanged axis; CUDA only copies a full identity.
            if $floating && !cfg!(any(clumsy_cuda, clumsy_hip)) && input == output {
                return (position, position, 0.);
            }
            let at = if align {
                scale * position as $ty
            } else if $floating {
                scale.mul_add_full(position as $ty + 0.5, -0.5)
            } else {
                scale * (position as $ty + 0.5) - 0.5
            };
            // The positive input extent bounds lo below usize::MAX, so lo+1 cannot wrap.
            let at = if $floating {
                at.max(0.)
            } else {
                at.max(0.).min((input - 1) as $ty)
            };
            let lo = (at as usize).min(input - 1);
            let hi = (lo + 1).min(input - 1);
            (lo, hi, (at - lo as $ty).clamp(0., 1.) as f64)
        }
    };
}
coordinates!(coordinate32, f32, true);
coordinates!(coordinate64, f64, true);
coordinates!(coordinate_integer, f64, false);
/// # Safety
/// PreparedResize2d's Bilinear shape/precision contract holds. Source/output
/// extent, disjointness, scalar GPU alignment and retained allocation/owner/guard
/// lifetimes match nearest's contract. Nonempty spatial dimensions are positive
/// and at most 2^53; scales match PreparedResize2d in both working types.
/// Output channels are positive. GPU Y/Z axes are one. Empty
/// output accesses no pointer. Coordinate neighbors are clamped to the input.
#[inline(always)]
pub unsafe fn bilinear<T: LinearValue>(args: &impl Resize2dArgsView<T>) {
    if args.len() == 0 {
        return;
    }
    let size = args.output_size();
    let input = args.input_size();
    let ss = Strides4::new(args.source_strides().map(|s| s as usize));
    let dense = Dense4::new_unchecked([args.channels() as usize, size[0] as usize, size[1] as usize]);
    let [c, h, w] = dense.inner();
    let align = args.align_corners() != 0;
    let sx = (args.scale_f32()[1], args.scale_f64()[1]);
    let sy = (args.scale_f32()[0], args.scale_f64()[0]);
    let spatial = h * w;
    let batches = args.batches() as usize;
    if cfg!(any(clumsy_cuda, clumsy_hip)) && input == size {
        RawTensor::new(
            args.source(),
            Strided::new([batches, c, h, w], args.source_strides().map(|s| s as usize)),
        )
        .copy_to(&RawTensor::new(args.output(), Contiguous::new(args.len() as usize)));
        return;
    }
    const GPU: bool = cfg!(any(clumsy_cuda, clumsy_hip));
    const TILE: usize = if GPU { 1 } else { 32 };
    let jobs = if GPU { spatial } else { w.div_ceil(TILE) };
    let mut index = clumsy_compute::execution::global_id_x();
    let step = clumsy_compute::execution::global_size_x();
    // GPU lanes share coordinates across planes. CPU column tiles also reuse X
    // coordinates across rows, with bounded stack storage and contiguous writes.
    while index < jobs {
        let x = if GPU { index % w } else { index * TILE };
        let first_y = if GPU { index / w } else { 0 };
        let end_y = if GPU { first_y + 1 } else { h };
        let count = (w - x).min(TILE);
        let mut xs = [(0, 0, 0.); TILE];
        for (i, coord) in xs[..count].iter_mut().enumerate() {
            *coord = T::coordinate(x + i, input[1] as usize, w, align, sx);
        }
        for y in first_y..end_y {
            let (y0, y1, ty) = T::coordinate(y, input[0] as usize, h, align, sy);
            for batch in 0..batches {
                for channel in 0..c {
                    let base = ss.offset([batch, channel, 0, 0]);
                    let read = #[inline(always)]
                    |y: usize, x: usize| args.source().get(base + ss.offset([0, 0, y, x]));
                    for (i, &(x0, x1, tx)) in xs[..count].iter().enumerate() {
                        let ox = x + i;
                        let value = T::interpolate(read(y0, x0), read(y0, x1), read(y1, x0), read(y1, x1), tx, ty);
                        args.output().set((batch * c + channel) * spatial + y * w + ox, value);
                    }
                }
            }
        }
        index += step;
    }
}
macro_rules! nearest_exports {($($name:ident=>$ty:ty),+) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=nearest_plan, admit=nearest_admit, entry = crate::resize::Nearest)]
    /// # Safety
    /// Arguments satisfy resize::nearest's shape, alignment and lifetime contract.
    pub unsafe fn [<clumsy_upsample_nearest2d_ $name>](args:Resize2dArgs<$ty>) {nearest(&args);}

)+
    #[cfg(test)]
    pub(crate) fn nearest_capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        $(
        rows.push(crate::capabilities::entry([<clumsy_upsample_nearest2d_ $name>]::TYPED));
        )+
    }
}};}
nearest_exports!(f32=>f32,f64=>f64,f16=>clumsy_compute::F16,bf16=>clumsy_compute::BF16,u8=>u8,u16=>u16,u32=>u32,i64=>i64);
macro_rules! linear_exports {($($name:ident=>$ty:ty),+) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=bilinear_plan, admit=bilinear_admit, entry = crate::resize::Bilinear)]
    /// # Safety
    /// Arguments satisfy resize::bilinear's shape, precision and memory contract.
    pub unsafe fn [<clumsy_upsample_bilinear2d_ $name>](args:Resize2dArgs<$ty>) {bilinear(&args);}

)+
    #[cfg(test)]
    pub(crate) fn linear_capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        $(
        rows.push(crate::capabilities::entry([<clumsy_upsample_bilinear2d_ $name>]::TYPED));
        )+
    }
}};}
linear_exports!(f32=>f32,f64=>f64,f16=>clumsy_compute::F16,bf16=>clumsy_compute::BF16,u8=>u8,u32=>u32);
