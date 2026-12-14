//! Fill and copy exports for the unsigned words, and the storage scalars each
//! word moves.
use crate::arguments::{
    CopyArgs,
    CopyKernel,
    FillArgs,
    FillKernel,
    Kernel,
    Stored,
    StoredWord,
    sealed,
};
use crate::{
    copy,
    fill,
};
use clumsy_compute::element::packet::Axes;
use clumsy_compute::{
    BF16,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
};

macro_rules! entries {
    ($($symbol:ident => $ty:ty),+ $(,)?) => { paste::paste! { $(
        #[clumsy_compute::kernel(launch = fill::plan, admit = fill::admit)]
        /// # Safety
        /// The argument satisfies the module's contiguous fill contract.
        pub unsafe fn [<clumsy_fill_ $symbol>](args: FillArgs<$ty>) { fill::map(&args); }
        impl sealed::Fill for $ty {}
        impl FillKernel for $ty {
            const KERNEL: Kernel<FillArgs<Self>> = [<clumsy_fill_ $symbol>]::TYPED;
        }

        #[clumsy_compute::kernel(launch = copy::plan, admit = copy::admit)]
        /// # Safety
        /// The argument satisfies the module's contiguous copy contract.
        pub unsafe fn [<clumsy_copy_ $symbol>](args: CopyArgs<$ty>) { copy::map(&args); }
        impl sealed::Copy<()> for $ty {}
        impl CopyKernel<()> for $ty {
            const KERNEL: Kernel<CopyArgs<Self>> = [<clumsy_copy_ $symbol>]::TYPED;
        }

        #[clumsy_compute::kernel(launch = copy::plan, admit = copy::admit)]
        /// # Safety
        /// The argument and inline metadata satisfy the module's strided copy contract.
        pub unsafe fn [<clumsy_copy_ $symbol _inline>](args: CopyArgs<$ty, Axes<2, 4>>) {
            copy::map(&args);
        }
        impl sealed::Copy<Axes<2, 4>> for $ty {}
        impl CopyKernel<Axes<2, 4>> for $ty {
            const KERNEL: Kernel<CopyArgs<Self, Axes<2, 4>>> =
                [<clumsy_copy_ $symbol _inline>]::TYPED;
        }

        #[clumsy_compute::kernel(launch = copy::plan, admit = copy::admit,
            shader_exclude = "external-only axes contain a native pointer without a shader binding")]
        /// # Safety
        /// The argument and metadata satisfy the module's strided copy contract.
        pub unsafe fn [<clumsy_copy_ $symbol _strided64>](args: CopyArgs<$ty, Axes<2, 0>>) {
            copy::map(&args);
        }
        impl sealed::Copy<Axes<2, 0>> for $ty {}
        impl CopyKernel<Axes<2, 0>> for $ty {
            const KERNEL: Kernel<CopyArgs<Self, Axes<2, 0>>> =
                [<clumsy_copy_ $symbol _strided64>]::TYPED;
        }
    )+ } };
}
entries!(u8 => u8, u16 => u16, u32 => u32, u64 => u64);

macro_rules! stored {
    ($($word:ty => $($ty:ty),+;)+) => { $($(
        const _: () = assert!(size_of::<$ty>() == size_of::<$word>() && align_of::<$ty>() == align_of::<$word>());
        impl sealed::Stored for $ty {}
        impl Stored for $ty {
            type Word = $word;
            const WORDS: usize = 1;
        }
        impl StoredWord for $ty {}
    )+)+ };
}
stored!(
    u8 => u8, i8, F8E4M3FN, F8E5M2, F8E8M0FNU, F4E2M1FN;
    u16 => u16, i16, F16, BF16;
    u32 => u32, i32, f32;
    u64 => u64, i64, f64;
);
impl sealed::Stored for clumsy_compute::U24 {}
impl Stored for clumsy_compute::U24 {
    type Word = u8;
    const WORDS: usize = 3;
}

macro_rules! random_entries {
    ($($symbol:ident => $ty:ty, $compute:ident, $lanes:literal),+ $(,)?) => { paste::paste! { $(
        #[clumsy_compute::kernel(launch = crate::rng::uniform_plan)]
        /// # Safety
        /// The argument satisfies the contiguous uniform-fill contract.
        pub unsafe fn [<clumsy_uniform_ $symbol>](args: crate::arguments::UniformArgs<$ty, $compute>) {
            crate::rng::[<uniform_ $symbol>](&args);
        }
        #[clumsy_compute::kernel(launch = crate::rng::normal_plan)]
        /// # Safety
        /// The argument satisfies the contiguous normal-fill contract.
        pub unsafe fn [<clumsy_normal_ $symbol>](args: crate::arguments::NormalArgs<$ty, $compute>) {
            crate::rng::[<normal_ $symbol>](&args);
        }
        impl sealed::Random for $ty {}
        impl crate::arguments::RandomKernel for $ty {
            type Compute = $compute;
            const LANES: u64 = $lanes;
            const UNIFORM: Kernel<crate::arguments::UniformArgs<Self, $compute>> = [<clumsy_uniform_ $symbol>]::TYPED;
            const NORMAL: Kernel<crate::arguments::NormalArgs<Self, $compute>> = [<clumsy_normal_ $symbol>]::TYPED;
        }
    )+ } };
}
random_entries!(f32 => f32, f32, 4, f64 => f64, f64, 2, bf16 => BF16, f32, 4);

#[cfg(feature = "bigdecimal")]
#[cfg(clumsy_host)]
entries!(decimal512 => clumsy_compute::BigDecimal<15>);
#[cfg(feature = "bigdecimal")]
#[cfg(clumsy_host)]
stored!(clumsy_compute::BigDecimal<15> => clumsy_compute::BigDecimal<15>;);
#[cfg(feature = "bigdecimal")]
#[cfg(clumsy_host)]
entries!(decimal128 => clumsy_compute::BigDecimal<3>);
#[cfg(feature = "bigdecimal")]
#[cfg(clumsy_host)]
stored!(clumsy_compute::BigDecimal<3> => clumsy_compute::BigDecimal<3>;);
