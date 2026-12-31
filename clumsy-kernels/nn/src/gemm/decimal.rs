//! Host-only decimal products. No binary precision mode or split K.
use super::{
    Accumulate,
    GemmArgs,
    Identity,
    batches,
    product,
};
use clumsy_compute::{
    BigDecimal,
    nn::tile::Decimal,
};

macro_rules! entry {
    ($n:literal, $_elementary:literal, $_cbrt:literal, $_special:literal, $suffix:ident) => {
        paste::paste! {
            /// Widen both inputs, accumulate in increasing K and round once to storage.
            /// An unrepresentable final result is an arithmetic failure, not saturation.
            /// # Safety
            /// As for [`product`] with one output plane and whole matrices in `args`.
            #[clumsy_compute::kernel(entry = (), admit = batches, shader_exclude = "BigDecimal is host-only")]
            pub unsafe fn [<clumsy_gemm_ $suffix>](args: GemmArgs<BigDecimal<$n>>) {
                // A 2×1 and a 1×2 panel share each operand between dots without
                // requiring a panel-relative offset larger than one u32 stride.
                const A: usize = 2 * $n + 3;
                let stage = Identity::default();
                clumsy_compute::with_workgroup_scratch!(|a: [BigDecimal<$n>; 2], b: [BigDecimal<$n>; 2]| {
                    // SAFETY: distinct panels, one scalar worker per output, no K padding.
                    unsafe {
                        product::<Decimal<$n, A>, _, _, _, _, _, 2, 2, 1, 4, 1, false, false>(
                            args, 1, a, b, (stage, stage), Accumulate, Decimal::<$n, A>,
                        );
                    }
                });
            }
        }
    };
}
clumsy_compute::registered_decimal_widths!(entry);
