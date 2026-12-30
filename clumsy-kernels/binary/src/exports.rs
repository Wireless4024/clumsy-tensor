//! BinaryKernel keeps three ordinary roles and exposes explicit recipe entries.
//! The operation rides in the argument packet and selects its configuration once.
//! Packet entries change IO width while retaining scalar arithmetic in every lane.
use crate::arguments::{
    BinaryArgs,
    BinaryKernel,
    Kernel,
    sealed,
};
use clumsy_compute::ops::{
    BitAnd,
    BitOr,
    Equal,
    Greater,
    GreaterEqual,
    Less,
    LessEqual,
    Maximum,
    Minimum,
    NotEqual,
};
use clumsy_compute::{
    BF16,
    F16,
    ops::{
        Add,
        BinaryOp,
        Div,
        Mul,
        Sub,
    },
};
// The packet is one repr(C) value shared by the host launcher and the device
// entry, with its size asserted on the host; a unit operation adds zero bytes.
// The FFI lint rejects any field-less struct, so these entries opt out of it.
macro_rules! packet_entry {
    (scalar,$op:ty,$ty:ty,$out:ty,$name:ident) => {};
    (packet,$op:ty,$ty:ty,$out:ty,$name:ident) => {paste::paste! {
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=crate::binary::plan_packet128,work=clumsy_compute::raw_tensor::MapWork,selection=$name)]
        /// # Safety
        /// binary::map_packet128's exact-view packet proof, IO and execution contract.
        pub unsafe fn [<$name _packet128>](args:BinaryArgs<$ty,$out,$op>) {
            <$op as BinaryOp<$ty>>::unswitch(&args.parameter,#[inline(always)] |op| unsafe {
                crate::binary::map_packet128(op,&args);
            });
        }
    }};
}
macro_rules! packet_kernel {
    (scalar,$name:ident) => {
        None
    };
    (packet,$name:ident) => {
        paste::paste! {Some([<$name _packet128>]::TYPED)}
    };
}
macro_rules! entry {
    ($packet:ident,$op:ty,$ty:ty,$out:ty,$name:ident,$slot:expr) => {
        entry!($packet,$op,$ty,$ty,$out,$name,$name,$slot);
    };
    ($packet:ident,$op:ty,$ty:ty,$rhs:ty,$out:ty,$name:ident,$selector:ident,$slot:expr) => {paste::paste! {
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=crate::binary::plan_contiguous,admit=crate::binary::admit_contiguous,work=clumsy_compute::raw_tensor::MapWork,selection=$selector)]
        /// # Safety
        /// binary::map_contiguous's flat input/output and execution contract.
        pub unsafe fn [<$name _contiguous>](args:BinaryArgs<$ty,$out,$op,$rhs>) {
            use clumsy_compute::work::LazyWork;
            <$op as BinaryOp<$ty,$rhs>>::unswitch(&args.parameter,#[inline(always)] |op| unsafe {crate::binary::map_contiguous(op,&args).execute()});
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=crate::binary::plan_inline_strided,work=clumsy_compute::raw_tensor::MapWork,selection=$selector)]
        /// # Safety
        /// binary::map_inline_strided's metadata, IO and execution contract.
        pub unsafe fn [<$name _inline_strided>](args:BinaryArgs<$ty,$out,$op,$rhs>) {
            if args.len==0 {return;}
            <$op as BinaryOp<$ty,$rhs>>::unswitch(&args.parameter,#[inline(always)] |op| unsafe {
                crate::binary::execute_inline_schedule(op,&args,clumsy_compute::raw_tensor::InlineSchedule::Tiles2);
            });
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=crate::binary::plan_strided,work=clumsy_compute::raw_tensor::MapWork,selection=$selector)]
        /// # Safety
        /// binary::map_strided's metadata, IO and execution contract applies.
        pub unsafe fn [<$name _strided>](args:BinaryArgs<$ty,$out,$op,$rhs>) {
            <$op as BinaryOp<$ty,$rhs>>::unswitch(&args.parameter,#[inline(always)] |op| unsafe {crate::binary::map_strided(op,&args)});
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=crate::binary::plan_inline_grid_stride1,admit=crate::binary::admit_inline_strided,work=clumsy_compute::raw_tensor::MapWork,selection=$selector)]
        /// # Safety
        /// binary::map_inline_schedule's metadata, IO and grid-stride contract.
        pub unsafe fn [<$name _inline_grid_stride1>](args:BinaryArgs<$ty,$out,$op,$rhs>) {
            if args.len==0 {return;}
            <$op as BinaryOp<$ty,$rhs>>::unswitch(&args.parameter,#[inline(always)] |op| unsafe {
                crate::binary::execute_inline_schedule(op,&args,clumsy_compute::raw_tensor::InlineSchedule::GridStride1);
            });
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=crate::binary::plan_inline_grid_stride2,work=clumsy_compute::raw_tensor::MapWork,selection=$selector)]
        /// # Safety
        /// binary::map_inline_schedule's metadata, IO and grid-stride contract.
        pub unsafe fn [<$name _inline_grid_stride2>](args:BinaryArgs<$ty,$out,$op,$rhs>) {
            if args.len==0 {return;}
            <$op as BinaryOp<$ty,$rhs>>::unswitch(&args.parameter,#[inline(always)] |op| unsafe {
                crate::binary::execute_inline_schedule(op,&args,clumsy_compute::raw_tensor::InlineSchedule::GridStride2);
            });
        }
        packet_entry!($packet,$op,$ty,$out,$name);
        impl sealed::Export<$ty,$rhs> for $op {}
        impl BinaryKernel<$ty,$rhs> for $op {
            const TUNING_SLOT:usize=$slot;
            const KERNELS:[Kernel<BinaryArgs<$ty,$out,$op,$rhs>>;3]=[
                [<$name _contiguous>]::TYPED,[<$name _inline_strided>]::TYPED,[<$name _strided>]::TYPED];
            const INLINE_GRID_STRIDE1:Kernel<BinaryArgs<$ty,$out,$op,$rhs>>=[<$name _inline_grid_stride1>]::TYPED;
            const INLINE_GRID_STRIDE2:Kernel<BinaryArgs<$ty,$out,$op,$rhs>>=[<$name _inline_grid_stride2>]::TYPED;
            const PACKET128:Option<Kernel<BinaryArgs<$ty,$out,$op,$rhs>>>=packet_kernel!($packet,$name);
        }
    }};
}
macro_rules! arithmetic_slot {
    (Add) => {
        0
    };
    (Sub) => {
        1
    };
    (Mul) => {
        2
    };
    (Div) => {
        3
    };
}
macro_rules! binary_exports {
    ($packet:ident,$ops:tt; $($symbol:ident => ($ty:ty,$base:expr)),+ $(,)?) => {$(binary_exports!(@dtype $packet,$symbol,$ty,$base;$ops);)+};
    (@dtype $packet:ident,$symbol:ident,$ty:ty,$base:expr;($($op:ident),+)) => {paste::paste! {
        $(entry!($packet,$op,$ty,$ty,[<clumsy_ $op:snake _ $symbol>],$base+arithmetic_slot!($op));)+
    }};
}
binary_exports!(packet,(Add,Sub,Mul,Div); f16=>(F16,0),bf16=>(BF16,4),f32=>(f32,8),f64=>(f64,12));
// Extremes keep the operand type; comparisons write u8 through the same mapper.
macro_rules! comparison_exports {
    ($extreme:ident,$compare:ident; $($symbol:ident => ($ty:ty,$base:expr)),+ $(,)?) => {$(paste::paste! {
        entry!($extreme,Maximum,$ty,$ty,[<clumsy_maximum_ $symbol>],$base);entry!($extreme,Minimum,$ty,$ty,[<clumsy_minimum_ $symbol>],$base+1);
        entry!($compare,Equal,$ty,u8,[<clumsy_equal_ $symbol>],$base+2);entry!($compare,NotEqual,$ty,u8,[<clumsy_not_equal_ $symbol>],$base+3);
        entry!($compare,Less,$ty,u8,[<clumsy_less_ $symbol>],$base+4);entry!($compare,LessEqual,$ty,u8,[<clumsy_less_equal_ $symbol>],$base+5);
        entry!($compare,Greater,$ty,u8,[<clumsy_greater_ $symbol>],$base+6);entry!($compare,GreaterEqual,$ty,u8,[<clumsy_greater_equal_ $symbol>],$base+7);
    })+};
}
comparison_exports!(packet,scalar;f16=>(F16,16),bf16=>(BF16,24),f32=>(f32,32),f64=>(f64,40),u16=>(u16,56),u32=>(u32,64),i64=>(i64,72));
comparison_exports!(packet,packet;u8=>(u8,48));

// Complex storage is outside the shader profile. Both mixed operand orders
// use the complex selector; only equality and inequality write byte masks.
cfg_if::cfg_if! {
    if #[cfg(not(clumsy_spirv))] {
        type C64 = clumsy_compute::Complex<f32>;
        type C128 = clumsy_compute::Complex<f64>;
        binary_exports!(scalar,(Add,Sub,Mul,Div); c64=>(C64,80),c128=>(C128,84));
        entry!(scalar, Equal, C64, u8, clumsy_equal_c64, 88);
        entry!(scalar, NotEqual, C64, u8, clumsy_not_equal_c64, 89);
        entry!(scalar, Equal, C128, u8, clumsy_equal_c128, 90);
        entry!(scalar, NotEqual, C128, u8, clumsy_not_equal_c128, 91);
        entry!(scalar, Add, C64, f32, C64, clumsy_add_c64_f32_c64, clumsy_add_c64, 92);
        entry!(scalar, Sub, C64, f32, C64, clumsy_sub_c64_f32_c64, clumsy_sub_c64, 93);
        entry!(scalar, Mul, C64, f32, C64, clumsy_mul_c64_f32_c64, clumsy_mul_c64, 94);
        entry!(scalar, Div, C64, f32, C64, clumsy_div_c64_f32_c64, clumsy_div_c64, 95);
        entry!(scalar, Add, f32, C64, C64, clumsy_add_f32_c64_c64, clumsy_add_c64, 96);
        entry!(scalar, Sub, f32, C64, C64, clumsy_sub_f32_c64_c64, clumsy_sub_c64, 97);
        entry!(scalar, Mul, f32, C64, C64, clumsy_mul_f32_c64_c64, clumsy_mul_c64, 98);
        entry!(scalar, Div, f32, C64, C64, clumsy_div_f32_c64_c64, clumsy_div_c64, 99);
        entry!(scalar, Add, C128, f64, C128, clumsy_add_c128_f64_c128, clumsy_add_c128, 100);
        entry!(scalar, Sub, C128, f64, C128, clumsy_sub_c128_f64_c128, clumsy_sub_c128, 101);
        entry!(scalar, Mul, C128, f64, C128, clumsy_mul_c128_f64_c128, clumsy_mul_c128, 102);
        entry!(scalar, Div, C128, f64, C128, clumsy_div_c128_f64_c128, clumsy_div_c128, 103);
        entry!(scalar, Add, f64, C128, C128, clumsy_add_f64_c128_c128, clumsy_add_c128, 104);
        entry!(scalar, Sub, f64, C128, C128, clumsy_sub_f64_c128_c128, clumsy_sub_c128, 105);
        entry!(scalar, Mul, f64, C128, C128, clumsy_mul_f64_c128_c128, clumsy_mul_c128, 106);
        entry!(scalar, Div, f64, C128, C128, clumsy_div_f64_c128_c128, clumsy_div_c128, 107);
    }
}

// Comparison masks stay in U8 for conjunction/disjunction on the device.
entry!(packet, BitAnd, u8, u8, clumsy_bitand_u8, crate::BINARY_TUNING_SLOTS - 2);
entry!(packet, BitOr, u8, u8, clumsy_bitor_u8, crate::BINARY_TUNING_SLOTS - 1);

#[cfg(feature = "bigdecimal")]
binary_exports!(scalar,(Add,Sub,Mul,Div); decimal512=>(clumsy_compute::BigDecimal<15>,108));
#[cfg(feature = "bigdecimal")]
binary_exports!(scalar,(Add,Sub,Mul,Div); decimal128=>(clumsy_compute::BigDecimal<3>,112));
#[cfg(feature = "bigdecimal")]
comparison_exports!(scalar,scalar;decimal512=>(clumsy_compute::BigDecimal<15>,116));
#[cfg(feature = "bigdecimal")]
comparison_exports!(scalar,scalar;decimal128=>(clumsy_compute::BigDecimal<3>,124));

entry!(
    scalar,
    Add,
    BF16,
    f32,
    BF16,
    clumsy_add_bf16_f32_bf16,
    clumsy_add_bf16,
    crate::BINARY_TUNING_SLOTS - 3
);
