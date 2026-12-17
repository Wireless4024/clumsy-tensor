use crate::{
    IndexOp,
    arguments::{
        IndexArgs,
        IndexKernel,
        ValidateArgs,
        ValidateKernel,
    },
    operations,
};
use clumsy_compute::TypedKernel;

macro_rules! values {
    ($id:ident:$I:ty;$($tag:ident:$T:ty $(=> $atomic:expr)?),+) => {$(paste::paste! {
        #[clumsy_compute::kernel(launch=operations::read_plan, admit=operations::admit_read)]
        /// # Safety
        /// operations::map's extent, metadata and disjoint output contract.
        pub unsafe fn [<clumsy_index_select_ $id _ $tag>](args:IndexArgs<$I,$T>) {operations::map(&args,IndexOp::IndexSelect);}
        #[clumsy_compute::kernel(launch=operations::read_plan, admit=operations::admit_read)]
        /// # Safety
        /// operations::map's extent, metadata and disjoint output contract.
        pub unsafe fn [<clumsy_gather_ $id _ $tag>](args:IndexArgs<$I,$T>) {operations::map(&args,IndexOp::Gather);}
        #[clumsy_compute::kernel(launch=operations::scatter_plan, admit=operations::admit_update)]
        /// # Safety
        /// operations::map's extent, metadata and disjoint output contract.
        pub unsafe fn [<clumsy_scatter_ $id _ $tag>](args:IndexArgs<$I,$T>) {operations::map(&args,IndexOp::Scatter);}
        #[clumsy_compute::kernel(launch=operations::additive_plan, admit=operations::admit_update)]
        /// # Safety
        /// operations::map's extent, metadata and disjoint output contract.
        pub unsafe fn [<clumsy_scatter_add_ $id _ $tag>](args:IndexArgs<$I,$T>) {operations::map(&args,IndexOp::ScatterAdd);}
        #[clumsy_compute::kernel(launch=operations::index_add_plan, admit=operations::admit_update)]
        /// # Safety
        /// operations::map's extent, metadata and disjoint output contract.
        pub unsafe fn [<clumsy_index_add_ $id _ $tag>](args:IndexArgs<$I,$T>) {operations::map(&args,IndexOp::IndexAdd);}
        impl IndexKernel<$T> for $I {
            fn kernel(operation:IndexOp)->TypedKernel<IndexArgs<Self,$T>> {match operation {
                IndexOp::IndexSelect=>[<clumsy_index_select_ $id _ $tag>]::TYPED,
                IndexOp::Gather=>[<clumsy_gather_ $id _ $tag>]::TYPED,
                IndexOp::Scatter=>[<clumsy_scatter_ $id _ $tag>]::TYPED,
                IndexOp::ScatterAdd=>[<clumsy_scatter_add_ $id _ $tag>]::TYPED,
                IndexOp::IndexAdd=>[<clumsy_index_add_ $id _ $tag>]::TYPED,
            }}
            $(fn atomic_scatter_add()->Option<TypedKernel<IndexArgs<Self,$T>>> {Some($atomic)})?
        }
    })+};
}
macro_rules! atomic_values {($id:ident:$I:ty;$($tag:ident:$T:ty),+) => {$(paste::paste! {
    #[clumsy_compute::kernel(launch=operations::atomic_plan,
        shader_exclude="floating-point atomic add has no shader implementation")]
    /// # Safety
    /// operations::atomic_scatter_add's layout and phase-order contract.
    pub unsafe fn [<clumsy_scatter_add_atomic_ $id _ $tag>](args:IndexArgs<$I,$T>) {operations::atomic_scatter_add(&args);}
})+};}
macro_rules! indices {($($tag:ident:$I:ty),+) => {$(paste::paste! {
    #[clumsy_compute::kernel(launch=operations::validate_plan, admit=operations::admit_validate, shader_workgroup=[32,1,1])]
    /// # Safety
    /// operations::validate's index metadata and per-chunk output contract.
    pub unsafe fn [<clumsy_validate_indices_ $tag>](args:ValidateArgs<$I>) {operations::validate(&args);}
    impl ValidateKernel for $I {const VALIDATE:TypedKernel<ValidateArgs<Self>>=[<clumsy_validate_indices_ $tag>]::TYPED;}
    atomic_values!($tag:$I;f32:f32,f64:f64);
    values!($tag:$I;f32:f32=>[<clumsy_scatter_add_atomic_ $tag _f32>]::TYPED,f64:f64=>[<clumsy_scatter_add_atomic_ $tag _f64>]::TYPED);
    // Packed update values need a separate physical-word read/write contract.
    values!($tag:$I;u8:u8,u16:u16,u32:u32,i64:i64,f16:clumsy_compute::F16,bf16:clumsy_compute::BF16);
})+};}
indices!(u8:u8,u16:u16,u32:u32,i64:i64);
indices!(u24:clumsy_compute::U24);
