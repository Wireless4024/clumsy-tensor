use crate::{
    arguments::ConvTranspose2dArgs,
    transpose2d,
};
use crate::{
    arguments::{
        Conv1dArgs,
        Conv2dArgs,
        ConvTranspose1dArgs,
    },
    conv2d,
    reference,
    transpose1d,
};

macro_rules! conv1d {
    ($name:ident => $ty:ty) => {
        paste::paste! {
            #[clumsy_compute::kernel(launch=reference::plan, admit=reference::admit, entry = ())]
            /// # Safety
            /// Arguments satisfy reference::conv1d's complete shape and memory contract.
            pub unsafe fn [<clumsy_conv1d_ $name>](args:Conv1dArgs<$ty>) {reference::conv1d(&args);}
        }
    };
}

#[cfg(clumsy_host)]
conv1d!(decimal128 => clumsy_compute::BigDecimal<3>);
#[cfg(clumsy_host)]
conv1d!(decimal512 => clumsy_compute::BigDecimal<15>);

macro_rules! exports {($($name:ident=>$ty:ty),+) => {paste::paste! {$(
    conv1d!($name => $ty);

    #[clumsy_compute::kernel(launch=conv2d::plan, admit=conv2d::admit, entry = ())]
    /// # Safety
    /// Arguments satisfy conv2d::map's complete shape and memory contract.
    pub unsafe fn [<clumsy_conv2d_ $name>](args:Conv2dArgs<$ty>) {conv2d::map(&args);}

    #[clumsy_compute::kernel(launch=transpose1d::plan, admit=transpose1d::admit, entry = ())]
    /// # Safety
    /// Arguments satisfy transpose1d::map's complete shape and memory contract.
    pub unsafe fn [<clumsy_conv_transpose1d_ $name>](args:ConvTranspose1dArgs<$ty>) {transpose1d::map(&args);}

    #[clumsy_compute::kernel(launch=transpose2d::plan, admit=transpose2d::admit, entry = ())]
    /// # Safety
    /// Arguments satisfy transpose2d::map's shape and memory contract.
    pub unsafe fn [<clumsy_conv_transpose2d_ $name>](args:ConvTranspose2dArgs<$ty>) {transpose2d::map(&args);}

)+
    #[cfg(test)]
    pub(crate) fn capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        rows.push(crate::capabilities::entry(clumsy_conv1d_decimal128::TYPED));
        rows.push(crate::capabilities::entry(clumsy_conv1d_decimal512::TYPED));
        $(
        rows.push(crate::capabilities::entry([<clumsy_conv1d_ $name>]::TYPED));
        rows.push(crate::capabilities::entry([<clumsy_conv2d_ $name>]::TYPED));
        rows.push(crate::capabilities::entry([<clumsy_conv_transpose1d_ $name>]::TYPED));
        rows.push(crate::capabilities::entry([<clumsy_conv_transpose2d_ $name>]::TYPED));
        )+
    }
}};}
exports!(f32=>f32,f64=>f64,f16=>clumsy_compute::F16,bf16=>clumsy_compute::BF16,u8=>u8,u16=>u16,u32=>u32,i64=>i64);
