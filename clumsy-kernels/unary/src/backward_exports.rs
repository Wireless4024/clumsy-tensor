//! Emit only the gradient-storage/mapper pairs named in the unary table.
macro_rules! backward_entries {
    (forward_only, $($rest:tt)*) => {};
    (backward [$($suffix:literal => $grad:ty => $map:ident),+],
        $op:ty, $ty:ty, $parameter:ty, $name:ident, $value:pat => $construct:expr
    ) => {$(paste::paste! {
        #[clumsy_compute::kernel(launch=crate::backward::plan,admit=crate::backward::admit,selection=$name)]
        /// # Safety
        /// The selected backward mapper's saved-value, layout, extent and destination contract.
        pub unsafe fn [<$name _backward $suffix>](args: BackwardArgs<$ty, $parameter, $grad>) {
            let $value = args.parameter;
            crate::backward::$map(&$construct, &args);
        }
        impl crate::backward::BackwardKernel<$ty, $grad> for $op {
            const BACKWARD: clumsy_compute::TypedKernel<BackwardArgs<$ty, $parameter, $grad>> =
                [<$name _backward $suffix>]::TYPED;
        }
    })+};
}
pub(crate) use backward_entries;
