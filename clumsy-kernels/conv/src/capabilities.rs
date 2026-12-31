//! Documentation rows inferred from the argument types of the exported entries.
use crate::{
    arguments::{
        Conv1dArgs,
        Conv2dArgs,
        ConvTranspose1dArgs,
        ConvTranspose2dArgs,
    },
    backward::ConvBackwardArgs,
    bicubic::BicubicArgs,
    columns::ColumnsArgs,
    pool::Pool2dArgs,
    pool_backward::PoolBackwardArgs,
    resize::Resize2dArgs,
    resize_backward::ResizeBackwardArgs,
};
use clumsy_compute::{
    DType,
    Scalar,
    TypedKernel,
};
use std::{
    fmt::Write,
    string::String,
    vec::Vec,
};

pub(crate) trait PacketDtypes {
    const PACKET: &'static str;
    const DTYPES: &'static [DType];
}

macro_rules! homogeneous {
    ($($packet:ident),+ $(,)?) => {$(
        impl<T: Scalar> PacketDtypes for $packet<T> {
            const PACKET: &'static str = concat!(stringify!($packet), "<T>");
            const DTYPES: &'static [DType] = &[T::DTYPE];
        }
    )+};
}
homogeneous!(
    Conv1dArgs,
    Conv2dArgs,
    ConvTranspose1dArgs,
    ConvTranspose2dArgs,
    Pool2dArgs,
    Resize2dArgs,
    ResizeBackwardArgs,
    ColumnsArgs,
);
impl<T: Scalar, S: Scalar> PacketDtypes for PoolBackwardArgs<T, S> {
    const PACKET: &'static str = "PoolBackwardArgs<T, S>";
    const DTYPES: &'static [DType] = &[T::DTYPE, S::DTYPE];
}
impl<T: Scalar, G: Scalar, O: Scalar> PacketDtypes for ConvBackwardArgs<T, G, O> {
    const PACKET: &'static str = "ConvBackwardArgs<T, G, O>";
    const DTYPES: &'static [DType] = &[T::DTYPE, G::DTYPE, O::DTYPE];
}
impl<T: Scalar, C: Scalar> PacketDtypes for BicubicArgs<T, C> {
    const PACKET: &'static str = "BicubicArgs<T, C>";
    const DTYPES: &'static [DType] = &[T::DTYPE, C::DTYPE];
}

pub(crate) struct Row {
    entry: &'static str,
    packet: &'static str,
    dtypes: &'static [DType],
}
pub(crate) fn entry<A: PacketDtypes, W>(kernel: TypedKernel<A, W>) -> Row {
    Row {
        entry: kernel.name(),
        packet: A::PACKET,
        dtypes: A::DTYPES,
    }
}

fn document() -> String {
    let mut rows = Vec::new();
    crate::exports::capabilities(&mut rows);
    crate::backward::capabilities(&mut rows);
    crate::pool::capabilities(&mut rows);
    crate::pool_backward::capabilities(&mut rows);
    crate::resize::nearest_capabilities(&mut rows);
    crate::resize::linear_capabilities(&mut rows);
    crate::resize_backward::capabilities(&mut rows);
    crate::bicubic::capabilities(&mut rows);
    crate::columns::capabilities(&mut rows);
    rows.sort_by_key(|row| row.entry);
    assert!(rows.windows(2).all(|pair| pair[0].entry != pair[1].entry));
    let mut text = String::from(
        "# Convolution entry capabilities\n\n\
Generated from the export macros and their typed argument packets by\n\
`src/capabilities.rs`. Check with:\n\n\
```sh\n\
cargo test --locked -p clumsy-kernels-conv --features std --lib capabilities::document_is_current\n\
```\n\n\
To regenerate after an intentional declaration change, prefix that command with\n\
`CLUMSY_UPDATE_CAPABILITIES=1`.\n\n\
The declared ragged matrix is the supported rule. There is no implied product\n\
of operations and dtypes, and a forward entry does not imply an adjoint. These\n\
are raw entry signatures: Tensor endpoints, packet admission and installed\n\
device images can impose further restrictions. Decimal entries are CPU only.\n\n\
`T` is the value storage type for single-parameter packets. The tracked maximum\n\
also writes a U8 winner per window. In `PoolBackwardArgs<T, S>`, `T` stores the\n\
gradient or tangent and `S` stores the input values or saved U8 offsets.\n\
In `ResizeBackwardArgs<T>` `T` stores incoming and outgoing gradients. In\n\
`ConvBackwardArgs<T, G, O>`, `T` stores source/weights, `G` the incoming gradient,\n\
and `O` the resulting gradient. In `BicubicArgs<T, C>`, `T` stores source/output\n\
and `C` stores coefficients. Dtype parameters below follow that order.\n\n",
    );
    writeln!(text, "Declared entries: {}.\n", rows.len()).unwrap();
    text.push_str("| Entry | Packet | Dtype parameters |\n| --- | --- | --- |\n");
    for row in rows {
        write!(text, "| `{}` | `{}` | ", row.entry, row.packet).unwrap();
        for (i, dtype) in row.dtypes.iter().enumerate() {
            if i != 0 {
                text.push_str(", ");
            }
            write!(text, "{dtype:?}").unwrap();
        }
        text.push_str(" |\n");
    }
    text
}

#[test]
fn document_is_current() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("CAPABILITIES.md");
    let expected = document();
    if std::env::var("CLUMSY_UPDATE_CAPABILITIES").as_deref() == Ok("1") {
        std::fs::write(&path, &expected).unwrap();
    }
    assert_eq!(
        std::fs::read_to_string(path).unwrap(),
        expected,
        "regenerate with CLUMSY_UPDATE_CAPABILITIES=1 after reviewing the entry change"
    );
}
