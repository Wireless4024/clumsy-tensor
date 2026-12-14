//! Parameter dtypes inferred from the fields of the declared entry packets.
use clumsy_compute::{
    DType,
    Scalar,
    TypedKernel,
    memory::{
        Global,
        ReadWrite,
    },
};
use std::{
    fmt::Write,
    string::String,
};

fn parameter<A, T: Scalar>(kernel: TypedKernel<A>, _: fn(&A) -> Global<T, ReadWrite>) -> (&'static str, DType) {
    (kernel.name(), T::DTYPE)
}

fn document() -> String {
    let mut rows = [
        parameter(crate::exports::clumsy_adamw_f32::TYPED, |a| a.parameter),
        parameter(crate::bnb8::clumsy_adamw_bnb8_f32::TYPED, |a| a.parameter),
        parameter(crate::bnb8::clumsy_adamw_bnb8_bf16::TYPED, |a| a.parameter),
    ];
    rows.sort_by_key(|row| row.0);
    assert!(rows.windows(2).all(|pair| pair[0].0 != pair[1].0));
    let mut text = String::from(
        "# Optimizer entry capabilities\n\n\
Generated from the typed entry descriptors and their parameter fields by\n\
`src/capabilities.rs`. Check with:\n\n\
```sh\n\
cargo test --locked -p clumsy-kernels-optim --features std --lib capabilities::document_is_current\n\
```\n\n\
To regenerate after an intentional declaration change, prefix that command with\n\
`CLUMSY_UPDATE_CAPABILITIES=1`.\n\n\
The declared ragged matrix is the supported rule. Configuration types do not\n\
imply device entries: F64/BigDecimal optimizer configuration and SGD configuration\n\
do not add exports. These are raw entry signatures; Tensor endpoints, packet\n\
admission and installed device images can impose further restrictions.\n\n\
Dense AdamW uses F32 gradients and moments. For both BNB8 parameter entries,\n\
`gradient_bf16=0` selects an F32 gradient and `gradient_bf16=1` selects BF16;\n\
the erased U8 gradient handle is not an U8 numeric gradient. BNB8 moments are\n\
U8 codes with F32 scales, and `use_master` selects optional F32 master parameters.\n\
The Nesterov coefficient flag selects a recurrence within these same entries.\n\
See the [argument packet](src/arguments.rs) and [BNB8 contract](src/bnb8.rs).\n\n",
    );
    writeln!(text, "Declared entries: {}.\n", rows.len()).unwrap();
    text.push_str("| Entry | Parameter storage |\n| --- | --- |\n");
    for (name, dtype) in rows {
        writeln!(text, "| `{name}` | {dtype:?} |").unwrap();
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
