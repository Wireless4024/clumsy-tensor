use clumsy_compute::ops::{
    Add,
    Binary,
    BinaryOp,
    BitAnd,
    BitOr,
    BitXor,
    Div,
    Mul,
    Shl,
    Shr,
    Sub,
};

#[test]
fn builtin_types_and_runtime_identity_come_from_the_same_declaration() {
    const ADD: Option<Binary> = <Add as BinaryOp<f32>>::OP;
    assert_eq!(ADD, Some(Binary::Add));
    macro_rules! check {
        ($($op:ident => $name:literal),+) => { $(
            assert_eq!(<$op as BinaryOp<u32>>::OP, Some(Binary::$op));
            assert_eq!(Binary::$op.name(), $name);
        )+ };
    }
    check!(Add => "add", Sub => "sub", Mul => "mul", Div => "div", BitAnd => "bitand",
        BitOr => "bitor", BitXor => "bitxor", Shl => "shl", Shr => "shr");
}

#[test]
fn custom_and_widening_operations_are_opaque_by_default() {
    struct Offset(u32);
    impl BinaryOp<u32> for Offset {
        type Output = u64;
        fn scalar(&self, a: u32, b: u32) -> u64 {
            u64::from(a) + u64::from(b) + u64::from(self.0)
        }
    }
    assert_eq!(<Offset as BinaryOp<u32>>::OP, None);
    assert_eq!(Offset(5).scalar(2, 3), 10);
}
