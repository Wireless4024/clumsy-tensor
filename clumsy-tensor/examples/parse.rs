use clumsy_tensor::{
    DType,
    Result,
    Tensor,
};

fn main() -> Result<()> {
    let values = ["0.1", "0.2", "1", "1.00000000000000000001"];
    for dtype in [DType::F32, DType::F64, DType::DECIMAL128, DType::DECIMAL512] {
        let matrix = Tensor::parse(values, dtype)?.reshape([2, 2])?;
        println!("{matrix}");
    }
    Ok(())
}
