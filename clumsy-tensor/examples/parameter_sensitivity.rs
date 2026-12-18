//! Joint parameter products and curved-path Taylor coefficients with live history.
//! Compare automatic Taylor propagation with repeated JVP on one exact workload.
//! One Tensor calculation supports F32/F64/DECIMAL128/DECIMAL512 on the selected owner.
//! Usage: parameter_sensitivity --dtype f32|f64|decimal128|decimal512 (default f64).
use clap::{
    Parser,
    ValueEnum,
};
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    ops::{
        BinaryOp,
        Mul,
    },
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    hvp_forward_many,
    jet_graph,
    jvp,
    taylor_graph,
};
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    TensorElement,
};
use std::fmt::Display;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DTypeArg {
    F32,
    F64,
    Decimal128,
    Decimal512,
}
#[derive(Parser, Debug)]
#[command(about = "Joint parameter derivatives and retained Taylor-seed history")]
struct Args {
    #[arg(long,value_enum,default_value_t=DTypeArg::F64)]
    dtype: DTypeArg,
}

/// Only scalar construction and observation vary; every dtype uses the same graph.
/// All inputs/oracles are small integers or halves, exactly representable in each dtype.
trait ExampleScalar: TensorElement + Display {
    const NAME: &'static str;
    fn integer(value: i32) -> Self;
    fn half(numerator: i32) -> Self;
    fn close(self, expected: Self) -> bool;
}
impl ExampleScalar for f32 {
    const NAME: &'static str = "F32";
    fn integer(value: i32) -> Self {
        value as f32
    }
    fn half(numerator: i32) -> Self {
        numerator as f32 * 0.5f32
    }
    fn close(self, expected: Self) -> bool {
        self.is_finite() && (self - expected).abs() < 1e-5f32
    }
}
impl ExampleScalar for f64 {
    const NAME: &'static str = "F64";
    fn integer(value: i32) -> Self {
        f64::from(value)
    }
    fn half(numerator: i32) -> Self {
        f64::from(numerator) * 0.5f64
    }
    fn close(self, expected: Self) -> bool {
        self.is_finite() && (self - expected).abs() < 1e-10f64
    }
}
impl<const N: usize> ExampleScalar for BigDecimal<N> {
    const NAME: &'static str = match N {
        3 => "DECIMAL128",
        15 => "DECIMAL512",
        _ => panic!("unsupported example width"),
    };
    fn integer(value: i32) -> Self {
        Self::from(BigInteger::from(value))
    }
    fn half(numerator: i32) -> Self {
        Self::from_parts(BigInteger::from(numerator) * BigInteger::from(5), 1)
    }
    fn close(self, expected: Self) -> bool {
        // Keep five decimal guard digits: absolute 1e-23/1e-139 at the supported widths.
        let tolerance = Self::from_parts(BigInteger::ONE, Self::max_precision() as i32 - 5);
        (self - expected).abs() <= tolerance
    }
}
fn integers<T: ExampleScalar>(values: &[i32]) -> Vec<T> {
    values.iter().copied().map(T::integer).collect()
}
async fn tensor<T: ExampleScalar>(values: &[i32], dims: &[usize], device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(&integers::<T>(values), dims, device).await
}
async fn host<T: ExampleScalar>(value: &Tensor) -> Result<Vec<T>> {
    Ok(value
        .detach()
        .contiguous()
        .await?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<T>()?
        .to_vec())
}
fn display<T: ExampleScalar>(values: &[T]) -> String {
    format!(
        "[{}]",
        values.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
    )
}
async fn predict(input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    input
        .matmul(weight, None)
        .await?
        .add(&bias.broadcast_as(&[2, 2])?)
        .await
}
async fn loss<T: ExampleScalar>(prediction: &Tensor) -> Result<Tensor>
where
    Mul: BinaryOp<T>,
{
    prediction
        .sqr()
        .await?
        .sum(.., false)
        .await?
        .mul_scalar(T::half(1))
        .await
}
async fn expect<T: ExampleScalar>(name: &str, value: &Tensor, dims: &[usize], expected: &[T]) -> Result<()> {
    assert_eq!(value.dtype(), T::DTYPE, "{name} dtype");
    assert_eq!(value.layout().dims().collect::<Vec<_>>(), dims, "{name} shape");
    let actual = host::<T>(value).await?;
    assert_eq!(actual.len(), expected.len(), "{name} length");
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(got.close(want), "{name}[{i}]: {got} != {want}");
    }
    Ok(())
}

async fn run<T: ExampleScalar>(device: &Device) -> Result<()>
where
    Mul: BinaryOp<T>,
{
    let input = tensor::<T>(&[1, 2, -1, 1], &[2, 2], device).await?;
    let weight = tensor::<T>(&[1, 0, 0, 1], &[2, 2], device).await?.with_grad()?;
    let bias = tensor::<T>(&[1, -1], &[2], device).await?.with_grad()?;
    let dw = tensor::<T>(&[1, -1, 2, 1], &[2, 2], device).await?;
    let db = tensor::<T>(&[-1, 2], &[2], device).await?;
    let inputs = [&weight, &bias];
    let direction = [&dw, &db];
    let prediction = predict(&input, &weight, &bias).await?;
    let objective = loss::<T>(&prediction).await?;
    expect::<T>("prediction", &prediction, &[2, 2], &integers(&[2, 1, 0, 0])).await?;
    expect::<T>("loss", &objective, &[], &[T::half(5)]).await?;

    // One joint direction, two outputs: results are in prediction/loss order.
    let tangents = jvp(&[&prediction, &objective], &inputs, &direction, ConstantOutputs::Reject).await?;
    assert_eq!(tangents.len(), 2);
    expect::<T>("prediction JVP", &tangents[0], &[2, 2], &integers(&[4, 3, 0, 4])).await?;
    expect::<T>("loss JVP", &tangents[1], &[], &integers(&[11])).await?;
    let gradient = grad(&objective, &inputs).await?;
    assert_eq!(gradient.len(), 2);
    expect::<T>("weight gradient", &gradient[0], &[2, 2], &integers(&[2, 1, 4, 2])).await?;
    expect::<T>("bias gradient", &gradient[1], &[2], &integers(&[2, 1])).await?;

    // Select both parameters together so the Hessian action includes cross terms.
    // This forward-over-reverse API takes a collection, including for one direction.
    let products = hvp_forward_many(&objective, &inputs, &[&direction]).await?;
    assert_eq!(products.len(), 1);
    assert_eq!(products[0].len(), 2);
    expect::<T>("weight Hv", &products[0][0], &[2, 2], &integers(&[4, -1, 8, 10])).await?;
    expect::<T>("bias Hv", &products[0][1], &[2], &integers(&[4, 7])).await?;
    let curvature = products[0][0]
        .mul(&dw)
        .await?
        .sum(.., false)
        .await?
        .add(&products[0][1].mul(&db).await?.sum(.., false).await?)
        .await?;
    expect::<T>("joint curvature", &curvature, &[], &integers(&[41])).await?;
    for value in tangents.iter().chain(&gradient).chain(&products[0]) {
        assert!(!value.requires_grad(), "terminal product must be detached");
    }

    // W(t)=W+t*dW, b(t)=b+t*db+t^2*c. Lists contain coefficients, not derivatives.
    let curve = tensor::<T>(&[1, -1], &[2], device).await?.with_grad()?;
    let zero_w = tensor::<T>(&[0; 4], &[2, 2], device).await?;
    let zero_b = tensor::<T>(&[0; 2], &[2], device).await?;
    let weight_path = [&dw, &zero_w, &zero_w, &zero_w];
    let bias_path = [&db, &curve, &zero_b, &zero_b];
    let paths = [weight_path.as_slice(), bias_path.as_slice()];
    // Automatic Taylor propagates coefficients through the already-recorded objective.
    let taylor = taylor_graph(&[&objective], &inputs, &paths, ConstantOutputs::Reject).await?;
    // Repeated JVP records the same expression from a callback. Keep this as a
    // second engine, with the same path and an independent exact polynomial oracle.
    let jets = jet_graph(&inputs, &paths, ConstantOutputs::Reject, async |p: &[Tensor]| {
        Ok(vec![loss::<T>(&predict(&input, &p[0], &p[1]).await?).await?])
    })
    .await?;
    let expected = [T::half(5), T::integer(11), T::half(43), T::integer(-3), T::integer(2)];
    let mut seed_gradients = Vec::with_capacity(2);
    for (engine, coefficients) in [("taylor_graph", &taylor), ("jet_graph", &jets)] {
        assert_eq!(coefficients.len(), expected.len(), "{engine} degree count");
        for (row, &value) in coefficients.iter().zip(&expected) {
            assert_eq!(row.len(), 1, "{engine} output count");
            assert!(row[0].requires_grad(), "{engine} coefficient lost its history");
            expect::<T>(&format!("{engine} loss coefficient"), &row[0], &[], &[value]).await?;
        }
        // b4=||c||^2 for two rows. Both engines retain the caller's trainable seed.
        let mut dc = grad(&coefficients[4][0], &[&curve]).await?;
        assert_eq!(dc.len(), 1);
        assert!(!dc[0].requires_grad(), "terminal seed gradient must be detached");
        expect::<T>(
            &format!("{engine} quartic coefficient gradient"),
            &dc[0],
            &[2],
            &integers(&[2, -2]),
        )
        .await?;
        seed_gradients.push(dc.remove(0));
    }
    // Later derivatives from either engine must leave both sets of saved values intact.
    for (engine, coefficients) in [("taylor_graph", &taylor), ("jet_graph", &jets)] {
        for (row, &value) in coefficients.iter().zip(&expected) {
            expect::<T>(&format!("{engine} retained loss coefficient"), &row[0], &[], &[value]).await?;
        }
    }
    expect::<T>("retained weight", &weight, &[2, 2], &integers(&[1, 0, 0, 1])).await?;
    expect::<T>("retained bias", &bias, &[2], &integers(&[1, -1])).await?;
    expect::<T>("retained curve", &curve, &[2], &integers(&[1, -1])).await?;

    for value in tangents
        .iter()
        .chain(&gradient)
        .chain(&products[0])
        .chain(&seed_gradients)
        .chain(taylor.iter().chain(&jets).map(|row| &row[0]))
    {
        assert!(
            value.device().same_device(&device.as_ref()),
            "scientific product changed execution owner"
        );
    }
    println!(
        "{device:?} {}: prediction JVP {}; loss JVP {}",
        T::NAME,
        display(&host::<T>(&tangents[0]).await?),
        display(&host::<T>(&tangents[1]).await?)
    );
    println!("Joint parameter curvature: {}", display(&host::<T>(&curvature).await?));
    for ((engine, coefficients), dc) in [("taylor_graph", &taylor), ("jet_graph", &jets)]
        .into_iter()
        .zip(&seed_gradients)
    {
        let mut reported = Vec::new();
        for row in coefficients {
            reported.push(host::<T>(&row[0]).await?[0]);
        }
        println!("{engine} loss coefficients: {}", display(&reported));
        println!(
            "{engine} quartic coefficient gradient: {}",
            display(&host::<T>(dc).await?)
        );
    }
    device.synchronize().await?;
    println!("PARAMETER_SENSITIVITY_OK {device:?} {}", T::NAME);
    Ok(())
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let device = Device::from_env()?;
    match args.dtype {
        DTypeArg::F32 => run::<f32>(&device).await,
        DTypeArg::F64 => run::<f64>(&device).await,
        DTypeArg::Decimal128 => run::<BigDecimal<3>>(&device).await,
        DTypeArg::Decimal512 => run::<BigDecimal<15>>(&device).await,
    }
}
