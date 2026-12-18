use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    autograd::{
        self,
        ConstantOutputs,
    },
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;

#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
macro_rules! width {
    ($module:ident,$n:literal,$fixture:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$n>;
            fn integer(n: i64) -> Decimal {
                Decimal::from(BigInteger::from(n))
            }
            fn field(fixture: &serde_json::Value, name: &str) -> Vec<Decimal> {
                fixture[name]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(value::<$n>)
                    .collect()
            }
            async fn make(data: &[Decimal], shape: &[usize], device: &Device) -> Result<Tensor> {
                Tensor::from_slice_on(data, shape, device).await
            }
            async fn strided(data: &[Decimal], rows: usize, cols: usize, device: &Device) -> Result<Tensor> {
                let mut backing = vec![integer(99); data.len() * 2 + 1];
                for (i, &x) in data.iter().enumerate() {
                    backing[1 + 2 * i] = x;
                }
                make(&backing, &[backing.len()], device)
                    .await?
                    .view(DynLayout::strided(&[rows, cols], &[cols * 2, 2])?, 1)
            }
            async fn close(actual: &Tensor, expected: &[Decimal]) -> Result<()> {
                assert_eq!(
                    actual.dtype(),
                    if $n == 3 {
                        DType::DECIMAL128
                    } else {
                        DType::DECIMAL512
                    }
                );
                let cpu = actual
                    .detach()
                    .contiguous()
                    .await?
                    .to_device(&Device::Cpu)
                    .await?;
                let actual = cpu.as_slice::<Decimal>()?;
                assert_eq!(actual.len(), expected.len());
                let tolerance = Decimal::from_parts(BigInteger::ONE, Decimal::max_precision() as i32 - 5);
                for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                    let scale = if b == Decimal::ZERO { Decimal::ONE } else { b.abs() };
                    assert!((a - b).abs() <= tolerance * scale, "element {i}: {a:e} != {b:e}");
                }
                Ok(())
            }
            async fn forward(device: &Device, fixture: &serde_json::Value) -> Result<()> {
                for (input, expected, rows) in [("input", "forward", 2), ("extra_input", "extra_forward", 3)] {
                    let data = field(fixture, input);
                    for x in [
                        make(&data, &[rows, 3], device).await?,
                        strided(&data, rows, 3, device).await?,
                    ] {
                        let y = x.softmax(-1).await?;
                        assert!(y.device().same_device(&x.device()));
                        assert!(y.layout().dims().eq([rows, 3]));
                        close(&y, &field(fixture, expected)).await?;
                    }
                }
                for shape in [[0, 3], [2, 0], [0, 0]] {
                    let x = make(&[], &shape, device).await?.with_grad()?;
                    let y = x.softmax(-1).await?;
                    assert!(y.layout().dims().eq(shape));
                    close(&y, &[]).await?;
                    close(&autograd::grad(&y.sum(.., false).await?, &[&x]).await?[0], &[]).await?;
                    let zero = make(&[], &shape, device).await?;
                    let coefficients = [&zero, &zero];
                    let series = autograd::taylor_graph(&[&y], &[&x], &[&coefficients], REJECT).await?;
                    for row in series {
                        close(&row[0], &[]).await?;
                    }
                }
                let x = make(&[integer(1000), integer(-1000)], &[2, 1], device)
                    .await?
                    .with_grad()?;
                let y = x.softmax(-1).await?;
                close(&y, &[Decimal::ONE; 2]).await?;
                close(
                    &autograd::grad(&y.sum(.., false).await?, &[&x]).await?[0],
                    &[Decimal::ZERO; 2],
                )
                .await?;
                let scalar = make(&[Decimal::ZERO], &[], device).await?;
                assert!(scalar.softmax(-1).await.is_err());
                Ok(())
            }
            async fn derivatives(device: &Device, fixture: &serde_json::Value) -> Result<()> {
                let x = strided(&field(fixture, "input"), 2, 3, device)
                    .await?
                    .with_grad()?;
                let g = strided(&field(fixture, "seed"), 2, 3, device)
                    .await?
                    .with_grad()?;
                let v = strided(&field(fixture, "direction"), 2, 3, device)
                    .await?
                    .with_grad()?;
                let y = x.softmax(-1).await?;
                let direct = autograd::vjp(&[(&y, &g)], &[&x], REJECT).await?.remove(0);
                let retained = autograd::vjp_graph(&[(&y, &g)], &[&x], REJECT).await?.remove(0);
                assert!(!direct.requires_grad());
                for actual in [&direct, &retained] {
                    close(actual, &field(fixture, "vjp")).await?;
                }
                for graph in [false, true] {
                    let tangent = if graph {
                        autograd::jvp_graph(&[&y], &[&x], &[&v], REJECT).await?
                    } else {
                        autograd::jvp(&[&y], &[&x], &[&v], REJECT).await?
                    };
                    close(&tangent[0], &field(fixture, "jvp")).await?;
                }
                close(
                    &autograd::vjp(&[(&retained, &v)], &[&g], REJECT).await?[0],
                    &field(fixture, "jvp"),
                )
                .await?;
                let loss = y.mul(&g).await?.sum(.., false).await?;
                let h = autograd::hvp_graph(&loss, &[&x], &[&v]).await?.remove(0);
                close(&h, &field(fixture, "hvp")).await?;
                let third = autograd::grad(&h.mul(&v).await?.sum(.., false).await?, &[&x])
                    .await?
                    .remove(0);
                close(
                    &third.mul(&v).await?.sum(.., false).await?,
                    &field(fixture, "third"),
                )
                .await?;
                let quadratic = strided(&field(fixture, "quadratic"), 2, 3, device).await?;
                let zero = make(&[Decimal::ZERO; 6], &[2, 3], device).await?;
                let coefficients = [&v, &quadratic, &zero];
                let series = autograd::taylor_graph(&[&y], &[&x], &[&coefficients], REJECT).await?;
                for (k, row) in series.iter().enumerate() {
                    let expected = fixture["taylor"][k]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(value::<$n>)
                        .collect::<Vec<_>>();
                    close(&row[0], &expected).await?;
                }
                Ok(())
            }
            async fn taylor(device: &Device) -> Result<()> {
                // At a tied maximum, softmax([t,0]) is the analytic logistic function.
                let x = make(&[integer(1000); 2], &[1, 2], device).await?.with_grad()?;
                let a = make(&[Decimal::ONE], &[], device).await?.with_grad()?;
                let axis = make(&[Decimal::ONE, Decimal::ZERO], &[1, 2], device).await?;
                let v = axis.mul(&a.sqr().await?).await?;
                let b = make(&[Decimal::ZERO; 2], &[1, 2], device).await?.with_grad()?;
                let zero = b.detach();
                let coefficients = [&v, &b, &zero, &zero, &zero];
                let y = x.softmax(-1).await?;
                let half = Decimal::ONE / integer(2);
                let quarter = Decimal::ONE / integer(4);
                let expected = [
                    [half, half],
                    [quarter, -quarter],
                    [Decimal::ZERO; 2],
                    [-Decimal::ONE / integer(48), Decimal::ONE / integer(48)],
                    [Decimal::ZERO; 2],
                    [Decimal::ONE / integer(480), -Decimal::ONE / integer(480)],
                ];
                let series =
                    clumsy_tensor::no_grad(autograd::taylor_graph(&[&y], &[&x], &[&coefficients], REJECT)).await?;
                let plain = autograd::taylor(&[&y], &[&x], &[&coefficients], REJECT).await?;
                for k in 0..=5 {
                    close(&series[k][0], &expected[k]).await?;
                    close(&plain[k][0], &expected[k]).await?;
                    assert!(!plain[k][0].requires_grad());
                }
                let selected = series[2][0].mul(&axis).await?.sum(.., false).await?;
                let history = autograd::grad(&selected, &[&x, &b]).await?;
                close(
                    &history[0],
                    &[-Decimal::ONE / integer(16), Decimal::ONE / integer(16)],
                )
                .await?;
                close(&history[1], &[quarter, -quarter]).await?;
                close(
                    &autograd::grad(&series[3][0].mul(&axis).await?.sum(.., false).await?, &[&a]).await?[0],
                    &[-Decimal::ONE / integer(8)],
                )
                .await?;
                let first = autograd::grad_graph(&y.mul(&axis).await?.sum(.., false).await?, &[&x])
                    .await?
                    .remove(0);
                let short = [&axis, &zero];
                let slope = autograd::taylor(&[&first], &[&x], &[&short], REJECT).await?;
                close(&slope[0][0], &[quarter, -quarter]).await?;
                close(&slope[1][0], &[Decimal::ZERO; 2]).await?;
                close(
                    &slope[2][0],
                    &[-Decimal::ONE / integer(16), Decimal::ONE / integer(16)],
                )
                .await?;
                Ok(())
            }
            async fn check(device: Device) -> Result<()> {
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture))?;
                assert_eq!(fixture["precision"], Decimal::max_precision());
                forward(&device, &fixture).await?;
                derivatives(&device, &fixture).await?;
                taylor(&device).await
            }
            #[clumsy_compute_macros::test]
            async fn cpu() -> Result<()> {
                check(Device::Cpu).await
            }
        }
    };
}
width!(decimal128, 3, "fixtures/big_decimal_softmax_128.json");
width!(decimal512, 15, "fixtures/big_decimal_softmax_512.json");
