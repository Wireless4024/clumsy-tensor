use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::autograd::{
    self,
    ConstantOutputs,
};
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    vmap,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;

macro_rules! width {
    ($module:ident,$n:literal,$tail:literal,$bound:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$n>;
            fn integer(n: i64) -> Decimal {
                Decimal::from(BigInteger::from(n))
            }
            async fn tensor(values: &[Decimal], shape: &[usize], device: &Device) -> Result<Tensor> {
                Tensor::from_slice_on(values, shape, device).await?.with_grad()
            }
            async fn check(value: &Tensor, expected: &[Decimal], shape: &[usize], device: &Device) -> Result<()> {
                assert!(value.device().same_device(&device.as_ref()));
                assert_eq!(value.layout().dims().collect::<Vec<_>>(), shape);
                let host = value.detach().contiguous().await?.to_device(&Device::Cpu).await?;
                let actual = host.as_slice::<Decimal>()?;
                assert_eq!(actual.len(), expected.len());
                let tolerance = Decimal::from_parts(BigInteger::ONE, $bound);
                for (&got, &want) in actual.iter().zip(expected) {
                    assert!(
                        (got - want).abs() <= tolerance * want.abs().max(Decimal::ONE),
                        "{got:e} != {want:e}"
                    );
                }
                Ok(())
            }
            pub async fn run(device: &Device) -> Result<()> {
                // These tails are far below f64 precision and still inside the decimal domain.
                let d = Decimal::from_parts(BigInteger::ONE, $tail);
                let xv = [integer(1) + d, integer(2) - d];
                let x = tensor(&xv, &[2], device).await?;
                let w = tensor(&[integer(2)], &[], device).await?;
                let b = tensor(&[integer(-1)], &[], device).await?;
                let calls = std::cell::Cell::new(0);
                let [y] = vmap(
                    [&x, &w, &b],
                    [Some(0), None, None],
                    [Some(0)],
                    async |[x, w, b]| {
                        calls.set(calls.get() + 1);
                        Ok([x.mul(&w).await?.add(&b).await?.cube().await?])
                    },
                )
                .await?;
                assert_eq!(calls.get(), 1);
                check(
                    &y,
                    &[integer(1) + integer(6) * d, integer(27) - integer(54) * d],
                    &[2],
                    device,
                )
                .await?;
                let gx = [integer(6) + integer(24) * d, integer(54) - integer(72) * d];
                let gradients = autograd::grad_graph(&y.sum(.., false).await?, &[&x, &w, &b]).await?;
                check(&gradients[0], &gx, &[2], device).await?;
                check(&gradients[1], &[integer(57) - integer(84) * d], &[], device).await?;
                check(&gradients[2], &[integer(30) - integer(24) * d], &[], device).await?;
                let second = autograd::grad_graph(&gradients[0].sum(.., false).await?, &[&x]).await?;
                check(
                    &second[0],
                    &[integer(24) + integer(48) * d, integer(72) - integer(48) * d],
                    &[2],
                    device,
                )
                .await?;
                let third = autograd::grad(&second[0].sum(.., false).await?, &[&x]).await?;
                check(&third[0], &[integer(48); 2], &[2], device).await?;

                // The actual incoming seed remains a dependency of a graph-producing VJP.
                let qv = [integer(2), integer(-1)];
                let q = tensor(&qv, &[2], device).await?;
                let seed = q.sqr().await?;
                let seeded = autograd::vjp_graph(&[(&y, &seed)], &[&w], REJECT).await?;
                let later = autograd::grad(&seeded[0], &[&q]).await?;
                let u = xv.map(|x| integer(2) * x - integer(1));
                let seed_gradient = core::array::from_fn::<_, 2, _>(|i| integer(6) * xv[i] * u[i] * u[i] * qv[i]);
                check(&later[0], &seed_gradient, &[2], device).await?;

                let av = [integer(2), integer(-1)];
                let bv = [integer(1), integer(3)];
                let cv = [integer(-2), integer(1)];
                let a = tensor(&av, &[2], device).await?;
                let bc = tensor(&bv, &[2], device).await?;
                let c = tensor(&cv, &[2], device).await?;
                let jvp = autograd::jvp_graph(&[&y], &[&x], &[&a], REJECT).await?;
                check(&jvp[0], &[gx[0] * av[0], gx[1] * av[1]], &[2], device).await?;
                check(
                    &autograd::grad(&jvp[0].sum(.., false).await?, &[&a]).await?[0],
                    &gx,
                    &[2],
                    device,
                )
                .await?;
                let hvp = autograd::hvp_graph(&y.sum(.., false).await?, &[&x], &[&a]).await?;
                let hdiag = u.map(|u| integer(24) * u);
                check(&hvp[0], &[hdiag[0] * av[0], hdiag[1] * av[1]], &[2], device).await?;
                check(
                    &autograd::grad(&hvp[0].sum(.., false).await?, &[&a]).await?[0],
                    &hdiag,
                    &[2],
                    device,
                )
                .await?;

                let coefficients = autograd::taylor_graph(&[&y], &[&x], &[&[&a, &bc, &c]], REJECT).await?;
                assert_eq!(coefficients.len(), 4);
                let t2 = core::array::from_fn::<_, 2, _>(|i| {
                    integer(6) * u[i] * u[i] * bv[i] + integer(12) * u[i] * av[i] * av[i]
                });
                let t3 = core::array::from_fn::<_, 2, _>(|i| {
                    integer(6) * u[i] * u[i] * cv[i]
                        + integer(24) * u[i] * av[i] * bv[i]
                        + integer(8) * av[i] * av[i] * av[i]
                });
                check(&coefficients[1][0], &[gx[0] * av[0], gx[1] * av[1]], &[2], device).await?;
                check(&coefficients[2][0], &t2, &[2], device).await?;
                check(&coefficients[3][0], &t3, &[2], device).await?;
                check(
                    &autograd::grad(&coefficients[3][0].sum(.., false).await?, &[&c]).await?[0],
                    &gx,
                    &[2],
                    device,
                )
                .await?;
                println!(
                    "VMAP_DECIMAL_AD_PASS device={device:?} precision={}",
                    Decimal::max_precision()
                );
                Ok(())
            }
        }
    };
}
width!(decimal128, 3, 18, 23);
width!(decimal512, 15, 100, 139);
#[clumsy_compute_macros::test]
async fn cpu() -> Result<()> {
    decimal128::run(&Device::Cpu).await?;
    decimal512::run(&Device::Cpu).await
}
