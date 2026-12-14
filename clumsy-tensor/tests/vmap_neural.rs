#[path = "../examples/common/vmap_neural.rs"]
mod workload;
use clumsy_compute::DecimalElementary;
use clumsy_tensor::{
    Device,
    Result,
};
use std::collections::BTreeMap;
use workload::{
    BATCH,
    Decimal,
    integer,
};

// Independent scalar matrix/chain/Taylor formulas; no Tensor or AD oracle.
// Scalar decimal primitives have their separate directed-MPFR qualification.
fn expected() -> BTreeMap<&'static str, Vec<Decimal>> {
    let mut values = BTreeMap::new();
    for (name, len) in [
        ("predictions", 12),
        ("losses", 3),
        ("x_gradient", 12),
        ("w_gradient", 4),
        ("b_gradient", 2),
        ("v_gradient", 4),
        ("c_gradient", 2),
        ("x_hvp", 12),
        ("seed_gradient", 12),
        ("coefficient_gradient", 12),
        ("taylor_y_1", 12),
        ("taylor_y_2", 12),
        ("taylor_y_3", 12),
        ("taylor_loss_1", 3),
        ("taylor_loss_2", 3),
        ("taylor_loss_3", 3),
    ] {
        values.insert(name, vec![Decimal::ZERO; len]);
    }
    let x = workload::input();
    let (w, b, v, c) = workload::parameters();
    let directions = workload::directions();
    let q = workload::seed();
    let probe = workload::probe();
    for batch in 0..BATCH {
        for row in 0..2 {
            let xi = |k| row * BATCH * 2 + batch * 2 + k;
            let yi = |k| (row * 2 + k) * BATCH + batch;
            let mut h = [[Decimal::ZERO; 2]; 4];
            let mut slope = [Decimal::ZERO; 2];
            for j in 0..2 {
                let u = b[j] + x[xi(0)] * w[j] + x[xi(1)] * w[2 + j];
                h[0][j] = u.tanh();
                slope[j] = Decimal::ONE - h[0][j] * h[0][j];
                let [u1, u2, u3] = directions.map(|d| d[xi(0)] * w[j] + d[xi(1)] * w[2 + j]);
                let z = h[0][j];
                let s = slope[j];
                h[1][j] = s * u1;
                h[2][j] = s * u2 - z * s * u1 * u1;
                h[3][j] = s * u3 - integer(2) * z * s * u1 * u2
                    + (integer(2) * z * z * s - s * s) * u1 * u1 * u1 / integer(3);
            }
            let mut y = [[Decimal::ZERO; 2]; 4];
            for k in 0..4 {
                for j in 0..2 {
                    y[k][j] = h[k][0] * v[j] + h[k][1] * v[2 + j] + if k == 0 { c[j] } else { Decimal::ZERO };
                }
            }
            for j in 0..2 {
                values.get_mut("predictions").unwrap()[yi(j)] = y[0][j];
                for (k, name) in ["taylor_y_1", "taylor_y_2", "taylor_y_3"].into_iter().enumerate() {
                    values.get_mut(name).unwrap()[yi(j)] = y[k + 1][j];
                }
                values.get_mut("losses").unwrap()[batch] = values["losses"][batch] + y[0][j] * y[0][j] / integer(2);
                values.get_mut("taylor_loss_1").unwrap()[batch] = values["taylor_loss_1"][batch] + y[0][j] * y[1][j];
                values.get_mut("taylor_loss_2").unwrap()[batch] =
                    values["taylor_loss_2"][batch] + y[0][j] * y[2][j] + y[1][j] * y[1][j] / integer(2);
                values.get_mut("taylor_loss_3").unwrap()[batch] =
                    values["taylor_loss_3"][batch] + y[0][j] * y[3][j] + y[1][j] * y[2][j];
                values.get_mut("c_gradient").unwrap()[j] = values["c_gradient"][j] + y[0][j];
                values.get_mut("seed_gradient").unwrap()[yi(j)] =
                    integer(2) * q[yi(j)] * (h[0][0] * probe[j] + h[0][1] * probe[2 + j]);
                for k in 0..2 {
                    let at = k * 2 + j;
                    values.get_mut("v_gradient").unwrap()[at] = values["v_gradient"][at] + h[0][k] * y[0][j];
                }
            }
            for j in 0..2 {
                let r = y[0][0] * v[j * 2] + y[0][1] * v[j * 2 + 1];
                let r1 = y[1][0] * v[j * 2] + y[1][1] * v[j * 2 + 1];
                let z = r * slope[j];
                let z1 = r1 * slope[j] - integer(2) * r * h[0][j] * h[1][j];
                values.get_mut("b_gradient").unwrap()[j] = values["b_gradient"][j] + z;
                for k in 0..2 {
                    let at = k * 2 + j;
                    values.get_mut("w_gradient").unwrap()[at] = values["w_gradient"][at] + x[xi(k)] * z;
                    values.get_mut("x_gradient").unwrap()[xi(k)] = values["x_gradient"][xi(k)] + z * w[at];
                    values.get_mut("x_hvp").unwrap()[xi(k)] = values["x_hvp"][xi(k)] + z1 * w[at];
                    values.get_mut("coefficient_gradient").unwrap()[xi(k)] =
                        values["coefficient_gradient"][xi(k)] + (v[j * 2] + v[j * 2 + 1]) * slope[j] * w[at];
                }
            }
        }
    }
    values
}
async fn check(device: Device) -> Result<()> {
    let wanted = expected();
    let actual = workload::run(&device).await?;
    assert_eq!(actual.callbacks, 1);
    assert_eq!(actual.values.len(), wanted.len());
    let tolerance = Decimal::from_parts(clumsy_compute::BigInteger::ONE, 136);
    let mut maximum = Decimal::ZERO;
    let mut count = 0;
    for (name, expected) in wanted {
        let got = &actual.values[name];
        assert_eq!(got.len(), expected.len(), "{name}");
        for (i, (&got, want)) in got.iter().zip(expected).enumerate() {
            let error = (got - want).abs() / want.abs().max(Decimal::ONE);
            maximum = maximum.max(error);
            count += 1;
            assert!(
                error <= tolerance,
                "{name}[{i}]: {got:e} != {want:e}; scaled error={error:e}"
            );
        }
    }
    println!(
        "VMAP_NEURAL_PASS {}",
        serde_json::json!({"device":format!("{device:?}"),"values":count,
        "maximum_scaled_error":format!("{maximum:e}"),"callbacks":actual.callbacks,"values_exact":workload::exact_report(&actual)})
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu() -> Result<()> {
    check(Device::Cpu).await
}
