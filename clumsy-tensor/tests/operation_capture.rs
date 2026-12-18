use clumsy_compute::ops::{
    OperationConfig,
    UMul,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    self as api,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Operation,
    TensorOperation,
    Vjp,
};
use clumsy_tensor::{
    Device,
    GradientSpec,
    OutputSpec,
    Result,
    Tensor,
    ValueSpec,
};
use std::{
    cell::Cell,
    rc::Rc,
};

#[derive(serde::Deserialize)]
struct Config {
    factor: f64,
    invalid: bool,
}
impl serde::Serialize for Config {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        if self.invalid {
            return Err(serde::ser::Error::custom("invalid custom capture configuration"));
        }
        let mut fields = s.serialize_struct("Config", 2)?;
        fields.serialize_field("factor", &self.factor)?;
        fields.serialize_field("invalid", &self.invalid)?;
        fields.end()
    }
}
struct Pair {
    factor: f64,
    invalid: bool,
    descriptions: Rc<Cell<usize>>,
    forwards: Rc<Cell<usize>>,
    saves: Rc<Cell<usize>>,
    vjps: Rc<Cell<usize>>,
}
impl Operation for Pair {
    const KEY: &'static str = "test.capture-pair";
    const INPUTS: &'static [&'static str] = &["input"];
    const OUTPUTS: &'static [&'static str] = &["scaled", "alias"];
}
impl OperationConfig for Pair {
    type Config = Config;
    type Error = std::convert::Infallible;
    fn config(&self) -> Config {
        self.descriptions.set(self.descriptions.get() + 1);
        Config {
            factor: self.factor,
            invalid: self.invalid,
        }
    }
    fn from_config(c: Config) -> std::result::Result<Self, Self::Error> {
        Ok(Self {
            factor: c.factor,
            invalid: c.invalid,
            ..pair()
        })
    }
}
impl TensorOperation<1, 2> for Pair {
    type Output = (Tensor, Tensor);
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], g: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 2]> {
        anyhow::ensure!(x.dtype == clumsy_tensor::DType::F64, "this fixture needs F64");
        Ok([
            OutputSpec {
                value: ValueSpec::dense::<f64>(&x.layout.dims().collect::<Vec<_>>(), x.owner.clone())?,
                cotangent: g[0].clone(),
            },
            OutputSpec {
                value: x.clone(),
                cotangent: g[0].clone(),
            },
        ])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Self::Output, Self>> {
        self.forwards.set(self.forwards.get() + 1);
        let y = x.apply(UMul(self.factor)).await?;
        cx.finish((y, x.clone()), |_| {
            self.saves.set(self.saves.get() + 1);
            Ok(self)
        })
    }
}
impl Vjp<1, 2> for Pair {
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        [a, b]: &[Option<&Tensor>; 2],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        self.vjps.set(self.vjps.get() + 1);
        if !needed {
            return Ok([Contribution::Unrequested]);
        }
        let a = match a {
            Some(g) => Some(g.apply(UMul(self.factor)).await?),
            None => None,
        };
        Ok([match (a, b) {
            (Some(a), Some(b)) => Contribution::Value(a.add(b).await?),
            (Some(a), None) => Contribution::Value(a),
            (None, Some(b)) => Contribution::Value((*b).clone()),
            _ => Contribution::Zero,
        }])
    }
}
fn pair() -> Pair {
    Pair {
        factor: 3.,
        invalid: false,
        descriptions: Rc::new(Cell::new(0)),
        forwards: Rc::new(Cell::new(0)),
        saves: Rc::new(Cell::new(0)),
        vjps: Rc::new(Cell::new(0)),
    }
}
fn value() -> Result<Tensor> {
    Tensor::from_slice(&[2f64, 4.], &[2])
}

#[clumsy_compute_macros::test]
async fn one_forward_boundary_coordinates_capture_and_autograd() -> Result<()> {
    for track in [false, true] {
        let x = value()?;
        let x = if track { x.with_grad()? } else { x };
        let op = pair();
        let counters = (
            op.descriptions.clone(),
            op.forwards.clone(),
            op.saves.clone(),
            op.vjps.clone(),
        );
        let captured = clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("x", &x)?;
            api::invoke(op, std::array::from_ref(&x)).await
        })
        .await?;
        assert_eq!(counters.0.get(), 1);
        assert_eq!(counters.1.get(), 1);
        assert_eq!(captured.trace.nodes.len(), 1);
        assert_eq!(captured.trace.nodes[0].operation.kind, Pair::KEY);
        let recipe = serde_json::from_value(captured.trace.nodes[0].operation.config.clone())?;
        let replay = api::invoke(Pair::from_config(recipe).unwrap(), &[value()?]).await?;
        assert_eq!(replay.0.as_slice::<f64>()?, [6., 12.]);
        assert_eq!(captured.trace.nodes[0].operation.outputs, ["scaled", "alias"]);
        assert_ne!(captured.trace.outputs[0].value, captured.trace.outputs[1].value);
        let (scaled, alias) = captured.output;
        assert!(alias.shares_storage(&x));
        assert_eq!(scaled.as_slice::<f64>()?, [6., 12.]);
        assert_eq!(alias.as_slice::<f64>()?, [2., 4.]);
        if track {
            let gradients = backward(&scaled.add(&alias).await?, None, BackwardMode::Detached).await?;
            assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f64>()?, [4.; 2]);
            assert_eq!(counters.2.get(), 1);
            assert_eq!(counters.3.get(), 1);
        } else {
            assert_eq!(counters.2.get(), 0);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn capture_configuration_and_inputs_fail_before_forward_and_poison_the_session() -> Result<()> {
    for invalid in [false, true] {
        let mut op = pair();
        op.invalid = invalid;
        let forwards = op.forwards.clone();
        let descriptions = op.descriptions.clone();
        let result = clumsy_tensor::capture::with_capture(async {
            let x = value()?;
            if invalid {
                clumsy_tensor::capture::input("x", &x)?;
            }
            let error = api::invoke(op, std::array::from_ref(&x))
                .await
                .expect_err("invalid config or missing input producer");
            assert!(format!("{error:#}").contains(Pair::KEY));
            Ok(x.clone())
        })
        .await;
        assert!(result.is_err());
        assert_eq!(forwards.get(), 0);
        assert_eq!(descriptions.get(), 1);
    }
    let mut op = pair();
    op.invalid = true;
    let descriptions = op.descriptions.clone();
    let saves = op.saves.clone();
    let y = api::invoke(op, &[value()?]).await?;
    assert_eq!(
        descriptions.get(),
        0,
        "inactive capture must not serialize configuration"
    );
    assert_eq!(saves.get(), 0);
    assert_eq!(y.0.to_device(&Device::Cpu).await?.as_slice::<f64>()?, [6., 12.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_known_failed_capture_cannot_start_another_custom_forward() -> Result<()> {
    let x = value()?;
    let op = pair();
    let forwards = op.forwards.clone();
    let result = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("x", &x)?;
        assert!(clumsy_tensor::reject_capture("intentional earlier failure").is_err());
        assert!(api::invoke(op, std::array::from_ref(&x)).await.is_err());
        Ok(x.clone())
    })
    .await;
    assert!(result.is_err());
    assert_eq!(forwards.get(), 0, "known-invalid capture executed a new forward");
    Ok(())
}
