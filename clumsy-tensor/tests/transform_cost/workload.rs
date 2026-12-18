//! One analytic workload for product collections, dense Jacobians and replay counts.
use anyhow::ensure;
use clumsy_tensor::autograd::{
    self as ad,
    ConstantOutputs,
};
use clumsy_tensor::operation::checkpoint::region;
use clumsy_tensor::operation::{
    self as api,
    BackwardContext,
    Contribution,
    DerivativeContext,
    Forward,
    ForwardContext,
    Jvp,
    Operation,
    TensorOperation,
    Vjp,
};
use clumsy_tensor::{
    DType,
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
pub(super) const DIRECTIONS: [[f64; 2]; 4] = [[1., 0.], [0., 1.], [1., -1.], [0., 0.]];
const SEEDS: [[f64; 3]; 4] = [[1., 0., 0.], [0., 1., 0.], [1., -1., 1.], [0., 0., 0.]];
fn coordinate(n: usize, i: usize) -> f64 {
    if n > 1 { [1., -2., 3., -4.][i % 4] } else { 1. }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Jvp,
    Vjp,
    ReverseHvp,
    ForwardHvp,
    Jacobian,
}
impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Jvp => "jvp",
            Self::Vjp => "vjp",
            Self::ReverseHvp => "reverse_hvp",
            Self::ForwardHvp => "forward_hvp",
            Self::Jacobian => "jacobian",
        }
    }
    pub fn variant(self, index: usize) -> &'static str {
        if self == Self::Jacobian {
            if index == 0 { "forward" } else { "reverse" }
        } else if index == 0 {
            "loop"
        } else {
            "collection"
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Case {
    pub kind: Kind,
    pub n: usize,
    pub k: usize,
    pub nested: bool,
    pub graph: bool,
}
pub(super) fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for nested in [false, true] {
        for graph in [false, true] {
            for kind in [Kind::Jvp, Kind::Vjp, Kind::ReverseHvp, Kind::ForwardHvp] {
                cases.push(Case {
                    kind,
                    n: 1,
                    k: 8,
                    nested,
                    graph,
                });
            }
        }
    }
    for kind in [Kind::Jvp, Kind::Vjp, Kind::ReverseHvp, Kind::ForwardHvp] {
        cases.push(Case {
            kind,
            n: 1024,
            k: 8,
            nested: false,
            graph: false,
        });
    }
    for n in [1, 8] {
        for nested in [false, true] {
            for graph in [false, true] {
                cases.push(Case {
                    kind: Kind::Jacobian,
                    n,
                    k: 0,
                    nested,
                    graph,
                });
            }
        }
    }
    cases
}
pub(super) async fn make(dtype: DType, device: &Device, values: &[f64], shape: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&values.iter().map(|&x| x as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(values, shape, device).await,
        _ => unreachable!(),
    }
}
async fn check(value: &Tensor, dims: &[usize], expected: impl Iterator<Item = f64>) -> Result<()> {
    ensure!(
        value.layout().dims().eq(dims.iter().copied()),
        "cost oracle shape mismatch"
    );
    let host = value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?;
    let actual = host.as_slice::<f64>()?;
    let expected = expected.collect::<Vec<_>>();
    ensure!(actual.len() == expected.len(), "cost oracle element count mismatch");
    let tolerance = if value.dtype() == DType::F64 { 1e-11 } else { 2e-5 };
    for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        ensure!(
            a.is_finite() && (a - b).abs() <= tolerance * b.abs().max(1.),
            "cost oracle index {i}: {a} != {b}"
        );
    }
    Ok(())
}
#[derive(Default)]
struct Calls {
    outer: Cell<usize>,
    inner: Cell<usize>,
    jvp: Cell<usize>,
    vjp: Cell<usize>,
}
struct Pair {
    calls: Rc<Calls>,
}
impl Operation for Pair {
    const KEY: &'static str = "test.transform-cost-pair";
    const INPUTS: &'static [&'static str] = &["q"];
    const OUTPUTS: &'static [&'static str] = &["double", "triple"];
}
impl TensorOperation<1, 2> for Pair {
    type Output = [Tensor; 2];
    type Backward = Self;
    fn resolve(&self, [q]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 2]> {
        let s = OutputSpec {
            value: q.clone(),
            cotangent: g.clone(),
        };
        Ok([s.clone(), s])
    }
    async fn forward(self, [q]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Self::Output, Self>> {
        cx.finish([q.add(q).await?, q.add(q).await?.add(q).await?], |_| Ok(self))
    }
}
impl Vjp<1, 2> for Pair {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        g: &[Option<&Tensor>; 2],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        self.calls.vjp.set(self.calls.vjp.get() + 1);
        if !needed {
            return Ok([Contribution::Unrequested]);
        }
        let a = if let Some(g) = g[0] {
            Some(g.add(g).await?)
        } else {
            None
        };
        let b = if let Some(g) = g[1] {
            Some(g.add(g).await?.add(g).await?)
        } else {
            None
        };
        Ok([match (a, b) {
            (Some(a), Some(b)) => Contribution::Value(a.add(&b).await?),
            (Some(a), None) | (None, Some(a)) => Contribution::Value(a),
            _ => Contribution::Zero,
        }])
    }
}
impl Jvp<1, 2> for Pair {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn tangents(&self, _: &DerivativeContext<'_>, [t]: &[Option<&Tensor>; 1]) -> Result<[Option<Tensor>; 2]> {
        self.calls.jvp.set(self.calls.jvp.get() + 1);
        Ok(if let Some(t) = t {
            [Some(t.add(t).await?), Some(t.add(t).await?.add(t).await?)]
        } else {
            [None, None]
        })
    }
}
pub(super) struct Fixture {
    pub x: Tensor,
    pub z: Tensor,
    outputs: [Tensor; 2],
    loss: Tensor,
    calls: Rc<Calls>,
    pub n: usize,
}
impl Fixture {
    pub async fn new(dtype: DType, device: &Device, n: usize, nested: bool) -> Result<Self> {
        let x = make(dtype, device, &vec![2.; n], &[n]).await?.with_grad()?;
        let z = make(dtype, device, &vec![3.; n], &[n]).await?.with_grad()?;
        let q = x.mul(&z).await?;
        let calls = Rc::new(Calls::default());
        let outputs = if nested {
            let description = match dtype {
                DType::F32 => OutputSpec {
                    value: ValueSpec::dense::<f32>(&[n], device.clone())?,
                    cotangent: Some(GradientSpec::dense::<f32>(&[n], device.clone())?),
                },
                DType::F64 => OutputSpec {
                    value: ValueSpec::dense::<f64>(&[n], device.clone())?,
                    cotangent: Some(GradientSpec::dense::<f64>(&[n], device.clone())?),
                },
                _ => unreachable!(),
            };
            let c = calls.clone();
            region(&[q], [description.clone(), description.clone()], async move |q| {
                c.outer.set(c.outer.get() + 1);
                let c = c.clone();
                region(q, [description.clone(), description.clone()], async move |q| {
                    c.inner.set(c.inner.get() + 1);
                    api::invoke(Pair { calls: c.clone() }, q).await
                })
                .await
            })
            .await?
        } else {
            api::invoke(Pair { calls: calls.clone() }, &[q]).await?
        };
        // Sum of elementwise squares: squaring the sum would couple coordinates.
        let loss = outputs[0].add(&outputs[1]).await?.sqr().await?.sum(.., false).await?;
        Ok(Self {
            x,
            z,
            outputs,
            loss,
            calls,
            n,
        })
    }
    pub fn counts(&self) -> [usize; 4] {
        [
            self.calls.outer.get(),
            self.calls.inner.get(),
            self.calls.jvp.get(),
            self.calls.vjp.get(),
        ]
    }
    pub fn delta(&self, before: [usize; 4]) -> [usize; 4] {
        let now = self.counts();
        std::array::from_fn(|i| now[i] - before[i])
    }
    pub async fn validate(&self, case: Case, result: &[Vec<Tensor>]) -> Result<()> {
        if case.kind == Kind::Jacobian {
            ensure!(
                result.len() == 3 && result.iter().all(|r| r.len() == 2),
                "Jacobian block collection shape"
            );
            for (o, row) in result.iter().enumerate() {
                for (i, value) in row.iter().enumerate() {
                    let coefficient = [[6., 4.], [9., 6.], [6., 4.]][o][i];
                    check(
                        value,
                        &[self.n, self.n],
                        (0..self.n * self.n).map(|j| if j / self.n == j % self.n { coefficient } else { 0. }),
                    )
                    .await?;
                }
            }
        } else {
            ensure!(result.len() == case.k, "product row collection shape");
            for (index, row) in result.iter().enumerate() {
                let [u, w] = DIRECTIONS[index % 4];
                let [a, b, c] = SEEDS[index % 4];
                let t = 2. * a + 3. * b + 2. * c;
                let expected = match case.kind {
                    Kind::Jvp => vec![2. * (3. * u + 2. * w), 3. * (3. * u + 2. * w), 2. * (3. * u + 2. * w)],
                    Kind::Vjp => vec![3. * t, 2. * t],
                    _ => vec![450. * u + 600. * w, 600. * u + 200. * w],
                };
                ensure!(row.len() == expected.len(), "product tensor collection shape");
                for (value, want) in row.iter().zip(expected) {
                    check(value, &[self.n], (0..self.n).map(|i| want * coordinate(self.n, i))).await?;
                }
            }
        }
        for value in result.iter().flatten() {
            ensure!(
                value.requires_grad() == (case.graph && self.n != 0),
                "requested graph mode did not match fixture history"
            );
        }
        Ok(())
    }
    pub async fn continuation(&self, case: Case, result: &[Vec<Tensor>]) -> Result<()> {
        if !case.graph || self.n == 0 {
            return Ok(());
        }
        let mut terms = result.iter().flatten().map(|term| term.sum(.., false));
        let mut loss = terms.next().expect("nonempty result").await?;
        for term in terms {
            loss = loss.add(&term.await?).await?;
        }
        let g = ad::grad(&loss, &[&self.x, &self.z]).await?;
        let want = if case.kind == Kind::Jacobian {
            [7., 7.]
        } else {
            (0..case.k).fold([0., 0.], |mut sum, index| {
                let [u, w] = DIRECTIONS[index % 4];
                let [a, b, c] = SEEDS[index % 4];
                let t = 2. * a + 3. * b + 2. * c;
                let row = match case.kind {
                    Kind::Jvp => [7. * w, 7. * u],
                    Kind::Vjp => [t, t],
                    _ => [300. * u + 500. * w, 500. * u + 200. * w],
                };
                for i in 0..2 {
                    sum[i] += row[i];
                }
                sum
            })
        };
        for (value, want) in g.iter().zip(want) {
            check(
                value,
                &[self.n],
                (0..self.n).map(|i| {
                    want * if case.kind == Kind::Jacobian {
                        1.
                    } else {
                        coordinate(self.n, i)
                    }
                }),
            )
            .await?;
        }
        Ok(())
    }
}
pub(super) fn expected(case: Case, variant: usize) -> [usize; 4] {
    let (sweeps, jvp, vjp) = match case.kind {
        Kind::Jvp => (case.k, case.k, 0),
        Kind::Vjp => (case.k, 0, case.k),
        Kind::ReverseHvp => {
            let s = if variant == 0 { 2 * case.k } else { case.k + 1 };
            (s, 0, s)
        }
        Kind::ForwardHvp => {
            let first = if variant == 0 { case.k } else { 1 };
            (case.k + first, case.k, first)
        }
        Kind::Jacobian => {
            let s = (if variant == 0 { 2 * case.n } else { 3 * case.n }).max(1);
            (s, if variant == 0 { s } else { 0 }, if variant == 1 { s } else { 0 })
        }
    };
    [
        if case.nested { sweeps } else { 0 },
        if case.nested { 2 * sweeps } else { 0 },
        jvp,
        vjp,
    ]
}
pub(super) struct Arguments<'a> {
    pub inputs: [&'a Tensor; 2],
    pub outputs: [&'a Tensor; 3],
    pub loss: &'a Tensor,
    pub directions: Vec<&'a [&'a Tensor]>,
    pub cotangents: Vec<&'a [&'a Tensor]>,
    pub seeded: Vec<Vec<(&'a Tensor, &'a Tensor)>>,
}
pub(super) async fn with_arguments<R>(
    fixture: &Fixture,
    k: usize,
    work: impl AsyncFnOnce(&Arguments<'_>) -> Result<R>,
) -> Result<R> {
    let dtype = fixture.x.dtype();
    let device = fixture.x.device().to_owned();
    let n = fixture.n;
    let mut directions = Vec::new();
    let mut seeds = Vec::new();
    for i in 0..k {
        let mut row = Vec::new();
        for &v in &DIRECTIONS[i % 4] {
            row.push(
                make(
                    dtype,
                    &device,
                    &(0..n).map(|j| v * coordinate(n, j)).collect::<Vec<_>>(),
                    &[n],
                )
                .await?,
            );
        }
        directions.push(row);
        let mut row = Vec::new();
        for &v in &SEEDS[i % 4] {
            row.push(
                make(
                    dtype,
                    &device,
                    &(0..n).map(|j| v * coordinate(n, j)).collect::<Vec<_>>(),
                    &[n],
                )
                .await?,
            );
        }
        seeds.push(row);
    }
    let drefs = directions
        .iter()
        .map(|r| r.iter().collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let crefs = seeds.iter().map(|r| r.iter().collect::<Vec<_>>()).collect::<Vec<_>>();
    let outputs = [&fixture.outputs[0], &fixture.outputs[1], &fixture.outputs[0]];
    let seeded = crefs
        .iter()
        .map(|row| outputs.iter().copied().zip(row.iter().copied()).collect())
        .collect();
    work(&Arguments {
        inputs: [&fixture.x, &fixture.z],
        outputs,
        loss: &fixture.loss,
        directions: drefs.iter().map(Vec::as_slice).collect(),
        cotangents: crefs.iter().map(Vec::as_slice).collect(),
        seeded,
    })
    .await
}
pub(super) async fn run(args: &Arguments<'_>, case: Case, variant: usize) -> Result<Vec<Vec<Tensor>>> {
    let c = ConstantOutputs::Reject;
    let graph = case.graph;
    let inputs = &args.inputs;
    let outputs = &args.outputs;
    match case.kind {
        Kind::Jacobian => match (variant, graph) {
            (0, false) => ad::jacfwd(outputs, inputs, c).await,
            (0, true) => ad::jacfwd_graph(outputs, inputs, c).await,
            (_, false) => ad::jacrev(outputs, inputs, c).await,
            (_, true) => ad::jacrev_graph(outputs, inputs, c).await,
        },
        Kind::Jvp => {
            if variant == 1 {
                if graph {
                    ad::jvp_many_graph(outputs, inputs, &args.directions, c).await
                } else {
                    ad::jvp_many(outputs, inputs, &args.directions, c).await
                }
            } else {
                let mut result = Vec::new();
                for row in &args.directions {
                    result.push(if graph {
                        ad::jvp_graph(outputs, inputs, row, c).await?
                    } else {
                        ad::jvp(outputs, inputs, row, c).await?
                    });
                }
                Ok(result)
            }
        }
        Kind::Vjp => {
            if variant == 1 {
                if graph {
                    ad::vjp_many_graph(outputs, inputs, &args.cotangents, c).await
                } else {
                    ad::vjp_many(outputs, inputs, &args.cotangents, c).await
                }
            } else {
                let mut result = Vec::new();
                for row in &args.seeded {
                    result.push(if graph {
                        ad::vjp_graph(row, inputs, c).await?
                    } else {
                        ad::vjp(row, inputs, c).await?
                    });
                }
                Ok(result)
            }
        }
        Kind::ReverseHvp => {
            if variant == 1 {
                if graph {
                    ad::hvp_many_graph(args.loss, inputs, &args.directions).await
                } else {
                    ad::hvp_many(args.loss, inputs, &args.directions).await
                }
            } else {
                let mut result = Vec::new();
                for row in &args.directions {
                    result.push(if graph {
                        ad::hvp_graph(args.loss, inputs, row).await?
                    } else {
                        ad::hvp(args.loss, inputs, row).await?
                    });
                }
                Ok(result)
            }
        }
        Kind::ForwardHvp => {
            if variant == 1 {
                if graph {
                    ad::hvp_forward_many_graph(args.loss, inputs, &args.directions).await
                } else {
                    ad::hvp_forward_many(args.loss, inputs, &args.directions).await
                }
            } else {
                let mut results = Vec::new();
                for row in &args.directions {
                    let mut result = if graph {
                        ad::hvp_forward_many_graph(args.loss, inputs, &[*row]).await?
                    } else {
                        ad::hvp_forward_many(args.loss, inputs, &[*row]).await?
                    };
                    results.push(result.remove(0));
                }
                Ok(results)
            }
        }
    }
}
pub(super) async fn qualify(
    dtype: DType,
    device: &Device,
    anchors: bool,
    keep_going: impl Fn() -> bool,
) -> Result<(usize, bool)> {
    let mut cases = cases().into_iter().filter(|c| c.n == 1 && c.nested).collect::<Vec<_>>();
    if anchors {
        for nested in [false, true] {
            for graph in [false, true] {
                for kind in [Kind::Jvp, Kind::Vjp, Kind::ReverseHvp, Kind::ForwardHvp] {
                    cases.push(Case {
                        kind,
                        n: 1,
                        k: 1,
                        nested,
                        graph,
                    });
                }
            }
        }
        for graph in [false, true] {
            cases.push(Case {
                kind: Kind::Jacobian,
                n: 0,
                k: 0,
                nested: true,
                graph,
            });
        }
    }
    let mut requests = 0;
    for case in cases {
        if !keep_going() {
            device.synchronize().await?;
            return Ok((requests, false));
        }
        let fixture = Fixture::new(dtype, device, case.n, case.nested).await?;
        with_arguments(&fixture, case.k, async |args| {
            let variants: Vec<_> = if !anchors && case.kind != Kind::Jacobian {
                vec![1]
            } else {
                vec![0, 1]
            };
            let mut retained = Vec::new();
            for variant in variants {
                let before = fixture.counts();
                let result = clumsy_tensor::no_grad(async { run(args, case, variant).await }).await?;
                ensure!(
                    fixture.delta(before) == expected(case, variant),
                    "qualification callback count mismatch: {case:?}, {variant}"
                );
                fixture.validate(case, &result).await?;
                retained.push(result);
                requests += 1;
            }
            for result in &retained {
                fixture.validate(case, result).await?;
                fixture.continuation(case, result).await?;
            }
            Ok(())
        })
        .await?;
    }
    device.synchronize().await?;
    Ok((requests, true))
}
