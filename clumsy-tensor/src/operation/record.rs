use super::{
    BackwardContext,
    GradientSink,
    SaveSet,
    TensorOperation,
    Vjp,
    sink::Targets,
};
use crate::{
    LocalFuture,
    OutputSpec,
    Result,
    Tensor,
    TensorError,
    TensorOutputs,
    autograd::{
        TaylorSeries,
        TensorId,
    },
    spec::GradientServices,
};
use anyhow::{
    Context,
    ensure,
};
use std::rc::Rc;

/// One value identity per output position, even when numerical storage aliases.
/// No duplicated shape/owner: live output values and managed saves own those.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OutputSlot {
    pub id: TensorId,
    pub gradient: Option<&'static GradientServices>,
}
impl OutputSlot {
    pub(crate) fn new(gradient: Option<&'static GradientServices>) -> Self {
        Self {
            id: TensorId::new(),
            gradient,
        }
    }
}
// Opaque regions prepare once per request, before any derivative callback. The
// walker owns and consumes this state; producers never cache a replay across calls.
pub(crate) trait PreparedVjp {
    fn backward<'a>(
        self: Box<Self>,
        gradients: &'a [Option<Tensor>],
        targets: &'a mut dyn Targets,
    ) -> LocalFuture<'a, Result<()>>
    where
        Self: 'a;
}
pub(crate) trait PreparedJvp {
    fn tangents<'a>(self: Box<Self>, tangents: &'a [Option<&Tensor>]) -> LocalFuture<'a, Result<Vec<Option<Tensor>>>>
    where
        Self: 'a;
}
pub(crate) trait PreparedTaylor {
    fn coefficients<'a>(
        self: Box<Self>,
        coefficients: &'a [Option<&TaylorSeries>],
        order: usize,
    ) -> LocalFuture<'a, Result<Vec<Option<TaylorSeries>>>>
    where
        Self: 'a;
}
pub(crate) trait Recorded: core::fmt::Debug {
    fn key(&self) -> &'static str;
    fn inputs(&self) -> &[Tensor];
    fn slots(&self) -> &[OutputSlot];
    fn saved_values<'a>(&'a self, _: &mut dyn FnMut(&'a Tensor)) {}
    fn supports_graph(&self) -> bool;
    fn prepare_graph(&self) -> LocalFuture<'_, Result<Option<Box<dyn PreparedVjp>>>> {
        Box::pin(async { Ok(None) })
    }
    fn supports_jvp(&self, _: bool) -> bool {
        false
    }
    fn prepare_jvp(&self, _: bool) -> LocalFuture<'_, Result<Option<Box<dyn PreparedJvp>>>> {
        Box::pin(async { Ok(None) })
    }
    fn supports_taylor(&self, _: bool) -> bool {
        false
    }
    /// How a caller can obtain a Taylor rule when this configuration has none.
    fn taylor_hint(&self) -> Option<&'static str> {
        None
    }
    fn prepare_taylor(&self, _: bool) -> LocalFuture<'_, Result<Option<Box<dyn PreparedTaylor>>>> {
        Box::pin(async { Ok(None) })
    }
    fn taylor<'a>(
        &'a self,
        _: &'a Rc<dyn Recorded>,
        _: &'a Tensor,
        _: &'a [TaylorSeries],
        _: usize,
    ) -> LocalFuture<'a, Result<Vec<Option<TaylorSeries>>>> {
        Box::pin(async move { anyhow::bail!("automatic Taylor rule unavailable for {}", self.key()) })
    }
    fn tangents<'a>(
        &'a self,
        _: &'a Rc<dyn Recorded>,
        _: &'a Tensor,
        _: &'a [Option<&Tensor>],
        graph: bool,
    ) -> LocalFuture<'a, Result<Vec<Option<Tensor>>>> {
        Box::pin(async move {
            Err(TensorError::JvpNotSupported {
                operation: self.key(),
                graph,
            }
            .into())
        })
    }
    fn backward<'a>(
        &'a self,
        producer: &'a Rc<dyn Recorded>,
        representative: &'a Tensor,
        gradients: &'a [Option<Tensor>],
        targets: &'a mut dyn Targets,
        graph: bool,
    ) -> LocalFuture<'a, Result<()>>;
}

/// Compact single-output adapter to the same producer/sink used by custom ops.
/// Each owning operation supplies its numerical rule and resolved cotangent service.
pub(crate) trait SingleRule<const N: usize>: core::fmt::Debug + 'static {
    fn saved_values<'a>(&'a self, _: &mut dyn FnMut(&'a Tensor)) {}
    fn key(&self) -> &'static str;
    fn names(&self) -> &'static [&'static str];
    fn graph(&self) -> bool {
        false
    }
    fn supports_jvp(&self, _: bool) -> bool {
        false
    }
    async fn tangent(&self, _: &[Tensor; N], _: &Tensor, _: &[Option<&Tensor>; N]) -> Result<Option<Tensor>> {
        Err(TensorError::JvpNotSupported {
            operation: self.key(),
            graph: crate::autograd::recording(),
        }
        .into())
    }
    fn supports_taylor(&self, _: bool) -> bool {
        false
    }
    fn taylor_hint(&self) -> Option<&'static str> {
        None
    }
    async fn taylor(&self, _: &[TaylorSeries; N], _: &Tensor, _: usize) -> Result<TaylorSeries> {
        anyhow::bail!("automatic Taylor rule unavailable for {}", self.key())
    }
    async fn backward(
        &self,
        inputs: &[Tensor; N],
        output: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()>;
}
#[derive(Debug)]
struct Single<R, const N: usize> {
    inputs: [Tensor; N],
    slots: [OutputSlot; 1],
    rule: R,
}
impl<R: SingleRule<N>, const N: usize> Recorded for Single<R, N> {
    fn key(&self) -> &'static str {
        self.rule.key()
    }
    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
    fn slots(&self) -> &[OutputSlot] {
        &self.slots
    }
    fn saved_values<'a>(&'a self, visit: &mut dyn FnMut(&'a Tensor)) {
        self.rule.saved_values(visit);
    }
    fn supports_graph(&self) -> bool {
        self.rule.graph()
    }
    fn supports_jvp(&self, graph: bool) -> bool {
        self.rule.supports_jvp(graph)
    }
    fn supports_taylor(&self, graph: bool) -> bool {
        self.rule.supports_taylor(graph)
    }
    fn taylor_hint(&self) -> Option<&'static str> {
        self.rule.taylor_hint()
    }
    fn taylor<'a>(
        &'a self,
        _: &'a Rc<dyn Recorded>,
        output: &'a Tensor,
        inputs: &'a [TaylorSeries],
        order: usize,
    ) -> LocalFuture<'a, Result<Vec<Option<TaylorSeries>>>> {
        Box::pin(async move {
            let values = inputs
                .try_into()
                .map_err(|_| anyhow::anyhow!("Taylor input arity mismatch"))?;
            Ok(vec![Some(self.rule.taylor(values, output, order).await?)])
        })
    }
    fn tangents<'a>(
        &'a self,
        _: &'a Rc<dyn Recorded>,
        output: &'a Tensor,
        tangents: &'a [Option<&Tensor>],
        _: bool,
    ) -> LocalFuture<'a, Result<Vec<Option<Tensor>>>> {
        Box::pin(async move {
            let tangents = tangents
                .try_into()
                .map_err(|_| anyhow::anyhow!("JVP input arity mismatch"))?;
            Ok(vec![self.rule.tangent(&self.inputs, output, tangents).await?])
        })
    }
    fn backward<'a>(
        &'a self,
        _: &'a Rc<dyn Recorded>,
        output: &'a Tensor,
        gradients: &'a [Option<Tensor>],
        targets: &'a mut dyn Targets,
        _: bool,
    ) -> LocalFuture<'a, Result<()>> {
        Box::pin(async move {
            async {
                let mut finalized = [false; N];
                let mut sink = GradientSink {
                    key: self.rule.key(),
                    names: self.rule.names(),
                    targets,
                    finalized: &mut finalized,
                    failed: false,
                };
                if let Some(grad) = &gradients[0] {
                    self.rule.backward(&self.inputs, output, grad, &mut sink).await?;
                } else {
                    for (i, needed) in sink.needed::<N>()?.into_iter().enumerate() {
                        sink.contribute(
                            i,
                            if needed {
                                super::Contribution::Zero
                            } else {
                                super::Contribution::Unrequested
                            },
                        )
                        .await?;
                    }
                }
                sink.finish()
            }
            .await
            .with_context(|| self.rule.key())
        })
    }
}
pub(crate) fn record_single<R: SingleRule<N>, const N: usize>(
    output: Tensor,
    inputs: [Tensor; N],
    rule: R,
    gradient: &'static GradientServices,
) -> Result<Tensor> {
    let producer: Rc<dyn Recorded> = Rc::new(Single {
        inputs,
        slots: [OutputSlot::new(Some(gradient))],
        rule,
    });
    output.record_producer(producer, 0)
}

struct Typed<Op: TensorOperation<I, O>, const I: usize, const O: usize> {
    inputs: [Tensor; I],
    slots: [OutputSlot; O],
    saves: SaveSet,
    rule: Op::Backward,
}

// Method-only specialization admits an optional author trait without imposing it
// on every existing VJP or allocating a second derivative state on ordinary calls.
trait TangentRule<const I: usize, const O: usize> {
    fn supports_jvp(&self, graph: bool) -> bool;
    fn evaluate<'a>(
        &'a self,
        cx: &'a BackwardContext<'_>,
        tangents: &'a [Option<&Tensor>; I],
    ) -> LocalFuture<'a, Result<[Option<Tensor>; O]>>;
}
impl<T, const I: usize, const O: usize> TangentRule<I, O> for T {
    default fn supports_jvp(&self, _: bool) -> bool {
        false
    }
    default fn evaluate<'a>(
        &'a self,
        _: &'a BackwardContext<'_>,
        _: &'a [Option<&Tensor>; I],
    ) -> LocalFuture<'a, Result<[Option<Tensor>; O]>> {
        Box::pin(async { anyhow::bail!("operation has no direct JVP") })
    }
}
impl<T: super::Jvp<I, O>, const I: usize, const O: usize> TangentRule<I, O> for T {
    fn supports_jvp(&self, graph: bool) -> bool {
        !graph || super::Jvp::supports_graph(self)
    }
    fn evaluate<'a>(
        &'a self,
        cx: &'a BackwardContext<'_>,
        tangents: &'a [Option<&Tensor>; I],
    ) -> LocalFuture<'a, Result<[Option<Tensor>; O]>> {
        Box::pin(super::Jvp::tangents(self, cx, tangents))
    }
}
// Optional typed Taylor rules: existing backward authors need not implement
// them, and ordinary forward/VJP calls allocate no coefficient state.
trait TaylorRule<const I: usize, const O: usize> {
    fn supports_taylor(&self, graph: bool) -> bool;
    fn evaluate<'a>(
        &'a self,
        cx: &'a BackwardContext<'_>,
        inputs: &'a [TaylorSeries; I],
        output: &'a Tensor,
        order: usize,
    ) -> LocalFuture<'a, Result<[Option<TaylorSeries>; O]>>;
}
impl<T, const I: usize, const O: usize> TaylorRule<I, O> for T {
    default fn supports_taylor(&self, _: bool) -> bool {
        false
    }
    default fn evaluate<'a>(
        &'a self,
        _: &'a BackwardContext<'_>,
        _: &'a [TaylorSeries; I],
        _: &'a Tensor,
        _: usize,
    ) -> LocalFuture<'a, Result<[Option<TaylorSeries>; O]>> {
        Box::pin(async { anyhow::bail!("operation has no automatic Taylor coefficient rule") })
    }
}
impl<T: super::Taylor<I, O>, const I: usize, const O: usize> TaylorRule<I, O> for T {
    fn supports_taylor(&self, graph: bool) -> bool {
        super::Taylor::supports(self) && (!graph || super::Taylor::supports_graph(self))
    }
    fn evaluate<'a>(
        &'a self,
        cx: &'a BackwardContext<'_>,
        inputs: &'a [TaylorSeries; I],
        output: &'a Tensor,
        order: usize,
    ) -> LocalFuture<'a, Result<[Option<TaylorSeries>; O]>> {
        Box::pin(super::Taylor::coefficients(self, cx, inputs, output, order))
    }
}
impl<Op: TensorOperation<I, O>, const I: usize, const O: usize> core::fmt::Debug for Typed<Op, I, O> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(Op::KEY)
    }
}
impl<Op: TensorOperation<I, O>, const I: usize, const O: usize> Recorded for Typed<Op, I, O> {
    fn key(&self) -> &'static str {
        Op::KEY
    }
    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
    fn slots(&self) -> &[OutputSlot] {
        &self.slots
    }
    fn saved_values<'a>(&'a self, visit: &mut dyn FnMut(&'a Tensor)) {
        for value in self.saves.values() {
            visit(value);
        }
    }
    fn supports_graph(&self) -> bool {
        self.rule.supports_graph()
    }
    fn supports_jvp(&self, graph: bool) -> bool {
        <Op::Backward as TangentRule<I, O>>::supports_jvp(&self.rule, graph)
    }
    fn supports_taylor(&self, graph: bool) -> bool {
        O == 1 && <Op::Backward as TaylorRule<I, O>>::supports_taylor(&self.rule, graph)
    }
    fn taylor<'a>(
        &'a self,
        producer: &'a Rc<dyn Recorded>,
        output: &'a Tensor,
        inputs: &'a [TaylorSeries],
        order: usize,
    ) -> LocalFuture<'a, Result<Vec<Option<TaylorSeries>>>> {
        Box::pin(async move {
            let inputs = inputs
                .try_into()
                .map_err(|_| anyhow::anyhow!("Taylor input arity mismatch"))?;
            let context = BackwardContext {
                set: &self.saves,
                graph: crate::autograd::recording(),
                producer,
            };
            Ok(
                <Op::Backward as TaylorRule<I, O>>::evaluate(&self.rule, &context, inputs, output, order)
                    .await?
                    .into_iter()
                    .collect(),
            )
        })
    }
    fn tangents<'a>(
        &'a self,
        producer: &'a Rc<dyn Recorded>,
        _: &'a Tensor,
        tangents: &'a [Option<&Tensor>],
        graph: bool,
    ) -> LocalFuture<'a, Result<Vec<Option<Tensor>>>> {
        Box::pin(async move {
            let tangents = tangents
                .try_into()
                .map_err(|_| anyhow::anyhow!("JVP input arity mismatch"))?;
            let context = BackwardContext {
                set: &self.saves,
                graph,
                producer,
            };
            Ok(
                <Op::Backward as TangentRule<I, O>>::evaluate(&self.rule, &context, tangents)
                    .await?
                    .into_iter()
                    .collect(),
            )
        })
    }
    fn backward<'a>(
        &'a self,
        producer: &'a Rc<dyn Recorded>,
        _: &'a Tensor,
        gradients: &'a [Option<Tensor>],
        targets: &'a mut dyn Targets,
        graph: bool,
    ) -> LocalFuture<'a, Result<()>> {
        Box::pin(async move {
            async {
                ensure!(gradients.len() == O, "output cotangent arity mismatch");
                let gradients = core::array::from_fn(|i| gradients[i].as_ref());
                let context = BackwardContext {
                    set: &self.saves,
                    graph,
                    producer,
                };
                let mut finalized = [false; I];
                let mut sink = GradientSink {
                    key: Op::KEY,
                    names: Op::INPUTS,
                    targets,
                    finalized: &mut finalized,
                    failed: false,
                };
                if graph {
                    ensure!(self.rule.supports_graph(), "operation has no graph-producing VJP");
                    let values = self.rule.gradients(&context, &gradients, sink.needed::<I>()?).await?;
                    for (i, value) in values.into_iter().enumerate() {
                        sink.contribute(i, value).await?;
                    }
                } else {
                    self.rule.write_gradients(&context, &gradients, &mut sink).await?;
                }
                sink.finish()
            }
            .await
            .with_context(|| Op::KEY)
        })
    }
}

pub(super) fn attach<Op: TensorOperation<I, O>, const I: usize, const O: usize>(
    output: Op::Output,
    inputs: [Tensor; I],
    descriptions: [OutputSpec; O],
    saves: SaveSet,
    rule: Op::Backward,
) -> Result<Op::Output> {
    let slots = descriptions.map(|spec| OutputSlot::new(spec.cotangent.map(|g| g.services)));
    let producer: Rc<dyn Recorded> = Rc::new(Typed::<Op, I, O> {
        inputs,
        slots,
        saves,
        rule,
    });
    attach_outputs::<_, O>(output, producer)
}
pub(super) fn attach_outputs<T: TensorOutputs, const O: usize>(mut output: T, producer: Rc<dyn Recorded>) -> Result<T> {
    // Keep a bounded snapshot of the visited handles to validate the same stable
    // slot order before graph attachment. No physical payload is copied.
    let mut originals: [Option<Tensor>; O] = core::array::from_fn(|_| None);
    let mut at = 0;
    output.visit(&mut |value| {
        if let Some(slot) = originals.get_mut(at) {
            *slot = Some(value.clone());
        }
        at += 1;
    });
    ensure!(at == O, "output visitor changed its arity");
    let mut valid = Ok(());
    let mut at = 0;
    output.visit_mut(&mut |value| {
        if valid.is_ok() {
            valid = (|| {
                let old = originals
                    .get(at)
                    .and_then(Option::as_ref)
                    .ok_or(TensorError::ShapeMismatch)?;
                ensure!(
                    old.same_handle(value),
                    "immutable/mutable output visitation order differs"
                );
                *value = value.clone().record_producer(producer.clone(), at)?;
                Ok(())
            })();
        }
        at += 1;
    });
    valid?;
    ensure!(at == O, "mutable output visitor changed its arity");
    Ok(output)
}
