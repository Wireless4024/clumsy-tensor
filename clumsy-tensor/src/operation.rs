//! Standalone operations and typed operation authoring over the Tensor graph.
//! The [`invoke`] boundary is opaque: forward runs once without an inner tape;
//! one shared producer owns its output slots. Numerical kernels, transfers and
//! capture descriptions are not inferred from a callback. Capture uses the same
//! invocation and OperationConfig.
use crate::{
    GradientSpec,
    OutputSpec,
    Result,
    Tensor,
    TensorOutputs,
    ValueSpec,
};
use anyhow::{
    Context,
    ensure,
};
pub use clumsy_compute::ops::Operation;
use futures_util::FutureExt;
mod saves;
pub(crate) mod sink;
pub use saves::BackwardContext as DerivativeContext;
use saves::SaveSet;
pub use saves::{
    BackwardContext,
    SaveContext,
    Saved,
};
pub use sink::{
    Contribution,
    GradientSink,
    WriteMode,
};
pub mod checkpoint;
pub mod creation;
pub mod fma;
pub mod fractional;
pub mod kernel;
/// Matrix products with an explicit numerical policy and unit-lower solves.
pub mod linalg {
    pub use crate::nn::{
        gemm,
        scaled_mm,
        solve_lower_unit,
    };
}
pub mod loss;
pub mod pointwise;
/// Reductions to a right-aligned target shape, sums of squares, weighted sums that
/// carry their weight, and explicit extremum selection. For axis reductions use [`crate::Tensor::sum`],
/// [`crate::Tensor::mean`], [`crate::Tensor::min`] and [`crate::Tensor::max`].
pub mod reduction {
    pub use crate::reduce::{
        Extremum,
        extreme_index,
        extreme_index_on_owner,
        max_to_shape,
        max_with_index,
        mean_to_shape,
        min_to_shape,
        sum_squares_f64,
        sum_squares_to_shape,
        sum_to_shape,
        weighted_mean_to_shape,
        weighted_sum_to_shape,
    };
}
pub mod shape;
pub mod sorting;
pub mod special;
/// Convolution, sliding windows and image resampling on the input's device.
/// [`spatial::unfold2d`] extracts patches into independent columns; [`spatial::fold2d`] sums
/// overlapping contributions rather than averaging them.
pub mod spatial {
    pub use crate::columns::{
        fold1d,
        fold2d,
        unfold1d,
        unfold2d,
    };
    pub use crate::conv::{
        conv_transpose1d,
        conv_transpose2d,
        conv1d,
        conv2d,
    };
    pub use crate::pooling::{
        avg_pool2d,
        max_pool2d,
    };
    pub use crate::resize::{
        resize_bicubic2d_aa,
        upsample_bilinear2d,
        upsample_nearest2d,
    };
}
pub use crate::nn::{
    Projection,
    rotary_split_half,
};
pub use crate::reduce::normalization;
pub mod gradcheck;
pub(crate) mod record;

/// Input-aligned contributions. Implement gradients for a functional VJP, or
/// write_gradients for a direct first-order implementation. No Clone/Copy/Send/
/// Sync requirement on the invocation-owned state. Saved tensors use SaveContext.
pub trait Vjp<const INPUTS: usize, const OUTPUTS: usize>: 'static {
    /// Return one contribution per input. `None` is a structural zero/unused
    /// output cotangent. `needed` controls which input slots must be supplied;
    /// frozen inputs may still be required as saved numerical dependencies.
    /// Value contributions must match each input's declared shape, dtype and owner.
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        _: &[Option<&Tensor>; OUTPUTS],
        _: [bool; INPUTS],
    ) -> Result<[Contribution; INPUTS]> {
        anyhow::bail!("this operation provides direct first-order destinations only")
    }
    /// First-order execution; the default routes functional contributions into
    /// the same sink. Override to write initialized destinations directly. Never
    /// replace a supplied TensorMut or retain mutable access after the callback.
    async fn write_gradients(
        &self,
        context: &BackwardContext<'_>,
        gradients: &[Option<&Tensor>; OUTPUTS],
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let contributions = self.gradients(context, gradients, sink.needed::<INPUTS>()?).await?;
        for (input, value) in contributions.into_iter().enumerate() {
            sink.contribute(input, value).await?;
        }
        Ok(())
    }
    /// The functional method records derivatives with respect to both primals
    /// and incoming cotangents. A raw native result does not establish this.
    /// Graph-producing calls use gradients, not the direct-write override. Every
    /// operation used by a later derivative must independently support that mode.
    fn supports_graph(&self) -> bool {
        false
    }
}

/// Optional direct forward-mode rule on a TensorOperation's invocation-owned
/// Backward state. Existing VJP authors need not implement this capability.
/// Uses the same managed saves; no extra state is built when JVP is unused.
pub trait Jvp<const INPUTS: usize, const OUTPUTS: usize>: 'static {
    /// Input-aligned tangents to output-aligned tangents, preserving each output's
    /// logical shape, dtype and owner. None means structural zero, including frozen
    /// inputs and nondifferentiable outputs. Do not inspect numerical zeros to drop
    /// a supplied tangent's history. The engine skips all-None invocations.
    async fn tangents(
        &self,
        context: &DerivativeContext<'_>,
        tangents: &[Option<&Tensor>; INPUTS],
    ) -> Result<[Option<Tensor>; OUTPUTS]>;
    /// The tangent expressions retain both primal and supplied-direction history.
    /// This capability is independent of the operation's graph-producing VJP.
    fn supports_graph(&self) -> bool {
        false
    }
}

/// Optional whole-series rule for one recorded typed TensorOperation.
/// One request propagates ordinary Taylor coefficients through the existing
/// producer, without replaying its forward kernel or repeated JVP callbacks.
/// The original output value is provided as degree zero. The implementation
/// must return the complete requested prefix or explicitly reject the rule.
/// Like JVP, graph retention is a separate declared capability.
///
/// The current typed propagation adapter admits only single-output producers
/// (`OUTPUTS == 1`). Implementing this generic trait for a larger output tuple
/// does not enable multi-output Taylor propagation.
pub trait Taylor<const INPUTS: usize, const OUTPUTS: usize>: 'static {
    async fn coefficients(
        &self,
        context: &DerivativeContext<'_>,
        inputs: &[crate::autograd::TaylorSeries; INPUTS],
        output: &Tensor,
        order: usize,
    ) -> Result<[Option<crate::autograd::TaylorSeries>; OUTPUTS]>;
    fn supports(&self) -> bool {
        true
    }
    fn supports_graph(&self) -> bool {
        false
    }
}

/// Authoring does not depend on tracked inputs. Resolve validates the
/// local signature using metadata; canonical input cotangents are not negotiable
/// by this consumer. Integer masks/frozen values have no input cotangent.
pub trait TensorOperation<const INPUTS: usize, const OUTPUTS: usize>: Operation {
    /// The visitor must enumerate exactly OUTPUTS slots in a stable order.
    type Output: TensorOutputs;
    type Backward: Vjp<INPUTS, OUTPUTS>;
    /// Shape relations recorded alongside the existing operation description.
    /// This metadata callback runs only during capture; it must not execute
    /// Tensor operations or inspect payloads. The default keeps custom outputs
    /// opaque to input-axis analysis. Rules do not replace `resolve` validation.
    fn shape_rule(&self) -> crate::capture::ShapeRule {
        crate::capture::ShapeRule::Opaque
    }
    /// Metadata-only signature validation. Do not execute kernels, read payloads,
    /// reserve RNG state or change input cotangent contracts here. Describe actual
    /// output layouts/origins, not merely shapes; mark nondifferentiable slots None.
    fn resolve(
        &self,
        inputs: &[ValueSpec; INPUTS],
        cotangents: &[Option<GradientSpec>; INPUTS],
    ) -> Result<[OutputSpec; OUTPUTS]>;
    /// Execute the opaque body once with its inner recording suppressed. Finish
    /// through ForwardContext::finish so inference does not construct save state.
    async fn forward(
        self,
        inputs: &[Tensor; INPUTS],
        context: ForwardContext<'_>,
    ) -> Result<Forward<Self::Output, Self::Backward>>;
}

/// Completed numerical outputs and optional invocation-owned backward state.
/// Construct this through ForwardContext::finish, not another tape/evaluator.
pub struct Forward<O, B> {
    output: O,
    backward: Option<B>,
}
/// Invocation-scoped forward finalization, supplied by operation::invoke.
pub struct ForwardContext<'a> {
    recording: bool,
    inputs: &'a [Tensor],
    saves: &'a mut SaveSet,
}
impl ForwardContext<'_> {
    /// Whether to prepare auxiliary saves that require asynchronous device work
    /// before `finish`. Forward itself always runs inside `no_grad`.
    pub(crate) fn recording(&self) -> bool {
        self.recording
    }

    /// Saves and rule state are built only for a tracked invocation. Parameter
    /// tensors must be explicit inputs, not hidden trainable closure captures.
    pub fn finish<O: TensorOutputs, B>(
        self,
        output: O,
        save: impl FnOnce(&mut SaveContext<'_>) -> Result<B>,
    ) -> Result<Forward<O, B>> {
        let backward = if self.recording {
            Some(save(&mut SaveContext {
                inputs: self.inputs,
                outputs: &output,
                set: self.saves,
            })?)
        } else {
            None
        };
        Ok(Forward { output, backward })
    }
}

fn validate_ports<Op: Operation, const I: usize, const O: usize>() -> Result<()> {
    ensure!(
        O != 0 && Op::INPUTS.len() == I && Op::OUTPUTS.len() == O,
        "operation metadata/typed arity disagree"
    );
    ensure!(
        !Op::KEY.is_empty() && Op::VERSION != 0,
        "operation identity is incomplete"
    );
    for names in [Op::INPUTS, Op::OUTPUTS] {
        for (i, name) in names.iter().enumerate() {
            ensure!(
                !name.is_empty() && !names[..i].contains(name),
                "operation ports must have unique nonempty names"
            );
        }
    }
    Ok(())
}

/// Execute once and attach the operation's VJP to the returned Tensor slots.
/// Repeated output handles become distinct logical outputs, without copying
/// payloads. Existing saved values must not be mutated before backward. This
/// explicit opaque boundary describes capture through OperationConfig when needed.
/// Missing descriptions reject before forward; configuration is not serialized in
/// ordinary execution. Capture records one node, not the forward's inner events.
/// Prepare mixed-owner inputs explicitly before this boundary when needed; invoke
/// itself does not choose an execution owner, transfer operands or infer a VJP.
pub async fn invoke<Op: TensorOperation<I, O>, const I: usize, const O: usize>(
    op: Op,
    inputs: &[Tensor; I],
) -> Result<Op::Output> {
    let attempt = crate::capture::Attempt::new();
    let result = async {
        validate_ports::<Op, I, O>()?;
        let capture = crate::capture::describe_custom(&op, || op.shape_rule())?;
        let cotangents = core::array::from_fn(|i| {
            if crate::autograd::recording() {
                inputs[i].gradient_spec()
            } else {
                None
            }
        });
        let values = core::array::from_fn(|i| ValueSpec::of(&inputs[i]));
        let descriptions = crate::capture::metadata(|| op.resolve(&values, &cotangents))?;
        for (i, output) in descriptions.iter().enumerate() {
            if let Some(spec) = &output.cotangent {
                spec.validate_domain(&output.value)
                    .with_context(|| format!("output {}", Op::OUTPUTS[i]))?;
            }
        }
        let recording = cotangents.iter().any(Option::is_some) && descriptions.iter().any(|o| o.cotangent.is_some());
        let work = async {
            if let Some(output) = descriptions
                .iter()
                .find(|output| output.value.owner.same_device(&crate::Device::Cpu))
            {
                output.value.owner.cooperate().await;
            }
            let mut saves = SaveSet::default();
            let mut forward = crate::no_grad(op.forward(
                inputs,
                ForwardContext {
                    recording,
                    inputs,
                    saves: &mut saves,
                },
            ))
            .await?;
            let mut count = 0;
            let mut valid = Ok(());
            forward.output.visit(&mut |value| {
                if let Some(spec) = descriptions.get(count)
                    && valid.is_ok()
                {
                    valid = spec
                        .value
                        .validate(value)
                        .with_context(|| format!("output {}", Op::OUTPUTS[count]));
                }
                count += 1;
            });
            ensure!(count == O, "actual output count differs from the declaration");
            valid?;
            ensure!(
                forward.backward.is_some() == recording,
                "forward did not finalize its requested backward state"
            );
            if let Some(rule) = forward.backward {
                return record::attach::<Op, _, I, O>(forward.output, inputs.clone(), descriptions, saves, rule);
            }
            // no_grad does not detach an already-tracked alias returned by forward.
            forward.output.visit_mut(&mut |value| *value = value.detach());
            Ok(forward.output)
        };
        if let Some(description) = capture {
            // Keep capture state out of the ordinary forward future.
            return crate::capture::opaque_prepared(description, inputs, work)
                .boxed_local()
                .await;
        }
        work.await
    }
    .await
    .with_context(|| Op::KEY);
    attempt.finish(result)
}
