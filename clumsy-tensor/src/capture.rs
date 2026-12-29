//! Task-owned forward recording, independent of the backward tape.
//! Hooks record only while a session is active. Traces retain metadata, never
//! activations. Named storage and unnamed external constants are discovered lazily;
//! unnamed constants are retained separately from the trace. Inputs are explicit.
//! Execution futures retain their context across suspension and cancellation.
//! Metadata callbacks remain synchronous and cannot execute numerical work.
use crate::{
    DType,
    Result,
    Tensor,
    TensorOutputs,
};
use anyhow::{
    bail,
    ensure,
};
use clumsy_compute::ops::OperationConfig;
use serde_json::Value;
use std::{
    cell::{
        Cell,
        RefCell,
    },
    collections::{
        BTreeMap,
        HashSet,
    },
    num::NonZeroU64,
    rc::Rc,
};
pub mod shapes;
pub use shapes::ShapeRule;
#[cfg(test)]
pub(crate) mod test_observer;
#[cfg(test)]
mod tests;

#[derive(Clone, Debug)]
pub struct ValueInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub offset: usize,
}
impl ValueInfo {
    fn of(tensor: &Tensor) -> Self {
        Self {
            dtype: tensor.dtype(),
            shape: tensor.layout().dims().collect(),
            strides: tensor.layout().strides().collect(),
            offset: tensor.start_offset(),
        }
    }
}
#[derive(Clone, Debug)]
pub struct Boundary {
    pub name: String,
    pub value: usize,
}
/// A pure, registered forward operation. Config is built outside recorder borrows.
#[derive(Clone, Debug)]
pub struct Description {
    pub kind: String,
    pub version: u32,
    pub config: Value,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub scope: String,
    pub bindings: BTreeMap<String, Rc<str>>,
    /// Native shape semantics supplied by the operation owner, independent of
    /// its serialized numerical configuration. Unspecified rules stay opaque.
    pub shape: ShapeRule,
}
impl Description {
    pub fn new(kind: impl Into<String>, version: u32, config: Value, inputs: &[&str], outputs: &[&str]) -> Self {
        Self {
            kind: kind.into(),
            version,
            config,
            inputs: inputs.iter().map(|s| (*s).into()).collect(),
            outputs: outputs.iter().map(|s| (*s).into()).collect(),
            scope: String::new(),
            bindings: BTreeMap::new(),
            shape: ShapeRule::Opaque,
        }
    }
    pub fn with_shape_rule(mut self, shape: ShapeRule) -> Self {
        self.shape = shape;
        self
    }
    fn check(&self) -> Result<()> {
        ensure!(
            !self.kind.is_empty() && self.version != 0,
            "capture requires an operation key and version"
        );
        for names in [&self.inputs, &self.outputs] {
            for (i, name) in names.iter().enumerate() {
                ensure!(
                    !name.is_empty() && !names[..i].contains(name),
                    "capture port names must be unique and nonempty"
                );
            }
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub operation: Description,
    /// Optional retained construction context for binding inferred dimensions
    /// to a model workload profile. This is local metadata, not persistent identity.
    pub profile_site: Option<crate::tuning::ProfileSite>,
    pub inputs: Vec<usize>,
    /// Layout dependencies that do not supply numerical inputs or gradients.
    /// These refer to values already present in this trace.
    pub shape_inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    pub gradients: bool,
}
#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub values: Vec<ValueInfo>,
    pub inputs: Vec<Boundary>,
    pub state: Vec<Boundary>,
    pub outputs: Vec<Boundary>,
    pub nodes: Vec<Node>,
}
#[derive(Debug)]
pub struct Captured<T> {
    pub output: T,
    pub trace: Trace,
    pub unnamed_state: Vec<CapturedState>,
}
/// An untracked external value discovered while recording. The generated name
/// belongs to this capture; the original Tensor is not named or copied.
/// This handle shares its source storage and is not an immutable snapshot.
#[derive(Clone, Debug)]
pub struct CapturedState {
    pub name: String,
    pub tensor: Tensor,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Mode {
    Off,
    Recording,
    Describing,
    Opaque,
}
#[derive(Default)]
struct Session {
    trace: Trace,
    scopes: Vec<String>,
    failure: Option<String>,
    provenance: BTreeMap<NonZeroU64, usize>,
    // An adapted model can reserve names without making unused weights graph inputs.
    reserved_state: BTreeMap<Rc<str>, NonZeroU64>,
    unnamed_state: Vec<(usize, Tensor)>,
}
impl Session {
    fn value(&self, tensor: &Tensor) -> Option<usize> {
        tensor
            .capture_identity()
            .and_then(|identity| self.provenance.get(&identity).copied())
    }
    fn identity(tensor: &Tensor) -> Result<NonZeroU64> {
        let identity = match tensor.capture_identity() {
            Some(identity) => identity,
            None => {
                let identity = NEXT_ID.with(|next| {
                    let identity = next
                        .get()
                        .ok_or_else(|| anyhow::anyhow!("capture Tensor identities exhausted"))?;
                    next.set(identity.checked_add(1));
                    Ok::<_, anyhow::Error>(identity)
                })?;
                tensor.set_capture_identity(identity);
                identity
            }
        };
        Ok(identity)
    }
    fn registered(&self, name: &str, tensor: &Tensor, input: bool) -> Result<bool> {
        let boundaries = if input { &self.trace.inputs } else { &self.trace.state };
        let value = self.value(tensor);
        if let Some(old) = boundaries.iter().find(|old| old.name == name) {
            ensure!(
                value == Some(old.value),
                "capture name {name} was registered with another Tensor"
            );
            return Ok(true);
        }
        ensure!(
            value.is_none(),
            "Tensor already has capture provenance; alias its existing boundary instead"
        );
        Ok(false)
    }
    fn publish(&mut self, tensor: &Tensor, value: usize, state: Option<&str>) -> Result<()> {
        let identity = Self::identity(tensor)?;
        if let Some(name) = state
            && let Some(expected) = self.reserved_state.remove(name)
        {
            ensure!(
                expected == identity,
                "capture name {name} was reserved for another Tensor"
            );
        }
        // The reserved handle itself cannot be published as an input, a different
        // state name or an operation output instead of its frozen boundary.
        if let Some(name) = tensor.capture_state_name() {
            ensure!(
                self.reserved_state.get(name) != Some(&identity),
                "reserved state {name} cannot be rebound"
            );
        }
        self.provenance.insert(identity, value);
        Ok(())
    }
}
// A nested future shares the recorder, origin and failure flag, but its mode
// belongs to its own polls (including cancellation), not to sibling futures.
#[derive(Clone)]
struct CaptureContext {
    origin: Rc<()>,
    mode: Cell<Mode>,
    failed: Rc<Cell<bool>>,
    session: Rc<RefCell<Session>>,
}
impl CaptureContext {
    fn new() -> Self {
        Self {
            origin: Rc::new(()),
            mode: Cell::new(Mode::Recording),
            failed: Rc::default(),
            session: Rc::default(),
        }
    }
}
clumsy_runtime::task_local! { static CONTEXT: CaptureContext; }
// Identities belong to header lifetimes, not sessions. Local Tensor handles may
// be shared by interleaved contexts, and pooled header addresses may be reused.
thread_local! {
    static NEXT_ID: Cell<Option<NonZeroU64>> = const { Cell::new(Some(NonZeroU64::MIN)) };
}
fn mode() -> Mode {
    CONTEXT.try_with(|context| context.mode.get()).unwrap_or(Mode::Off)
}
// The token identifies construction within this capture without owning its trace.
// Reading it never borrows the recorder, including during metadata callbacks.
pub(crate) fn origin() -> Option<Rc<()>> {
    CONTEXT.try_with(|context| context.origin.clone())
}
pub fn is_active() -> bool {
    mode() == Mode::Recording
}
/// Whether a caller already declared a boundary or began recording. Typed NN
/// adapters use this only inside an active session to distinguish explicit roots.
#[doc(hidden)]
pub fn has_boundary() -> Result<bool> {
    session(|session| {
        Ok(!session.trace.inputs.is_empty()
            || !session.trace.state.is_empty()
            || !session.trace.nodes.is_empty()
            || !session.trace.outputs.is_empty())
    })
}
pub(crate) struct Attempt(bool);
impl Attempt {
    pub(crate) fn new() -> Self {
        Self(matches!(mode(), Mode::Recording | Mode::Describing))
    }
    pub(crate) fn finish<T>(self, result: Result<T>) -> Result<T> {
        if self.0 { checked(result) } else { result }
    }
}
impl Drop for Attempt {
    fn drop(&mut self) {
        if self.0 && std::thread::panicking() {
            poison("Tensor operation unwound during capture");
        }
    }
}
pub(crate) fn is_recording_session() -> bool {
    mode() != Mode::Off
}
fn poison(message: &str) {
    CONTEXT.try_with(|context| {
        context.failed.set(true);
        if let Ok(mut session) = context.session.try_borrow_mut()
            && session.failure.is_none()
        {
            session.failure = Some(message.into());
        }
    });
}
fn checked<T>(result: Result<T>) -> Result<T> {
    if let Err(error) = &result {
        poison(&error.to_string());
    }
    result
}
fn session<T>(work: impl FnOnce(&mut Session) -> Result<T>) -> Result<T> {
    checked(
        CONTEXT
            .try_with(|context| {
                let mut session = context
                    .session
                    .try_borrow_mut()
                    .map_err(|_| anyhow::anyhow!("capture recorder was reentered"))?;
                work(&mut session)
            })
            .unwrap_or_else(|| Err(anyhow::anyhow!("no active capture session"))),
    )
}
struct ModeGuard(Mode);
impl ModeGuard {
    fn enter(mode: Mode) -> Self {
        Self(CONTEXT.with(|context| context.mode.replace(mode)))
    }
}
impl Drop for ModeGuard {
    fn drop(&mut self) {
        CONTEXT.with(|context| context.mode.set(self.0));
        if std::thread::panicking() {
            poison("capture callback unwound");
        }
    }
}
/// Execute once, returning the ordinary result and its forward recipe. Register
/// inputs and tracked state inside the future; output() optionally names the ports.
/// Unnamed, untracked values constructed outside this capture become retained
/// constants named `unnamed.0`, `unnamed.1`, and so on, skipping explicit state names.
/// Values created inside the capture still require a recorded producer or boundary.
/// Independent nested captures are errors. Use scope() for nested model calls.
///
/// ```compile_fail
/// // Capture executes a future, not a synchronous closure.
/// let _ = clumsy_tensor::capture::with_capture(|| Ok(async {}));
/// ```
pub async fn with_capture<T: TensorOutputs>(
    work: impl core::future::Future<Output = Result<T>>,
) -> Result<Captured<T>> {
    if is_recording_session() {
        poison("independent nested captures are not supported; use scope");
        bail!("capture is already active");
    }
    CONTEXT
        .scope(CaptureContext::new(), async { finish_capture(work.await?) })
        .await
}
fn finish_capture<T: TensorOutputs>(output: T) -> Result<Captured<T>> {
    let mut ids = Vec::new();
    let mut error = None;
    output.visit(&mut |value| match value_id(value) {
        Ok(id) => ids.push(id),
        Err(err) => error = Some(err),
    });
    if let Some(error) = error {
        return Err(error);
    }
    let (trace, unnamed_state) = session(|session| {
        ensure!(
            !CONTEXT.with(|context| context.failed.get()),
            "capture invalid: {}",
            session.failure.as_deref().unwrap_or("recording failed")
        );
        ensure!(!ids.is_empty(), "capture returned no Tensor outputs");
        if session.trace.outputs.is_empty() {
            session.trace.outputs = ids
                .iter()
                .enumerate()
                .map(|(i, &value)| Boundary {
                    name: format!("output{i}"),
                    value,
                })
                .collect();
        } else {
            ensure!(
                session.trace.outputs.iter().map(|value| value.value).eq(ids),
                "named capture outputs must match the returned Tensor order"
            );
        }
        let mut names: HashSet<_> = session.trace.state.iter().map(|state| state.name.clone()).collect();
        let mut index = 0usize;
        let unnamed_state = core::mem::take(&mut session.unnamed_state)
            .into_iter()
            .map(|(boundary, tensor)| {
                let name = loop {
                    let name = format!("unnamed.{index}");
                    index += 1;
                    if !session.reserved_state.contains_key(name.as_str()) && names.insert(name.clone()) {
                        break name;
                    }
                };
                session.trace.state[boundary].name = name.clone();
                CapturedState { name, tensor }
            })
            .collect();
        Ok((core::mem::take(&mut session.trace), unnamed_state))
    })?;
    Ok(Captured {
        output,
        trace,
        unnamed_state,
    })
}

/// Lazily build metadata only for an active capture, without borrowing its builder.
/// Tensor operations inside this callback invalidate the capture rather than recurse.
pub fn if_capture<T>(describe: impl FnOnce() -> Result<T>) -> Result<Option<T>> {
    match mode() {
        Mode::Off | Mode::Opaque => Ok(None),
        Mode::Describing => {
            poison("Tensor operation during capture description");
            bail!("capture description must not execute Tensor operations");
        }
        Mode::Recording => {
            let guard = ModeGuard::enter(Mode::Describing);
            let result = describe();
            drop(guard);
            checked(result).map(Some)
        }
    }
}

/// A naming scope on the current recorder, not another graph or independent session.
pub async fn scope<T>(name: &str, work: impl core::future::Future<Output = Result<T>>) -> Result<T> {
    if !is_active() {
        return work.await;
    }
    session(|session| {
        ensure!(!name.is_empty(), "empty capture scope");
        session.scopes.push(name.into());
        Ok(())
    })?;
    struct Scope;
    impl Drop for Scope {
        fn drop(&mut self) {
            let _ = session(|session| {
                session.scopes.pop();
                Ok(())
            });
            if std::thread::panicking() {
                poison("capture scope unwound");
            }
        }
    }
    let guard = Scope;
    let result = work.await;
    drop(guard);
    checked(result)
}
/// Label a canonical named value during construction, without retaining its store.
/// Aliases share the same label; computed results and new views do not inherit it.
/// Existing labels cannot be silently renamed.
pub fn name_state(name: impl Into<Rc<str>>, tensor: &Tensor) -> Result<()> {
    let name = name.into();
    ensure!(
        !name.is_empty() && name.as_ref() != "__metadata__",
        "invalid capture state name"
    );
    if let Some(old) = tensor.capture_state_name() {
        ensure!(
            old == name.as_ref(),
            "Tensor is already named {old:?}; use a canonical state alias, not {name:?}"
        );
        return Ok(());
    }
    reject("naming new state during forward capture; construct the model first")?;
    tensor.set_capture_state_name(name);
    Ok(())
}
/// Inspect the construction-time label without creating a recording session.
pub fn state_name(tensor: &Tensor) -> Option<&str> {
    tensor.capture_state_name()
}
fn identify(session: &mut Session, tensor: &Tensor) -> Result<usize> {
    if let Some(value) = session.value(tensor) {
        return Ok(value);
    }
    ensure!(
        !CONTEXT.with(|context| tensor
            .capture_origin()
            .is_some_and(|origin| Rc::ptr_eq(origin, &context.origin))),
        "Tensor has no producer in this capture; values constructed during forward require a recorded operation or an explicit boundary"
    );
    let name = if let Some(name) = tensor.capture_state_name() {
        ensure!(
            !session.trace.state.iter().any(|old| old.name == name),
            "different Tensor values use the same capture state name {name:?}"
        );
        name.to_owned()
    } else {
        ensure!(
            !tensor.requires_grad(),
            "unnamed tracked Tensor has no producer in this capture; construct named weights with VarBuilder or register an input or state before use"
        );
        session.unnamed_state.push((session.trace.state.len(), tensor.clone()));
        String::new()
    };
    let value = session.trace.values.len();
    session.trace.values.push(ValueInfo::of(tensor));
    session.publish(tensor, value, Some(&name))?;
    session.trace.state.push(Boundary { name, value });
    Ok(value)
}
fn value_id(tensor: &Tensor) -> Result<usize> {
    session(|session| identify(session, tensor))
}
fn register(name: &str, tensor: &Tensor, input: bool) -> Result<()> {
    if !is_active() {
        return checked(Err(anyhow::anyhow!("boundary registration requires active capture")));
    }
    session(|session| {
        ensure!(!name.is_empty(), "empty capture boundary name");
        if session.registered(name, tensor, input)? {
            return Ok(());
        }
        let value = session.trace.values.len();
        session.trace.values.push(ValueInfo::of(tensor));
        let boundary = Boundary {
            name: name.into(),
            value,
        };
        if input {
            session.trace.inputs.push(boundary);
        } else {
            session.trace.state.push(boundary);
        }
        session.publish(tensor, value, (!input).then_some(name))
    })
}
/// Reserve a canonical handle for an adapted model without recording an unused
/// boundary. The first actual use must still publish this exact handle and name.
#[doc(hidden)]
pub fn reserve_state(name: Rc<str>, tensor: &Tensor) -> Result<()> {
    session(|session| {
        ensure!(
            is_active() && tensor.capture_state_name() == Some(&name),
            "expected named state {name} during capture"
        );
        if !session.registered(&name, tensor, false)? {
            let identity = Session::identity(tensor)?;
            ensure!(
                *session.reserved_state.entry(name).or_insert(identity) == identity,
                "different Tensors reserved the same state name"
            );
        }
        Ok(())
    })
}
pub fn input(name: &str, tensor: &Tensor) -> Result<()> {
    register(name, tensor, true)
}
pub fn state(name: &str, tensor: &Tensor) -> Result<()> {
    register(name, tensor, false)
}
pub fn output(name: &str, tensor: &Tensor) -> Result<()> {
    session(|session| {
        ensure!(
            !name.is_empty() && !session.trace.outputs.iter().any(|old| old.name == name),
            "output names must be nonempty and unique"
        );
        let value = identify(session, tensor)?;
        session.trace.outputs.push(Boundary {
            name: name.into(),
            value,
        });
        Ok(())
    })
}
fn gradients() -> bool {
    crate::recording::enabled()
}
fn append(
    operation: Description,
    inputs: &[&Tensor],
    shape_inputs: &[&Tensor],
    outputs: &[&Tensor],
    gradients: bool,
) -> Result<()> {
    let profile_site = crate::tuning::current_profile_site();
    session(|session| {
        operation.check()?;
        ensure!(
            operation.inputs.len() == inputs.len() && operation.outputs.len() == outputs.len(),
            "capture operation port count mismatch"
        );
        let inputs = inputs
            .iter()
            .map(|value| identify(session, value))
            .collect::<Result<Vec<_>>>()?;
        let shape_inputs = shape_inputs
            .iter()
            .map(|value| {
                session.value(value).ok_or_else(|| {
                    anyhow::anyhow!(
                        "shape-only reference requires an existing capture producer or explicit input/state boundary"
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut ids = Vec::with_capacity(outputs.len());
        for tensor in outputs {
            ensure!(
                session.value(tensor).is_none(),
                "capture output aliases an existing value without an explicit boundary"
            );
            let value = session.trace.values.len();
            session.trace.values.push(ValueInfo::of(tensor));
            session.publish(tensor, value, None)?;
            ids.push(value);
        }
        let prefix = session.scopes.join("/");
        let index = session.trace.nodes.len();
        let name = if prefix.is_empty() {
            format!("n{index}")
        } else {
            format!("{prefix}/n{index}")
        };
        session.trace.nodes.push(Node {
            name,
            operation,
            profile_site,
            inputs,
            shape_inputs,
            outputs: ids,
            gradients,
        });
        Ok(())
    })
}
trait Describe {
    fn description(&self) -> Result<Description>;
}
impl<T: 'static> Describe for T {
    default fn description(&self) -> Result<Description> {
        bail!(
            "operation {} has no OperationConfig for capture",
            core::any::type_name::<T>()
        )
    }
}
impl<T: OperationConfig> Describe for T {
    fn description(&self) -> Result<Description> {
        Ok(Description::new(
            T::KEY,
            T::VERSION,
            serde_json::to_value(self.config())?,
            T::INPUTS,
            T::OUTPUTS,
        ))
    }
}
/// Resolve the optional custom description while payload operations are forbidden.
/// The caller retains it until publication; no config work occurs outside capture.
pub(crate) fn describe_custom<Op: clumsy_compute::ops::Operation>(
    op: &Op,
    shape: impl FnOnce() -> ShapeRule,
) -> Result<Option<Description>> {
    #[cfg(test)]
    test_observer::record(|| op.description())?;
    if_capture(|| Ok(op.description()?.with_shape_rule(shape())))
}
pub(crate) fn metadata<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    if !is_active() {
        return work();
    }
    let guard = ModeGuard::enter(Mode::Describing);
    let result = work();
    drop(guard);
    checked(result)
}
pub(crate) fn operation<Op: 'static>(
    operation: &Op,
    inputs: &[&Tensor],
    output: &Tensor,
    shape: impl FnOnce() -> ShapeRule,
) -> Result<()> {
    #[cfg(test)]
    test_observer::record(|| operation.description())?;
    if let Some(description) = if_capture(|| Ok(operation.description()?.with_shape_rule(shape())))? {
        append(description, inputs, &[], &[output], gradients())?;
    }
    Ok(())
}
pub(crate) fn binary(
    kind: &'static str,
    lhs: &Tensor,
    rhs: &Tensor,
    output: &Tensor,
    shape: impl FnOnce() -> ShapeRule,
) -> Result<()> {
    if let Some(description) = if_capture(|| {
        Ok(Description::new(kind, 1, serde_json::json!({}), &["lhs", "rhs"], &["output"]).with_shape_rule(shape()))
    })? {
        append(description, &[lhs, rhs], &[], &[output], gradients())?;
    }
    Ok(())
}
pub(crate) fn view(
    kind: &'static str,
    config: impl FnOnce() -> Value,
    input: &Tensor,
    output: &Tensor,
    shape: impl FnOnce() -> ShapeRule,
) -> Result<()> {
    view_with_shape_inputs(kind, config, input, &[], output, shape)
}
pub(crate) fn view_with_shape_inputs(
    kind: &'static str,
    config: impl FnOnce() -> Value,
    input: &Tensor,
    shape_inputs: &[&Tensor],
    output: &Tensor,
    shape: impl FnOnce() -> ShapeRule,
) -> Result<()> {
    if let Some(description) =
        if_capture(|| Ok(Description::new(kind, 1, config(), &["input"], &["output"]).with_shape_rule(shape())))?
    {
        append(description, &[input], shape_inputs, &[output], gradients())?;
    }
    Ok(())
}

/// Record one explicitly described pure native node, suppressing its inner events.
/// The callback still runs once. A module may read values internally because its
/// registered implementation, not one observed branch, will execute on replay.
/// Persistent mutation is not supported, even inside an opaque node.
pub async fn opaque<T: TensorOutputs>(
    describe: impl FnOnce() -> Result<Description>,
    inputs: &[Tensor],
    work: impl core::future::Future<Output = Result<T>>,
) -> Result<T> {
    let Some(description) = if_capture(describe)? else {
        return work.await;
    };
    opaque_prepared(description, inputs, work).await
}
pub(crate) async fn opaque_prepared<T: TensorOutputs>(
    description: Description,
    inputs: &[Tensor],
    work: impl core::future::Future<Output = Result<T>>,
) -> Result<T> {
    session(|session| {
        ensure!(
            !CONTEXT.with(|context| context.failed.get()),
            "capture invalid: {}",
            session.failure.as_deref().unwrap_or("recording failed")
        );
        Ok(())
    })?;
    checked(description.check())?;
    checked(ensure_ports(&description, inputs.len()))?;
    for input in inputs {
        value_id(input)?;
    }
    let grad = gradients();
    let mut result = CONTEXT
        .scope(CONTEXT.with(Clone::clone), async {
            let _guard = ModeGuard::enter(Mode::Opaque);
            checked(work.await)
        })
        .await?;
    let mut seen = HashSet::new();
    result.visit_mut(&mut |value| {
        if value.capture_identity().is_some()
            || value.capture_state_name().is_some()
            || !seen.insert(value.capture_header_address())
        {
            *value = value.capture_fresh_alias();
        }
    });
    let input_refs: Vec<_> = inputs.iter().collect();
    let mut output_refs = Vec::new();
    // TensorOutputs' visitor does not let borrowed references escape. Clones here
    // retain output headers only for this append, never in the completed trace.
    result.visit(&mut |value| output_refs.push(value.clone()));
    append(
        description,
        &input_refs,
        &[],
        &output_refs.iter().collect::<Vec<_>>(),
        grad,
    )?;
    Ok(result)
}
fn ensure_ports(description: &Description, inputs: usize) -> Result<()> {
    ensure!(
        description.inputs.len() == inputs,
        "capture operation input count mismatch"
    );
    Ok(())
}
/// Undescribed raw numerical work is permitted only inside a described boundary.
pub(crate) fn native_kernel() -> Result<()> {
    if mode() != Mode::Opaque {
        reject("raw kernel execution outside a described operation")?;
    }
    Ok(())
}
/// Unsupported effects make finalization fail even when the immediate error is caught.
pub fn reject(action: &'static str) -> Result<()> {
    if is_recording_session() {
        poison(action);
        bail!("capture does not support {action}");
    }
    Ok(())
}
pub(crate) fn host_read() -> Result<()> {
    if mode() != Mode::Opaque {
        reject("host Tensor value extraction")?;
    }
    Ok(())
}
pub fn evaluation(train: bool) -> Result<()> {
    if train {
        reject("training-mode native module execution (capture evaluation forward)")?;
    }
    Ok(())
}
