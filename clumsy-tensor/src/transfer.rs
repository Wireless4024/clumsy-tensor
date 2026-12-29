//! Explicit input preparation and a default-off, per-thread permission switch.
//! This layer reuses Tensor::to_device; it owns no cache, device or allocator.
use crate::{
    Device,
    DeviceRef,
    Result,
    Tensor,
    TensorError,
};
use anyhow::Context;
use futures_util::FutureExt;
use std::{
    borrow::Cow,
    cell::Cell,
    marker::PhantomData,
};

thread_local! {
    // Tensors are thread-local, so the permission to move them implicitly is too.
    // Threads never observe each other's setting; no atomic or lock is involved.
    static AUTO_TRANSFER: Cell<bool> = const { Cell::new(false) };
}

/// Permit implicit mixed-owner inputs in supported pure families and TensorMut
/// writes on the calling thread, and the CPU to compute what a dynamic device
/// declines in the operations the runtime guide's transfers page lists. Other
/// threads keep their own setting; a new thread starts disabled. Changing this
/// does not cancel already-prepared work.
/// Use [`auto_transfer_scope`] when the change should end with a scope.
pub fn set_auto_transfer(enabled: bool) {
    AUTO_TRANSFER.with(|flag| flag.set(enabled));
}
/// Read the calling thread's permission. Explicit transfers do not consult it.
pub fn auto_transfer_enabled() -> bool {
    AUTO_TRANSFER.with(Cell::get)
}
/// Arm the calling thread's permission when `CLUMSY_AUTO_TRANSFER` is exactly
/// `1`, as [`set_auto_transfer`] with `true` does. An unset variable or `0`
/// leaves the thread's setting as it is, and any other value is an error.
///
/// This is an explicit startup helper, which [`Device::from_env`] calls. Tensor
/// operations never read the variable, so a thread that calls neither keeps
/// the setting it has.
pub fn auto_transfer_from_env() -> Result<()> {
    match std::env::var_os("CLUMSY_AUTO_TRANSFER") {
        None => {}
        Some(value) if value == "0" => {}
        Some(value) if value == "1" => set_auto_transfer(true),
        Some(value) => anyhow::bail!("CLUMSY_AUTO_TRANSFER is {value:?}; expected 0 or 1"),
    }
    Ok(())
}
/// Set the calling thread's permission until the guard drops, then restore the
/// previous value. Guards nest; drop them in reverse order of creation.
///
/// ```
/// use clumsy_tensor::transfer::{auto_transfer_enabled, auto_transfer_scope};
/// assert!(!auto_transfer_enabled());
/// {
///     let _permit = auto_transfer_scope(true);
///     assert!(auto_transfer_enabled());
/// }
/// assert!(!auto_transfer_enabled());
/// ```
pub fn auto_transfer_scope(enabled: bool) -> AutoTransferScope {
    let previous = auto_transfer_enabled();
    set_auto_transfer(enabled);
    AutoTransferScope {
        previous,
        thread_bound: PhantomData,
    }
}
/// Restores the calling thread's previous auto-transfer permission on drop.
/// The guard stays on the thread whose permission it changed: it is not `Send`,
/// so it cannot restore that value onto another thread.
///
/// ```compile_fail,E0277
/// let permit = clumsy_tensor::transfer::auto_transfer_scope(true);
/// std::thread::spawn(move || drop(permit));
/// ```
#[must_use = "the previous permission is restored when the guard drops"]
pub struct AutoTransferScope {
    previous: bool,
    thread_bound: PhantomData<*const ()>,
}
impl Drop for AutoTransferScope {
    fn drop(&mut self) {
        set_auto_transfer(self.previous);
    }
}

/// Prepared inputs retain their temporary storage until the consumer is submitted.
/// Compatible inputs borrow the original slice, allocating/copying nothing.
/// Native storage owners retain their existing stream-ordered release contract.
pub struct PreparedInputs<'a> {
    inputs: Cow<'a, [Tensor]>,
    bytes: u64,
}
impl AsRef<[Tensor]> for PreparedInputs<'_> {
    fn as_ref(&self) -> &[Tensor] {
        &self.inputs
    }
}
impl PreparedInputs<'_> {
    /// Requested physical backing bytes, not logical-view bytes, disk traffic,
    /// host-bridge legs, or native staging overhead. There is no replica cache.
    pub fn transferred_bytes(&self) -> u64 {
        self.bytes
    }
}
/// Explicitly prepare to a caller-selected owner, independently of auto-transfer.
/// Group execution uses this path. Existing to_device layout/offset/encoding,
/// and capture contracts are retained; differentiable transfers record their own
/// edges before any opaque custom forward. No cast or detach occurs.
/// All source/destination completion and copies use the existing staged routes.
pub async fn prepare_inputs<'a>(inputs: &'a [Tensor], device: &Device) -> Result<PreparedInputs<'a>> {
    if inputs.iter().all(|t| t.device().same_device(&device.as_ref())) {
        return Ok(PreparedInputs {
            inputs: Cow::Borrowed(inputs),
            bytes: 0,
        });
    }
    let bytes = inputs
        .iter()
        .filter(|t| !t.device().same_device(&device.as_ref()))
        .try_fold(0u64, |n, t| n.checked_add(t.storage().num_bytes() as u64))
        .context("input transfer byte overflow")?;
    let mut prepared = Vec::with_capacity(inputs.len());
    for input in inputs {
        prepared.push(prepare_input(input, device.as_ref()).await?.into_owned());
    }
    Ok(PreparedInputs {
        inputs: Cow::Owned(prepared),
        bytes,
    })
}
/// Call only after operation-specific metadata/support validation. A compatible
/// input stays borrowed; moving a value never mutates its source or the target.
///
/// Operations await this for an operand that may live on another owner, and
/// usually nothing moves. The move is erased, so an operation's future holds a
/// pointer for this arm instead of the transfer path.
pub(crate) async fn prepare_input<'a>(source: &'a Tensor, device: DeviceRef<'_>) -> Result<Cow<'a, Tensor>> {
    if source.device().same_device(&device) {
        Ok(Cow::Borrowed(source))
    } else {
        Ok(Cow::Owned(source.to_device(&device.to_owned()).boxed_local().await?))
    }
}
/// One permission snapshot for an operation known to need a cross-owner input.
/// It is permission only; the caller already selected lhs or destination owner.
pub(crate) fn check_implicit(operation: &'static str, target: &Tensor, source: &Tensor) -> Result<()> {
    check_implicit_inputs(operation, target, &[source])
}
pub(crate) fn check_implicit_inputs(operation: &'static str, target: &Tensor, inputs: &[&Tensor]) -> Result<()> {
    let Some(source) = inputs
        .iter()
        .find(|source| !target.device().same_device(&source.device()))
    else {
        return Ok(());
    };
    if !auto_transfer_enabled() {
        return Err(TensorError::BackendMismatch).with_context(||format!(
            "{operation}: distinct execution owners {:?} -> {:?}; prepare explicitly with to_device or enable transfer::set_auto_transfer(true)",source.device(),target.device()));
    }
    crate::capture::reject("implicit cross-device transfer inside captured forward")?;
    Ok(())
}

mod jobs;
mod stored;
pub use jobs::{
    TransferCapacity,
    TransferJob,
    TransferLimits,
    TransferPermit,
    TransferQueue,
    TransferResult,
    TransferStats,
};
pub use stored::{
    DenseExport,
    DenseImport,
    FileBacking,
    FileChecksum,
    StoredBytes,
    StoredTensor,
};
