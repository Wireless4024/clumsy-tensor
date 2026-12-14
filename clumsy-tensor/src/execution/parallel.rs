//! CPU arithmetic forked across Rayon while the local executor stays free.
use crate::{
    PooledAllocation,
    Result,
    Tensor,
    TensorElement,
};
use anyhow::Context;
use clumsy_compute::{
    execution::with_share,
    memory::MemoryValue,
    ops::BinaryOp,
};
use clumsy_kernels::binary::{
    self,
    arguments::BoundBinaryArgs,
};
use clumsy_runtime::RayonFork;

/// Output elements from which a CPU mapping leaves the calling thread.
/// Smaller work runs inline and never pays for a submission or a wake.
/// `clumsy.cpu.parallel.min_elements` selects it at build time; a value no
/// tensor reaches keeps every mapping inline.
pub(super) const MIN_ELEMENTS: usize = clumsy_compute_macros::clumsy_config_literal!(
    "clumsy.cpu.parallel.min_elements",
    [2..=9223372036854775807],
    262144
);

/// A launch packet shared with Rayon workers: contiguous, or strided with its
/// prepared axes stored inline. Every share receives the same packet, as every
/// block of a GPU launch does; the worker's
/// [share](clumsy_compute::execution::Share) selects its part of the mapping.
struct Launch<T, U, R>(BoundBinaryArgs<T, U, R>);
// SAFETY: the packet is three addresses, a length and axes it stores itself:
// plain bits with no owner and no thread affinity, like the copy a GPU launch receives.
// Workers read and write through it only between the fork's submission and
// its barrier, which `fork`'s caller contract covers.
unsafe impl<T: MemoryValue, U: MemoryValue, R: MemoryValue> Send for Launch<T, U, R> {}
// SAFETY: as above; the shares of one launch map disjoint parts of the packet.
unsafe impl<T: MemoryValue, U: MemoryValue, R: MemoryValue> Sync for Launch<T, U, R> {}
impl<T: MemoryValue, U: MemoryValue, R: MemoryValue> Launch<T, U, R> {
    fn packet(&self) -> &BoundBinaryArgs<T, U, R> {
        &self.0
    }
}

// Method-only specialization: an operation rides Rayon only when workers may
// call a bitwise copy of it concurrently. A `Copy` value has no interior state
// of its own, so the copy computes what the original would. Operation types
// are 'static, so no erased borrowed lifetime takes part in the selection.
trait Ride<T: TensorElement, R: TensorElement>: BinaryOp<T, R>
where
    Self::Output: TensorElement,
{
    /// # Safety
    /// [`fork`]'s contract.
    unsafe fn ride(&self, launch: Launch<T, Self::Output, R>, len: usize) -> Option<RayonFork>;
}
impl<T: TensorElement, R: TensorElement, Op: BinaryOp<T, R>> Ride<T, R> for Op
where
    Op::Output: TensorElement,
{
    default unsafe fn ride(&self, _: Launch<T, Self::Output, R>, _: usize) -> Option<RayonFork> {
        None
    }
}
impl<T: TensorElement, R: TensorElement, Op> Ride<T, R> for Op
where
    Op: BinaryOp<T, R> + Copy + Send + Sync + 'static,
    Op::Output: TensorElement,
{
    unsafe fn ride(&self, launch: Launch<T, Self::Output, R>, len: usize) -> Option<RayonFork> {
        let op = *self;
        Some(clumsy_runtime::fork_rayon(
            len,
            MIN_ELEMENTS / 2,
            move |share, shares| {
                let packet = launch.packet();
                // SAFETY: the packet is contiguous or inline-strided, so its entry is
                // the flat mapping or the prepared schedule, and each divides the
                // elements by share; the fork calls every share
                // and its barrier comes before the output is read. `fork`'s caller
                // keeps the operands readable and the output writable until then,
                // and workers call a bitwise copy of a `Sync` operation. Only the
                // entry runs under the share: its traversal takes the share, so the
                // operation's own code sees the whole domain.
                op.unswitch(
                    #[inline(always)]
                    |op| unsafe { with_share(share, shares, || binary::map_selected(op, packet)) },
                );
            },
        ))
    }
}

/// One forked mapping together with the owners of every address its workers
/// use. The fork is declared first: its barrier runs before an owner is
/// released, whether this value completes, is dropped or unwinds, and a leaked
/// value keeps the owners alive.
pub(super) struct Forked {
    fork: RayonFork,
    output: PooledAllocation,
    _operands: [Tensor; 2],
}
impl Forked {
    /// The initialized output once every share has been mapped.
    pub(super) async fn join(mut self) -> Result<PooledAllocation> {
        (&mut self.fork).await.context("CPU arithmetic on Rayon")?;
        Ok(self.output)
    }
}

/// Map a contiguous or prepared inline-strided packet of at least
/// [`MIN_ELEMENTS`] outputs on Rayon, or hand `output` back: when the
/// operation cannot be shared with workers, and for every other packet form.
/// Those include the packets that borrow their axes from the caller's
/// preparation, which a submitted fork could outlive.
///
/// # Safety
/// `args` is a packet whose two inputs lie in the storages of `operands` and
/// stay unwritten while the returned value exists, and whose output is
/// `output`, fresh, disjoint from the inputs and holding `args.len` values.
/// `binary::map`'s arithmetic and alignment contract applies.
pub(super) unsafe fn fork<T: TensorElement, R: TensorElement, Op: BinaryOp<T, R> + 'static>(
    op: &Op,
    args: &BoundBinaryArgs<T, Op::Output, R>,
    output: PooledAllocation,
    operands: [&Tensor; 2],
) -> core::result::Result<Forked, PooledAllocation>
where
    Op::Output: TensorElement,
{
    if !(args.is_contiguous() || args.is_inline_strided()) {
        return Err(output);
    }
    // Clone the handles first: a submitted fork must never outlive an owner.
    let operands = operands.map(Tensor::clone);
    // SAFETY: forwarded; `Forked` holds the owners behind the fork.
    match unsafe { Ride::ride(op, Launch(*args), args.len as usize) } {
        Some(fork) => Ok(Forked {
            fork,
            output,
            _operands: operands,
        }),
        None => Err(output),
    }
}
