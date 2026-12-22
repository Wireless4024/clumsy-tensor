//! CPU arithmetic forked across Rayon while the local executor stays free.
use super::calibration::{
    self,
    SAMPLE,
};
use crate::{
    PooledAllocation,
    Result,
    Tensor,
    TensorElement,
};
use anyhow::Context;
use clumsy_compute::{
    Contiguous,
    RawTensor,
    execution::with_share,
    memory::MemoryValue,
    ops::{
        BinaryOp,
        UnaryOp,
    },
};
use clumsy_kernels::binary::{
    self,
    arguments::BoundBinaryArgs,
};
use clumsy_runtime::RayonFork;
use std::time::Duration;

/// Fixed threshold for maps that cannot be sampled, or for every map when
/// explicitly configured. An unreachable value disables forks altogether.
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
// its barrier, which `fork_binary`'s caller contract covers.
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
trait Ride<const N: usize>: Sized {
    fn ride(
        &self,
        len: usize,
        grain: usize,
        operands: [&Tensor; N],
        output: PooledAllocation,
        run: impl Fn(&Self, u32, u32) + Send + Sync + 'static,
    ) -> core::result::Result<Forked<N>, PooledAllocation>;
}
impl<const N: usize, Op: 'static> Ride<N> for Op {
    default fn ride(
        &self,
        _: usize,
        _: usize,
        _: [&Tensor; N],
        output: PooledAllocation,
        _: impl Fn(&Self, u32, u32) + Send + Sync + 'static,
    ) -> core::result::Result<Forked<N>, PooledAllocation> {
        Err(output)
    }
}
impl<const N: usize, Op: Copy + Send + Sync + 'static> Ride<N> for Op {
    fn ride(
        &self,
        len: usize,
        grain: usize,
        operands: [&Tensor; N],
        output: PooledAllocation,
        run: impl Fn(&Self, u32, u32) + Send + Sync + 'static,
    ) -> core::result::Result<Forked<N>, PooledAllocation> {
        let op = *self;
        Ok(fork(len, grain, operands, output, move |i, n| run(&op, i, n)))
    }
}

/// One forked mapping together with the owners of every address its workers
/// use. The fork is declared first: its barrier runs before an owner is
/// released, whether this value completes, is dropped or unwinds, and a leaked
/// value keeps the owners alive.
pub(super) struct Forked<const N: usize, O = PooledAllocation> {
    fork: RayonFork,
    output: O,
    _operands: [Tensor; N],
}
impl<const N: usize, O> Forked<N, O> {
    /// The initialized output once every share has been mapped.
    pub(super) async fn join(mut self) -> Result<O> {
        (&mut self.fork).await.context("CPU arithmetic on Rayon")?;
        Ok(self.output)
    }
}

pub(super) fn fork<const N: usize, O>(
    len: usize,
    grain: usize,
    operands: [&Tensor; N],
    output: O,
    run: impl Fn(u32, u32) + Send + Sync + 'static,
) -> Forked<N, O> {
    // Clone the handles first: a submitted fork must never outlive an owner.
    let operands = operands.map(Tensor::clone);
    Forked {
        fork: clumsy_runtime::fork_rayon(len, grain, run),
        output,
        _operands: operands,
    }
}

/// Map a contiguous input on Rayon, or return the allocation for inline use.
/// # Safety
/// `source` points to `input.numel()` initialized values in `input` that stay
/// unwritten until the fork ends. `destination` points to as many writable
/// output values in the fresh, disjoint `output`. Both are scalar-aligned.
pub(super) unsafe fn fork_unary<T: TensorElement, Op: UnaryOp<T> + 'static>(
    op: &Op,
    input: &Tensor,
    source: *const T,
    destination: *mut Op::Output,
    output: PooledAllocation,
    overhead: Option<Duration>,
) -> core::result::Result<Forked<1>, PooledAllocation>
where
    Op::Output: TensorElement,
{
    let len = input.numel();
    let Some(grain) = calibration::grain::<(Op, T)>(len, overhead, 0, size_of::<Op::Output>(), |out| {
        let sample = RawTensor::from_raw_parts(source, Contiguous::new(SAMPLE));
        let scratch = RawTensor::from_raw_parts_mut(out.cast::<Op::Output>(), Contiguous::new(SAMPLE));
        // SAFETY: only a flat, guarded prefix longer than SAMPLE qualifies,
        // and scratch holds SAMPLE aligned outputs, disjoint from the input.
        unsafe { sample.map(&scratch, op) };
    }) else {
        return Err(output);
    };
    let (source, destination) = (source as usize, destination as usize);
    op.ride(len, grain, [input], output, move |op, share, shares| {
        let input = RawTensor::from_raw_parts(source as *const T, Contiguous::new(len));
        let out = RawTensor::from_raw_parts_mut(destination as *mut Op::Output, Contiguous::new(len));
        // SAFETY: the guarded spans above outlive every share. Only the traversal
        // sees the share: unswitch and the arithmetic may themselves map tensors.
        op.unswitch(
            #[inline(always)]
            |op| unsafe { with_share(share, shares, || input.map_selected(&out, op)) },
        );
    })
}

/// Map a contiguous or prepared inline-strided packet on Rayon, or hand
/// `output` back for small work, unshareable ops and other packet forms.
/// Those include the packets that borrow their axes from the caller's
/// preparation, which a submitted fork could outlive.
///
/// # Safety
/// `args` is a packet whose two inputs lie in the storages of `operands` and
/// stay unwritten while the returned value exists, and whose output is
/// `output`, fresh, disjoint from the inputs and holding `args.len` values.
/// `binary::map`'s arithmetic and alignment contract applies.
pub(super) unsafe fn fork_binary<T: TensorElement, R: TensorElement, Op: BinaryOp<T, R> + 'static>(
    op: &Op,
    args: &BoundBinaryArgs<T, Op::Output, R>,
    output: PooledAllocation,
    operands: [&Tensor; 2],
    overhead: Option<Duration>,
) -> core::result::Result<Forked<2>, PooledAllocation>
where
    Op::Output: TensorElement,
{
    if !(args.is_contiguous() || args.is_inline_strided()) {
        return Err(output);
    }
    let launch = Launch(*args);
    let len = args.len as usize;
    let Some(grain) = calibration::grain::<(Op, T, R)>(len, overhead, 0, size_of::<Op::Output>(), |out| {
        let mut sample = *args;
        sample.len = SAMPLE as u64;
        sample.output = clumsy_compute::memory::Global::new_mut(out.cast());
        // SAFETY: only flat inputs of more than SAMPLE elements qualify. The
        // new packet writes only to the disposable SAMPLE-element allocation.
        op.unswitch(|op| unsafe { binary::map_selected(op, &sample) });
    }) else {
        return Err(output);
    };
    op.ride(len, grain, operands, output, move |op, share, shares| {
        let packet = launch.packet();
        // SAFETY: flat and inline-strided traversals divide the guarded spans
        // by share. As for unary, set the share only inside unswitch.
        op.unswitch(
            #[inline(always)]
            |op| unsafe { with_share(share, shares, || binary::map_selected(op, packet)) },
        );
    })
}
