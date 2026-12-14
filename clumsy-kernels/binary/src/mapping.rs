//! Argument representation adapters. Binary consumers receive typed tensor views;
//! backend adapters supply memory handles and axes, never traversal algorithms.
use clumsy_compute::{
    Contiguous,
    Layout,
    RawTensor,
    element::PreparedLayout,
    memory::{
        Memory,
        Writable,
    },
};

#[inline(always)]
fn binary_numel(count: u64) -> usize {
    clumsy_compute::device_assert!(count <= usize::MAX as u64, "binary_count");
    count as usize
}

pub use clumsy_compute::element::MappingAxes;

/// Consume typed views immediately inside the selected metadata branch.
///
/// The generic method retains concrete layouts and distinct memory handles without
/// an intermediate enum or dynamic dispatch. Inspecting descriptors is safe;
/// consumers accessing tensor values must establish RawTensor's access contracts.
pub trait BinaryTensorConsumer<T, U, R = T> {
    type Output;
    /// # Safety
    /// Views must describe compatible logical domains with valid, live layout
    /// metadata. Any element accesses performed by the consumer must satisfy
    /// RawTensor's validity, alignment, aliasing and execution contracts.
    /// Descriptor-only consumers do not require dereferenceable element pointers.
    unsafe fn call<L: Layout, A: Memory<T>, B: Memory<R>, O: Memory<U, Access: Writable>>(
        self,
        lhs: RawTensor<T, L, A>,
        rhs: RawTensor<R, L, B>,
        output: RawTensor<U, Contiguous, O>,
    ) -> Self::Output;
}

/// Binary argument access shared by native packets and descriptor-backed packets.
/// Adapters implement the transport projections; this interface owns domain
/// selection and immediate consumption of typed tensor views.
/// Execution requires the count to fit the executing processor's `usize`.
pub trait BinaryMapping<T, U, R = T>: MappingAxes<3> {
    type Lhs: Memory<T>;
    type Rhs: Memory<R>;
    type Output: Memory<U, Access: Writable>;
    fn lhs(&self) -> Self::Lhs;
    fn rhs(&self) -> Self::Rhs;
    fn output(&self) -> Self::Output;
    fn is_inline_strided(&self) -> bool;
    /// Inline fields without a conditional reference. Execution requires
    /// is_inline_strided(); selection must not turn the parameter address dynamic.
    /// Native packets reject external metadata before borrowing inline fields.
    fn prepared_axes(&self) -> (usize, &[[u32; crate::arguments::INLINE_AXIS_CAP]; 5]);
    /// Flat views for an already selected contiguous entry. Construction does not
    /// validate storage; nonempty inputs must be contiguous before unsafe mapping.
    #[inline(always)]
    fn contiguous_tensors(
        &self,
    ) -> (
        RawTensor<T, Contiguous, Self::Lhs>,
        RawTensor<R, Contiguous, Self::Rhs>,
        RawTensor<U, Contiguous, Self::Output>,
    ) {
        let layout = Contiguous::new(binary_numel(self.len()));
        (
            RawTensor::new(self.lhs(), layout),
            RawTensor::new(self.rhs(), layout),
            RawTensor::new(self.output(), layout),
        )
    }
    /// Select the packet's shared domain once and call the consumer in that branch.
    /// There is no returned metadata variant to decode again before traversal.
    /// # Safety
    /// Valid matching dimensions/count and inline rank, with matching prepared
    /// dividers when is_inline_strided(), or readable external axes on the
    /// executing processor. Selection does not access tensor values;
    /// the consumer establishes the memory access contract.
    #[inline(always)]
    unsafe fn with_tensors<C: BinaryTensorConsumer<T, U, R>>(&self, consumer: C) -> C::Output {
        if self.is_contiguous() {
            let (lhs, rhs, output) = self.contiguous_tensors();
            consumer.call(lhs, rhs, output)
        } else if self.is_indirect() {
            let [dims, lhs, rhs] = self.axes_external();
            let numel = binary_numel(self.len());
            consumer.call(
                RawTensor::new(self.lhs(), (numel, dims, lhs)),
                RawTensor::new(self.rhs(), (numel, dims, rhs)),
                RawTensor::new(self.output(), Contiguous::new(numel)),
            )
        } else if self.is_inline_strided() {
            let (rank, axes) = self.prepared_axes();
            let numel = binary_numel(self.len());
            let divisors = [&axes[3], &axes[4]];
            consumer.call(
                RawTensor::new(
                    self.lhs(),
                    PreparedLayout::new((numel, (rank, &axes[0]), (rank, &axes[1])), divisors),
                ),
                RawTensor::new(
                    self.rhs(),
                    PreparedLayout::new((numel, (rank, &axes[0]), (rank, &axes[2])), divisors),
                ),
                RawTensor::new(self.output(), Contiguous::new(numel)),
            )
        } else {
            let [dims, lhs, rhs] = self.inline_axes();
            let numel = binary_numel(self.len());
            consumer.call(
                RawTensor::new(self.lhs(), (numel, dims, lhs)),
                RawTensor::new(self.rhs(), (numel, dims, rhs)),
                RawTensor::new(self.output(), Contiguous::new(numel)),
            )
        }
    }
}
