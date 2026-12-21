//! Explicit logical names for contiguous, representation-valid source slices.
use super::Placement;
use crate::{
    Held,
    Result,
    SourceRange,
    StateInfo,
};
use anyhow::{
    Context,
    ensure,
};
use std::ops::Range;

pub(super) fn overlaps(a: &SourceRange, b: &SourceRange) -> bool {
    a.shard() == b.shard()
        && !a.is_empty()
        && !b.is_empty()
        && a.offset() < b.offset() + b.len() as u64
        && b.offset() < a.offset() + a.len() as u64
}
impl Placement {
    /// Declare a contiguous leading-axis region before constructing any weights.
    /// `source` describes the full physical parent; `shape` describes the selected
    /// logical value, for example one expert with its leading singleton removed.
    /// Names become ordinary canonical builder targets. Duplicate/overlapping
    /// regions require aliases instead; mixing a parent and its slices is rejected.
    ///
    /// A region is a value of its own. Of a source that is [described](crate::Held) as a
    /// whole value, each region is described as a whole value of its own shape. A source
    /// that holds a part of a larger value is rejected.
    pub fn declare_leading_region(
        &self,
        name: &str,
        source: &StateInfo,
        rows: Range<usize>,
        shape: &[usize],
    ) -> Result<()> {
        crate::store::valid_name(name)?;
        source.validate_gradient()?;
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.building()?;
        ensure!(
            runtime.source.hf_fp8_weight(&source.name).is_none(),
            "declared source regions cannot split an HF block FP8 payload and grid"
        );
        ensure!(
            !source.held.as_ref().is_some_and(Held::is_cut),
            "declared source regions cannot split a tensor that holds a part of a larger value"
        );
        ensure!(
            runtime.names.is_empty(),
            "declare source regions before constructing weights"
        );
        ensure!(
            !runtime.source.tensors().contains_key(name)
                && !runtime.regions.contains_key(name)
                && !runtime.aliases.contains_key(name),
            "region name conflicts with existing state"
        );
        let range = runtime.source.leading_range(source, rows)?;
        let layout = clumsy_tensor::DynLayout::contiguous(shape)?;
        let bytes = match source.encoding {
            Some(format) => format.bytes_for_shape(shape)?,
            None => source
                .dtype
                .storage_bytes(layout.numel())
                .context("region byte extent overflow")?,
        };
        ensure!(
            bytes == range.len(),
            "region shape does not match selected physical extent"
        );
        ensure!(
            !runtime.regions.values().any(|(_, old)| overlaps(old, &range)),
            "overlapping source regions require one canonical declaration and aliases"
        );
        let mut info = source.clone();
        info.name = name.into();
        info.shape = shape.to_vec();
        // A region is a value of its own: of a source that says it is a whole value, each
        // region says the same of itself.
        info.held = info.held.map(|_| Held::entire(shape));
        if let Some(policy) = &info.policy {
            policy.validate(shape)?;
        }
        runtime.regions.insert(info.name.clone(), (info, range));
        Ok(())
    }
}
