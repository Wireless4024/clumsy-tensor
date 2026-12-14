//! Same-shape layout metadata; allocation ownership stays with the caller.
use super::{
    BackwardArgs,
    WriteMode,
};
use alloc::vec::Vec;
use clumsy_compute::{
    DynLayout,
    LayoutError,
    element::packet::Axes,
    memory::Global,
    prepared_axes::PreparedAxes,
};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PrepareError {
    #[error("{0}")]
    Layout(#[from] LayoutError),
    #[error("unary backward inputs must have the same logical shape")]
    Shape,
}
pub struct Prepared {
    len: usize,
    axes: PreparedAxes<3>,
}
impl Prepared {
    pub fn new(input: &DynLayout, output: &DynLayout, gradient: &DynLayout) -> Result<Self, PrepareError> {
        if !input.dims().eq(output.dims()) || !input.dims().eq(gradient.dims()) {
            return Err(PrepareError::Shape);
        }
        let len = input.numel();
        if len <= 1 || [input, output, gradient].iter().all(|layout| layout.is_contiguous()) {
            return Ok(Self {
                len,
                axes: PreparedAxes::Flat,
            });
        }
        let axes = PreparedAxes::wide_in(
            Vec::new(),
            (0..input.rank()).map(|axis| {
                (
                    input.dim(axis),
                    [input.stride(axis), output.stride(axis), gradient.stride(axis)],
                )
            }),
        )?;
        Ok(Self { len, axes })
    }
    pub fn metadata(&self) -> &[u64] {
        self.axes.words()
    }
    pub fn bind<T, P, G>(
        &self,
        input: *const T,
        output: *const T,
        gradient: *const G,
        destination: *mut G,
        parameter: P,
        mode: WriteMode,
    ) -> BackwardArgs<T, P, G> {
        BackwardArgs {
            input: Global::new(input),
            output: Global::new(output),
            gradient: Global::new(gradient),
            destination: Global::new_mut(destination),
            axes: if self.axes.words().is_empty() {
                Axes::flat()
            } else {
                Axes::external(Global::new(self.axes.words().as_ptr()), self.axes.words().len() / 4)
            },
            len: self.len as u64,
            parameter,
            mode,
        }
    }
}
