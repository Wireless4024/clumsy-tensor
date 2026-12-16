//! Native packed GGML recipes using the shared tuning cache and measurement loop.
//! Matrix workspace is private; projections of one immutable vector may share its Q8 pack.
use super::NativeI8Mmq;
use crate::{
    MissingImage,
    ModuleRuntime,
    ResolvedKernel,
    TuningLevel,
    autotune::{
        AutotunableImpl,
        NoApplicableCandidate,
        alignment_class,
        profile::ProfilePoint,
    },
    ggml::{
        MmqMode,
        PackedProduct,
        PackedRecipe,
        ProductArgs,
    },
    module_runtime::Scratch,
};
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::{
    BF16,
    DType,
    Scalar,
    encoding::QuantizedFormat,
    launch::{
        Gpu,
        LaunchDecision,
    },
    memory::{
        Global,
        Memory,
    },
    nn::quantized::{
        QuantizedMatmulArgs,
        ggml::{
            MMQ_WORKGROUP_SIZE,
            tiled::StreamK,
        },
    },
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    boxed::Box,
    cell::{
        Cell,
        OnceCell,
    },
    rc::Rc,
    string::String,
    vec::Vec,
};

enum Arguments {
    F32(QuantizedMatmulArgs<f32>),
    Bf16(QuantizedMatmulArgs<BF16>),
}

fn copy_args<T, U>(a: &QuantizedMatmulArgs<T>) -> QuantizedMatmulArgs<U> {
    QuantizedMatmulArgs {
        lhs: Global::new(a.lhs.as_ptr().cast()),
        rhs: Global::new(a.rhs.as_ptr()),
        output: Global::new_mut(a.output.as_ptr().cast_mut().cast()),
        len: a.len,
        m: a.m,
        n: a.n,
        k: a.k,
        lhs_strides: a.lhs_strides,
        rhs_strides: a.rhs_strides,
        axes: Global::new(a.axes.as_ptr()),
        batch_rank: a.batch_rank,
        rhs_offset: a.rhs_offset,
    }
}
impl Arguments {
    fn new<T: Scalar>(a: &QuantizedMatmulArgs<T>) -> Option<Self> {
        match T::DTYPE {
            DType::F32 => Some(Self::F32(copy_args(a))),
            DType::BF16 => Some(Self::Bf16(copy_args(a))),
            _ => None,
        }
    }
    fn copy(&self) -> Self {
        match self {
            Self::F32(a) => Self::F32(copy_args(a)),
            Self::Bf16(a) => Self::Bf16(copy_args(a)),
        }
    }
}
macro_rules! with_args {
    ($args:expr, |$a:ident| $body:expr) => {
        match $args {
            Arguments::F32($a) => $body,
            Arguments::Bf16($a) => $body,
        }
    };
}

/// Exact reusable signature. Pointer values are reduced to alignment classes;
/// logical origins and the complete broadcast mapping remain part of the key.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct PackedKey {
    pub format: String,
    pub reconstruction: DType,
    pub dtype: DType,
    pub len: u64,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub lhs_strides: [u64; 2],
    pub rhs_strides: [u64; 2],
    pub batch_rank: u64,
    pub rhs_offset: u64,
    pub axes: Box<[u64]>,
    pub alignment: [u8; 3],
}

/// An operation-defined varying dimension. Activation rows describe `[M, K]`
/// multiplied by one packed weight matrix, not a leading batch dimension.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum PackedAxis {
    ActivationRows,
}

/// Fixed identity for a nonbatched packed activation-row profile. The compatible
/// module's typed cache supplies device and executable identity. Current buffer
/// addresses are reduced to the same alignment classes as the exact key.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct PackedFixed {
    pub format: String,
    pub reconstruction: DType,
    pub dtype: DType,
    pub n: u64,
    pub k: u64,
    pub lhs_strides: [u64; 2],
    pub rhs_strides: [u64; 2],
    pub rhs_offset: u64,
    pub alignment: [u8; 3],
}

impl PackedKey {
    /// Project one validated matrix shape onto its declared varying axis. The
    /// output length can be omitted only when it is exactly derived from M and
    /// N. Batched layouts remain distinct; `[B, 1, K]` is never flattened here.
    /// A matching profile still requires recipe preparation for the current
    /// invocation's resource limits, packing, stages and scratch.
    pub fn profile_point(&self, axis: PackedAxis) -> Option<ProfilePoint<PackedFixed, PackedAxis>> {
        // Destructure every exact-key field so a new semantic field requires an
        // explicit decision about this projection as well.
        let Self {
            format,
            reconstruction,
            dtype,
            len,
            m,
            n,
            k,
            lhs_strides,
            rhs_strides,
            batch_rank,
            rhs_offset,
            axes,
            alignment,
        } = self;
        match axis {
            PackedAxis::ActivationRows => {
                if *batch_rank != 0
                    || !axes.is_empty()
                    || *m == 0
                    || *n == 0
                    || *k == 0
                    || m.checked_mul(*n) != Some(*len)
                {
                    return None;
                }
                Some(ProfilePoint {
                    fixed: PackedFixed {
                        format: format.clone(),
                        reconstruction: *reconstruction,
                        dtype: *dtype,
                        n: *n,
                        k: *k,
                        lhs_strides: *lhs_strides,
                        rhs_strides: *rhs_strides,
                        rhs_offset: *rhs_offset,
                        alignment: *alignment,
                    },
                    axis,
                    extent: *m,
                })
            }
        }
    }
}

/// Current F32/BF16 bindings plus a host copy of validated batch metadata.
/// Construction snapshots the selected module's GPU facts and ordinary recipe
/// for enumeration. Preparation still validates the current image and resources.
/// Keep operand guards through enqueue, owners through completion, and use a
/// compatible execution owner for this invocation; none of this state is cached.
pub struct PackedInvocation {
    args: Arguments,
    format: QuantizedFormat,
    reconstruction: DType,
    axes: Box<[u64]>,
    gpu: Gpu,
    native_mmq: bool,
    heuristic: Option<PackedRecipe>,
    vector: Option<Rc<VectorPack>>,
}

type Entries = [Option<ResolvedKernel<ProductArgs>>; 3];

struct Preferred {
    product: PackedProduct,
    entries: Entries,
}

/// A single activation's pack, not a lookup by device address. The caller
/// keeps the input immutable and uses one stream and capture scope. A group
/// starts empty or owns a pack produced alongside its normalized row.
#[derive(Default)]
pub struct VectorPack {
    scratch: OnceCell<Scratch>,
    ready: Cell<bool>,
}

impl VectorPack {
    /// Produce the dense row and its vector pack together, if supported.
    /// # Safety
    /// Use the reduction module on the activation's stream. The input,
    /// weight and dense output meet `clumsy_rmsnorm_bf16_q8_1`'s contract.
    /// Share the result only with projections of this exact dense output.
    pub unsafe fn from_rms(
        runtime: &mut ModuleRuntime<'_>,
        mut args: crate::reduce::rms_vector::RmsVectorArgs,
    ) -> Result<Option<Self>> {
        use crate::reduce::rms_vector::clumsy_rmsnorm_bf16_q8_1;
        use clumsy_compute::nn::quantized::ggml::OperandLayout;
        let crate::Probe::Eligible((entry, LaunchDecision::Run(_))) =
            runtime.probe(&clumsy_rmsnorm_bf16_q8_1::TYPED, &args, &())?
        else {
            return Ok(None);
        };
        let bytes = OperandLayout::Vector
            .bytes(1, args.cols as usize, 1)
            .ok_or_else(|| anyhow::anyhow!("packed RMS row size overflow"))?;
        let Some(scratch) = runtime.scratch(bytes)? else {
            return Ok(None);
        };
        {
            let (address, _guard) = scratch.pointer(runtime)?;
            args.packed = Global::new_mut(address as *mut u8);
            // SAFETY: the caller guards the row operands. This fresh aligned
            // scratch covers the complete padded pack on that same stream.
            unsafe { runtime.launch_resolved(&entry, &args, &())? };
        }
        Ok(Some(Self {
            scratch: OnceCell::from(scratch),
            ready: Cell::new(true),
        }))
    }
}

enum Workspace {
    Private(Scratch),
    Shared(Rc<VectorPack>),
}

/// Retained stage handles and workspace for one current invocation.
pub struct PreparedPacked {
    args: Arguments,
    product: PackedProduct,
    entries: Entries,
    scratch: Workspace,
}

fn accepts(format: QuantizedFormat, reconstruction: DType, dtype: DType) -> bool {
    format.is_ggml() && reconstruction == DType::F32 && matches!(dtype, DType::F32 | DType::BF16)
}

fn native_facts(runtime: &mut ModuleRuntime<'_>) -> Result<Option<(Gpu, bool)>> {
    let facts: Result<_> = (|| Ok((runtime.module_gpu()?, *runtime.image_fact::<NativeI8Mmq>()?)))();
    match facts {
        Ok(facts) => Ok(Some(facts)),
        Err(error) if error.is::<MissingImage>() => Ok(None),
        Err(error) => Err(error),
    }
}

fn resolve_stages<T: Scalar>(
    runtime: &mut ModuleRuntime<'_>,
    product: &PackedProduct,
    args: &QuantizedMatmulArgs<T>,
) -> Result<Option<Entries>> {
    let mut entries = core::array::from_fn(|_| None);
    for (index, (kernel, packet)) in product.stages(args, core::ptr::null_mut()).enumerate() {
        let crate::Probe::Eligible((entry, LaunchDecision::Run(_))) = runtime.probe(&kernel, &packet, &())? else {
            return Ok(None);
        };
        entries[index] = Some(entry);
    }
    Ok(Some(entries))
}

fn ordinary<T: Scalar>(
    runtime: &mut ModuleRuntime<'_>,
    format: QuantizedFormat,
    reconstruction: DType,
    args: &QuantizedMatmulArgs<T>,
    axes: &[u64],
    gpu: &Gpu,
    native_mmq: bool,
) -> Result<Option<Preferred>> {
    let modes: &[MmqMode] = if native_mmq {
        &[MmqMode::Auto, MmqMode::Whole, MmqMode::Disabled]
    } else {
        &[MmqMode::Disabled]
    };
    for &mode in modes {
        let Some(product) = PackedProduct::prepare(format, reconstruction, args, axes, Some(gpu), mode)? else {
            // An absent ordinary product selects decoded fallback. Only a
            // missing or unusable selected entry advances to another mode.
            return Ok(None);
        };
        if let Some(entries) = resolve_stages(runtime, &product, args)? {
            return Ok(Some(Preferred { product, entries }));
        }
    }
    Ok(None)
}

fn explicit<T: Scalar>(
    runtime: &mut ModuleRuntime<'_>,
    format: QuantizedFormat,
    reconstruction: DType,
    args: &QuantizedMatmulArgs<T>,
    axes: &[u64],
    gpu: &Gpu,
    native_mmq: bool,
    recipe: PackedRecipe,
) -> Result<Option<Preferred>> {
    if !native_mmq && !matches!(recipe, PackedRecipe::Mmvq { .. }) {
        return Ok(None);
    }
    let Some(product) = PackedProduct::prepare_recipe(format, reconstruction, args, axes, Some(gpu), recipe)? else {
        return Ok(None);
    };
    Ok(resolve_stages(runtime, &product, args)?.map(|entries| Preferred { product, entries }))
}

impl PackedInvocation {
    /// Probe the ordinary preference against the selected image, then admit
    /// legal explicit recipes without requiring their default entry to exist.
    /// No GPU scratch or tuning key is created here. None preserves decoded
    /// fallback for an unsupported invocation or missing image; actual load and
    /// ABI errors propagate. Candidate preparation checks every selected entry.
    pub fn new<T: Scalar>(
        runtime: &mut ModuleRuntime<'_>,
        format: QuantizedFormat,
        reconstruction: DType,
        args: &QuantizedMatmulArgs<T>,
        host_axes: &[u64],
    ) -> Result<Option<Self>> {
        if !accepts(format, reconstruction, T::DTYPE) {
            return Ok(None);
        }
        let Some((gpu, native_mmq)) = native_facts(runtime)? else {
            return Ok(None);
        };
        let preferred = ordinary(runtime, format, reconstruction, args, host_axes, &gpu, native_mmq)?;
        let heuristic = preferred.as_ref().map(|p| p.product.recipe());
        if preferred.is_none() {
            let matrix_tiles = if native_mmq {
                PackedProduct::supported_tiles(format)
            } else {
                &[]
            };
            let mut applicable = false;
            for recipe in PackedProduct::vector_recipe(format, args.m, args.k).into_iter().chain(
                matrix_tiles
                    .iter()
                    .map(|&[rows, tokens]| PackedRecipe::Mmq { rows, tokens }),
            ) {
                if PackedProduct::prepare_recipe(format, reconstruction, args, host_axes, Some(&gpu), recipe)?.is_some()
                {
                    applicable = true;
                    break;
                }
            }
            if !applicable {
                return Ok(None);
            }
        }
        Ok(Some(Self {
            args: Arguments::new(args).expect("accepted packed dtype"),
            format,
            reconstruction,
            axes: host_axes.into(),
            gpu,
            native_mmq,
            heuristic,
            vector: None,
        }))
    }

    /// Reuse the activation for heuristic execution, never for timed candidates.
    /// # Safety
    /// All users of `vector` must bind the same unchanged single BF16 row
    /// on the same stream within one forward (including graph recording).
    pub unsafe fn share_vector(&mut self, vector: Rc<VectorPack>) {
        self.vector = Some(vector);
    }
}

fn materialize(
    runtime: &ModuleRuntime<'_>,
    args: Arguments,
    preferred: Preferred,
    vector: Option<&Rc<VectorPack>>,
) -> Result<Option<PreparedPacked>> {
    let bytes = preferred.product.scratch_bytes;
    let scratch = if let Some(vector) = vector
        && matches!(preferred.product.recipe(), PackedRecipe::Mmvq { .. })
    {
        if vector.scratch.get().is_none() {
            let Some(scratch) = runtime.scratch(bytes)? else {
                return Ok(None);
            };
            vector.scratch.set(scratch).ok().expect("first vector projection");
        }
        Workspace::Shared(vector.clone())
    } else {
        let Some(scratch) = runtime.scratch(bytes)? else {
            return Ok(None);
        };
        Workspace::Private(scratch)
    };
    Ok(Some(PreparedPacked {
        args,
        product: preferred.product,
        entries: preferred.entries,
        scratch,
    }))
}

/// Execute only the ordinary packed preference using borrowed metadata. This
/// bypass creates no owned invocation, key, tuning namespace, cache or timer.
/// # Safety
/// Current operand/output/metadata bindings and guards satisfy every stage's
/// contract on this runtime's stream through enqueue and ordered completion.
/// A supplied `vector` obeys [`PackedInvocation::share_vector`].
pub unsafe fn execute_bypassed<T: Scalar>(
    runtime: &mut ModuleRuntime<'_>,
    format: QuantizedFormat,
    reconstruction: DType,
    args: &QuantizedMatmulArgs<T>,
    host_axes: &[u64],
    vector: Option<&Rc<VectorPack>>,
) -> Result<Option<PackedRecipe>> {
    if !accepts(format, reconstruction, T::DTYPE) {
        return Ok(None);
    }
    let Some((gpu, native_mmq)) = native_facts(runtime)? else {
        return Ok(None);
    };
    let Some(preferred) = ordinary(runtime, format, reconstruction, args, host_axes, &gpu, native_mmq)? else {
        return Ok(None);
    };
    let recipe = preferred.product.recipe();
    let mut prepared = materialize(
        runtime,
        Arguments::new(args).expect("accepted packed dtype"),
        preferred,
        vector,
    )?
    .ok_or_else(|| anyhow::anyhow!("packed GGML heuristic scratch is unavailable"))?;
    unsafe { recipe.run(runtime, &mut prepared)? };
    Ok(Some(recipe))
}

fn ordinary_recipes(invocation: &PackedInvocation) -> Result<[Option<PackedRecipe>; 4]> {
    let mut recipes = [invocation.heuristic, None, None, None];
    if invocation.heuristic.is_none() {
        return Ok(recipes);
    }
    let modes: &[MmqMode] = if invocation.native_mmq {
        &[MmqMode::Auto, MmqMode::Whole, MmqMode::Disabled]
    } else {
        &[MmqMode::Disabled]
    };
    let mut position = 1;
    for &mode in modes {
        let product = with_args!(&invocation.args, |a| {
            PackedProduct::prepare(
                invocation.format,
                invocation.reconstruction,
                a,
                &invocation.axes,
                Some(&invocation.gpu),
                mode,
            )
        });
        if let Some(product) = product? {
            let recipe = product.recipe();
            if !recipes.contains(&Some(recipe)) {
                recipes[position] = Some(recipe);
                position += 1;
            }
        }
    }
    Ok(recipes)
}

fn push(choices: &mut Vec<PackedRecipe>, recipe: PackedRecipe) {
    if !choices.contains(&recipe) {
        choices.push(recipe);
    }
}

fn tiles<T>(args: &QuantizedMatmulArgs<T>, rows: u32, tokens: u32) -> Option<u32> {
    let batches = args.len.checked_div(args.m.checked_mul(args.n)?)?;
    u32::try_from(
        args.n
            .div_ceil(u64::from(rows))
            .checked_mul(args.m.div_ceil(u64::from(tokens)))?
            .checked_mul(batches)?,
    )
    .ok()
    .filter(|&tiles| tiles != 0)
}

// Target one or two partitions per compute unit. Nearby distinct counts keep an exact
// division from erasing a useful neighboring partition count.
fn split_counts(tiles: u32, k: u64, compute_unit_count: u32) -> [Option<u32>; 3] {
    let max = k.div_ceil(256).min(u64::from(u32::MAX)) as u32;
    let mut counts = [None; 3];
    if max < 2 {
        return counts;
    }
    let compute_unit_count = u64::from(compute_unit_count);
    let tiles = u64::from(tiles);
    for (slot, target) in [
        compute_unit_count / tiles,
        compute_unit_count.div_ceil(tiles),
        compute_unit_count * 2 / tiles,
    ]
    .into_iter()
    .enumerate()
    {
        let initial = target.clamp(2, u64::from(max)) as u32;
        let next = (initial..=max)
            .find(|value| !counts.contains(&Some(*value)))
            .or_else(|| (2..initial).rev().find(|value| !counts.contains(&Some(*value))));
        counts[slot] = next;
    }
    counts
}

fn matrix_candidates<T>(
    choices: &mut Vec<PackedRecipe>,
    args: &QuantizedMatmulArgs<T>,
    gpu: &Gpu,
    rows: u32,
    tokens: u32,
) {
    let Some(tiles) = tiles(args, rows, tokens) else {
        return;
    };
    push(choices, PackedRecipe::Mmq { rows, tokens });
    for parts in split_counts(tiles, args.k, gpu.compute_unit_count)
        .into_iter()
        .flatten()
    {
        push(choices, PackedRecipe::SplitK { rows, tokens, parts });
    }
}

fn stream_candidates<T>(
    choices: &mut Vec<PackedRecipe>,
    args: &QuantizedMatmulArgs<T>,
    gpu: &Gpu,
    rows: u32,
    tokens: u32,
) {
    let Some(tiles) = tiles(args, rows, tokens) else {
        return;
    };
    let Ok(k) = usize::try_from(args.k) else {
        return;
    };
    let limit = gpu.max_grid(0, MMQ_WORKGROUP_SIZE as u32);
    for k_chunk in [128, 256, 512] {
        let Some(schedule) = StreamK::new(tiles, k, 1, k_chunk) else {
            continue;
        };
        let workers = gpu
            .compute_unit_count
            .saturating_mul(2)
            .min(limit)
            .min((schedule.total / 4).max(1))
            .min(tiles.saturating_mul(4));
        if workers != 0 {
            push(
                choices,
                PackedRecipe::StreamK {
                    rows,
                    tokens,
                    k_chunk,
                    workers,
                },
            );
        }
    }
}

impl AutotunableImpl for PackedRecipe {
    const CACHE_FAMILY: &'static str = "packed-ggml-v1";
    type Key = PackedKey;
    type Args = PackedInvocation;
    type Runtime<'a> = ModuleRuntime<'a>;
    type Prepared = PreparedPacked;

    fn key_heap_bytes(key: &Self::Key) -> usize {
        key.format.capacity() + core::mem::size_of_val(key.axes.as_ref())
    }

    fn key(invocation: &Self::Args) -> Self::Key {
        fn key<T: Scalar>(a: &QuantizedMatmulArgs<T>, invocation: &PackedInvocation) -> PackedKey {
            PackedKey {
                format: invocation.format.name().into(),
                reconstruction: invocation.reconstruction,
                dtype: T::DTYPE,
                len: a.len,
                m: a.m,
                n: a.n,
                k: a.k,
                lhs_strides: a.lhs_strides,
                rhs_strides: a.rhs_strides,
                batch_rank: a.batch_rank,
                rhs_offset: a.rhs_offset,
                axes: invocation.axes.clone(),
                alignment: [
                    alignment_class(a.lhs.as_ptr().addr()),
                    alignment_class(a.rhs.as_ptr().addr()),
                    alignment_class(a.output.as_ptr().addr()),
                ],
            }
        }
        with_args!(&invocation.args, |a| key(a, invocation))
    }

    fn heuristic(runtime: &mut ModuleRuntime<'_>, invocation: &Self::Args) -> Result<(Self, Self::Prepared)> {
        for recipe in ordinary_recipes(invocation)?.into_iter().flatten() {
            if let Some(prepared) = recipe.prepare(runtime, invocation)? {
                return Ok((recipe, prepared));
            }
        }
        Err(NoApplicableCandidate.into())
    }

    fn candidates(_: &ModuleRuntime<'_>, invocation: &Self::Args, level: TuningLevel) -> Result<Vec<Self>> {
        let mut choices: Vec<_> = ordinary_recipes(invocation)?.into_iter().flatten().collect();
        if level == TuningLevel::Heuristic {
            return Ok(choices);
        }
        with_args!(&invocation.args, |a| {
            if let Some(recipe) = PackedProduct::vector_recipe(invocation.format, a.m, a.k) {
                push(&mut choices, recipe);
            }
            if level >= TuningLevel::Parameters {
                for columns in 1..=a.m.min(8) as u32 {
                    for rows in [1, 2, 4] {
                        push(&mut choices, PackedRecipe::Mmvq { columns, rows });
                    }
                }
            }
            if invocation.native_mmq {
                if let Some([rows, tokens]) = PackedProduct::matrix_tile(invocation.format, a, Some(&invocation.gpu)) {
                    matrix_candidates(&mut choices, a, &invocation.gpu, rows, tokens);
                }
                stream_candidates(&mut choices, a, &invocation.gpu, 64, 32);
                if level >= TuningLevel::Parameters {
                    for &[rows, tokens] in PackedProduct::supported_tiles(invocation.format) {
                        matrix_candidates(&mut choices, a, &invocation.gpu, rows, tokens);
                        stream_candidates(&mut choices, a, &invocation.gpu, rows, tokens);
                    }
                }
            }
        });
        // Enumerate only legal packet/geometry combinations. Actual loaded
        // entries, allocation availability and owner facts are checked again
        // by prepare, so a persisted recipe receives the same validation.
        let mut legal = Vec::with_capacity(choices.len());
        for recipe in choices {
            let product = with_args!(&invocation.args, |a| {
                PackedProduct::prepare_recipe(
                    invocation.format,
                    invocation.reconstruction,
                    a,
                    &invocation.axes,
                    Some(&invocation.gpu),
                    recipe,
                )
            })?;
            if product.is_some() {
                legal.push(recipe);
            }
        }
        Ok(legal)
    }

    fn prepare(&self, runtime: &mut ModuleRuntime<'_>, invocation: &Self::Args) -> Result<Option<Self::Prepared>> {
        let Some((gpu, native_mmq)) = native_facts(runtime)? else {
            return Ok(None);
        };
        let Some(preferred) = with_args!(&invocation.args, |a| {
            explicit(
                runtime,
                invocation.format,
                invocation.reconstruction,
                a,
                &invocation.axes,
                &gpu,
                native_mmq,
                *self,
            )
        })?
        else {
            return Ok(None);
        };
        materialize(runtime, invocation.args.copy(), preferred, invocation.vector.as_ref())
    }

    unsafe fn run(&self, runtime: &mut ModuleRuntime<'_>, prepared: &mut Self::Prepared) -> Result<()> {
        ensure!(
            *self == prepared.product.recipe(),
            "packed recipe and prepared invocation differ"
        );
        let (scratch, ready) = match &prepared.scratch {
            Workspace::Private(scratch) => (scratch, None),
            Workspace::Shared(vector) => (vector.scratch.get().expect("prepared vector"), Some(&vector.ready)),
        };
        let (address, _guard) = scratch.pointer(runtime)?;
        let skip = usize::from(ready.is_some_and(Cell::get));
        with_args!(&prepared.args, |a| {
            for (index, (_, packet)) in prepared.product.stages(a, address as *mut u8).enumerate().skip(skip) {
                let entry = prepared.entries[index].as_ref().expect("all packed stages preflighted");
                // SAFETY: preparation validated the matching retained stage and
                // scratch extent; caller guards retain every current operand.
                unsafe { runtime.launch_resolved(entry, &packet, &())? };
            }
        });
        if let Some(ready) = ready {
            ready.set(true);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PackedAxis,
        PackedFixed,
        PackedKey,
        split_counts,
    };
    use clumsy_compute::{
        DType,
        encoding::QuantizedFormat,
    };

    fn profile_key(m: u64) -> PackedKey {
        PackedKey {
            format: QuantizedFormat::Q8_0.name().into(),
            reconstruction: DType::F32,
            dtype: DType::F32,
            len: m * 65,
            m,
            n: 65,
            k: 768,
            lhs_strides: [768, 1],
            rhs_strides: [1, 768],
            batch_rank: 0,
            rhs_offset: 0,
            axes: std::boxed::Box::default(),
            alignment: [0; 3],
        }
    }

    #[test]
    fn key_heap_estimate_includes_owned_format_and_axes() {
        let heap = |key: &PackedKey| <super::PackedRecipe as crate::autotune::AutotunableImpl>::key_heap_bytes(key);
        let mut key = profile_key(1);
        let before = heap(&key);
        key.format.reserve(1024);
        assert!(heap(&key) >= before + 1024);
        let before = heap(&key);
        key.axes = std::vec![2, 128, 0].into_boxed_slice();
        assert_eq!(heap(&key) - before, 3 * core::mem::size_of::<u64>());
    }

    #[test]
    fn activation_row_profile_varies_only_rows_and_derived_output_length() {
        let first = profile_key(1).profile_point(PackedAxis::ActivationRows).unwrap();
        for rows in [1, 16, 64, 2048] {
            let point = profile_key(rows).profile_point(PackedAxis::ActivationRows).unwrap();
            assert_eq!(point.axis, PackedAxis::ActivationRows);
            assert_eq!(point.extent, rows);
            assert_eq!(point.fixed, first.fixed);
        }
        let restored: PackedFixed = serde_json::from_str(&serde_json::to_string(&first.fixed).unwrap()).unwrap();
        assert_eq!(restored, first.fixed);
    }

    #[test]
    fn activation_row_profile_retains_every_fixed_semantic_field() {
        let original = profile_key(16);
        let fixed = original.profile_point(PackedAxis::ActivationRows).unwrap().fixed;
        let changes: &[fn(&mut PackedKey)] = &[
            |key| key.format = QuantizedFormat::Q4_K.name().into(),
            |key| key.reconstruction = DType::F16,
            |key| key.dtype = DType::BF16,
            |key| {
                key.n += 1;
                key.len = key.m * key.n;
            },
            |key| key.k += 32,
            |key| key.lhs_strides[0] += 32,
            |key| key.lhs_strides[1] = 2,
            |key| key.rhs_strides[0] = 2,
            |key| key.rhs_strides[1] += 32,
            |key| key.rhs_offset = 32,
            |key| key.alignment[0] = 4,
            |key| key.alignment[1] = 2,
            |key| key.alignment[2] = 4,
        ];
        for (index, change) in changes.iter().enumerate() {
            let mut changed = original.clone();
            change(&mut changed);
            let point = changed.profile_point(PackedAxis::ActivationRows).unwrap();
            assert_eq!(point.extent, original.m);
            assert_ne!(point.fixed, fixed, "fixed semantic field {index}");
        }
    }

    #[test]
    fn activation_row_profile_rejects_batches_and_inconsistent_shapes() {
        let changes: &[fn(&mut PackedKey)] = &[
            |key| key.m = 0,
            |key| key.n = 0,
            |key| key.k = 0,
            |key| key.len -= 1,
            |key| key.batch_rank = 1,
            |key| key.axes = std::vec![1, 0, 0].into_boxed_slice(),
            |key| {
                key.m = u64::MAX;
                key.n = 2;
                key.len = u64::MAX - 1;
            },
            |key| {
                key.m = 1;
                key.batch_rank = 1;
                key.axes = std::vec![16, 768, 0].into_boxed_slice();
            },
        ];
        for (index, change) in changes.iter().enumerate() {
            let mut key = profile_key(16);
            change(&mut key);
            assert!(
                key.profile_point(PackedAxis::ActivationRows).is_none(),
                "invalid row projection {index}"
            );
        }
    }

    #[test]
    fn split_presets_follow_gpu_fill_and_keep_distinct_legal_neighbors() {
        assert_eq!(split_counts(16, 5120, 76), [Some(4), Some(5), Some(9)]);
        assert_eq!(split_counts(16, 5120, 64), [Some(4), Some(5), Some(8)]);
        assert_eq!(split_counts(16, 768, 76), [Some(3), Some(2), None]);
        assert_eq!(split_counts(16, 256, 76), [None; 3]);
    }
}
