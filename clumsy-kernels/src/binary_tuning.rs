//! Native binary recipes using the shared cache and measurement scheduler.
//! Keys describe numerical configuration and normalized traversal, while each
//! preparation retains current arguments and a resolved entry for repeatable IO.
use crate::{
    ModuleRuntime,
    ResolvedKernel,
    TuningLevel,
    autotune::{
        AutotunableImpl,
        NoApplicableCandidate,
        alignment_class,
    },
    binary::{
        BinaryArgs,
        BinaryEntry,
        BinaryKernel,
        BinaryLaunchWork,
        BinaryRecipe,
        Traversal,
    },
};
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::{
    DType,
    Scalar,
    launch::LaunchDecision,
    memory::{
        Memory,
        MemoryValue,
    },
    ops::{
        Operation,
        OperationConfig,
    },
    raw_tensor::MapWork,
};
use core::{
    fmt,
    marker::PhantomData,
};
use serde::{
    Deserialize,
    Serialize,
};
use smallvec::SmallVec;
use std::{
    borrow::Cow,
    string::String,
    vec::Vec,
};

/// One supported recipe for a typed binary numerical signature. Persistence
/// contains only the recipe; input/operation types select the in-memory bucket.
#[derive(Serialize, Deserialize)]
#[serde(transparent, bound(serialize = "", deserialize = ""))]
pub struct BinaryImpl<T, Op, R = T> {
    recipe: BinaryRecipe,
    #[serde(skip)]
    signature: PhantomData<fn() -> (T, Op, R)>,
}
impl<T, Op, R> BinaryImpl<T, Op, R> {
    pub const fn new(recipe: BinaryRecipe) -> Self {
        Self {
            recipe,
            signature: PhantomData,
        }
    }
    pub const fn recipe(&self) -> BinaryRecipe {
        self.recipe
    }
}
impl<T, Op, R> Copy for BinaryImpl<T, Op, R> {}
impl<T, Op, R> Clone for BinaryImpl<T, Op, R> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, Op, R> PartialEq for BinaryImpl<T, Op, R> {
    fn eq(&self, other: &Self) -> bool {
        self.recipe == other.recipe
    }
}
impl<T, Op, R> Eq for BinaryImpl<T, Op, R> {}
impl<T, Op, R> fmt::Debug for BinaryImpl<T, Op, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("BinaryImpl").field(&self.recipe).finish()
    }
}

/// Exact invocation identity, including the operation-owned serialized config.
/// Addresses contribute only their residue modulo the maximum packet alignment.
/// Layout roles use stable names rather than runtime catalogue identifiers.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct BinaryKey {
    pub operation: Cow<'static, str>,
    pub version: u32,
    pub configuration: String,
    pub inputs: [DType; 2],
    pub output: DType,
    pub len: u64,
    pub axes: SmallVec<[[u64; 3]; 6]>,
    pub role: Cow<'static, str>,
    pub packet_jobs: u64,
    pub tail_jobs: u64,
    pub alignment: [u8; 3],
}

/// Current bindings and owned host metadata. Construct only after the caller
/// has selected enabled tuning; ordinary bypass needs none of this allocation.
/// Arguments, work and traversal must describe the same prepared mapping. This
/// owner does not retain operands or external device metadata: execution callers
/// keep their access guards through enqueue and owners through completion.
pub struct BinaryInvocation<T: Scalar, Op: BinaryKernel<T, R>, R: Scalar = T> {
    args: BinaryArgs<T, Op::Output, Op, R>,
    work: MapWork,
    axes: SmallVec<[[u64; 3]; 6]>,
    configuration: String,
}
impl<T, Op, R> BinaryInvocation<T, Op, R>
where
    T: Scalar + MemoryValue,
    R: Scalar + MemoryValue,
    Op: BinaryKernel<T, R> + OperationConfig,
    Op::Output: Scalar + MemoryValue,
{
    /// Snapshot validated traversal/configuration without reading tensor data or
    /// dereferencing metadata that may already belong to a native device.
    pub fn new(args: BinaryArgs<T, Op::Output, Op, R>, work: MapWork, traversal: Traversal<'_>) -> Result<Self> {
        ensure!(
            args.len == work.elements() && args.len == traversal.len() as u64,
            "binary tuning arguments, work and traversal lengths differ"
        );
        Ok(Self {
            configuration: serde_json::to_string(&args.parameter.config())?,
            args,
            work,
            axes: traversal.axes().collect(),
        })
    }
}

/// Current arguments and an owner-bound entry. Preparation records its checked
/// plan; repeated submission revalidates through the retained handle, without
/// symbol discovery, and overwrites the same disjoint output every time.
pub struct PreparedBinary<T: Scalar, Op: BinaryKernel<T, R>, R: Scalar = T> {
    args: BinaryArgs<T, Op::Output, Op, R>,
    entry: ResolvedKernel<BinaryArgs<T, Op::Output, Op, R>, BinaryLaunchWork>,
    work: BinaryLaunchWork,
    plan: LaunchDecision,
}
impl<T: Scalar, Op: BinaryKernel<T, R>, R: Scalar> PreparedBinary<T, Op, R> {
    pub fn entry_name(&self) -> &'static str {
        self.entry.name()
    }
    pub const fn plan(&self) -> LaunchDecision {
        self.plan
    }
}

impl<T, Op, R> AutotunableImpl for BinaryImpl<T, Op, R>
where
    T: Scalar + MemoryValue,
    R: Scalar + MemoryValue,
    Op: BinaryKernel<T, R> + OperationConfig,
    Op::Output: Scalar + MemoryValue,
{
    const CACHE_FAMILY: &'static str = "binary-map-v2";
    type Key = BinaryKey;
    type Args = BinaryInvocation<T, Op, R>;
    type Runtime<'a> = ModuleRuntime<'a>;
    type Prepared = PreparedBinary<T, Op, R>;

    fn key_heap_bytes(key: &Self::Key) -> usize {
        let owned = |text: &Cow<'static, str>| match text {
            Cow::Owned(text) => text.capacity(),
            Cow::Borrowed(_) => 0,
        };
        key.configuration.capacity()
            + owned(&key.operation)
            + owned(&key.role)
            + if key.axes.spilled() {
                key.axes.capacity() * core::mem::size_of::<[u64; 3]>()
            } else {
                0
            }
    }

    fn key(invocation: &Self::Args) -> Self::Key {
        let args = &invocation.args;
        BinaryKey {
            operation: Cow::Borrowed(<Op as Operation>::KEY),
            version: <Op as Operation>::VERSION,
            configuration: invocation.configuration.clone(),
            inputs: [T::DTYPE, R::DTYPE],
            output: <Op::Output as Scalar>::DTYPE,
            len: args.len,
            axes: invocation.axes.clone(),
            role: Cow::Borrowed(match args.entry() {
                BinaryEntry::Contiguous => "contiguous",
                BinaryEntry::InlineStrided => "inline_strided",
                BinaryEntry::Strided => "strided",
            }),
            packet_jobs: invocation.work.packet_jobs(),
            tail_jobs: invocation.work.tail_jobs(),
            alignment: [
                alignment_class(args.lhs.as_ptr().addr()),
                alignment_class(args.rhs.as_ptr().addr()),
                alignment_class(args.output.as_ptr().addr()),
            ],
        }
    }

    fn heuristic(runtime: &mut ModuleRuntime<'_>, invocation: &Self::Args) -> Result<(Self, Self::Prepared)> {
        let choice = Self::new(BinaryRecipe::Heuristic);
        match choice.prepare(runtime, invocation)? {
            Some(prepared) => Ok((choice, prepared)),
            None => Err(NoApplicableCandidate.into()),
        }
    }

    fn candidates(_: &ModuleRuntime<'_>, invocation: &Self::Args, level: TuningLevel) -> Result<Vec<Self>> {
        let recipes: &[BinaryRecipe] = if level == TuningLevel::Heuristic {
            &[BinaryRecipe::Heuristic]
        } else if level >= TuningLevel::Parameters {
            &BinaryRecipe::PARAMETERS
        } else {
            &BinaryRecipe::PLANS
        };
        let mut choices = Vec::with_capacity(recipes.len());
        for &recipe in recipes {
            // This leaf probe reads address facts, never driver state; its error
            // is work that does not describe these arguments. `prepare` checks
            // the loaded entry.
            if invocation.args.recipe_kernel(recipe, &invocation.work)?.is_some() {
                choices.push(Self::new(recipe));
            }
        }
        Ok(choices)
    }

    fn prepare(&self, runtime: &mut ModuleRuntime<'_>, invocation: &Self::Args) -> Result<Option<Self::Prepared>> {
        let Some((kernel, work)) = invocation.args.recipe_kernel(self.recipe, &invocation.work)? else {
            return Ok(None);
        };
        // A missing optional export or a geometry this device cannot launch is
        // ineligible. Every other failure reaches the caller.
        let crate::Probe::Eligible((entry, plan)) = runtime.probe(&kernel, &invocation.args, &work)? else {
            return Ok(None);
        };
        Ok(Some(PreparedBinary {
            args: invocation.args,
            entry,
            work,
            plan,
        }))
    }

    unsafe fn run(&self, runtime: &mut ModuleRuntime<'_>, prepared: &mut Self::Prepared) -> Result<()> {
        ensure!(
            self.recipe == prepared.work.recipe(),
            "binary recipe and prepared invocation differ"
        );
        // SAFETY: preparation checked this recipe's entry, coverage and current
        // address proof. The caller retains current operands, disjoint output
        // and any external metadata on the same execution owner through enqueue.
        unsafe { runtime.launch_resolved(&prepared.entry, &prepared.args, &prepared.work)? };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_compute::{
        DynLayout,
        ops::{
            Add,
            Div,
            Equal,
            Policy,
            Rounding,
        },
    };

    // Key construction never dereferences these distinct logical origins.
    fn invocation<Op>(prepared: &crate::binary::Prepared, operation: Op, base: usize) -> BinaryInvocation<f32, Op>
    where
        Op: BinaryKernel<f32> + OperationConfig,
        Op::Output: Scalar + MemoryValue,
    {
        let args = prepared
            .bind::<f32, f32, Op::Output>(
                core::ptr::without_provenance(base),
                core::ptr::without_provenance(base + 0x1000),
                core::ptr::without_provenance_mut(base + 0x2000),
            )
            .with_parameter(operation);
        BinaryInvocation::new(
            args,
            prepared.work_for::<f32, f32, Op::Output>().unwrap(),
            prepared.traversal(),
        )
        .unwrap()
    }

    #[test]
    fn recipe_serde_has_no_signature_trait_requirements() {
        struct Signature;
        for recipe in BinaryRecipe::PARAMETERS {
            let choice = BinaryImpl::<Signature, Signature>::new(recipe);
            let json = serde_json::to_string(&choice).unwrap();
            assert_eq!(json, serde_json::to_string(&recipe).unwrap());
            let restored: BinaryImpl<Signature, Signature> = serde_json::from_str(&json).unwrap();
            assert_eq!(restored, choice);
        }
    }

    #[test]
    fn keys_separate_numerics_layout_and_alignment_but_reuse_new_origins() {
        let dense = DynLayout::contiguous(&[4usize, 4]).unwrap();
        let prepared = crate::binary::prepare(&dense, &dense).unwrap();
        let full = Div(Policy::Full, Rounding::Default);
        let base = BinaryImpl::<f32, Div>::key(&invocation(&prepared, full, 0x1000));
        assert!(!base.axes.spilled());
        let restored: BinaryKey = serde_json::from_str(&serde_json::to_string(&base).unwrap()).unwrap();
        assert_eq!(restored, base);
        assert!(matches!(restored.operation, Cow::Owned(_)));
        assert!(matches!(restored.role, Cow::Owned(_)));
        assert!(BinaryImpl::<f32, Div>::key_heap_bytes(&restored) > BinaryImpl::<f32, Div>::key_heap_bytes(&base));
        let mut grown = restored.clone();
        let before = BinaryImpl::<f32, Div>::key_heap_bytes(&grown);
        grown.configuration.reserve(1024);
        assert!(BinaryImpl::<f32, Div>::key_heap_bytes(&grown) >= before + 1024);
        let before = BinaryImpl::<f32, Div>::key_heap_bytes(&grown);
        grown.axes.extend([[1, 2, 3]; 7]);
        assert!(grown.axes.spilled());
        assert!(BinaryImpl::<f32, Div>::key_heap_bytes(&grown) > before);
        assert_eq!(base, BinaryImpl::<f32, Div>::key(&invocation(&prepared, full, 0x8000)));
        assert_ne!(base, BinaryImpl::<f32, Div>::key(&invocation(&prepared, full, 0x1004)));
        for operation in [
            Div(Policy::Approx, Rounding::Default),
            Div(Policy::Full, Rounding::Ceil),
        ] {
            assert_ne!(
                base,
                BinaryImpl::<f32, Div>::key(&invocation(&prepared, operation, 0x1000))
            );
        }
        let transpose = DynLayout::strided(&[4, 4], &[1, 4]).unwrap();
        let transposed = crate::binary::prepare(&transpose, &dense).unwrap();
        assert_ne!(
            base,
            BinaryImpl::<f32, Div>::key(&invocation(&transposed, full, 0x1000))
        );
        let wide = DynLayout::strided(&[2; 7], &[1, 3, 9, 27, 81, 243, 729]).unwrap();
        let wide = crate::binary::prepare(&wide, &wide).unwrap();
        let wide = BinaryImpl::<f32, Div>::key(&invocation(&wide, full, 0x1000));
        assert_eq!(wide.axes.len(), 7);
        assert!(wide.axes.spilled());
        assert_eq!(
            wide,
            serde_json::from_str::<BinaryKey>(&serde_json::to_string(&wide).unwrap()).unwrap()
        );

        let add = BinaryImpl::<f32, Add>::key(&invocation(&prepared, Add, 0x1000));
        let equal = BinaryImpl::<f32, Equal>::key(&invocation(&prepared, Equal, 0x1000));
        assert_eq!(add.output, DType::F32);
        assert_eq!(equal.output, DType::U8);
        assert_ne!(add.operation, equal.operation);
        assert_ne!(add, equal);
    }

    #[test]
    fn construction_rejects_mismatched_work_or_traversal_lengths() {
        let dense = DynLayout::contiguous(&[16usize]).unwrap();
        let prepared = crate::binary::prepare(&dense, &dense).unwrap();
        let current = invocation(&prepared, Add, 0x1000);
        assert!(BinaryInvocation::new(current.args, MapWork::scalar(15), prepared.traversal()).is_err());
        let other = DynLayout::contiguous(&[15usize]).unwrap();
        let other = crate::binary::prepare(&other, &other).unwrap();
        assert!(BinaryInvocation::new(current.args, current.work, other.traversal()).is_err());
    }
}
