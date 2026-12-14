//! Explicit host recipes pair legal traversal bodies with bounded launch choices.
//! BinaryArgs carries the numerical operation; recipes choose traversal and geometry.
use crate::{
    BinaryArgs,
    BinaryEntry,
    BinaryKernel,
};
use clumsy_compute::{
    TypedKernel,
    launch::{
        LaunchContext,
        LaunchError,
        PlanResult,
    },
    memory::MemoryValue,
    raw_tensor::MapWork,
};

/// Supported binary traversal and launch choices. Scalar presets name preferred
/// workgroup size and workgroups per compute unit; runtime/function limits can shrink them.
/// Fixed inline tiles are available only through Heuristic and keep full coverage.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum BinaryRecipe {
    #[default]
    Heuristic,
    Scalar128x4,
    Scalar256x4,
    Scalar256x16,
    Scalar256x32,
    Scalar512x4,
    InlineGridStride1,
    InlineGridStride2,
    Packet128,
}

impl BinaryRecipe {
    /// Small traversal/geometry menu; preparation rejects inapplicable roles.
    pub const PLANS: [Self; 6] = [
        Self::Heuristic,
        Self::Scalar128x4,
        Self::Scalar256x4,
        Self::InlineGridStride1,
        Self::InlineGridStride2,
        Self::Packet128,
    ];
    /// A bounded extension, rather than the full size/count Cartesian product.
    pub const PARAMETERS: [Self; 9] = [
        Self::Heuristic,
        Self::Scalar128x4,
        Self::Scalar256x4,
        Self::InlineGridStride1,
        Self::InlineGridStride2,
        Self::Packet128,
        Self::Scalar256x16,
        Self::Scalar256x32,
        Self::Scalar512x4,
    ];

    const fn scalar_launch(self) -> Option<(u32, u32)> {
        match self {
            Self::Scalar128x4 => Some((128, 4)),
            Self::Scalar256x4 => Some((256, 4)),
            Self::Scalar256x16 => Some((256, 16)),
            Self::Scalar256x32 => Some((256, 32)),
            Self::Scalar512x4 => Some((512, 4)),
            _ => None,
        }
    }
}

/// Host-only work facts, including the selected body's original layout role.
/// No recipe selector is added to the native argument packet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BinaryLaunchWork {
    recipe: BinaryRecipe,
    mapping: MapWork,
    entry: BinaryEntry,
}
impl BinaryLaunchWork {
    pub const fn recipe(&self) -> BinaryRecipe {
        self.recipe
    }
    pub const fn mapping(&self) -> &MapWork {
        &self.mapping
    }
}

pub type RecipeKernel<A> = TypedKernel<A, BinaryLaunchWork>;

impl<T: MemoryValue, U: MemoryValue, R: MemoryValue, Op: BinaryKernel<T, R, Output = U>> BinaryArgs<T, U, Op, R> {
    /// Select an explicit recipe without reading tensor values or metadata.
    /// None rejects unsupported roles, packet capabilities, or effective addresses.
    /// The caller's work was described from these exact layouts before external
    /// metadata was uploaded; that proof must remain valid for unsafe execution.
    pub fn recipe_kernel(
        &self,
        recipe: BinaryRecipe,
        work: &MapWork,
    ) -> Result<Option<(RecipeKernel<Self>, BinaryLaunchWork)>, LaunchError> {
        crate::binary::count(self, work)?;
        let mut mapping = *work;
        let kernel = match recipe {
            BinaryRecipe::Heuristic => self.kernel(),
            BinaryRecipe::InlineGridStride1 if self.is_inline_strided() => Op::INLINE_GRID_STRIDE1,
            BinaryRecipe::InlineGridStride2 if self.is_inline_strided() => Op::INLINE_GRID_STRIDE2,
            BinaryRecipe::Packet128 => {
                let Some(kernel) = Op::PACKET128 else {
                    return Ok(None);
                };
                mapping = work.for_memories::<T, U>(&[&self.lhs, &self.rhs], &self.output)?;
                if mapping.packet_jobs() == 0 {
                    return Ok(None);
                }
                kernel
            }
            _ if recipe.scalar_launch().is_some() && self.entry() != BinaryEntry::InlineStrided => self.kernel(),
            _ => return Ok(None),
        };
        let work = BinaryLaunchWork {
            recipe,
            mapping,
            entry: self.entry(),
        };
        // SAFETY: the selected code already has this exact single-aggregate
        // BinaryArgs ABI. The policy below preserves the selected body's work
        // and coverage contracts, and TypedKernel revalidates native resources.
        let kernel = unsafe { TypedKernel::from_raw(kernel.code(), Some(plan::<T, U, R, Op>)) };
        Ok(Some((kernel, work)))
    }
}

#[clumsy_compute::kernel(plan)]
fn plan<T: MemoryValue, U: MemoryValue, R: MemoryValue, Op: BinaryKernel<T, R, Output = U>>(
    args: &BinaryArgs<T, U, Op, R>,
    work: &BinaryLaunchWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    crate::binary::count(args, &work.mapping)?;
    if args.entry() != work.entry {
        return Err(LaunchError::InvalidWork("binary recipe layout role changed"));
    }
    if let Some((workgroup_size, workgroups_per_unit)) = work.recipe.scalar_launch() {
        if args.is_inline_strided() {
            return Err(LaunchError::InvalidWork(
                "scalar launch preset cannot cap fixed inline tiles",
            ));
        }
        return context.linear(args.len, workgroup_size, workgroups_per_unit);
    }
    match work.recipe {
        BinaryRecipe::Heuristic => args.kernel().plan(args, &work.mapping, context),
        BinaryRecipe::InlineGridStride1 => crate::binary::plan_inline_grid_stride1(args, &work.mapping, context),
        BinaryRecipe::InlineGridStride2 => crate::binary::plan_inline_grid_stride2(args, &work.mapping, context),
        BinaryRecipe::Packet128 => crate::binary::plan_packet128(args, &work.mapping, context),
        _ => Err(LaunchError::InvalidWork("unsupported binary recipe")),
    }
}
