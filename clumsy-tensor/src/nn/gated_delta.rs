use crate::{
    DType,
    DynLayout,
    GradientSpec,
    OutputSpec,
    Result,
    StorageFormat,
    Tensor,
    ValueSpec,
    operation::{
        BackwardContext,
        Contribution,
        Forward,
        ForwardContext,
        Operation,
        Saved,
        TensorOperation,
        Vjp,
        invoke,
        kernel::Kernel,
    },
};
use clumsy_compute::{
    BF16,
    memory::Global,
    ops::Silu,
};
use clumsy_kernels::TRANSFORMER;
use clumsy_kernels::transformer::{
    delta_norm::{
        DeltaGatedNormArgs,
        DeltaNormArgs,
        DeltaNormBackwardArgs,
        clumsy_delta_gated_norm128_bf16,
        clumsy_delta_norm128_bf16_f32,
        clumsy_delta_norm128_bf16_f32_backward,
    },
    gated_delta::{
        GatedDelta128Args,
        clumsy_gated_delta_step128_f32,
    },
};

mod step;

impl Tensor {
    /// Normalize token-major BF16 rows `[1,N,H,128]` into fresh head-major F32
    /// `[1,H,N,128]` on a native GPU, dividing each row by `sqrt(sum(x^2) + 1e-6)`.
    /// The input must be dense and contiguous. First-order tracking supports F32
    /// cotangents; higher-order VJP, JVP and Taylor propagation are unsupported.
    /// Ineligible inputs, a missing transformer image or required entry, and
    /// forward capture return `None`. Invalid images and launch errors propagate.
    ///
    /// The squared sum uses the F32 tree that eager reduction applies to sixteen
    /// or more aligned 128-wide rows. Eager reduction sums fewer rows in another
    /// order, so those blocks return `None`. Tracked calls also require the actual
    /// eager column-reduction plan to be available on the native device.
    pub async fn try_delta_norm128(&self) -> Result<Option<Self>> {
        if matches!(self.device(), crate::DeviceRef::Cpu) || self.layout().rank() != 4 {
            return Ok(None);
        }
        let (Ok(tokens), Ok(heads)) = (u32::try_from(self.layout().dim(1)), u32::try_from(self.layout().dim(2))) else {
            return Ok(None);
        };
        let (n, h) = (tokens as usize, heads as usize);
        if n.saturating_mul(h) < 16
            || self.format() != StorageFormat::Dense(DType::BF16)
            || !self.layout().is_contiguous()
            || !self.layout().dims().eq([1, n, h, 128])
            || crate::capture::if_capture(|| Ok(()))?.is_some()
        {
            return Ok(None);
        }
        let owner = self.device().to_owned();
        let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_norm128_bf16_f32::TYPED);
        let result = if self.requires_grad() {
            let gpu: Option<&clumsy_compute::launch::Gpu> = match self.device() {
                #[cfg(feature = "cuda")]
                crate::DeviceRef::Cuda(device) => Some(device.gpu()),
                #[cfg(feature = "hip")]
                crate::DeviceRef::Hip(device) => Some(device.gpu()),
                _ => None,
            };
            let Some(gpu) = gpu else { return Ok(None) };
            if self.gradient_spec().is_none_or(|g| g.dtype() != DType::F32) || !delta_norm_reduction(n * h, gpu)? {
                return Ok(None);
            }
            let entry = &clumsy_delta_norm128_bf16_f32_backward::TYPED;
            let backward = Kernel::new(&owner, &TRANSFORMER, entry);
            // Planning reads only the row dimensions. Resolve before recording forward, so an older
            // forward-only image declines without leaving a producer that cannot run its adjoint.
            match owner.plan(
                &TRANSFORMER,
                entry,
                &DeltaNormBackwardArgs {
                    input: Global::new(core::ptr::null()),
                    gradient: Global::new(core::ptr::null()),
                    output: Global::new_mut(core::ptr::null_mut()),
                    tokens,
                    heads,
                },
                &(),
            ) {
                Ok(_) => {}
                Err(error) if backward.entry_missing(&error) => return Ok(None),
                #[cfg(any(feature = "cuda", feature = "hip"))]
                Err(error) if matches!(error.downcast_ref::<clumsy_kernels::MissingImage>(), Some(e) if e.0 == TRANSFORMER.name()) =>
                {
                    return Ok(None);
                }
                Err(error) => return Err(error),
            }
            invoke(DeltaNorm128 { tokens, heads }, core::array::from_ref(self)).await
        } else {
            delta_norm_forward(self, tokens, heads).await
        };
        match result {
            Ok(output) => Ok(Some(output)),
            Err(error) if kernel.entry_missing(&error) => Ok(None),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Err(error) if matches!(error.downcast_ref::<clumsy_kernels::MissingImage>(), Some(e) if e.0 == TRANSFORMER.name()) => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Normalize BF16 `[rows, 128]` output heads in F32, scale by F32 `[128]`
    /// weights and apply the SiLU of a matching BF16 gate. The normalized rows,
    /// weights and affine product round to BF16 before the F32 gate multiply.
    /// Returns fresh BF16 rows on the same CPU, CUDA or HIP owner.
    ///
    /// Requires untracked, contiguous dense operands and finite positive epsilon.
    /// Other inputs, forward capture and a missing transformer image or entry
    /// return `None`. Invalid images and launch errors propagate.
    pub async fn try_delta_gated_norm128(&self, weight: &Self, gate: &Self, epsilon: f32) -> Result<Option<Self>> {
        #[cfg(feature = "dynamic")]
        if matches!(self.device(), crate::DeviceRef::Dynamic(_)) {
            return Ok(None);
        }
        if self.layout().rank() != 2 || self.layout().dim(1) != 128 {
            return Ok(None);
        }
        let Ok(rows) = u32::try_from(self.layout().dim(0)) else {
            return Ok(None);
        };
        let inputs = [self, weight, gate];
        if rows == 0
            || !epsilon.is_finite()
            || epsilon <= 0.
            || !weight.layout().dims().eq([128])
            || !gate.layout().dims().eq(self.layout().dims())
            || !inputs
                .iter()
                .zip([DType::BF16, DType::F32, DType::BF16])
                .all(|(t, dtype)| {
                    t.format() == StorageFormat::Dense(dtype)
                        && t.layout().is_contiguous()
                        && !t.requires_grad()
                        && self.device().same_device(&t.device())
                })
            || crate::capture::if_capture(|| Ok(()))?.is_some()
        {
            return Ok(None);
        }
        let owner = self.device().to_owned();
        let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_gated_norm128_bf16::TYPED);
        // SAFETY: dense bindings include the view origins. Each subgroup reads
        // one full row and the shared weight vector, and initializes a disjoint
        // row of the fresh output, including when inputs alias each other.
        let result = unsafe {
            kernel
                .allocate(
                    &inputs,
                    [ValueSpec::dense::<BF16>(&[rows as usize, 128], owner.clone())?],
                    &[],
                    &(),
                    |i, o, _| {
                        Ok(DeltaGatedNormArgs {
                            input: Global::new(i[0].dense::<BF16>()?),
                            weight: Global::new(i[1].dense::<f32>()?),
                            gate: Global::new(i[2].dense::<BF16>()?),
                            output: Global::new_mut(o[0].dense::<BF16>()?),
                            rows,
                            epsilon,
                            silu: Silu::default(),
                        })
                    },
                )
                .await
        };
        match result {
            Ok([output]) => Ok(Some(output)),
            Err(error) if kernel.entry_missing(&error) => Ok(None),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Err(error) if matches!(error.downcast_ref::<clumsy_kernels::MissingImage>(), Some(e) if e.0 == TRANSFORMER.name()) => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Return fresh `(readout, next_state)` for a single cached gated-delta step
    /// on a native GPU. State is `[1,H,128,128]` in key/value order, key and scaled
    /// query are `[1,H,128,1]`, value and readout are `[1,H,1,128]`, and
    /// exponentiated decay and beta are `[1,H,1,1]`. Inputs must be dense,
    /// contiguous F32 on the same device. Ineligible inputs, a missing transformer
    /// image or entry, and forward capture return `None` without updating state.
    /// Tracked calls support F32 cotangents, graph-producing VJP, JVP and Taylor
    /// propagation when the native forward reduction plan matches eager execution.
    /// Invalid images and launch errors propagate.
    ///
    /// The memory dot and readout use a fixed F32 reduction tree. If eager
    /// reduction selects a different tree (for example, when the head count
    /// exceeds the device's grid Z limit), the next state and readout need not
    /// match eager execution bit for bit. Cancellation can magnify the difference.
    pub async fn try_cached_gated_delta_step(
        &self,
        key: &Tensor,
        query: &Tensor,
        value: &Tensor,
        decay: &Tensor,
        beta: &Tensor,
    ) -> Result<Option<(Self, Self)>> {
        if matches!(self.device(), crate::DeviceRef::Cpu) || self.layout().rank() != 4 {
            return Ok(None);
        }
        let heads = self.layout().dim(1);
        let inputs = [self, key, query, value, decay, beta];
        let matrix = [1, heads, 128, 128];
        let readout = [1, heads, 1, 128];
        let key_shape = [1, heads, 128, 1];
        let factor = [1, heads, 1, 1];
        if heads == 0
            || !inputs
                .iter()
                .zip([matrix, key_shape, key_shape, readout, factor, factor])
                .all(|(t, dims)| {
                    t.format() == StorageFormat::Dense(DType::F32)
                        && t.layout().is_contiguous()
                        && t.layout().dims().eq(dims)
                        && self.device().same_device(&t.device())
                })
            || crate::capture::if_capture(|| Ok(()))?.is_some()
        {
            return Ok(None);
        }
        if inputs.iter().any(|t| t.requires_grad()) {
            let gpu: Option<&clumsy_compute::launch::Gpu> = match self.device() {
                #[cfg(feature = "cuda")]
                crate::DeviceRef::Cuda(device) => Some(device.gpu()),
                #[cfg(feature = "hip")]
                crate::DeviceRef::Hip(device) => Some(device.gpu()),
                _ => None,
            };
            let Some(gpu) = gpu else { return Ok(None) };
            if inputs
                .iter()
                .any(|t| t.gradient_spec().is_some_and(|g| g.dtype() != DType::F32))
                || !gated_delta_reduction(heads, gpu)?
            {
                return Ok(None);
            }
        }
        let owner = self.device().to_owned();
        let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_gated_delta_step128_f32::TYPED);
        let recording = crate::autograd::recording();
        let result = crate::no_grad(async {
            // SAFETY: the checked contiguous extents cover each F32 access. Dense
            // binding applies view origins; the two fresh outputs never alias a
            // committed input state, and the entry initializes every element.
            unsafe {
                kernel
                    .allocate(
                        &inputs,
                        [
                            ValueSpec::dense::<f32>(&readout, owner.clone())?,
                            ValueSpec::dense::<f32>(&matrix, owner.clone())?,
                        ],
                        &[],
                        &(),
                        |i, o, _| {
                            Ok(GatedDelta128Args {
                                state: Global::new(i[0].dense::<f32>()?),
                                key: Global::new(i[1].dense::<f32>()?),
                                query: Global::new(i[2].dense::<f32>()?),
                                value: Global::new(i[3].dense::<f32>()?),
                                decay: Global::new(i[4].dense::<f32>()?),
                                beta: Global::new(i[5].dense::<f32>()?),
                                next: Global::new_mut(o[1].dense::<f32>()?),
                                output: Global::new_mut(o[0].dense::<f32>()?),
                                heads: heads as u64,
                            })
                        },
                    )
                    .await
            }
        })
        .await;
        match result {
            Ok([output, next]) => Ok(Some(step::record(output, next, inputs, recording)?)),
            Err(error) if kernel.entry_missing(&error) => Ok(None),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Err(error) if matches!(error.downcast_ref::<clumsy_kernels::MissingImage>(), Some(e) if e.0 == TRANSFORMER.name()) => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}

fn gated_delta_reduction(heads: usize, gpu: &clumsy_compute::launch::Gpu) -> Result<bool> {
    // Eager memory/readout products have fresh packed F32 matrix storage. Ask their actual reduction
    // owner whether it selects the fused forward's column tree, including the device's batch-grid limit.
    let layout = DynLayout::contiguous(&[1, heads, 128, 128])?;
    Ok(
        clumsy_kernels::reduce::PreparedReduce::new(&layout, &[1, heads, 1, 128])?
            .column_sum_plan::<f32>(gpu)
            .is_some(),
    )
}

fn delta_norm_reduction(rows: usize, gpu: &clumsy_compute::launch::Gpu) -> Result<bool> {
    // The eager squared and gradient products are freshly packed F32 [rows, 128]. Their alignment and
    // shape, not the BF16 input's physical origin, select the canonical consecutive-four reduction.
    let layout = DynLayout::contiguous(&[rows, 128])?;
    Ok(clumsy_kernels::reduce::PreparedReduce::new(&layout, &[rows, 1])?
        .column_sum_plan::<f32>(gpu)
        .is_some())
}

async fn delta_norm_forward(input: &Tensor, tokens: u32, heads: u32) -> Result<Tensor> {
    let owner = input.device().to_owned();
    let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_norm128_bf16_f32::TYPED);
    // SAFETY: admission or managed resolve checked the complete contiguous BF16 extent. Binding applies
    // its logical origin. The fresh head-major F32 output is disjoint and each row has one writer.
    let [output] = unsafe {
        kernel
            .allocate(
                &[input],
                [ValueSpec::dense::<f32>(
                    &[1, heads as usize, tokens as usize, 128],
                    owner.clone(),
                )?],
                &[],
                &(),
                |i, o, _| {
                    Ok(DeltaNormArgs {
                        input: Global::new(i[0].dense::<BF16>()?),
                        output: Global::new_mut(o[0].dense::<f32>()?),
                        tokens,
                        heads,
                    })
                },
            )
            .await?
    };
    Ok(output)
}

struct DeltaNorm128 {
    tokens: u32,
    heads: u32,
}
impl Operation for DeltaNorm128 {
    const KEY: &'static str = "clumsy.function.delta_norm128";
    const INPUTS: &'static [&'static str] = &["input"];
}
struct DeltaNormBackward {
    input: Saved,
    tokens: u32,
    heads: u32,
}
impl TensorOperation<1, 1> for DeltaNorm128 {
    type Output = Tensor;
    type Backward = DeltaNormBackward;
    fn resolve(&self, [input]: &[ValueSpec; 1], [gradient]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        anyhow::ensure!(
            self.tokens != 0
                && self.heads != 0
                && input.format == StorageFormat::Dense(DType::BF16)
                && input.layout.is_contiguous()
                && input
                    .layout
                    .dims()
                    .eq([1, self.tokens as usize, self.heads as usize, 128]),
            "delta norm128 requires contiguous dense BF16 input [1,N,H,128]"
        );
        anyhow::ensure!(
            gradient.as_ref().is_none_or(|g| g.dtype() == DType::F32),
            "delta norm128 requires F32 cotangents"
        );
        let dims = [1, self.heads as usize, self.tokens as usize, 128];
        Ok([OutputSpec {
            value: ValueSpec::dense::<f32>(&dims, input.owner.clone())?,
            cotangent: Some(GradientSpec::dense::<f32>(&dims, input.owner.clone())?),
        }])
    }
    async fn forward(
        self,
        [input]: &[Tensor; 1],
        cx: ForwardContext<'_>,
    ) -> Result<Forward<Tensor, DeltaNormBackward>> {
        let output = delta_norm_forward(input, self.tokens, self.heads).await?;
        cx.finish(output, |save| {
            Ok(DeltaNormBackward {
                input: save.input(0)?,
                tokens: self.tokens,
                heads: self.heads,
            })
        })
    }
}
impl Vjp<1, 1> for DeltaNormBackward {
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [gradient]: &[Option<&Tensor>; 1],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        if !needed {
            return Ok([Contribution::Unrequested]);
        }
        let Some(gradient) = gradient else {
            return Ok([Contribution::Zero]);
        };
        let input = cx.value(&self.input)?;
        let gradient = gradient.contiguous().await?;
        let owner = input.device().to_owned();
        let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_norm128_bf16_f32_backward::TYPED);
        // SAFETY: resolve fixes the primal and cotangent domains; the engine validates seed owner, shape and
        // dtype. The saved BF16 input retains its checked extent/origin and contiguous packs logical F32 seeds.
        // Each head-major seed row maps bijectively to a fresh token-major output row, disjoint from both inputs.
        let [output] = unsafe {
            kernel
                .allocate(
                    &[&input, &gradient],
                    [ValueSpec::dense::<f32>(
                        &[1, self.tokens as usize, self.heads as usize, 128],
                        owner.clone(),
                    )?],
                    &[],
                    &(),
                    |i, o, _| {
                        Ok(DeltaNormBackwardArgs {
                            input: Global::new(i[0].dense::<BF16>()?),
                            gradient: Global::new(i[1].dense::<f32>()?),
                            output: Global::new_mut(o[0].dense::<f32>()?),
                            tokens: self.tokens,
                            heads: self.heads,
                        })
                    },
                )
                .await?
        };
        Ok([Contribution::Value(output)])
    }
}
