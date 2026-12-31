//! A logical parameter and its views in a mesh program.
use std::rc::Rc;

use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::mesh::{
    Declared,
    GradientPlacement,
    InputBinding,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    RegionInputs,
    SemanticPlan,
    Spread,
    ValueLabel,
};
use clumsy_tensor::{
    QuantizedFormat,
    QuantizedType,
    StorageFormat,
};

use super::ranges;
use crate::store::{
    Entry,
    valid_name,
};
use crate::{
    DType,
    DTypeCapabilities,
    Device,
    Held,
    ParameterPolicy,
    Result,
    Role,
    SourceArchive,
    StateInfo,
    Tensor,
    TensorMut,
    VarStore,
};

/// The canonical weight before choosing a mesh. `policy.enabled` is the resolved training
/// selection: a frozen parameter is neither a gradient leaf nor an optimizer update.
#[derive(Clone, Debug, PartialEq)]
pub struct Parameter {
    pub name: Rc<str>,
    pub dims: Box<[usize]>,
    pub dtype: DType,
    pub policy: ParameterPolicy,
}

/// One checked declaration shared by loading, the region and its backward pass.
#[derive(Clone, Debug)]
pub struct PlacedParameter {
    parameter: Parameter,
    format: StorageFormat,
    storage: MeshLayout,
    gradient: GradientPlacement,
    compute: MeshLayout,
}

/// The parts at one coordinate. Absence is distinct from holding an empty tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalParameter {
    /// Persistent weights. Normally the updater owns these same ranges.
    pub storage: Option<Held>,
    /// Complete gradient before any return to storage.
    pub gradient: Option<Held>,
    /// Ranges stepped here, also the ownership of the optimizer state.
    pub update: Option<Held>,
    /// The view used by the region. This need not have any local persistent state.
    pub compute: Option<Held>,
}

impl Parameter {
    /// Each element of a selected weight has one updater. Pin or shard each
    /// nontrivial storage axis, or give replicated storage a ZeRO-1 or
    /// ZeRO-2 update cut. Both cuts require every gang. For ZeRO-3 use
    /// the same shard for storage and `Via`, with replicated compute.
    pub fn place(
        self,
        storage: MeshLayout,
        gradient: GradientPlacement,
        compute: MeshLayout,
    ) -> Result<PlacedParameter> {
        valid_name(&self.name)?;
        self.policy.validate(&self.dims)?;
        let placed = PlacedParameter {
            format: StorageFormat::Dense(self.dtype),
            parameter: self,
            storage,
            gradient,
            compute,
        };
        let input = placed.declared();
        input
            .check()
            .map_err(|fault| anyhow::anyhow!("invalid placement of {}: {fault:?}", placed.parameter.name))?;
        // Explicit bindings can train independent copies. A placed parameter
        // requires a single updater even when it steps storage directly.
        if input.tracked
            && let Some(axis) = placed.storage.replicated_axis()
            && placed.gradient.update_shard().is_none()
        {
            anyhow::bail!(
                "{} would have more than one updater along {axis}",
                placed.parameter.name
            );
        }
        Ok(placed)
    }
}

impl PlacedParameter {
    pub fn parameter(&self) -> &Parameter {
        &self.parameter
    }

    /// Encode this frozen BF16 matrix by whole rows when loading it. Q8_0
    /// changes the effective weights; it is not a lossless BF16 packing.
    pub fn encode_frozen_rows(&mut self) -> Result<()> {
        let p = &self.parameter;
        let format = QuantizedFormat::Q8_0;
        ensure!(QuantizedType::has_decoder(format, DType::BF16), "Q8_0 requires ggml");
        ensure!(p.dtype == DType::BF16, "Q8_0 requires BF16 source rows");
        let mut input = self.declared();
        input.label.format = StorageFormat::Encoded(format);
        input
            .check()
            .map_err(|fault| anyhow::anyhow!("invalid frozen Q8_0 rows of {}: {fault:?}", p.name))?;
        self.format = input.label.format;
        Ok(())
    }

    /// Use this input in `dry_run`. The region sees the compute view, while `follow`
    /// takes storage and `Run::backward` returns the retained gradient.
    pub fn declared(&self) -> Declared {
        Declared {
            label: ValueLabel {
                layout: self.storage.clone(),
                dims: self.parameter.dims.clone(),
                format: self.format,
            },
            tracked: self.parameter.policy.enabled,
            binding: Some(InputBinding {
                name: self.parameter.name.as_ref().into(),
                gradient: self.gradient.clone(),
                compute: self.compute.clone(),
            }),
        }
    }

    fn view(&self, coord: MeshCoord, layout: &MeshLayout) -> Result<Option<Held>> {
        layout
            .holds(coord)
            .then(|| ranges(layout, &self.parameter.dims, coord))
            .transpose()
    }

    pub fn local(&self, coord: MeshCoord) -> Result<LocalParameter> {
        self.storage.mesh().check(coord)?;
        let view = |layout| self.view(coord, layout);
        Ok(LocalParameter {
            storage: view(&self.storage)?,
            gradient: self.gradient.layout(&self.storage).map(view).transpose()?.flatten(),
            update: if self.parameter.policy.enabled {
                view(self.gradient.update_shard().unwrap_or(&self.storage))?
            } else {
                None
            },
            compute: view(&self.compute)?,
        })
    }

    /// Load a dense, whole source parameter directly into this seat's packed
    /// storage. The same row-major runs used for checkpoint overlap cover
    /// section-major projections as well as cuts across matrix columns.
    pub async fn load_dense(
        &self,
        coord: MeshCoord,
        model: &VarStore,
        source: &mut SourceArchive<'_>,
        device: &Device,
    ) -> Result<()> {
        let p = &self.parameter;
        let info = source.tensor(&p.name)?;
        ensure!(
            info.shape == p.dims && info.tensor_dtype()? == p.dtype,
            "dense source does not match {}",
            p.name
        );
        let file = source.range(&p.name)?;
        self.load(coord, model, async |held| {
            let dims = held.dims();
            let mut bytes = vec![0; StorageFormat::Dense(p.dtype).bytes_for_shape(&dims)?];
            let width = p.dtype.size_in_bytes();
            let mut runs = Vec::new();
            held.runs(&Held::entire(&p.dims), |at, from, len| {
                runs.push((at * width, from * width..(from + len) * width));
            });
            for (to, from) in runs {
                source
                    .read_owned_range_at(&file.subrange(from)?, &mut bytes, to)
                    .await?;
            }
            TensorMut::from_le_bytes(&bytes, p.dtype, &dims, device).await
        })
        .await
    }

    /// Request only the ranges that live here. A coordinate that merely computes on the
    /// weight never calls `read` or registers an optimizer parameter for it.
    pub async fn load(
        &self,
        coord: MeshCoord,
        model: &VarStore,
        read: impl AsyncFnOnce(&Held) -> Result<TensorMut>,
    ) -> Result<()> {
        self.storage.mesh().check(coord)?;
        let Some(held) = self.view(coord, &self.storage)? else {
            return Ok(());
        };
        let p = &self.parameter;
        let dense = read(&held).await?;
        let value = match self.format {
            StorageFormat::Dense(_) => Entry::Parameter(dense),
            StorageFormat::Encoded(format) => {
                Entry::EncodedParameter(clumsy_tensor::quantized::quantize_direct(&dense, format).await?)
            }
        };
        let gradient_dtype = if p.policy.enabled {
            StorageFormat::Dense(p.dtype).default_gradient_dtype()
        } else {
            None
        };
        let info = StateInfo {
            name: p.name.clone(),
            role: Role::Parameter,
            dtype: p.dtype,
            shape: held.dims(),
            encoding: value.tensor().quantization(),
            policy: Some(p.policy.clone()),
            gradient_dtype,
            held: Some(held),
        };
        model.insert_state(&info, value, p.policy.enabled)?;
        Ok(())
    }
}

/// Named inputs are stored state, unlike samples that the surviving gangs
/// can divide up again. A replicated weight with partitioned moments still
/// needs every update owner, even though every gang can run the forward pass.
pub(super) fn check_owners(plan: &SemanticPlan, replicas: &[u32]) -> Result<()> {
    let axis = MeshAxis::Replica;
    if replicas.len() == plan.mesh().extent(axis) as usize {
        return Ok(());
    }
    for input in 0..plan.inputs() {
        let Some(binding) = plan.binding(input) else {
            continue;
        };
        let stored = &plan.values()[input].label.layout;
        let storage = binding.gradient.update_shard().unwrap_or(stored);
        // A named shard has a nonempty, distinct piece on every holder.
        // Only a copy or a surviving pin can tolerate an absent replica.
        ensure!(
            storage.spread(axis) == Some(&Spread::Replica)
                || storage.pinned(axis).is_some_and(|owner| replicas.contains(&owner)),
            "no remaining owner of {} range on sealed replicas {replicas:?}",
            binding.name
        );
    }
    Ok(())
}

// Reports a wrong binding as the refusal of a gang, which `wasm32` leaves out.
#[cfg(not(target_arch = "wasm32"))]
/// Supply a region's named inputs from the store and the other inputs (samples, for
/// example) from `operand`. Check the actual ranges, not just the tensor dimensions:
/// equal-sized shards are not interchangeable. A parameter without declared ranges
/// is a whole value. Invalid bindings are refusals; errors from `operand` pass through.
pub fn inputs<P: RegionInputs<Option<Tensor>>>(
    plan: &SemanticPlan,
    coord: MeshCoord,
    model: &VarStore,
    mut operand: impl FnMut(usize) -> Result<Option<Tensor>>,
) -> Result<P> {
    // Validate the entire binding before asking the caller to read any samples.
    let mut inputs = super::refusing(stored_inputs::<P>(plan, coord, model))?;
    for (index, input) in inputs.as_mut().iter_mut().enumerate() {
        if plan.binding(index).is_none() {
            *input = operand(index)?;
        }
    }
    Ok(inputs)
}

fn stored_inputs<P: RegionInputs<Option<Tensor>>>(
    plan: &SemanticPlan,
    coord: MeshCoord,
    model: &VarStore,
) -> Result<P> {
    plan.mesh().check(coord)?;
    let mut inputs =
        P::try_from(vec![None; plan.inputs()]).map_err(|_| anyhow::anyhow!("expected {} inputs", plan.inputs()))?;
    for (index, input) in inputs.as_mut().iter_mut().enumerate() {
        let Some(binding) = plan.binding(index) else {
            continue;
        };
        *input = stored_input(model, &binding.name, &plan.values()[index], coord)
            .with_context(|| format!("input {index} at {coord}"))?;
    }
    Ok(inputs)
}

fn stored_input(
    model: &VarStore,
    name: &str,
    stored: &clumsy_tensor::mesh::PlannedValue,
    coord: MeshCoord,
) -> Result<Option<Tensor>> {
    if !stored.label.layout.holds(coord) {
        ensure!(!model.contains(name)?, "{name} stored outside its placement");
        return Ok(None);
    }
    if let StorageFormat::Encoded(_) = stored.label.format {
        let expected = super::held(&stored.label, coord)?;
        let tensor = model.frozen_encoded(name, &expected)?;
        ensure!(
            !stored.tracked && tensor.format() == stored.label.format,
            "encoded binding mismatch for {name}"
        );
        return Ok(Some(tensor));
    }
    let variable = model.named_parameter(name)?;
    check_variable(&variable, name, stored, coord)?;
    Ok(Some(variable.tensor().clone()))
}

pub(super) fn check_variable(
    variable: &crate::NamedVar,
    name: &str,
    stored: &clumsy_tensor::mesh::PlannedValue,
    coord: MeshCoord,
) -> Result<()> {
    ensure!(variable.name() == name, "{name} is not a canonical name");
    let expected = super::held(&stored.label, coord)?;
    let matches = match variable.held() {
        Some(held) => held == &expected,
        None => !expected.is_cut() && variable.whole_dims() == expected.whole(),
    };
    ensure!(matches, "wrong ranges of {name}");
    ensure!(
        variable.policy().enabled == stored.tracked,
        "selection mismatch for {name}"
    );
    ensure!(
        variable.tensor().format() == stored.label.format,
        "format mismatch for {name}"
    );
    Ok(())
}
