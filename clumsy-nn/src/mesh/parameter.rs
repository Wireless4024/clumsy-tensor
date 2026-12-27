//! A logical parameter and the three views of it in a mesh program.
use std::rc::Rc;

use anyhow::ensure;
use clumsy_tensor::StorageFormat;
use clumsy_tensor::mesh::{
    Declared,
    InputBinding,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    SemanticPlan,
    Spread,
    ValueLabel,
};

use super::ranges;
use crate::store::{
    Entry,
    valid_name,
};
use crate::{
    DType,
    DTypeCapabilities,
    Held,
    ParameterPolicy,
    Result,
    Role,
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
    storage: MeshLayout,
    gradient: Option<MeshLayout>,
    compute: MeshLayout,
}

/// The parts at one coordinate. Absence is distinct from holding an empty tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalParameter {
    /// Persistent weights and, when selected, the corresponding update and moments.
    pub storage: Option<Held>,
    /// The complete gradient at the boundary between computation and return to storage.
    pub gradient: Option<Held>,
    /// The view used by the region. This need not have any local persistent state.
    pub compute: Option<Held>,
}

impl Parameter {
    /// Each element of a selected weight has one updater. Pin or shard each nontrivial
    /// storage axis; replicas belong in `compute` or `gradient`. A frozen weight can be
    /// stored in replicas and has no gradient layout.
    /// This cannot distribute a trained weight across gangs: their replica axis only
    /// carries the sum of input gradients. Use [`InputBinding`] with replicated storage
    /// for data parallelism where each gang steps its own copy.
    pub fn place(
        self,
        storage: MeshLayout,
        gradient: Option<MeshLayout>,
        compute: MeshLayout,
    ) -> Result<PlacedParameter> {
        valid_name(&self.name)?;
        self.policy.validate(&self.dims)?;
        let placed = PlacedParameter {
            parameter: self,
            storage,
            gradient,
            compute,
        };
        let input = placed.declared();
        input
            .check()
            .map_err(|fault| anyhow::anyhow!("invalid placement of {}: {fault:?}", placed.parameter.name))?;
        for axis in MeshAxis::ALL {
            ensure!(
                !input.tracked
                    || placed.storage.mesh().extent(axis) == 1
                    || placed.storage.spread(axis) != Some(&Spread::Replica),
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

    /// Use this input in `dry_run`. The region sees the compute view, while `follow`
    /// takes the storage view and `Run::backward` returns its cotangent there.
    pub fn declared(&self) -> Declared {
        Declared {
            label: ValueLabel {
                layout: self.storage.clone(),
                dims: self.parameter.dims.clone(),
                format: StorageFormat::Dense(self.parameter.dtype),
            },
            tracked: self.parameter.policy.enabled,
            binding: Some(InputBinding {
                name: self.parameter.name.as_ref().into(),
                gradient: self.gradient.clone(),
                compute: self.compute.clone(),
            }),
        }
    }

    pub fn local(&self, coord: MeshCoord) -> Result<LocalParameter> {
        self.storage.mesh().check(coord)?;
        let view = |layout: &MeshLayout| {
            layout
                .holds(coord)
                .then(|| ranges(layout, &self.parameter.dims, coord))
                .transpose()
        };
        Ok(LocalParameter {
            storage: view(&self.storage)?,
            gradient: self.gradient.as_ref().map(view).transpose()?.flatten(),
            compute: view(&self.compute)?,
        })
    }

    /// Request only the ranges that live here. A coordinate that merely computes on the
    /// weight never calls `read` or registers an optimizer parameter for it.
    pub async fn load(
        &self,
        coord: MeshCoord,
        model: &VarStore,
        read: impl AsyncFnOnce(&Held) -> Result<TensorMut>,
    ) -> Result<()> {
        let Some(held) = self.local(coord)?.storage else {
            return Ok(());
        };
        let p = &self.parameter;
        let value = read(&held).await?;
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
            encoding: None,
            policy: Some(p.policy.clone()),
            gradient_dtype,
            held: Some(held),
        };
        model.insert_state(&info, Entry::Parameter(value), p.policy.enabled)?;
        Ok(())
    }
}

/// Supply a region's named inputs from the store and the other inputs (samples, for
/// example) from `operand`. Check the actual ranges, not just the tensor dimensions:
/// equal-sized shards are not interchangeable. A parameter without declared ranges
/// is a whole value. Invalid bindings are refusals; errors from `operand` pass through.
pub fn inputs<const I: usize>(
    plan: &SemanticPlan,
    coord: MeshCoord,
    model: &VarStore,
    mut operand: impl FnMut(usize) -> Result<Option<Tensor>>,
) -> Result<[Option<Tensor>; I]> {
    // Validate the entire binding before asking the caller to read any samples.
    let mut inputs = super::refusing(stored_inputs::<I>(plan, coord, model))?;
    for (index, input) in inputs.iter_mut().enumerate() {
        if plan.binding(index).is_none() {
            *input = operand(index)?;
        }
    }
    Ok(inputs)
}

fn stored_inputs<const I: usize>(
    plan: &SemanticPlan,
    coord: MeshCoord,
    model: &VarStore,
) -> Result<[Option<Tensor>; I]> {
    plan.mesh().check(coord)?;
    ensure!(plan.inputs() == I, "expected {} inputs, got {I}", plan.inputs());
    let mut inputs = [const { None }; I];
    for (index, input) in inputs.iter_mut().enumerate() {
        let Some(binding) = plan.binding(index) else {
            continue;
        };
        let name = &*binding.name;
        let stored = &plan.values()[index];
        if !stored.label.layout.holds(coord) {
            ensure!(!model.contains(name)?, "{coord} stores {name} outside its placement");
            continue;
        }
        let variable = model.named_parameter(name)?;
        check_variable(&variable, name, stored, coord)?;
        *input = Some(variable.tensor().clone());
    }
    Ok(inputs)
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
    ensure!(matches, "{coord} holds the wrong ranges of {name}");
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
