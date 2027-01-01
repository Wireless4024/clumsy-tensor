//! Bind a gang's inputs to the state held by each coordinate.
use crate::{
    Result,
    Tensor,
    VarStore,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::StorageFormat;
use clumsy_tensor::mesh::{
    MeshAxis,
    MeshCoord,
    RegionInputs,
    SemanticPlan,
    Spread,
};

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
