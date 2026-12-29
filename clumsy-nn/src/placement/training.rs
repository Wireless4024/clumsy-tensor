//! Explicit canonical resident state; immutable replica caches never become masters.
use super::{
    Placement,
    Residency,
    ResidencyState,
};
use crate::{
    BackendInfo,
    DType,
    Result,
    Role,
    TensorMut,
    VarStore,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::bytes::from_le_bytes;

impl crate::Weight {
    /// Give a tied logical weight another name for [`crate::FullRank`] selection.
    /// Declare the tie while building the model. It neither renames the stored
    /// parameter nor adds an alias to the checkpoint.
    pub fn alias_for_selection(&self, alias: &str) -> Result<()> {
        crate::store::valid_name(alias)?;
        let super::weight::WeightValue::Logical { group, entry, .. } = &self.inner else {
            anyhow::bail!("selection aliases require a logical weight");
        };
        let mut runtime = group.placement.inner.runtime.try_borrow_mut()?;
        runtime.building()?;
        let name = runtime.entries[*entry].info.name.clone();
        ensure!(
            runtime.canonical(alias) == alias && !runtime.selection_aliases.contains_key(alias),
            "duplicate selection alias {alias}"
        );
        runtime.selection_aliases.insert(alias.into(), name);
        Ok(())
    }
}

impl Placement {
    /// Take the model's dense declaration to a mesh without materializing
    /// resident weights. The caller places the canonical parameters, not the
    /// constructor groups (which may mention the same weight many times).
    pub fn mesh_parameters(&self) -> Result<Box<[crate::mesh::Parameter]>> {
        let runtime = self.inner.runtime.try_borrow()?;
        runtime.ready()?;
        ensure!(
            runtime.training().is_none()
                && self.inner.lora.try_borrow()?.is_none()
                && runtime.pending_qat_scopes.is_none()
                && runtime.qat.is_none(),
            "mesh parameters require a dense declaration before materialization"
        );
        runtime
            .entries
            .iter()
            .map(|entry| {
                let info = &entry.info;
                ensure!(
                    info.role == Role::Parameter && info.encoding.is_none() && info.held.is_none(),
                    "{} is not a whole dense parameter",
                    info.name
                );
                let mut policy = info.policy.clone().unwrap_or_default();
                if let Some(selected) = &runtime.full_rank {
                    policy.enabled = selected.contains(&info.name);
                }
                Ok(crate::mesh::Parameter {
                    name: info.name.clone(),
                    dims: info.shape.as_slice().into(),
                    dtype: info.dtype,
                    policy,
                })
            })
            .collect()
    }

    /// Select full-rank weights after resolving the complete declaration and before
    /// materializing training state. Reject unmatched paths before any payload I/O.
    pub fn select_full_rank(&self, selection: &crate::FullRank) -> Result<()> {
        ensure!(
            self.inner.lora.try_borrow()?.is_none(),
            "full-rank selection excludes LoRA"
        );
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.ready()?;
        ensure!(runtime.training().is_none(), "training state is already materialized");
        ensure!(
            runtime.pending_qat_scopes.is_none() && runtime.qat.is_none(),
            "full-rank selection excludes QAT"
        );
        let inventory = runtime.entries.iter().map(|entry| {
            let info = &entry.info;
            let enabled = info.role == Role::Parameter
                && info.encoding.is_none()
                && info.policy.as_ref().is_none_or(|p| p.enabled);
            (&info.name, info.shape.as_slice(), enabled)
        });
        let aliases = runtime.aliases().chain(&runtime.selection_aliases);
        let selected = selection.resolve(inventory, aliases)?;
        runtime.full_rank = Some(selected);
        Ok(())
    }

    /// Select whole opted-in projection weights before declaring groups. Dense BF16/F32 targets require
    /// an explicit deployment encoding; original GGUF targets keep their individual formats.
    /// With no selection, restore the inference arithmetic of a native GGUF QAT export.
    pub fn configure_qat_projections(
        &self,
        selected: &[Box<str>],
        dense_format: Option<clumsy_compute::encoding::QuantizedFormat>,
    ) -> Result<()> {
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.building()?;
        ensure!(
            runtime.entries.is_empty(),
            "configure GGUF projections before declaring weights"
        );
        let training = !selected.is_empty();
        if let Some(format) = dense_format {
            ensure!(training, "a deployment encoding requires selected QAT projections");
            ensure!(
                !runtime.source.uses_gguf_layout()?,
                "dense-source QAT requires a non-GGUF base"
            );
            clumsy_tensor::Direct::validate(format)?;
        }
        let layout = if !training {
            runtime.source.qat_layout()?
        } else {
            ensure!(
                dense_format.is_some() || runtime.source.is_original_gguf(),
                "QAT target {:?} requires an original GGUF",
                selected[0]
            );
            Some(crate::model::archive::qat::Layout {
                selected: Default::default(),
                packed_decode: runtime.source.is_gguf(),
                base_sha256: None,
            })
        };
        if !training && let Some(qat) = &layout {
            ensure!(
                qat.base_sha256.is_none() && !qat.selected.is_empty(),
                "trainable-only weights require the original GGUF"
            );
            for name in &qat.selected {
                let info = runtime
                    .schema
                    .as_ref()
                    .context("missing GGUF schema")?
                    .state_info(name)?;
                ensure!(info.name == *name, "GGUF projection must be canonical: {name}");
                ensure!(
                    info.encoding.is_some_and(|f| f.is_ggml()) && info.dtype == DType::BF16 && info.shape.len() == 2,
                    "expected a packed BF16 GGUF projection: {name}"
                );
            }
        }
        let mut pending = std::collections::BTreeSet::new();
        for scope in selected {
            ensure!(pending.insert(scope.clone()), "duplicate QAT projection {scope}");
        }
        runtime.qat = layout;
        runtime.dense_qat_format = dense_format;
        runtime.pending_qat_scopes = training.then_some(pending);
        Ok(())
    }
    /// Whether [`Self::materialize_training`] returns a partial state: LoRA
    /// factors or selected QAT masters, whose frozen base stays in the source.
    /// Such a state does not reload as a model by itself.
    pub fn trains_partial_state(&self) -> Result<bool> {
        Ok(self
            .inner
            .lora
            .try_borrow()
            .context("adapter materialization is busy")?
            .is_some()
            || self
                .inner
                .runtime
                .try_borrow()
                .context("placement store is borrowed")?
                .pending_qat_scopes
                .is_some())
    }
    /// With `configure_lora`, materialize resident immutable checkpoint weights
    /// and return only the F32 factors used by the selected projections: fresh
    /// ones, or the values `set_lora_factors` supplied.
    /// With projection QAT, return only the selected masters (source dtype for a
    /// dense base, BF16 for GGUF) with F32 gradients. Other weights stay frozen.
    /// Otherwise materialize all declared protected weights into an ordinary training
    /// VarStore on their resolved owners. Resident AND deferred groups are loaded
    /// explicitly. Dense BF16/F32/F64 parameters are tracked unless frozen by
    /// [`Self::select_full_rank`]; encoded parameters remain frozen. Groups retain
    /// the exact canonical training values, not stale copies.
    ///
    /// Call after resolve and before any acquisition or concurrent loader setup.
    /// Each canonical state needs one owner; tied cross-owner replicas and streamed
    /// training require a separate authority/writeback policy and are rejected
    /// before payload work. Repeating this call returns the same state identities.
    /// Budgets cover weights/staging, not activations, gradients or optimizer state.
    /// Save QAT projections through the QAT exporter, other updates through
    /// the returned VarStore, not immutable source export.
    /// Parameters must stay unchanged until every graph using their old values is done.
    #[allow(clippy::await_holding_refcell_ref)] // One exclusive materialization owns source/staging state until canonical values are published.
    pub async fn materialize_training(&self) -> Result<VarStore> {
        clumsy_tensor::reject_capture("resident training materialization inside capture")?;
        if let Some(lora) = self
            .inner
            .lora
            .try_borrow_mut()
            .context("adapter materialization is busy")?
            .as_mut()
        {
            return lora.materialize(self, super::lora::Materialization::Training).await;
        }
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.ready()?;
        let selective = runtime.pending_qat_scopes.is_some();
        ensure!(
            selective || (!runtime.source.is_gguf() && runtime.qat.is_none()),
            "GGUF base weights cannot be trained without selected projections"
        );
        ensure!(
            !runtime
                .source
                .hf_fp8_config()
                .is_some_and(crate::HfFp8Config::is_tensorwide),
            "HF tensorwide FP8 training materialization cannot preserve its activation policy in native state"
        );
        if let Some(store) = runtime.training() {
            return Ok(store.clone());
        }
        let store = VarStore::for_training()?;
        ensure!(
            runtime
                .groups
                .iter()
                .all(|g| g.residency != Residency::Streamed && g.active == 0),
            "resident training requires inactive protected groups, not streamed residency"
        );
        ensure!(
            matches!(runtime.mode, super::Mode::Synchronous),
            "resident training materialization uses the synchronous source path, not a concurrent immutable loader"
        );
        ensure!(
            runtime.blocks.iter().all(|block| !block.packed),
            "packed blocks are immutable inference weights; omit weight_blocks for training"
        );
        ensure!(
            runtime
                .blocks
                .iter()
                .all(|block| block.replica.tensor.is_none() && block.replica.state == ResidencyState::Absent),
            "select resident training before acquiring immutable replicas"
        );
        let mut owners = vec![None; runtime.entries.len()];
        for group in &runtime.groups {
            for &entry in &group.members {
                ensure!(
                    owners[entry].is_none_or(|owner| owner == group.owner),
                    "canonical state {} has conflicting training owners; tied mutable state cannot use independent replicas",
                    runtime.entries[entry].info.name
                );
                owners[entry] = Some(group.owner);
            }
        }
        let owners = owners
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .context("training state is outside any group")?;
        for entry in &runtime.entries {
            let info = &entry.info;
            ensure!(
                info.role != Role::Buffer,
                "mutable runtime buffers are not weight-group state"
            );
            ensure!(
                info.role != Role::Parameter
                    || info.encoding.is_some()
                    || matches!(info.dtype, DType::BF16 | DType::F32 | DType::F64),
                "resident trainable parameter {} requires BF16/F32/F64 storage; encoded parameters remain frozen",
                info.name
            );
        }
        // Reuse the configured bounded staging allocation. Publishing happens only
        // after every tensor, alias, policy, group and generation check succeeds.
        let result = async {
            runtime.source.check_generation().await?;
            let mut values = Vec::with_capacity(runtime.entries.len());
            let mut allocated = vec![0u64; self.inner.owners.len()];
            for (entry, &owner) in owners.iter().enumerate() {
                let block = runtime.entries[entry].slots[owner]
                    .context("training weight has no allocation")?
                    .block;
                let info = runtime.entries[entry].info.clone();
                let source = runtime.entries[entry].source.clone();
                let device = &self.inner.owners[owner].device;
                let count = source.len();
                let resident_bytes = runtime.blocks[block].bytes as u64;
                let master = runtime.entries[entry].master_bytes.is_some();
                let remaining = runtime.cache.budgets[owner] - allocated[owner] - resident_bytes;
                if info.encoding.is_none() {
                    // Dense variables allocate outside the pool and cannot reuse
                    // idle encoded storage left by a previous projection.
                    runtime.cache.pools[owner].trim_to(usize::try_from(remaining)?);
                }
                let mut bytes = std::mem::take(&mut runtime.cache.source_buffer);
                let read = async {
                    if bytes.len() < count {
                        crate::model::archive::resize_scratch(&mut bytes, count)?;
                    }
                    runtime.source.read_value_at(&source, &mut bytes, 0).await
                }
                .await;
                let loaded = async {
                    read?;
                    if let Some(encoding) = info.encoding {
                        let available = usize::try_from(runtime.cache.budgets[owner] - allocated[owner])?;
                        let value = runtime.cache.pools[owner]
                            .load_bytes(
                                &bytes[..count],
                                clumsy_tensor::StorageFormat::Encoded(encoding),
                                &info.shape,
                                device,
                                available,
                            )
                            .await?
                            .with_dequant_dtype(info.dtype)?;
                        if master {
                            let dense = clumsy_tensor::quantized::dequantize::<crate::BF16>(&value).await?;
                            let variable = TensorMut::copy(&dense).await?;
                            let mut info = info.clone();
                            info.encoding = None;
                            info.gradient_dtype = Some(DType::F32);
                            return store.insert_state(&info, crate::store::Entry::Parameter(variable), true);
                        }
                        if selective {
                            return Ok(value);
                        }
                        let entry = if info.role == Role::Parameter {
                            crate::store::Entry::EncodedParameter(value)
                        } else {
                            crate::store::Entry::Constant(value)
                        };
                        store.insert_state(&info, entry, false)
                    } else if master {
                        let variable =
                            TensorMut::from_le_bytes(&bytes[..count], info.dtype, &info.shape, device).await?;
                        let mut info = info.clone();
                        info.gradient_dtype = Some(DType::F32);
                        store.insert_state(&info, crate::store::Entry::Parameter(variable), true)
                    } else if selective {
                        from_le_bytes(&bytes[..count], info.dtype, &info.shape, device).await
                    } else if info.role == Role::Parameter {
                        let value = TensorMut::from_le_bytes(&bytes[..count], info.dtype, &info.shape, device).await?;
                        let tracked = runtime
                            .full_rank
                            .as_ref()
                            .is_none_or(|names| names.contains(&info.name));
                        let value = if tracked {
                            value.with_grad_dtype(info.gradient_dtype.unwrap_or(info.dtype))?
                        } else {
                            value
                        };
                        store.insert_state(&info, crate::store::Entry::Parameter(value), tracked)
                    } else {
                        store.insert_state(
                            &info,
                            crate::store::Entry::Constant(
                                from_le_bytes(&bytes[..count], info.dtype, &info.shape, device).await?,
                            ),
                            false,
                        )
                    }
                }
                .await;
                runtime.cache.source_buffer = bytes;
                let value = loaded.with_context(|| format!("resident state {}", info.name))?;
                allocated[owner] += resident_bytes;
                if master && info.encoding.is_some() {
                    // The temporary encoded projection has returned to the
                    // pool. Keep only idle space that fits beside the masters.
                    runtime.cache.pools[owner].trim_to(usize::try_from(remaining)?);
                }
                runtime.cache.charge(owner, allocated[owner])?;
                values.push((block, value));
            }
            for (alias, target) in runtime.aliases() {
                if store.contains(target)? {
                    store.alias(alias.clone(), target)?;
                }
            }
            let registry = store.group_registry();
            for group in self.groups()?.into_iter().filter(|_| !selective) {
                let declaration = registry.begin(&group.id, group.kind)?;
                for member in group.members {
                    declaration.scope.member(member)?;
                }
                declaration.complete()?;
            }
            runtime.source.check_generation().await?;
            Ok::<_, crate::Error>(values)
        }
        .await;
        let values = match result {
            Ok(values) => values,
            Err(error) => {
                runtime.failure = Some(format!("resident training load: {error:#}"));
                return Err(error);
            }
        };
        for (block, value) in values {
            runtime.publish(block, value);
        }
        runtime.loaded_groups = runtime.groups.len() as u64;
        let store = store.into_existing();
        runtime.mode = super::Mode::Training(store.clone());
        Ok(store)
    }
}
