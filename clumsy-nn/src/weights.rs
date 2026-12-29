//! Strict resident construction. The caller chooses the interpretation, store and device.
use crate::{
    Backend,
    DType,
    Device,
    Initialization,
    Request,
    Result,
    Role,
    SourceArchive,
    Tensor,
    TensorMut,
    VarStore,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::StorageFormat;
use std::{
    cell::RefCell,
    collections::BTreeSet,
    rc::Rc,
};

#[derive(Clone)]
pub(crate) struct Weights<'a> {
    source: Rc<RefCell<SourceArchive<'a>>>,
    store: VarStore,
    device: Device,
    present: Rc<RefCell<BTreeSet<Rc<str>>>>,
    import: Import,
}
#[derive(Clone)]
enum Import {
    Plain,
    Cast(DType, DType),
    #[cfg(feature = "ggml")]
    Gguf(Rc<crate::SavedState>),
}
impl<'a> Weights<'a> {
    pub(crate) fn new(source: SourceArchive<'a>, store: VarStore, device: Device) -> Self {
        Self {
            source: Rc::new(RefCell::new(source)),
            store,
            device,
            present: Rc::new(RefCell::new(BTreeSet::new())),
            import: Import::Plain,
        }
    }
    pub(crate) fn with_cast(mut self, from: DType, to: DType) -> Self {
        self.import = Import::Cast(from, to);
        self
    }
    #[cfg(feature = "ggml")]
    pub(crate) fn gguf(source: SourceArchive<'a>, store: VarStore, device: Device) -> Result<Self> {
        let saved = source.saved_state()?;
        Ok(Self {
            import: Import::Gguf(saved),
            ..Self::new(source, store, device)
        })
    }
    fn format(&self, request: &Request<'_>, physical: &crate::SourceTensor) -> Result<StorageFormat> {
        let source_dtype = match &self.import {
            #[cfg(feature = "ggml")]
            Import::Gguf(saved) => {
                let info = saved.state_info(request.name)?;
                ensure!(info.shape == request.shape, "GGUF shape mismatch for {}", request.name);
                if let Some(format) = info.encoding {
                    ensure!(
                        request.role != Role::Buffer,
                        "encoded GGUF mutable buffers are not implemented"
                    );
                    clumsy_tensor::QuantizedType::new(format, request.dtype)?;
                } else {
                    ensure!(info.dtype == request.dtype, "GGUF dtype mismatch for {}", request.name);
                }
                return Ok(info.storage_format());
            }
            Import::Cast(from, to)
                if request.dtype == *to && physical.dtype == crate::checkpoint::file_dtype(*from)? =>
            {
                *from
            }
            _ => request.dtype,
        };
        let (dtype, shape) = crate::checkpoint::file_layout(source_dtype, request.shape)?;
        ensure!(
            physical.dtype == dtype && physical.shape.as_ref() == shape,
            "plain-weight dtype/shape mismatch for {}; encoded interpretation requires an explicit representation schema",
            request.name
        );
        Ok(StorageFormat::Dense(source_dtype))
    }
    // A positive presence query can change a constructor without reading a value.
    // Retain that state before publishing a self-contained Model, as LoRA discovery
    // already does. Direct contains remains header-only; untouched values stay absent.
    pub(crate) async fn retain_presence(&self) -> Result<()> {
        let names = self
            .present
            .try_borrow()
            .context("source presence is borrowed")?
            .clone();
        for name in &names {
            self.get_existing(name).await?;
        }
        Ok(())
    }
}
impl crate::BackendInfo for Weights<'_> {
    fn weight_bindings(&self) -> Rc<crate::StateAliases> {
        self.source.borrow().weight_bindings()
    }
    fn group_registry(&self) -> crate::ResidencyGroups {
        self.store.group_registry()
    }
    fn group_member(&self, name: &str) -> Result<Option<Rc<str>>> {
        self.store.group_member(name)
    }
    fn contains(&self, name: &str) -> Result<bool> {
        let present = self
            .source
            .try_borrow()
            .context("weight source is borrowed")?
            .tensors()
            .get_key_value(name)
            .map(|(name, _)| name.clone());
        if let Some(name) = present {
            self.present
                .try_borrow_mut()
                .context("source presence is borrowed")?
                .insert(name);
            return Ok(true);
        }
        self.store.contains(name)
    }
    fn get_metadata(&self, key: &str) -> Result<Option<Rc<str>>> {
        crate::BackendInfo::get_metadata(&self.store, key)
    }
    fn set_metadata(&self, key: &str, value: String) -> Result<()> {
        self.store.put_metadata(key, value)
    }
}
impl Backend for Weights<'_> {
    #[allow(clippy::await_holding_refcell_ref)] // Archive I/O reuses scratch whose borrowed bytes must remain live through import.
    async fn get(&self, request: &Request<'_>, _: Option<Initialization<'_>>) -> Result<Tensor> {
        ensure!(
            request.device.as_ref().same_device(&self.device.as_ref()),
            "weight execution owner mismatch for {}",
            request.name
        );
        crate::store::valid_name(request.name)?;
        if let Some(value) = self.store.existing(request)? {
            return Ok(value);
        }
        let (name, format) = {
            let source = self.source.try_borrow().context("weight source is borrowed")?;
            let (name, info) = source.tensor_entry(request.name)?;
            (name.clone(), self.format(request, info)?)
        };
        // Only a validated source hit can reach this import. Layer hints and
        // random initialization are never used to hide a missing checkpoint value.
        let value = {
            let mut source = self.source.try_borrow_mut().context("weight source is borrowed")?;
            let bytes = source.bytes(request.name).await?;
            let value = match format {
                StorageFormat::Encoded(format) => {
                    let value = clumsy_tensor::quantized::from_encoded_format(format, bytes, &self.device)
                        .await?
                        .reshape(request.shape)?
                        .with_dequant_dtype(request.dtype)?;
                    if request.role == Role::Constant {
                        return self.store.insert_named_constant(name, value);
                    }
                    let value = self.store.insert_quantized_parameter(&name, value)?;
                    if let Some(policy) = &request.policy {
                        self.store.declare_parameter_policy(&name, policy.clone())?;
                    }
                    return Ok(value);
                }
                StorageFormat::Dense(dtype) if dtype == request.dtype => {
                    TensorMut::from_le_bytes(bytes, dtype, request.shape, &self.device).await?
                }
                StorageFormat::Dense(dtype) => {
                    TensorMut::from_le_bytes_cast(bytes, dtype, request.dtype, request.shape, &self.device).await?
                }
            };
            // Plain training imports explicitly match the requested gradient
            // dtype. GGUF dense values use the store's ordinary leaf convention.
            if self.store.tracks_gradients()
                && request.role == Role::Parameter
                && matches!(self.import, Import::Plain | Import::Cast(..))
            {
                value.with_grad_dtype(request.dtype)?
            } else {
                value
            }
        };
        if request.role == Role::Constant {
            let value = value.into_tensor();
            crate::store::validate(&value, request)?;
            self.store.insert_named_constant(name, value)
        } else {
            self.store.insert_requested(name, value, request)
        }
    }
    async fn get_existing(&self, name: &str) -> Result<Tensor> {
        if self.store.contains(name)? {
            let value = self.store.get(name)?;
            ensure!(
                value.device().same_device(&self.device.as_ref()),
                "weight execution owner mismatch for {name}"
            );
            return Ok(value);
        }
        let (shape, dtype) = match &self.import {
            #[cfg(feature = "ggml")]
            Import::Gguf(saved) => {
                let info = saved.state_info(name)?;
                (
                    info.shape.clone(),
                    info.encoding.map_or(info.dtype, |format| format.value_dtype()),
                )
            }
            import => {
                let source = self.source.try_borrow().context("weight source is borrowed")?;
                let info = source.tensor(name)?;
                let dtype = if let Import::Cast(_, to) = import {
                    *to
                } else {
                    info.tensor_dtype()?
                };
                (info.shape.to_vec(), dtype)
            }
        };
        // Raw files have no state roles. A first shape-free access defaults to an
        // parameter; explicit buffer requests must declare their role first.
        self.get(
            &Request {
                name,
                shape: &shape,
                dtype,
                device: &self.device,
                role: Role::Parameter,
                policy: None,
            },
            None,
        )
        .await
    }
    async fn get_mutable(&self, request: &Request<'_>, _: Option<Initialization<'_>>) -> Result<TensorMut> {
        ensure!(
            request.role == Role::Buffer,
            "mutable weight access requires a buffer request"
        );
        self.get(request, None).await?;
        self.store.get_mutable(request.name)
    }
}
