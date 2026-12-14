//! Strict plain-weight construction. No recipe, grouping or device policy is read from files.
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
use std::{
    cell::RefCell,
    collections::BTreeSet,
    rc::Rc,
};

#[derive(Clone)]
pub(crate) struct Weights {
    source: Rc<RefCell<SourceArchive<'static>>>,
    store: VarStore,
    device: Device,
    present: Rc<RefCell<BTreeSet<Rc<str>>>>,
    cast: Option<(DType, DType)>,
}
impl Weights {
    pub(crate) fn new(source: SourceArchive<'static>, store: VarStore, device: Device) -> Self {
        Self {
            source: Rc::new(RefCell::new(source)),
            store,
            device,
            present: Rc::new(RefCell::new(BTreeSet::new())),
            cast: None,
        }
    }
    pub(crate) fn with_cast(mut self, from: DType, to: DType) -> Self {
        self.cast = Some((from, to));
        self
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
impl Backend for Weights {
    fn weight_bindings(&self) -> Rc<crate::StateAliases> {
        self.source.borrow().weight_bindings()
    }
    fn group_registry(&self) -> crate::ResidencyGroups {
        self.store.group_registry()
    }
    fn group_member(&self, name: &str) -> Result<Option<Rc<str>>> {
        self.store.group_member(name)
    }
    #[allow(clippy::await_holding_refcell_ref)] // Archive I/O reuses scratch whose borrowed bytes must remain live through import.
    async fn get(&self, request: &Request<'_>, _: Option<Initialization<'_>>) -> Result<Tensor> {
        ensure!(
            request.device.as_ref().same_device(&self.device.as_ref()),
            "plain-weight execution owner mismatch for {}",
            request.name
        );
        if self.store.contains(request.name)? {
            return Backend::get(&self.store, request, None).await;
        }
        crate::store::valid_name(request.name)?;
        crate::store::validate_policy(request)?;
        let (name, source_dtype) = {
            let source = self.source.try_borrow().context("plain-weight source is borrowed")?;
            let (name, info) = source.tensor_entry(request.name)?;
            let source_dtype = match self.cast {
                Some((from, to)) if request.dtype == to && info.dtype == crate::checkpoint::file_dtype(from)? => from,
                _ => request.dtype,
            };
            let (dtype, shape) = crate::checkpoint::file_layout(source_dtype, request.shape)?;
            ensure!(
                info.dtype == dtype && info.shape == shape,
                "plain-weight dtype/shape mismatch for {}; encoded interpretation requires an explicit representation schema",
                request.name
            );
            (name.clone(), source_dtype)
        };
        // Only a validated source hit can reach this import. Layer hints and
        // random initialization are never used to hide a missing checkpoint value.
        let value = {
            let mut source = self
                .source
                .try_borrow_mut()
                .context("plain-weight source is borrowed")?;
            let bytes = source.bytes(request.name).await?;
            let value = if source_dtype == request.dtype {
                TensorMut::from_le_bytes(bytes, request.dtype, request.shape, &self.device).await?
            } else {
                TensorMut::from_le_bytes_cast(bytes, source_dtype, request.dtype, request.shape, &self.device).await?
            };
            if self.store.tracks_gradients() && request.role == Role::Parameter {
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
            return self.store.get(name);
        }
        let info = self
            .source
            .try_borrow()
            .context("plain-weight source is borrowed")?
            .tensor(name)?
            .clone();
        let dtype = match self.cast {
            Some((_, to)) => to,
            None => DType::ALL
                .into_iter()
                .find(|dtype| crate::checkpoint::file_dtype(*dtype).ok() == Some(info.dtype))
                .with_context(|| format!("unsupported plain-weight dtype {:?}", info.dtype))?,
        };
        // Raw files have no state roles. A first shape-free access defaults to an
        // parameter; explicit buffer requests must declare their role first.
        self.get(
            &Request {
                name,
                shape: &info.shape,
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
            "plain-weight mutable access requires a buffer request"
        );
        self.get(request, None).await?;
        self.store.get_mutable(request.name)
    }
    fn contains(&self, name: &str) -> Result<bool> {
        let present = self
            .source
            .try_borrow()
            .context("plain-weight source is borrowed")?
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
        Backend::get_metadata(&self.store, key)
    }
    fn set_metadata(&self, key: &str, value: String) -> Result<()> {
        self.store.put_metadata(key, value)
    }
}
