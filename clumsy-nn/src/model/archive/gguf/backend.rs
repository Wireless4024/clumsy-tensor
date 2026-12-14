//! Construction-time GGUF lookup; VarStore owns every retained tensor.
use super::GgufArchive;
use crate::{
    Backend,
    Device,
    Initialization,
    Request,
    Result,
    Role,
    Tensor,
    TensorMut,
    VarStore,
};
use anyhow::ensure;
use clumsy_tensor::{
    QuantizedType,
    StorageFormat,
};
use std::rc::Rc;

pub(super) struct GgufWeights<'a> {
    bindings: Rc<crate::StateAliases>,
    source: GgufArchive<'a>,
    store: VarStore,
    device: Device,
}
impl<'a> GgufWeights<'a> {
    pub(super) fn new(
        source: GgufArchive<'a>,
        store: VarStore,
        device: Device,
        bindings: Rc<crate::StateAliases>,
    ) -> Self {
        Self {
            source,
            store,
            device,
            bindings,
        }
    }
}
impl Backend for GgufWeights<'_> {
    fn weight_bindings(&self) -> Rc<crate::StateAliases> {
        self.bindings.clone()
    }
    fn group_registry(&self) -> crate::ResidencyGroups {
        self.store.group_registry()
    }
    fn group_member(&self, name: &str) -> Result<Option<Rc<str>>> {
        self.store.group_member(name)
    }
    async fn get(&self, request: &Request<'_>, _: Option<Initialization<'_>>) -> Result<Tensor> {
        ensure!(
            request.device.as_ref().same_device(&self.device.as_ref()),
            "GGUF execution owner mismatch for {}",
            request.name
        );
        crate::store::valid_name(request.name)?;
        crate::store::validate_policy(request)?;
        if self.store.contains(request.name)? {
            return Backend::get(&self.store, request, None).await;
        }
        let info = self.source.tensor(request.name)?;
        ensure!(
            info.shape.as_ref() == request.shape,
            "GGUF shape mismatch for {}",
            request.name
        );
        let value = match info.imported_format() {
            StorageFormat::Dense(dtype) => {
                ensure!(
                    dtype == request.dtype,
                    "GGUF dtype mismatch for {}: {:?} versus {:?}",
                    request.name,
                    dtype,
                    request.dtype
                );
                let bytes = self.source.bytes(request.name).await?;
                let value = TensorMut::from_le_bytes(&bytes, dtype, request.shape, &self.device).await?;
                match request.role {
                    Role::Parameter => self.store.insert_parameter(request.name, value)?,
                    Role::Buffer => self.store.insert_buffer(request.name, value)?,
                    Role::Constant => self.store.insert_constant(request.name, value.into_tensor())?,
                }
            }
            StorageFormat::Encoded(format) => {
                ensure!(
                    request.role != Role::Buffer,
                    "encoded GGUF mutable buffers are not implemented"
                );
                QuantizedType::new(format, request.dtype)?;
                let value = self
                    .source
                    .load_tensor(request.name, &self.device)
                    .await?
                    .with_dequant_dtype(request.dtype)?;
                match request.role {
                    Role::Parameter => self.store.insert_quantized_parameter(request.name, value)?,
                    Role::Constant => self.store.insert_constant(request.name, value)?,
                    Role::Buffer => unreachable!(),
                }
            }
        };
        if let Some(policy) = &request.policy {
            self.store.declare_parameter_policy(request.name, policy.clone())?;
        }
        Ok(value)
    }
    async fn get_existing(&self, name: &str) -> Result<Tensor> {
        if self.store.contains(name)? {
            let value = self.store.get(name)?;
            ensure!(
                value.device().same_device(&self.device.as_ref()),
                "GGUF execution owner mismatch for {name}"
            );
            return Ok(value);
        }
        let info = self.source.tensor(name)?;
        self.get(
            &Request {
                name,
                shape: &info.shape,
                dtype: info.imported_format().value_dtype(),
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
            "GGUF mutable access requires a buffer request"
        );
        self.get(request, None).await?;
        self.store.get_mutable(request.name)
    }
    fn contains(&self, name: &str) -> Result<bool> {
        Ok(self.store.contains(name)? || self.source.tensors().contains_key(name))
    }
    fn get_metadata(&self, key: &str) -> Result<Option<Rc<str>>> {
        Backend::get_metadata(&self.store, key)
    }
    fn set_metadata(&self, key: &str, value: String) -> Result<()> {
        self.store.put_metadata(key, value)
    }
}
