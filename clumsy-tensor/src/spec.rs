use crate::{
    ArithmeticIdentity,
    DType,
    Device,
    DynLayout,
    Result,
    StorageFormat,
    Tensor,
    TensorElement,
    TensorMut,
    TensorPool,
};
use anyhow::ensure;
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

/// Metadata only. A physical representation is not a gradient allocation policy.
#[derive(Clone, Debug)]
pub struct ValueSpec {
    pub layout: DynLayout,
    pub offset: usize,
    pub format: StorageFormat,
    pub dtype: DType,
    pub owner: Device,
}
impl ValueSpec {
    pub fn of(value: &Tensor) -> Self {
        Self {
            layout: value.layout().clone(),
            offset: value.start_offset(),
            format: value.format(),
            dtype: value.dtype(),
            owner: value.device().to_owned(),
        }
    }
    pub fn dense<T: TensorElement>(shape: &[usize], owner: Device) -> Result<Self> {
        let layout = DynLayout::contiguous(shape)?;
        extent(&layout, T::DTYPE)?;
        Ok(Self {
            layout,
            offset: 0,
            format: StorageFormat::Dense(T::DTYPE),
            dtype: T::DTYPE,
            owner,
        })
    }
    pub fn validate(&self, value: &Tensor) -> Result<()> {
        ensure!(
            value.layout() == &self.layout && value.start_offset() == self.offset,
            "output layout/origin differs from its description"
        );
        ensure!(
            value.format() == self.format && value.dtype() == self.dtype,
            "output representation differs from its description"
        );
        ensure!(
            value.device().same_device(&self.owner.as_ref()),
            "output execution owner differs from its description"
        );
        Ok(())
    }
}

/// Dense logical cotangent domain, independent of the primal's physical format.
/// Typed construction selects numerical services once; graph traversal does not
/// infer precision from a primal allocation or the first arriving contribution.
#[derive(Clone, Debug)]
pub struct GradientSpec {
    layout: DynLayout,
    owner: Device,
    pub(crate) services: &'static GradientServices,
}
impl GradientSpec {
    pub fn dense<T: TensorElement + ArithmeticIdentity>(shape: &[usize], owner: Device) -> Result<Self> {
        Self::with_services(shape, owner, services::<T>())
    }
    pub(crate) fn with_services(shape: &[usize], owner: Device, services: &'static GradientServices) -> Result<Self> {
        let layout = DynLayout::contiguous(shape)?;
        extent(&layout, services.dtype)?;
        Ok(Self {
            layout,
            owner,
            services,
        })
    }
    pub fn dtype(&self) -> DType {
        self.services.dtype
    }
    pub fn layout(&self) -> &DynLayout {
        &self.layout
    }
    pub fn owner(&self) -> &Device {
        &self.owner
    }
    pub fn validate_domain(&self, value: &ValueSpec) -> Result<()> {
        ensure!(
            self.layout.dims().eq(value.layout.dims()),
            "cotangent shape differs from the logical value domain"
        );
        ensure!(
            self.owner.same_device(&value.owner),
            "cotangent accumulation owner differs from the value owner"
        );
        Ok(())
    }
    pub fn validate(&self, value: &Tensor) -> Result<()> {
        ensure!(
            value.format() == StorageFormat::Dense(self.dtype()),
            "cotangent dtype/representation mismatch: expected {:?}",
            self.dtype()
        );
        ensure!(
            self.layout.dims().eq(value.layout().dims()),
            "cotangent logical shape mismatch"
        );
        ensure!(
            value.device().same_device(&self.owner.as_ref()),
            "cotangent execution owner mismatch"
        );
        Ok(())
    }
    /// Fill an already initialized matching destination. Does not change its owner.
    pub async fn zero(&self, target: &mut TensorMut) -> Result<()> {
        self.validate(target)?;
        (self.services.zero)(target).await
    }
    /// Allocate an initialized dense cotangent, optionally reusing cached backing.
    pub async fn zeros(&self, pool: Option<&TensorPool>) -> Result<TensorMut> {
        self.services.zeros_on(&self.layout, &self.owner, pool).await
    }
    /// Ones in the declared cotangent dtype, with one scalar and a broadcast view.
    pub async fn ones(&self) -> Result<Tensor> {
        self.services.ones_on(&self.layout, &self.owner).await
    }
}

/// One shared typed service table, not a heap object per value. Shapes/owners are
/// derived from the value domain; each graph record retains only this reference.
pub(crate) struct GradientServices {
    pub dtype: DType,
    zero: fn(&mut TensorMut) -> LocalBoxFuture<'_, Result<()>>,
    #[allow(clippy::type_complexity)]
    // Keep the allocation service signature at its single table slot.
    allocate: for<'a> fn(&'a [usize], &'a Device, Option<&'a TensorPool>) -> LocalBoxFuture<'a, Result<TensorMut>>,
    seed: for<'a> fn(&'a [usize], &'a Device) -> LocalBoxFuture<'a, Result<Tensor>>,
}
impl core::fmt::Debug for GradientServices {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("GradientServices").field(&self.dtype).finish()
    }
}
impl GradientServices {
    pub(crate) async fn zeros_on(
        &self,
        layout: &DynLayout,
        owner: &Device,
        pool: Option<&TensorPool>,
    ) -> Result<TensorMut> {
        (self.allocate)(&layout.dims().collect::<Vec<_>>(), owner, pool).await
    }
    pub(crate) async fn ones_on(&self, layout: &DynLayout, owner: &Device) -> Result<Tensor> {
        (self.seed)(&layout.dims().collect::<Vec<_>>(), owner).await
    }
}
pub(crate) fn services<T: TensorElement + ArithmeticIdentity>() -> &'static GradientServices {
    struct Typed<T>(core::marker::PhantomData<T>);
    impl<T: TensorElement + ArithmeticIdentity> Typed<T> {
        const SERVICES: GradientServices = GradientServices {
            dtype: T::DTYPE,
            zero: |target| target.fill(T::ZERO).boxed_local(),
            allocate: |shape, owner, pool| TensorMut::full_in(T::ZERO, shape, owner, pool).boxed_local(),
            seed: |shape, owner| {
                async move { Tensor::from_slice_on(&[T::ONE], &[], owner).await?.broadcast_as(shape) }.boxed_local()
            },
        };
    }
    &Typed::<T>::SERVICES
}

/// One output's exact forward metadata and optional logical cotangent contract.
/// None denotes a nondifferentiable output, not an allocated zero gradient.
#[derive(Clone, Debug)]
pub struct OutputSpec {
    pub value: ValueSpec,
    pub cotangent: Option<GradientSpec>,
}
pub(crate) fn extent(layout: &DynLayout, dtype: DType) -> Result<()> {
    ensure!(
        layout
            .numel()
            .checked_mul(dtype.size_in_bytes())
            .is_some_and(|n| n <= isize::MAX as usize),
        "declared extent exceeds addressable storage"
    );
    Ok(())
}
