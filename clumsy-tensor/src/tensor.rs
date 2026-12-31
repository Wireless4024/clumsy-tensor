//! Minimal local tensor handle. Header and storage are shared independently so
//! metadata-only views never copy numerical buffers. No operation graph or ID
//! is created by the inference path. TensorMut may update shared values explicitly.

use crate::{
    DType,
    Device,
    DeviceRef,
    DynLayout,
    LayoutError,
    Result,
    Storage,
    TensorElement,
};
use std::rc::Rc;
mod ops;
pub(crate) mod reinterpret;
mod shape;
mod transfer;
mod unary;
pub use ops::Pending;

/// The typed cause behind most tensor failures, carried inside the crate's
/// [`Error`](crate::Error); recover it with `downcast_ref` when present (some
/// guards report through `anyhow` alone). New variants may be added, so matches
/// need a wildcard arm.
#[non_exhaustive]
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum TensorError {
    #[error("{0}")]
    Layout(#[from] LayoutError),
    #[error("shape requires {expected} elements, storage contains {actual}")]
    ElementCount { expected: usize, actual: usize },
    #[error("view addresses outside its backing allocation")]
    StorageBounds,
    #[error("typed slice access requires a contiguous view")]
    NonContiguous,
    #[error("binary inputs must share the same execution device; transfer explicitly")]
    BackendMismatch,
    #[error("typed host access requires CPU storage; transfer to Device::Cpu first")]
    HostAccess,
    #[error("invalid allocation layout: {bytes} bytes aligned to {alignment}")]
    AllocationLayout { bytes: usize, alignment: usize },
    #[error("requested {expected:?}, storage contains {actual:?}")]
    DType { expected: DType, actual: DType },
    #[error("cannot parse element {index} as {dtype:?}")]
    Parse { index: usize, dtype: DType },
    #[error("no conversion from {from:?} to {to:?}")]
    UnsupportedCast { from: DType, to: DType },
    #[error("conversion from {from:?} to {to:?} failed at logical element {index}: {reason}")]
    ExpansionCast {
        from: DType,
        to: DType,
        index: usize,
        reason: clumsy_compute::ExpansionCastError,
    },
    #[error("conversion from {from:?} to {to:?} failed at logical element {index}: {reason}")]
    DecimalCast {
        from: DType,
        to: DType,
        index: usize,
        reason: clumsy_compute::DecimalCastError,
    },
    #[error("cannot reinterpret {from:?} as {to:?}: {reason}")]
    Reinterpret {
        from: DType,
        to: DType,
        reason: &'static str,
    },
    #[error("cannot broadcast axis {axis}: {lhs} against {rhs}")]
    Broadcast { axis: usize, lhs: usize, rhs: usize },
    #[error("{operation} is not implemented for {dtype:?}")]
    UnsupportedOperation { operation: &'static str, dtype: DType },
    #[error("storage is already borrowed; release the active slice before writing")]
    StorageBorrow,
    #[error("overlapping update layouts require an explicit independent copy")]
    AliasedMutation,
    #[error("tensor shapes must match")]
    ShapeMismatch,
    #[error("matmul requires rank at least two, got {lhs} and {rhs}")]
    MatmulRank { lhs: usize, rhs: usize },
    #[error("matmul inner dimensions must match, got {lhs} and {rhs}")]
    MatmulInner { lhs: usize, rhs: usize },
    #[error("{operation} is not implemented on this backend")]
    UnsupportedBackend { operation: &'static str },
    #[error("encoded storage does not support {operation}; explicitly dequantize or use an encoded consumer")]
    EncodedOperation { operation: &'static str },
    #[error("backward is not implemented for {operation}; detach explicitly for forward-only use")]
    BackwardNotSupported { operation: &'static str },
    #[error(
        "graph-building backward is not implemented for {operation}; use BackwardMode::Detached for its first-order rule"
    )]
    HigherOrderNotSupported { operation: &'static str },
    #[error("JVP is not implemented for {operation} in the requested mode (graph={graph})")]
    JvpNotSupported { operation: &'static str, graph: bool },
    #[error(
        "{operation} requires {expected:?} cotangents, got {actual:?}; choose a compatible leaf contract or operation"
    )]
    UnsupportedGradient {
        operation: &'static str,
        expected: DType,
        actual: DType,
    },
    #[error("gradient accumulation window is invalid; reset and redo the entire window before reading or updating")]
    InvalidGradientStore,
    #[error("backward requires a tracked value")]
    NoGradient,
    #[error("copy destination must be contiguous; write a strided region block by block")]
    StridedDestination,
}

#[derive(Debug)]
pub(crate) struct TensorInner {
    storage: StorageRc,
    layout: DynLayout,
    offset: usize,
    view_dtype: Option<DType>,
    backprop: Option<BackpropBox>,
    capture_identity: std::cell::Cell<Option<std::num::NonZeroU64>>,
    capture_origin: Option<Rc<()>>,
    state_name: std::cell::OnceCell<Rc<str>>,
}

crate::tls_pool!(pub(crate) TensorRc, TensorHeaderAlloc = Rc<TensorInner>);
crate::tls_pool!(pub(crate) StorageRc, StorageHeaderAlloc = Rc<Storage>);
crate::tls_pool!(pub(crate) BackpropBox, BackpropAlloc = Box<crate::autograd::Backprop>);

/// A thread-local, read-only tensor/view. Handle cloning allocates nothing and
/// shares the header; creating a view allocates a new header but shares storage.
/// Values shared with TensorMut can change; this handle is not a snapshot.
///
/// CPU storage is always available; GPU storage and operations require their
/// backend feature and exported capabilities. Autograd records supported
/// F32/F64 operations only when an input is a tracked value.
/// Formatting GPU values shows metadata without readback or synchronization.
/// To format their contents, explicitly await `to_device(&Device::Cpu)` first.
///
/// ```
/// use clumsy_tensor::Tensor;
/// let tensor = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2])?;
/// let transpose = tensor.permute(&[1, 0])?;
/// assert_eq!(transpose.get::<f32>(&[0, 1])?, 3.0);
/// assert!(tensor.shares_storage(&transpose));
/// # Ok::<(), clumsy_tensor::Error>(())
/// ```
/// ```compile_fail
/// use clumsy_tensor::Tensor;
/// fn require_send<T: Send>() {}
/// require_send::<Tensor>();
/// ```
/// ```compile_fail
/// use clumsy_tensor::Tensor;
/// fn require_sync<T: Sync>() {}
/// require_sync::<Tensor>();
/// ```
#[derive(Clone)]
pub struct Tensor(TensorRc);

impl AsRef<Tensor> for Tensor {
    fn as_ref(&self) -> &Tensor {
        self
    }
}

// The storage visitor selects the ordered BinaryOp<L, R> and its output type once.
// Named methods add no dtype table, traversal, or operation-specific allocation.
macro_rules! binary_methods {
    ($($method:ident => $op:ident),+ $(,)?) => { $(
        #[doc = concat!("Elementwise `", stringify!($op), "` with right-aligned broadcasting and a fresh result.")]
        /// Operand dtypes follow the ordered signatures of [`Tensor::map_binary`].
        /// Mixed owners require transfer::set_auto_transfer(true);
        /// execution follows the left owner, without changing either input.
        /// Uses the element's arithmetic policy; integer overflow/division/shift
        /// behavior is unchanged. Autograd records supported tracked inputs only.
        pub async fn $method(&self, rhs: &Self) -> Result<Self> {
            let work = async {
                const LABEL: &core::ffi::CStr = match core::ffi::CStr::from_bytes_with_nul(
                    concat!("clumsy.tensor.", stringify!($method), "\0").as_bytes()) {
                    Ok(label) => label, Err(_) => panic!("invalid static profiling label"),
                };
                let _span=clumsy_gpu_driver::profiling::Span::start(LABEL, self.numel() as u64);
                crate::execution::map_binary(&clumsy_compute::ops::$op::default(), stringify!($method), self, rhs).await
            };
            #[cfg(feature = "fastrace")]
            let work = fastrace::future::FutureExt::in_span(
                work,
                fastrace::Span::enter_with_local_parent(concat!("clumsy_tensor::tensor::", stringify!($method))),
            );
            work.await
        }
    )+ };
}

macro_rules! same_shape_binary_methods {
    ($($method:ident => $inner:ident, $recipe:ident);+ $(;)?) => { $(
        #[doc = concat!("Like [`Self::", stringify!($inner), "`], but require identical ranks and dimensions before arithmetic.")]
        /// Strides may differ. Dtype, device, numerical and autograd policies
        /// are unchanged. Capture preserves the shape check on replay.
        pub async fn $method(&self, rhs: &Self) -> Result<Self> {
            let work = async {
                if !self.layout().dims().eq(rhs.layout().dims()) {
                    return Err(TensorError::ShapeMismatch.into());
                }
                self.$inner(rhs).await
            };
            if crate::capture::is_active() {
                return crate::capture::opaque(|| crate::capture::builtin::$recipe {}.describe(),
                    &[self.clone(), rhs.clone()], work).await;
            }
            let capture = crate::capture::Attempt::new();
            let result = work.await;
            capture.finish(result)
        }
    )+ };
}

impl Tensor {
    /// Whether this handle records gradients.
    pub fn requires_grad(&self) -> bool {
        self.backprop().is_some()
    }
    /// Share the values without backward history. This is not an independent
    /// snapshot and does not make mutation of saved forward values correct.
    pub fn detach(&self) -> Self {
        if crate::capture::is_active() {
            let output = Self::new(
                self.0.storage.clone(),
                self.0.layout.clone(),
                self.0.offset,
                self.0.view_dtype,
            );
            let _ = crate::capture::record(|| crate::capture::builtin::Detach {}.describe(), &[self], &[], &output);
            return output;
        }
        if self.0.backprop.is_some() {
            return Self::new(
                self.0.storage.clone(),
                self.0.layout.clone(),
                self.0.offset,
                self.0.view_dtype,
            );
        }
        self.clone()
    }
    binary_methods!(add => Add, sub => Sub, mul => Mul, div => Div,
        bitand => BitAnd, bitor => BitOr, bitxor => BitXor, shl => Shl, shr => Shr);
    binary_methods!(maximum => Maximum, minimum => Minimum, eq => Equal, ne => NotEqual, lt => Less, le => LessEqual, gt => Greater, ge => GreaterEqual);
    same_shape_binary_methods!(
        add_same_shape => add, AddSameShape;
        sub_same_shape => sub, SubSameShape;
        mul_same_shape => mul, MulSameShape;
        div_same_shape => div, DivSameShape;
    );

    /// Division selecting a compute [Policy](clumsy_compute::ops::Policy) per
    /// launch; [`Self::div`] follows the configured `Div::default()` (Full in
    /// the source configuration). Approx takes the target's approximate leaf
    /// under [Division](clumsy_compute::Division)'s contract and is Full elsewhere.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::tensor::div_custom"))]
    pub async fn div_custom(&self, rhs: &Self, policy: clumsy_compute::ops::Policy) -> Result<Self> {
        let _span = clumsy_gpu_driver::profiling::Span::start(c"clumsy.tensor.div_custom", self.numel() as u64);
        crate::execution::map_binary(
            &clumsy_compute::ops::Div(policy, clumsy_compute::ops::Rounding::Default),
            "div_custom",
            self,
            rhs,
        )
        .await
    }

    /// Apply a `BinaryOp<L, R>` for a supported ordered pair of input dtypes.
    /// Alongside equal dtypes, BF16 + F32 adds in F32 and rounds once to BF16.
    /// Add, subtract, multiply and divide also accept a complex value and
    /// its real component dtype in either order, returning the complex dtype.
    /// There is no implicit promotion or reversal. Mixed owners require transfer::set_auto_transfer(true)
    /// and execute on the left owner. Unsupported input/output
    /// signatures return an error; output dtype comes from BinaryOp::Output.
    /// The operation is borrowed and may have owned parameters. Its type must
    /// be 'static for the runtime capability adapter; the borrow need not be.
    /// The typed arity mapper has no such operator-lifetime restriction.
    /// On CPU, a large mapping may call a `Copy + Send + Sync` operation
    /// concurrently on Rayon workers in no fixed element order. A worker panic
    /// returns an error. Only built-ins are sampled for timing; custom
    /// operations keep the fixed fork threshold. An
    /// operation that reads thread-local state or depends on call order should
    /// not have all three traits.
    /// Built-in floating arithmetic records tracked inputs;
    /// an opaque operation on tracked inputs returns BackwardNotSupported.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// use clumsy_compute::ops::BitXor;
    /// # clumsy_runtime::block_on(async {
    /// let a = Tensor::from_vec(vec![1u32, 2, 3], &[3])?;
    /// let b = Tensor::from_vec(vec![3u32], &[])?;
    /// assert_eq!(a.map_binary(&b, &BitXor).await?.as_slice::<u32>()?, &[2, 1, 0]);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::tensor::map_binary"))]
    pub async fn map_binary<Op: 'static>(&self, rhs: &Self, op: &Op) -> Result<Self> {
        let _span = clumsy_gpu_driver::profiling::Span::start(c"clumsy.tensor.map_binary", self.numel() as u64);
        crate::execution::map_binary(op, core::any::type_name::<Op>(), self, rhs).await
    }

    /// Apply a value operation to one tensor. RHS-bound operations keep their
    /// constant in the operation/launch arguments, never a scalar allocation.
    /// CPU accepts supported UnaryOp tuples; GPUs require a stock unary export.
    /// On large contiguous CPU inputs, `Copy + Send + Sync` operations can run
    /// concurrently on Rayon workers in no fixed element order. A worker panic
    /// returns an error. Leave off `Copy` if the operation relies on thread-local
    /// state or call order. CPU calibration never replays custom operations.
    /// The actual owned operation is retained only for tracked inputs. Its
    /// UnaryBackward rule supplies first-order gradients on admitted owners.
    /// F32, F64 and decimal rules with a shared compute recipe also retain
    /// derivative graphs and seed dependencies; the Tensor capability page
    /// lists them. Other unary rules reject graph-producing backward.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// use clumsy_compute::ops::{UAdd, UPowf};
    /// # clumsy_runtime::block_on(async {
    /// let x = Tensor::from_slice(&[1.0f32, 4.0, 9.0], &[3])?;
    /// assert_eq!(x.apply(UPowf(0.5f32)).await?.apply(UAdd(2.0f32)).await?.as_slice::<f32>()?, &[3.0, 4.0, 5.0]);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::tensor::apply"))]
    pub async fn apply<Op: 'static>(&self, op: Op) -> Result<Self> {
        self.device().cooperate().await;
        crate::execution::map_unary(op, self).await
    }

    /// GELU with the configured default variant and general input domain (Tanh in source).
    /// CPU decimals round the selected formula once and support higher derivatives.
    /// Same dtype and shape as the input. This delegates to [`Self::apply`].
    /// First-order backward retains the selected variant. BF16 inputs support BF16 or F32 cotangents.
    ///
    /// Use [`Self::apply`] with `Gelu` for an explicit evaluation variant.
    /// CUDA exports are independent of the variant, which travels in a compact
    /// by-value parameter. Bounded evaluators are compute-only math functions.
    ///
    /// ```
    /// use clumsy_tensor::{Tensor, Gelu, GeluVariant};
    /// # clumsy_runtime::block_on(async {
    /// let x = Tensor::from_slice(&[-1f32, 0., 1.], &[3])?;
    /// let ordinary = x.gelu().await?;
    /// let erf = x.apply(Gelu::new(GeluVariant::Full)).await?;
    /// assert_eq!(ordinary.numel(), x.numel());
    /// assert_eq!(erf.numel(), x.numel());
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub async fn gelu(&self) -> Result<Self> {
        self.apply(clumsy_compute::ops::Gelu::default()).await
    }

    /// Logistic sigmoid with the configured default variant and general input domain (Native in source).
    /// CPU decimals use the same certified evaluation for Native and Accurate.
    /// Same dtype and shape as the input; delegates to [`Self::apply`].
    /// First-order backward retains the selected variant. BF16 inputs support BF16 or F32 cotangents.
    ///
    /// Use [`Self::apply`] with `Sigmoid` for an explicit configuration.
    ///
    /// ```
    /// use clumsy_tensor::{Tensor, Sigmoid, SigmoidVariant};
    /// # clumsy_runtime::block_on(async {
    /// let x = Tensor::from_slice(&[-1f32, 0., 1.], &[3])?;
    /// let ordinary = x.sigmoid().await?;
    /// let accurate = x.apply(Sigmoid::new(SigmoidVariant::Accurate)).await?;
    /// assert_eq!(ordinary.as_slice::<f32>()?[1], 0.5);
    /// assert_eq!(accurate.numel(), x.numel());
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub async fn sigmoid(&self) -> Result<Self> {
        self.apply(clumsy_compute::ops::Sigmoid::default()).await
    }

    /// SiLU with the configured default variant and general input domain (Native in source).
    /// CPU decimals use the same certified evaluation for Native and Accurate.
    /// Same dtype and shape as the input; delegates to [`Self::apply`].
    /// First-order backward retains the selected variant. BF16 inputs support BF16 or F32 cotangents.
    ///
    /// Use [`Self::apply`] with `Silu` for an explicit configuration.
    ///
    /// ```
    /// use clumsy_tensor::{Tensor, Silu, SiluVariant};
    /// # clumsy_runtime::block_on(async {
    /// let x = Tensor::from_slice(&[-1f32, 0., 1.], &[3])?;
    /// let ordinary = x.silu().await?;
    /// let accurate = x.apply(Silu::new(SiluVariant::Accurate)).await?;
    /// assert_eq!(ordinary.as_slice::<f32>()?[1], 0.0);
    /// assert_eq!(accurate.numel(), x.numel());
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub async fn silu(&self) -> Result<Self> {
        self.apply(clumsy_compute::ops::Silu::default()).await
    }

    /// Hyperbolic tangent with the configured default variant (Native in source).
    /// Same dtype and shape as the input; delegates to [`Self::apply`].
    /// First-order backward retains the selected variant. BF16 inputs support BF16 or F32 cotangents.
    ///
    /// Use [`Self::apply`] with `Tanh` for an explicit configuration.
    ///
    /// ```
    /// use clumsy_tensor::{Tensor, Tanh, TanhVariant};
    /// # clumsy_runtime::block_on(async {
    /// let x = Tensor::from_slice(&[-1f32, 0., 1.], &[3])?;
    /// let ordinary = x.tanh().await?;
    /// let accurate = x.apply(Tanh::new(TanhVariant::Accurate)).await?;
    /// assert_eq!(ordinary.as_slice::<f32>()?[1], 0.0);
    /// assert_eq!(accurate.numel(), x.numel());
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub async fn tanh(&self) -> Result<Self> {
        self.apply(clumsy_compute::ops::Tanh::default()).await
    }

    /// Parse a flat array, slice or vector of strings into a contiguous 1-D CPU tensor.
    /// Each string goes directly to the destination's [`FromStr`](std::str::FromStr)
    /// parser, without trimming or conversion through another numeric type.
    ///
    /// - U8/I8, U16/I16, U32/I32 and U64/I64 require in-range base-ten integers.
    /// - F32 and F64 use Rust's float syntax and rounding, including infinities and NaN.
    /// - DECIMAL128 and DECIMAL512 require exact plain decimals (no exponent) with a signed 96- or 480-bit coefficient
    ///   and an I32 scale, respectively.
    ///
    /// [`TensorError::Parse`] identifies the first failing zero-based index and dtype.
    /// Other dtypes return [`TensorError::UnsupportedOperation`].
    ///
    /// ```
    /// use clumsy_tensor::{DType, Tensor};
    /// let dtype = DType::DECIMAL512;
    /// let x = Tensor::parse(["0.1", "0.2", "0.3", "0.4"], dtype)?.reshape([2, 2])?;
    /// assert_eq!(x.dtype(), dtype);
    /// println!("{x}");
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn parse<S: AsRef<str>>(values: impl AsRef<[S]>, dtype: DType) -> Result<Self> {
        use anyhow::Context;
        use clumsy_compute::BigDecimal;

        fn parse_as<T: TensorElement + std::str::FromStr>(values: &[impl AsRef<str>]) -> Result<Tensor>
        where
            T::Err: std::error::Error + Send + Sync + 'static,
        {
            let mut parsed = Vec::new();
            parsed
                .try_reserve_exact(values.len())
                .map_err(|_| TensorError::Layout(LayoutError::AllocationFailed))?;
            for (index, text) in values.iter().enumerate() {
                parsed.push(
                    text.as_ref()
                        .parse::<T>()
                        .context(TensorError::Parse { index, dtype: T::DTYPE })?,
                );
            }
            Tensor::from_vec(parsed, &[values.len()])
        }

        let values = values.as_ref();
        match dtype {
            DType::U8 => parse_as::<u8>(values),
            DType::I8 => parse_as::<i8>(values),
            DType::U16 => parse_as::<u16>(values),
            DType::I16 => parse_as::<i16>(values),
            DType::U32 => parse_as::<u32>(values),
            DType::I32 => parse_as::<i32>(values),
            DType::U64 => parse_as::<u64>(values),
            DType::I64 => parse_as::<i64>(values),
            DType::F32 => parse_as::<f32>(values),
            DType::F64 => parse_as::<f64>(values),
            DType::DECIMAL128 => parse_as::<BigDecimal<3>>(values),
            DType::DECIMAL512 => parse_as::<BigDecimal<15>>(values),
            _ => Err(TensorError::UnsupportedOperation {
                operation: "parse",
                dtype,
            }
            .into()),
        }
    }

    /// Convert a Vec into fixed-size CPU backing after validating its shape.
    /// Exact-capacity vectors are adopted; spare-capacity buffers are copied once
    /// into exact-size aligned storage. Byte-addressable boxes move unchanged through
    /// `from_boxed_slice`. FP4 uses the same one-byte-per-scalar ownership path.
    /// <https://doc.rust-lang.org/std/vec/struct.Vec.html#method.into_boxed_slice>
    pub fn from_vec<T: TensorElement>(values: Vec<T>, dims: &[usize]) -> Result<Self> {
        let layout = crate::layout::checked_contiguous(values.len(), dims)?;
        let storage = if values.len() == values.capacity() {
            Storage::from_boxed_slice(values.into_boxed_slice())
        } else {
            Storage::from_slice(&values)?
        };
        Self::from_storage(storage, layout, 0)
    }

    /// Copy borrowed values into exact-size, 64-byte-aligned CPU storage.
    pub fn from_slice<T: TensorElement>(values: &[T], dims: &[usize]) -> Result<Self> {
        let layout = crate::layout::checked_contiguous(values.len(), dims)?;
        Self::from_storage(Storage::from_slice(values)?, layout, 0)
    }
    /// Copy directly onto a device, without constructing a temporary CPU Tensor.
    ///
    /// ```no_run
    /// # #[cfg(feature = "cuda")]
    /// # async fn example() -> clumsy_tensor::Result<()> {
    /// use clumsy_tensor::{Device, Tensor};
    /// let device = Device::cuda(0)?;
    /// let a = Tensor::from_slice_on(&[1.0f32, 2.0, 3.0], &[3], &device).await?;
    /// let b = Tensor::from_slice_on(&[10.0f32], &[], &device).await?;
    /// let output = a.add(&b).await?.to_device(&Device::Cpu).await?;
    /// assert_eq!(output.as_slice::<f32>()?, &[11.0, 12.0, 13.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn from_slice_on<T: TensorElement>(values: &[T], dims: &[usize], device: &Device) -> Result<Self> {
        let layout = crate::layout::checked_contiguous(values.len(), dims)?;
        Self::from_storage(Storage::from_slice_on(values, device).await?, layout, 0)
    }

    /// Move byte-addressable fixed-size CPU data without reallocating or copying.
    /// FP4 scalars retain one byte per element, without implicit packing.
    /// Ownership/header allocations are separate.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// let values: Box<[u32]> = Box::new([2, 3, 5, 7]);
    /// let pointer = values.as_ptr();
    /// let tensor = Tensor::from_boxed_slice(values, &[2, 2])?;
    /// assert_eq!(tensor.as_slice::<u32>()?.as_ptr(), pointer);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn from_boxed_slice<T: TensorElement>(values: Box<[T]>, dims: &[usize]) -> Result<Self> {
        let layout = crate::layout::checked_contiguous(values.len(), dims)?;
        Self::from_storage(Storage::from_boxed_slice(values), layout, 0)
    }

    /// Move backend storage into a read-only tensor with a validated layout and
    /// absolute element offset. This does not allocate or copy numerical data.
    pub fn from_storage(storage: Storage, layout: DynLayout, offset: usize) -> Result<Self> {
        Self::validate(&storage, &layout, offset, storage.dtype())?;
        Ok(Self::new(
            StorageRc::new_in(storage, StorageHeaderAlloc),
            layout,
            offset,
            None,
        ))
    }
    /// Publish a contiguous representation-local range of this backing without
    /// copying. The range is in bytes relative to Storage, not this tensor's view.
    /// All aliases of the source become permanently read-only. The leaf retains
    /// the allocation, but exposes only its own format and byte extent; its logical
    /// start offset is zero. CPU/CUDA/HIP are supported.
    ///
    /// # Safety
    /// The complete range must already contain a valid native representation for
    /// `format` (including canonical FP4 bits and validated encoded headers/scales).
    /// GPU writes must precede publication on the owning stream. Bounds, shape and
    /// alignment are checked here; payload validation belongs to the importer.
    pub unsafe fn storage_region(
        &self,
        range: core::ops::Range<usize>,
        format: crate::StorageFormat,
        dims: &[usize],
    ) -> Result<Self> {
        crate::capture::reject("storage region publication inside capture")?;
        anyhow::ensure!(!self.requires_grad(), "detach before publishing a storage region");
        anyhow::ensure!(
            range.start <= range.end && range.len() == format.bytes_for_shape(dims)?,
            "storage region shape mismatch"
        );
        Self::from_storage(
            Storage::region(self.0.storage.clone(), range, format)?,
            DynLayout::contiguous(dims)?,
            0,
        )
    }
    fn validate(storage: &Storage, layout: &DynLayout, offset: usize, dtype: DType) -> Result<()> {
        let end = offset
            .checked_add(layout.span_elements())
            .ok_or(TensorError::StorageBounds)?;
        let valid = match storage.format() {
            crate::StorageFormat::Dense(_) => dtype
                .storage_bytes(end)
                .is_some_and(|bytes| bytes <= storage.num_bytes() && bytes <= isize::MAX as usize),
            crate::StorageFormat::Encoded(format) => {
                anyhow::ensure!(
                    storage.alignment() >= format.storage_alignment(),
                    "encoded storage is not aligned for its representation"
                );
                end <= storage.len()
            }
        };
        if valid {
            Ok(())
        } else {
            Err(TensorError::StorageBounds.into())
        }
    }
    fn new(storage: StorageRc, layout: DynLayout, offset: usize, view_dtype: Option<DType>) -> Self {
        Self(TensorRc::new_in(
            TensorInner {
                storage,
                layout,
                offset,
                view_dtype,
                backprop: None,
                capture_identity: std::cell::Cell::new(None),
                capture_origin: crate::capture::origin(),
                state_name: std::cell::OnceCell::new(),
            },
            TensorHeaderAlloc,
        ))
    }
    pub(crate) fn backprop(&self) -> Option<&crate::autograd::Backprop> {
        self.0.backprop.as_deref()
    }
    pub(crate) fn record_gradient(
        mut self,
        op: crate::autograd::Op,
        gradient: &'static crate::spec::GradientServices,
    ) -> Result<Self> {
        crate::spec::extent(self.layout(), gradient.dtype)?;
        // Only freshly constructed result headers enter here. Domain/owner come
        // from this value; no full duplicate shape or owner is stored in its node.
        Rc::get_mut(&mut self.0).expect("fresh result header").backprop = Some(BackpropBox::new_in(
            crate::autograd::Backprop::new(op, gradient),
            BackpropAlloc,
        ));
        Ok(self)
    }
    pub(crate) fn same_handle(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    pub(crate) fn record_producer(
        mut self,
        producer: Rc<dyn crate::operation::record::Recorded>,
        slot: usize,
    ) -> Result<Self> {
        let output = producer.slots().get(slot).ok_or(TensorError::ShapeMismatch)?;
        let Some(gradient) = output.gradient else {
            return Ok(self.detach());
        };
        crate::spec::extent(self.layout(), gradient.dtype)?;
        // A returned input alias/repeated output or a managed output save shares
        // this header. Fork only the header; never overwrite another value's edge.
        if Rc::get_mut(&mut self.0).is_none() || self.backprop().is_some() {
            self = Self::new(
                self.0.storage.clone(),
                self.0.layout.clone(),
                self.0.offset,
                self.0.view_dtype,
            );
        }
        Rc::get_mut(&mut self.0).expect("fresh producer output").backprop = Some(BackpropBox::new_in(
            crate::autograd::Backprop::produced(producer, slot, gradient),
            BackpropAlloc,
        ));
        Ok(self)
    }
    /// Track this logical value using the leaf convention: F32/F64 preserve
    /// precision; F16/BF16/selected FP8 use F32 cotangents. Encoded weights use
    /// dense BF16 cotangents of their effective decoded values. Leaf admission
    /// does not promise every operation/backend implements that signature. Reuses an
    /// existing tracked identity, including an explicitly selected contract.
    pub fn with_grad(&self) -> Result<Self> {
        crate::reject_capture("creating gradient leaves inside forward capture")?;
        if self.requires_grad() {
            return Ok(self.clone());
        }
        self.with_grad_dtype(crate::autograd::leaf::convention(self)?.dtype)
    }
    /// Select a BF16/F32/F64 cotangent for a floating logical leaf, independently
    /// of its primal storage. Encoded weights accept BF16/F32 logical-value gradients,
    /// not gradients of packed codes, scales or LUT entries. Existing contracts
    /// cannot change under retained graphs; detach to establish a new identity.
    /// Quantizing a tracked dense tensor still requires an explicit surrogate.
    pub fn with_grad_dtype(&self, dtype: DType) -> Result<Self> {
        crate::reject_capture("creating gradient leaves inside forward capture")?;
        if let Some(node) = self.backprop() {
            if node.gradient.dtype != dtype {
                return Err(TensorError::UnsupportedGradient {
                    operation: "changing a recorded cotangent contract",
                    expected: node.gradient.dtype,
                    actual: dtype,
                }
                .into());
            }
            return Ok(self.clone());
        }
        let gradient = crate::autograd::leaf::select(self, dtype)?;
        crate::autograd::leaf::validate(self, gradient)?;
        Self::new(
            self.0.storage.clone(),
            self.0.layout.clone(),
            self.0.offset,
            self.0.view_dtype,
        )
        .record_gradient(crate::autograd::Op::Leaf, gradient)
    }
    /// Describe another read-only region of the SAME backing allocation.
    /// start_offset is absolute within that allocation, not relative to this
    /// view. This is not a writable view or a promise of logical subsetting.
    pub fn view(&self, layout: DynLayout, start_offset: usize) -> Result<Self> {
        crate::capture::reject("raw storage views; use reshape or permute")?;
        if crate::autograd::recording() && self.requires_grad() {
            return Err(TensorError::BackwardNotSupported {
                operation: "raw storage view",
            }
            .into());
        }
        self.view_unrecorded(layout, start_offset)
    }
    pub(crate) fn view_unrecorded(&self, layout: DynLayout, start_offset: usize) -> Result<Self> {
        Self::validate(&self.0.storage, &layout, start_offset, self.dtype())?;
        if self.0.view_dtype.is_some() && self.quantization().is_none() {
            reinterpret::validate_alignment(self.storage(), self.dtype(), start_offset, layout.is_empty())?;
        }
        Ok(Self::new(
            self.0.storage.clone(),
            layout,
            start_offset,
            self.0.view_dtype,
        ))
    }
    pub fn reshape(&self, dims: impl crate::Axes) -> Result<Self> {
        self.reshape_with_shape(dims, &[], || crate::capture::ShapeRule::ReshapeLiteral)
    }
    pub(crate) fn reshape_with_shape(
        &self,
        dims: impl crate::Axes,
        shape_inputs: &[&Tensor],
        shape: impl FnOnce() -> crate::capture::ShapeRule,
    ) -> Result<Self> {
        let output = self.view_unrecorded(self.0.layout.reshape(dims).map_err(TensorError::from)?, self.0.offset)?;
        let output = if crate::autograd::recording() && self.requires_grad() {
            crate::autograd::builtin::shape(output, self, crate::autograd::builtin::Shape::Reshape)?
        } else {
            output
        };
        crate::capture::record(
            || {
                crate::capture::builtin::Reshape {
                    dims: output.layout().dims().collect(),
                }
                .describe(shape())
            },
            &[self],
            shape_inputs,
            &output,
        )?;
        Ok(output)
    }
    /// Read-only logical broadcasting for every storage dtype, without copying.
    /// Autograd records the view and sums expanded axes in backward.
    /// No raw-view provenance is inferred from storage addresses or kernel axes.
    pub fn broadcast_as(&self, dims: &[usize]) -> Result<Self> {
        self.broadcast_with_shape(dims, &[], || crate::capture::ShapeRule::BroadcastLiteral)
    }
    pub(crate) fn broadcast_unrecorded(&self, dims: &[usize]) -> Result<Self> {
        if dims.len() < self.layout().rank() {
            return Err(TensorError::ShapeMismatch.into());
        }
        let leading = dims.len() - self.layout().rank();
        let mut strides = crate::ShapeVec::new();
        strides.resize(dims.len(), 0);
        for axis in leading..dims.len() {
            let source = axis - leading;
            let dim = self.layout().dim(source);
            if dim != dims[axis] && dim != 1 {
                return Err(TensorError::ShapeMismatch.into());
            }
            strides[axis] = if dim == 1 { 0 } else { self.layout().stride(source) };
        }
        let layout = DynLayout::strided(dims, &strides).map_err(TensorError::from)?;
        self.view_unrecorded(layout, self.start_offset())
    }
    pub(crate) fn broadcast_with_shape(
        &self,
        dims: &[usize],
        shape_inputs: &[&Tensor],
        shape: impl FnOnce() -> crate::capture::ShapeRule,
    ) -> Result<Self> {
        let output = self.broadcast_unrecorded(dims)?;
        let output = if crate::autograd::recording() && self.requires_grad() {
            crate::autograd::builtin::shape(output, self, crate::autograd::builtin::Shape::Broadcast)?
        } else {
            output
        };
        crate::capture::record(
            || crate::capture::builtin::Broadcast { dims: dims.into() }.describe(shape()),
            &[self],
            shape_inputs,
            &output,
        )?;
        Ok(output)
    }
    /// Reorder every axis. Accepts positive or negative axes; duplicates are errors.
    pub fn permute(&self, axes: impl crate::Dims) -> Result<Self> {
        let axes = axes.to_indexes(self.layout(), "permute")?;
        let axes = axes.as_ref();
        let output = self.view_unrecorded(self.0.layout.permute(axes).map_err(TensorError::from)?, self.0.offset)?;
        let output = if crate::autograd::recording() && self.requires_grad() {
            crate::autograd::builtin::shape(output, self, crate::autograd::builtin::Shape::Permute(axes.to_vec()))?
        } else {
            output
        };
        crate::capture::record(
            || crate::capture::builtin::Permute { dims: axes.into() }.describe(),
            &[self],
            &[],
            &output,
        )?;
        Ok(output)
    }
    /// Move one axis while preserving the relative order of all other axes.
    pub fn movedim(&self, source: impl crate::Dim, destination: impl crate::Dim) -> Result<Self> {
        let rank = self.layout().rank();
        let source = source.to_index(self.layout(), "movedim")?;
        let destination = destination.to_index(self.layout(), "movedim")?;
        if source == destination {
            return Ok(self.clone());
        }
        let mut axes = (0..rank).collect::<crate::ShapeVec>();
        axes.remove(source);
        axes.insert(destination, source);
        self.permute(axes.as_slice())
    }
    #[inline]
    pub fn layout(&self) -> &DynLayout {
        &self.0.layout
    }
    #[inline]
    pub fn storage(&self) -> &Storage {
        &self.0.storage
    }
    /// Whether dropping this local handle releases the final numerical owner.
    /// Includes cloned handles AND independently shared layout views. This is not
    /// a GPU completion test or permission to overwrite a submitted allocation.
    pub fn is_storage_unique(&self) -> bool {
        Rc::strong_count(&self.0) == 1 && Rc::strong_count(&self.0.storage) == 1 && self.0.storage.parent_is_unique()
    }
    /// Borrow the execution identity. Use device().to_owned() to retain an owner.
    pub fn device(&self) -> DeviceRef<'_> {
        self.0.storage.device()
    }
    #[inline]
    pub fn start_offset(&self) -> usize {
        self.0.offset
    }
    /// Logical scalar interpretation of this view. Storage retains its original
    /// dtype; a dense bitcast or encoded decode selection never changes other views.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.0.view_dtype.unwrap_or_else(|| self.0.storage.dtype())
    }
    /// Select a decoded value type without changing encoded bytes or other views.
    /// Dense casts and quantizer arithmetic are not affected by this operation.
    pub fn with_dequant_dtype(&self, dtype: DType) -> Result<Self> {
        let format = self.quantization().ok_or(TensorError::EncodedOperation {
            operation: "decode interpretation of dense storage",
        })?;
        crate::QuantizedType::new(format, dtype)?;
        crate::capture::reject("changing encoded decode interpretation inside capture")?;
        if self.dtype() == dtype {
            return Ok(self.clone());
        }
        if crate::autograd::recording() && self.requires_grad() {
            return Err(TensorError::BackwardNotSupported {
                operation: "changing tracked decode dtype; select it before with_grad",
            }
            .into());
        }
        Ok(Self::new(
            self.0.storage.clone(),
            self.0.layout.clone(),
            self.0.offset,
            Some(dtype),
        ))
    }
    #[inline]
    pub fn numel(&self) -> usize {
        self.0.layout.numel()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.layout.is_empty()
    }
    pub fn shares_storage(&self, other: &Self) -> bool {
        self.0.storage.allocation_identity() == other.0.storage.allocation_identity()
    }
    // Elide alias-index work for a private gradient. This is not a condition for
    // writing: shared handles are still writable under the existing borrow rules.
    // Both shared headers and independent views/weak owners can expose the data.
    pub(crate) fn storage_may_be_aliased(&self) -> bool {
        Rc::strong_count(&self.0) != 1
            || Rc::weak_count(&self.0) != 0
            || Rc::strong_count(&self.0.storage) != 1
            || Rc::weak_count(&self.0.storage) != 0
            || !self.0.storage.parent_is_unique()
    }

    /// Borrow CPU values. The guard prevents mutation through a shared TensorMut
    /// until it is dropped; ordinary Tensor handles do not prevent mutation.
    pub fn as_slice<T: TensorElement>(&self) -> Result<crate::TensorRead<'_, T>> {
        crate::capture::host_read()?;
        if !self.0.layout.is_contiguous() {
            return Err(TensorError::NonContiguous.into());
        }
        self.read_values::<T>()
    }
    pub fn get<T: TensorElement>(&self, coordinates: &[usize]) -> Result<T> {
        crate::capture::host_read()?;
        if self.dtype() != T::DTYPE {
            return Err(TensorError::DType {
                expected: T::DTYPE,
                actual: self.dtype(),
            }
            .into());
        }
        let index = self.0.layout.offset(coordinates).map_err(TensorError::from)?;
        self.read_values::<T>()?
            .get(index)
            .copied()
            .ok_or_else(|| TensorError::StorageBounds.into())
    }
    // A typed borrow of the view's address span, starting at its logical origin.
    // Consumers apply layout strides, never the absolute storage offset again.
    pub(crate) fn read_values<T: TensorElement>(&self) -> Result<crate::TensorRead<'_, T>> {
        if self.dtype() != T::DTYPE {
            return Err(TensorError::DType {
                expected: T::DTYPE,
                actual: self.dtype(),
            }
            .into());
        }
        self.0
            .storage
            .read_values::<T>(self.0.offset, self.0.layout.span_elements())
    }
}

impl Tensor {
    pub(crate) fn capture_identity(&self) -> Option<std::num::NonZeroU64> {
        self.0.capture_identity.get()
    }
    pub(crate) fn set_capture_identity(&self, identity: std::num::NonZeroU64) {
        self.0.capture_identity.set(Some(identity));
    }
    pub(crate) fn capture_origin(&self) -> Option<&Rc<()>> {
        self.0.capture_origin.as_ref()
    }
    pub(crate) fn capture_state_name(&self) -> Option<&str> {
        self.0.state_name.get().map(AsRef::as_ref)
    }
    pub(crate) fn set_capture_state_name(&self, name: Rc<str>) {
        let _ = self.0.state_name.set(name);
    }
    pub(crate) fn capture_header_address(&self) -> usize {
        Rc::as_ptr(&self.0).addr()
    }
    // An opaque identity output needs a separate value token, not a storage copy.
    // Preserve its existing derivative relationship when recording is enabled.
    pub(crate) fn capture_fresh_alias(&self) -> Self {
        let output = Self::new(
            self.0.storage.clone(),
            self.0.layout.clone(),
            self.0.offset,
            self.0.view_dtype,
        );
        if crate::autograd::recording() && self.requires_grad() {
            crate::autograd::builtin::shape(output, self, crate::autograd::builtin::Shape::Reshape)
                .expect("alias preserves the checked cotangent domain")
        } else {
            output
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::{
        BackwardMode,
        backward,
    };

    #[clumsy_compute_macros::test]
    async fn mesh_scatters_each_tied_term_and_releases_whole_temporaries_between_uses() -> Result<()> {
        use crate::mesh::*;
        use futures_util::future::LocalBoxFuture;
        use std::cell::RefCell;

        // Observe the storage, not just a header: a detached leaf, transpose
        // or saved primal would all keep the allocation alive.
        #[derive(Default)]
        struct Watch(RefCell<Vec<std::rc::Weak<Storage, StorageHeaderAlloc>>>);
        impl Exchange for Watch {
            fn send<'a>(&'a self, _: ExchangeKey, _: &'a Tensor) -> LocalBoxFuture<'a, Result<()>> {
                unreachable!()
            }
            fn receive<'a>(&'a self, _: ExchangeKey, _: Landing<'a>) -> LocalBoxFuture<'a, Result<Tensor>> {
                unreachable!()
            }
            fn poison(&self, _: &str) {}
            fn shards<'a>(
                &'a self,
                _: u64,
                _: u32,
                _: MeshCoord,
                op: &'a Transition,
                _: &'a ValueLabel,
                source: &'a Tensor,
            ) -> Option<LocalBoxFuture<'a, Result<Tensor>>> {
                Some(Box::pin(async move {
                    assert!(self.0.borrow().iter().all(|storage| storage.strong_count() == 0));
                    match op {
                        Transition::AllGather { .. } => {
                            let weight = Tensor::from_slice(&[2f64, 3.], &[2])?;
                            self.0.borrow_mut().push(Rc::downgrade(&weight.0.storage));
                            Ok(weight)
                        }
                        // The other replica contributes zero.
                        Transition::ReduceScatter { .. } => {
                            self.0.borrow_mut().push(Rc::downgrade(&source.0.storage));
                            Tensor::from_slice(&source.as_slice::<f64>()?[..1], &[1])
                        }
                        _ => unreachable!(),
                    }
                }))
            }
        }
        async fn twice([x, w]: [MeshValue; 2]) -> Result<[RegionOutput; 1]> {
            Ok([x.mul(&w).await?.mul(&w).await?.into()])
        }
        let mesh = MeshShape::new(2, 1, 1)?;
        let at = MeshCoord::ORIGIN;
        let home = MeshLayout::at(mesh, at)?;
        let cut = home.clone().across(
            MeshAxis::Replica,
            Spread::Shard {
                tensor_axis: 0,
                pieces: PieceMap::new(2, 1, &[1], &[0, 1], 2)?.into(),
            },
        )?;
        let input = |dims: &[usize]| {
            Declared::new(
                ValueLabel {
                    layout: cut.clone(),
                    dims: dims.into(),
                    format: crate::StorageFormat::Dense(crate::DType::F64),
                },
                true,
            )
        };
        let compute = home.across(MeshAxis::Replica, Spread::Replica)?;
        for replicated in [true, false] {
            let mut w = input(&[2]);
            if replicated {
                w.label.layout = compute.clone();
            }
            w.binding = Some(InputBinding {
                name: "w".into(),
                gradient: if replicated {
                    GradientPlacement::Sharded { update: cut.clone() }
                } else {
                    GradientPlacement::Via(cut.clone())
                },
                compute: compute.clone(),
            });
            let plan = Rc::new(dry_run(mesh, [input(&[2, 2]), w], twice).await?);
            for seeded in [true, false] {
                let watch = Rc::new(Watch::default());
                let x = Tensor::from_slice(&[1f64, 1.], &[1, 2])?;
                let part = if replicated {
                    Tensor::from_slice(&[2f64, 3.], &[2])?
                } else {
                    Tensor::from_slice(&[2f64], &[1])?
                };
                let run = follow(
                    &plan,
                    at,
                    0,
                    &Device::Cpu,
                    watch.clone(),
                    [Some(x.clone()), Some(part)],
                    twice,
                )
                .await?;
                let gathers = if replicated { 0 } else { 2 };
                assert_eq!(watch.0.borrow().len(), gathers);
                assert!(watch.0.borrow().iter().all(|storage| storage.strong_count() == 0));
                let [_, gradient] = run.backward([seeded.then_some(x)]).await?;
                assert_eq!(gradient.unwrap().as_slice::<f64>()?[0], if seeded { 4. } else { 0. });
                assert_eq!(watch.0.borrow().len(), 2 * gathers + 2); // two whole gradient terms
                assert!(watch.0.borrow().iter().all(|storage| storage.strong_count() == 0));
            }
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn checkpoint_releases_original_and_replayed_interior_payloads() {
        use crate::{
            GradientSpec,
            OutputSpec,
            ValueSpec,
            operation::checkpoint::region,
        };
        let x = Tensor::from_slice(&[2f64; 17], &[17]).unwrap().with_grad().unwrap();
        let input = Rc::downgrade(&x.0);
        let observed = Rc::new(std::cell::RefCell::new(Vec::new()));
        let watch = observed.clone();
        let description = OutputSpec {
            value: ValueSpec::dense::<f64>(&[17], Device::Cpu).unwrap(),
            cotangent: Some(GradientSpec::dense::<f64>(&[17], Device::Cpu).unwrap()),
        };
        let [y] = region(
            std::array::from_ref(&x),
            [description],
            async move |[x]: &[Tensor; 1]| {
                let hidden = x.mul(x).await?;
                watch.borrow_mut().push(Rc::downgrade(&hidden.0.storage));
                Ok([hidden.mul(x).await?])
            },
        )
        .await
        .unwrap();
        assert!(
            observed.borrow().iter().all(|weak| weak.upgrade().is_none()),
            "original interior payload retained"
        );
        let gradients = backward(&y, None, BackwardMode::Detached).await.unwrap();
        assert_eq!(
            gradients.get(&x).unwrap().unwrap().as_slice::<f64>().unwrap(),
            [12.; 17]
        );
        assert_eq!(observed.borrow().len(), 2);
        assert!(
            observed.borrow().iter().all(|weak| weak.upgrade().is_none()),
            "replayed interior payload retained"
        );
        drop(x);
        assert!(input.upgrade().is_some());
        drop(y);
        assert!(input.upgrade().is_none());
        assert_eq!(
            Rc::strong_count(&observed),
            1,
            "checkpoint closure retained after graph drop"
        );
    }

    #[clumsy_compute_macros::test]
    async fn capture_metadata_does_not_keep_intermediate_storage_alive() {
        let input = Tensor::from_slice(&[2f32; 17], &[17]).unwrap();
        let mut intermediate = None;
        let captured = crate::capture::with_capture(async {
            crate::capture::input("input", &input)?;
            let value = input.apply(clumsy_compute::ops::UMul(3f32)).await?;
            intermediate = Some(Rc::downgrade(&value.0.storage));
            let output = value.apply(clumsy_compute::ops::UAdd(1f32)).await?;
            drop(value);
            assert!(
                intermediate.as_ref().unwrap().upgrade().is_none(),
                "capture retained an intermediate activation"
            );
            Ok(output)
        })
        .await
        .unwrap();
        assert_eq!(captured.trace.nodes.len(), 2);
        assert!(captured.unnamed_state.is_empty());
        assert!(intermediate.unwrap().upgrade().is_none());
        assert_eq!(captured.output.as_slice::<f32>().unwrap(), [7.; 17]);
    }

    #[test]
    fn cached_header_memory_waits_for_actual_tensor_and_storage_weaks() {
        crate::cache::set_enabled(true);
        crate::cache::clear();
        let a = Tensor::from_slice(&[3u32; 9], &[9]).unwrap();
        let header = Rc::as_ptr(&a.0);
        let storage = Rc::as_ptr(&a.0.storage);
        let weak_header = Rc::downgrade(&a.0);
        let weak_storage = Rc::downgrade(&a.0.storage);
        drop(a);
        assert!(weak_header.upgrade().is_none());
        assert!(weak_storage.upgrade().is_none());
        assert_eq!(TensorHeaderAlloc::cached_blocks(), 0);
        assert_eq!(StorageHeaderAlloc::cached_blocks(), 0);
        let b = Tensor::from_slice(&[4u32; 9], &[9]).unwrap();
        assert_ne!(Rc::as_ptr(&b.0), header);
        assert_ne!(Rc::as_ptr(&b.0.storage), storage);
        drop(weak_header);
        drop(weak_storage);
        let c = Tensor::from_slice(&[5u32; 9], &[9]).unwrap();
        assert_eq!(Rc::as_ptr(&c.0), header);
        assert_eq!(Rc::as_ptr(&c.0.storage), storage);
        assert_eq!(b.as_slice::<u32>().unwrap(), [4; 9]);
        assert_eq!(c.as_slice::<u32>().unwrap(), [5; 9]);
    }

    #[clumsy_compute_macros::test]
    async fn detached_backward_leaves_no_saved_output_or_parent_cycles() {
        let input = Tensor::from_slice(&[2f64], &[]).unwrap().with_grad().unwrap();
        let input_weak = Rc::downgrade(&input.0);
        let output = input.mul(&input).await.unwrap();
        let output_weak = Rc::downgrade(&output.0);
        drop(input);
        assert!(input_weak.upgrade().is_some());
        let gradients = backward(&output, None, BackwardMode::Detached).await.unwrap();
        drop(output);
        assert!(output_weak.upgrade().is_none());
        assert!(input_weak.upgrade().is_none());
        assert_eq!(gradients.len().unwrap(), 1);
    }

    #[clumsy_compute_macros::test]
    async fn graph_building_gradients_retain_only_their_needed_graph_lifetime() {
        let input = Tensor::from_slice(&[2f64], &[]).unwrap().with_grad().unwrap();
        let weak = Rc::downgrade(&input.0);
        let output = input.mul(&input).await.unwrap();
        let gradients = backward(&output, None, BackwardMode::Recorded).await.unwrap();
        drop(output);
        drop(input);
        assert!(weak.upgrade().is_some());
        drop(gradients);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn header_and_optional_training_state_are_bounded() {
        let tensor = Tensor::from_vec(vec![1u8], &[]).unwrap();
        assert_eq!(size_of::<Tensor>(), size_of::<usize>());
        assert_eq!(tensor.numel(), 1);
        {
            assert_eq!(size_of::<Option<BackpropBox>>(), size_of::<usize>());
            assert!(tensor.0.backprop.is_none());
            assert!(
                size_of::<crate::autograd::Backprop>() <= size_of::<[usize; 8]>(),
                "saved operation metadata inflated every graph node to {} bytes",
                size_of::<crate::autograd::Backprop>()
            );
        }
        println!(
            "TENSOR_LAYOUT handle={} inner={} layout={} cpu_storage={} storage={}",
            size_of::<Tensor>(),
            size_of::<TensorInner>(),
            size_of::<DynLayout>(),
            size_of::<crate::storage::CpuAllocation>(),
            size_of::<Storage>()
        );
    }

    #[clumsy_compute_macros::test]
    async fn managed_output_keeps_payload_not_its_own_graph_header() -> Result<()> {
        use crate::operation::{
            self as api,
            BackwardContext,
            Contribution,
            Forward,
            ForwardContext,
            Operation,
            Saved,
            TensorOperation,
            Vjp,
        };
        struct ExpAndAlias;
        struct Rule(Saved);
        impl Operation for ExpAndAlias {
            const KEY: &'static str = "test.exp-and-alias";
            const INPUTS: &'static [&'static str] = &["x"];
            const OUTPUTS: &'static [&'static str] = &["exp", "identity"];
        }
        impl TensorOperation<1, 2> for ExpAndAlias {
            type Output = [Tensor; 2];
            type Backward = Rule;
            fn resolve(
                &self,
                [x]: &[crate::ValueSpec; 1],
                [g]: &[Option<crate::GradientSpec>; 1],
            ) -> Result<[crate::OutputSpec; 2]> {
                let spec = crate::OutputSpec {
                    value: x.clone(),
                    cotangent: g.clone(),
                };
                Ok([spec.clone(), spec])
            }
            async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Self::Output, Rule>> {
                cx.finish([x.exp().await?, x.clone()], |save| Ok(Rule(save.output(0)?)))
            }
        }
        impl Vjp<1, 2> for Rule {
            async fn gradients(
                &self,
                cx: &BackwardContext<'_>,
                [a, b]: &[Option<&Tensor>; 2],
                _: [bool; 1],
            ) -> Result<[Contribution; 1]> {
                let a = match a {
                    Some(g) => Some(g.mul(&cx.value(&self.0)?).await?),
                    None => None,
                };
                Ok([match (a, b) {
                    (Some(a), Some(b)) => Contribution::Value(a.add(b).await?),
                    (Some(a), None) => Contribution::Value(a),
                    (None, Some(b)) => Contribution::Value((*b).clone()),
                    _ => Contribution::Zero,
                }])
            }
        }
        let x = Tensor::from_slice(&[2f64], &[])?.with_grad()?;
        let input = Rc::downgrade(&x.0);
        let [a, b] = api::invoke(ExpAndAlias, std::array::from_ref(&x)).await?;
        let header = Rc::downgrade(&a.0);
        let payload = Rc::downgrade(&a.0.storage);
        drop(x);
        drop(a);
        assert!(header.upgrade().is_none());
        assert!(payload.upgrade().is_some());
        assert!(input.upgrade().is_some());
        let gradients = backward(&b, None, BackwardMode::Detached).await?;
        assert_eq!(gradients.len()?, 1);
        drop(b);
        assert!(payload.upgrade().is_none());
        assert!(input.upgrade().is_none());
        Ok(())
    }
}
