//! Reusable host packing and tensor backing for bounded training minibatches.

use crate::{
    Device,
    Result,
    Tensor,
    TensorMut,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::TensorElement;

/// A fixed-capacity, row-major input buffer on one execution owner.
///
/// Construction allocates initialized host and tensor buffers once. Fill the
/// active host prefix with [`Self::rows_mut`], then publish it with
/// [`Self::upload`]. Both buffers retain their capacity across full and short
/// minibatches. This supports packing shuffled records without constructing a
/// fresh host Vec and tensor payload for every minibatch. Tensor views and the
/// surrounding model graph can still allocate their own metadata or temporaries.
///
/// This is an input workspace: both buffers stay live until it is dropped. A
/// [`clumsy_tensor::TensorPool`] instead caches backing only after its final user
/// releases it, for example detached intermediate gradients. Using the two
/// together reuses different memory; neither requires resetting a bump arena.
/// One host buffer and one tensor buffer each hold `capacity * width` elements.
/// On CPU these are still separate buffers; on a GPU the tensor buffer belongs
/// to the execution owner supplied at construction.
///
/// Upload copies the full capacity, including the unused tail of a short batch.
/// Only the returned `[rows, width]` view is active. This trades a bounded final
/// batch copy for stable allocation and shape-independent reuse.
///
/// Returned views share writable backing: a later upload changes earlier views.
/// Finish every forward/backward operation that reads a batch before refilling
/// it. Retaining a Tensor handle does not freeze its values. A live CPU read
/// guard blocks upload through Tensor's ordinary storage-borrow checks, but a
/// saved graph operand is not a snapshot. The caller chooses a reuse boundary
/// after that graph has finished reading the batch.
///
/// ```
/// use clumsy_nn::{BatchBuffer, Device};
/// # clumsy_runtime::block_on(async {
/// let mut batch = BatchBuffer::<f32>::new(64, 2, &Device::Cpu).await?;
/// batch.rows_mut(2)?.copy_from_slice(&[1., 2., 3., 4.]);
/// let input = batch.upload(2).await?;
/// assert_eq!(input.layout().dims().collect::<Vec<_>>(), [2, 2]);
/// assert_eq!(input.as_slice::<f32>()?, [1., 2., 3., 4.]);
/// # Ok::<(), clumsy_nn::Error>(())
/// # })?;
/// # Ok::<(), clumsy_nn::Error>(())
/// ```
pub struct BatchBuffer<T: TensorElement> {
    host: Vec<T>,
    tensor: TensorMut,
    capacity: usize,
    width: usize,
}

impl<T: TensorElement + Default> BatchBuffer<T> {
    /// Allocate for at most `capacity` rows of `width` elements each.
    /// Width must be positive; zero row capacity is supported. CPU and native
    /// copies follow Tensor's existing dtype and owner capabilities.
    pub async fn new(capacity: usize, width: usize, device: &Device) -> Result<Self> {
        ensure!(width > 0, "batch row width must be positive");
        let elements = capacity.checked_mul(width).context("batch element count overflow")?;
        let bytes = elements
            .checked_mul(size_of::<T>())
            .context("batch byte count overflow")?;
        ensure!(
            bytes <= isize::MAX as usize,
            "batch allocation exceeds addressable size"
        );
        let mut host = Vec::new();
        host.try_reserve_exact(elements)?;
        host.resize(elements, T::default());
        let tensor = TensorMut::from_slice_on(&host, &[capacity, width], device).await?;
        Ok(Self {
            host,
            tensor,
            capacity,
            width,
        })
    }
}

impl<T: TensorElement> BatchBuffer<T> {
    /// Maximum number of rows; it never grows after construction.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of contiguous elements in each row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Payload bytes in each buffer. One host buffer and one tensor buffer are
    /// retained, so their combined payload storage is twice this amount.
    pub fn capacity_bytes(&self) -> usize {
        self.host.len() * size_of::<T>()
    }

    fn check_rows(&self, rows: usize) -> Result<usize> {
        ensure!(rows <= self.capacity, "minibatch rows exceed fixed buffer capacity");
        Ok(rows * self.width)
    }

    /// Lend the initialized host prefix for `rows` complete rows.
    /// Existing values remain until overwritten; callers fill the whole active
    /// prefix. This does not modify or synchronize the tensor buffer.
    pub fn rows_mut(&mut self, rows: usize) -> Result<&mut [T]> {
        let elements = self.check_rows(rows)?;
        Ok(&mut self.host[..elements])
    }

    /// Copy host values into the retained tensor and return its active row view.
    /// The copy covers the full capacity, even when `rows` selects a short batch.
    /// All previously returned views observe this same backing after the write.
    /// A successful await completes the copy, including native upload.
    /// This operation is outside graph capture and does not record gradients.
    /// Bounds are checked before writing; backend errors or cancellation have
    /// TensorMut's ordinary partial-write contract.
    pub async fn upload(&mut self, rows: usize) -> Result<Tensor> {
        self.check_rows(rows)?;
        let view = self.tensor.narrow(0, 0, rows)?;
        self.tensor.set_slice(&self.host).await?;
        Ok(view)
    }
}
