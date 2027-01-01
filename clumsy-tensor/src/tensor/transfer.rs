//! Rebuild the original logical view on transferred storage, independent of staging.
use super::{
    StorageHeaderAlloc,
    StorageRc,
    reinterpret,
};
use crate::{
    Device,
    HostBuffers,
    Result,
    Storage,
    Tensor,
};
use futures_util::FutureExt;

impl Tensor {
    /// Transfer the exact backing and preserve this view's layout and offset.
    /// Same-owner transfers only clone the handle. GPU completion is awaited;
    /// CUDA/HIP transit uses one shared registered host allocation. Setup and
    /// cancellation can block. Other cross-owner routes use host staging. This API
    /// works independently of the calling thread's automatic-transfer permission.
    /// Tracked CPU/CUDA/HIP transfers preserve the cotangent contract and return
    /// logical gradients to the original owner; capture/shader gradients are separate.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::tensor::to_device"))]
    pub async fn to_device(&self, device: &Device) -> Result<Self> {
        // Check read access even when the same-owner path only clones the handle.
        {
            let _backing = self.0.storage.read_encoded()?;
            #[cfg(feature = "fastrace")]
            fastrace::local::LocalSpan::add_property(|| ("backing_bytes", _backing.num_bytes().to_string()));
        }
        // Preserve the selected view's minimum, not incidental source allocation
        // over-alignment. Encoded reconstruction does not reinterpret its bytes.
        #[cfg(feature = "dynamic")]
        let view_alignment = if self.quantization().is_some() || self.is_empty() {
            1
        } else {
            reinterpret::alignment(self.dtype()).unwrap_or(1)
        };
        transfer_to(self, device, || {
            self.0.storage.copy_to(
                device,
                #[cfg(feature = "dynamic")]
                view_alignment,
            )
        })
        .await
    }
}

impl HostBuffers {
    /// Transfer the full backing through shared CUDA/HIP slots. As with
    /// [`Tensor::to_device`], a same-owner request just clones the handle.
    /// Cross-owner transfers preserve layout, offset, encoding, decode dtype
    /// and autograd, with no CPU payload copy. Use [`Self::download`] for a
    /// detached read of just the contiguous logical view.
    ///
    /// The source pool must use the input's compute stream and `target` must
    /// be a registered peer from [`Self::share_with`]. Each request transfers
    /// one chunk at a time, bounded by the slot capacity. Extra slots permit
    /// concurrent requests. Allocation and cancellation may block.
    pub async fn transfer(&self, input: &Tensor, target: &Self) -> Result<Tensor> {
        transfer_to(input, &target.device().to_owned(), || {
            input.storage().copy_with_buffers(self, target)
        })
        .await
    }
}

// A copy between owners is never cheap, and its future nests the whole staging
// and completion path. It is erased so that path stays out of the layout of
// every future that can reach a transfer, such as a cast awaiting its status
// readback. `copy` is called on the cross-owner arm only, so a same-owner
// request still allocates nothing.
async fn transfer_to<F: core::future::Future<Output = Result<Storage>>>(
    input: &Tensor,
    device: &Device,
    copy: impl FnOnce() -> F,
) -> Result<Tensor> {
    if input.device().same_device(&device.as_ref()) {
        return Ok(input.clone());
    }
    crate::capture::reject("cross-device transfer inside captured forward")?;
    let tracked = crate::autograd::recording() && input.requires_grad();
    let storage = copy().boxed_local().await?;
    Tensor::validate(&storage, &input.0.layout, input.0.offset, input.dtype())?;
    if input.0.view_dtype.is_some() && input.quantization().is_none() {
        reinterpret::validate_alignment(&storage, input.dtype(), input.0.offset, input.is_empty())?;
    }
    let output = Tensor::new(
        StorageRc::new_in(storage, StorageHeaderAlloc),
        input.0.layout.clone(),
        input.0.offset,
        input.0.view_dtype,
    );
    let output = if tracked {
        crate::autograd::builtin::transfer(output, input)?
    } else {
        output
    };
    Ok(output)
}
