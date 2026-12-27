//! A worker-driven WebGPU submission through Tensor's initialized provider.
//! The SDK lets us set a resource origin and a separate packet offset explicitly.
#![cfg(target_arch = "wasm32")]

use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_kernels::{
    backend::{
        Access,
        BufferSpec,
        Format,
        Initialization,
        KernelPacket,
        KernelView,
        ResourceView,
    },
    data::arguments::FillArgs,
};
use clumsy_tensor::{
    DType,
    Device,
    DynamicDevice,
};
use futures_util::{
    FutureExt,
    StreamExt,
    lock::Mutex,
    stream::FuturesUnordered,
};
use wasm_bindgen::prelude::*;

/// Resolve the JS promise only after the runtime drains the device.
#[wasm_bindgen]
pub async fn check_webgpu() -> Result<String, JsError> {
    check().await.map_err(|error| JsError::new(&format!("{error:#}")))
}

async fn check() -> Result<String> {
    let (owner, info) = clumsy_runtime::nested(fill()).await?;
    // Each session gets a distinct waker. Before yielding to JS, replace the
    // first session's queue marker, then let the middle and last share one.
    let gate = Mutex::new(());
    let hold = gate.lock().await;
    let mut sessions = FuturesUnordered::new();
    for gate in [None, Some(&gate), None] {
        let owner = owner.clone();
        sessions.push(clumsy_runtime::nested(async move {
            // Submit but cancel the explicit wait. Only runtime teardown can
            // wake this session once the root returns.
            ensure!(
                owner.erased().synchronize().now_or_never().is_none(),
                "expected pending WebGPU work"
            );
            if let Some(gate) = gate {
                drop(gate.lock().await);
            }
            Ok::<_, anyhow::Error>(())
        }));
        ensure!(
            sessions.next().now_or_never().is_none(),
            "expected pending WebGPU teardown"
        );
    }
    drop(hold);
    while let Some(done) = sessions.next().await {
        done?;
    }
    Ok(format!("WEBGPU_FILL_PASS WEBGPU_DRAIN_PASS {info}"))
}

async fn fill() -> Result<(DynamicDevice, String)> {
    let Device::Dynamic(owner) = Device::webgpu().await? else {
        anyhow::bail!("expected a WebGPU owner");
    };
    let device = owner.erased();
    let info = clumsy_wgpu_backend::adapter_info(device).context("expected the WGPU provider")?;
    let module = clumsy_wgpu_backend::data_module();
    let loaded = owner.load_module(&module).await?;

    const LEN: usize = 65;
    const VALUE: u32 = 0x1234_5678;
    const BYTES: usize = (3 + LEN + 1) * 4;
    let spec = BufferSpec::new(Format::Dense(DType::U32), BYTES, 4)?;
    let buffer = device.upload(spec, vec![0xa5; BYTES]).await?;
    let output = ResourceView::new(&*buffer, 8, (1 + LEN) * 4, Access::Write, Initialization::Initialized)?;
    let args = FillArgs::new(std::ptr::without_provenance_mut(4), LEN, VALUE);
    let kernel = args.kernel();
    let form = kernel.shader_form().context("fill has no shader form")?;
    let packet = KernelPacket::resolved(form, &args, |offset| Ok((0, offset)))?;
    // Compare against the shader's words, not the host's offset_of! result.
    ensure!(
        packet.views()
            == [KernelView {
                resource: 0,
                position: 0
            }]
    );
    ensure!(packet.bytes() == [4, 0, LEN as u32, 0, VALUE, 0].map(u32::to_le_bytes).as_flattened());
    let work = kernel.admission().context("fill has no work predicate")?(&args)?;
    let call = packet.operation(Some(&module), kernel.name(), work);
    // SAFETY: this private initialized buffer has no other users. The fill
    // starts one word into the view and ends exactly at its exclusive end.
    unsafe {
        let mut dispatch = device
            .prepare(call, &[output], Some(&*loaded), Default::default())
            .await?;
        dispatch.run()?;
    }
    device.synchronize().await?;
    let all = ResourceView::new(&*buffer, 0, BYTES, Access::Read, Initialization::Initialized)?;
    // SAFETY: the upload initialized the guards and the only writer has finished.
    let bytes = unsafe { device.readback(all).await? };
    let mut expected = [[0xa5; 4]; BYTES / 4];
    expected[3..3 + LEN].fill(VALUE.to_le_bytes());
    ensure!(
        bytes == expected.as_flattened(),
        "WebGPU fill or guard mismatch: {bytes:?}"
    );
    Ok((owner, format!("{info:?}")))
}
