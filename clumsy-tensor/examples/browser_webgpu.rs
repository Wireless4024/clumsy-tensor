//! Tensor operations and first-order gradients on the browser CPU or WebGPU.
//! The SDK lets us set a resource origin and a separate packet offset explicitly.
#![cfg(target_arch = "wasm32")]

#[path = "browser_webgpu/operations.rs"]
mod operations;
#[path = "browser_webgpu/smollm3.rs"]
mod smollm3;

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
    unary,
};
use clumsy_tensor::{
    DType,
    Device,
    DynamicDevice,
    Silu,
    SiluVariant,
    Tensor,
    TensorMut,
    operation::kernel::Kernel,
    transfer,
};
use futures_util::{
    FutureExt,
    StreamExt,
    lock::Mutex,
    stream::FuturesUnordered,
};
use wasm_bindgen::prelude::*;

/// Use the same WASM and checks without requesting a GPU adapter.
#[wasm_bindgen]
pub async fn check_cpu() -> Result<String, JsError> {
    clumsy_runtime::nested(operations::check(&Device::Cpu))
        .await
        .map_err(|error| JsError::new(&format!("{error:#}")))?;
    Ok("CPU_AUTOGRAD_PASS".into())
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn now() -> f64;

    #[wasm_bindgen(catch, js_namespace = globalThis, js_name = verifyAdapter)]
    fn verify_adapter(device: &JsValue) -> Result<String, JsValue>;

    #[wasm_bindgen(catch, js_namespace = globalThis, js_name = verifySilu)]
    async fn verify_silu(device: &JsValue, native: Box<[f32]>, accurate: Box<[f32]>) -> Result<JsValue, JsValue>;
}

/// Run the same seeded transformer and SGD step on either browser device.
#[wasm_bindgen]
pub async fn check_smollm3(cpu: bool, fixture: Box<[u8]>, bench: bool) -> Result<String, JsError> {
    clumsy_runtime::nested(async {
        let (device, info) = if cpu {
            (Device::Cpu, "CPU".to_owned())
        } else {
            let (owner, info) = webgpu().await?;
            (Device::Dynamic(owner), info)
        };
        let report = smollm3::check(&device, &fixture, bench).await?;
        Ok::<_, anyhow::Error>(format!("SMOLLM3_PASS {report} device={info}"))
    })
    .await
    .map_err(|error| JsError::new(&format!("{error:#}")))
}

/// Resolve the JS promise only after the runtime drains the device.
#[wasm_bindgen]
pub async fn check_webgpu(cases: &[f32]) -> Result<String, JsError> {
    check(cases).await.map_err(|error| JsError::new(&format!("{error:#}")))
}

async fn check(cases: &[f32]) -> Result<String> {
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
    let report = clumsy_runtime::nested(silu(&owner, cases)).await?;
    clumsy_runtime::nested(operations::check(&Device::Dynamic(owner))).await?;
    Ok(format!(
        "WEBGPU_FILL_PASS WEBGPU_DRAIN_PASS WEBGPU_SILU_PASS WEBGPU_AUTOGRAD_PASS F64_SQR_CPU_FALLBACK_PASS {report} {info}"
    ))
}

async fn silu(owner: &DynamicDevice, cases: &[f32]) -> Result<String> {
    let _no_fallback = transfer::auto_transfer_scope(false);
    let device = Device::Dynamic(owner.clone());
    let mut padded = vec![f32::from_bits(0x3f01_2345); 1 + cases.len() + 8];
    padded[1..=cases.len()].copy_from_slice(cases);
    let input = Tensor::from_slice_on(&padded, &[padded.len()], &device)
        .await?
        .narrow(0, 1, cases.len())?;
    let native = run_silu(&device, &input, SiluVariant::Native).await?;
    let accurate = run_silu(&device, &input, SiluVariant::Accurate).await?;
    let gpu = clumsy_wgpu_backend::webgpu_device(owner.erased()).context("expected a browser GPUDevice")?;
    verify_silu(gpu.as_ref(), native, accurate)
        .await
        .map_err(|error| anyhow::anyhow!("SiLU reference: {error:?}"))?
        .as_string()
        .context("missing SiLU report")
}

async fn run_silu(device: &Device, input: &Tensor, variant: SiluVariant) -> Result<Box<[f32]>> {
    let op = Silu::new(variant);
    let result = input.apply(op).await?;
    ensure!(result.device().same_device(&device.as_ref()) && !transfer::auto_transfer_enabled());

    // apply allocates exactly the result. Replay the same entry through the
    // Tensor kernel interface to inspect the words on either side of its writes.
    const GUARD: u32 = 0xa7c3_5e91;
    let initial = vec![f32::from_bits(GUARD); 3 + input.numel() + 9];
    let mut guarded = TensorMut::from_slice_on(&initial, &[initial.len()], device).await?;
    let prepared = unary::prepare(input.layout())?;
    let entry = <Silu as unary::UnaryKernel<f32>>::CONTIGUOUS;
    let module = clumsy_wgpu_backend::unary_module();
    // SAFETY: the input is a contiguous view, the distinct destination is
    // initialized and has room for all input elements after its three guards.
    unsafe {
        Kernel::new(device, &module, &entry)
            .write_into(
                &[input],
                &mut [&mut guarded],
                &[],
                &prepared.work::<f32>()?,
                |inputs, outputs, _| {
                    Ok(prepared.bind(
                        inputs[0].dense::<f32>()?,
                        outputs[0].dense::<f32>()?.wrapping_add(3),
                        op,
                    ))
                },
            )
            .await?;
    }
    let host = result.to_device(&Device::Cpu).await?;
    let replay = guarded.to_device(&Device::Cpu).await?;
    let values = host.as_slice::<f32>()?;
    let words = replay.as_slice::<f32>()?;
    let end = 3 + input.numel();
    ensure!(
        words[..3].iter().chain(&words[end..]).all(|x| x.to_bits() == GUARD),
        "{variant:?} guard changed"
    );
    ensure!(
        values
            .iter()
            .map(|v| v.to_bits())
            .eq(words[3..end].iter().map(|v| v.to_bits())),
        "{variant:?} replay mismatch"
    );
    Ok(Box::from(&*values))
}

async fn webgpu() -> Result<(DynamicDevice, String)> {
    let Device::Dynamic(owner) = Device::webgpu().await? else {
        anyhow::bail!("expected a WebGPU owner");
    };
    let device = owner.erased();
    let info = clumsy_wgpu_backend::adapter_info(device).context("expected the WGPU provider")?;
    let gpu = clumsy_wgpu_backend::webgpu_device(device).context("expected a browser GPUDevice")?;
    let report = verify_adapter(gpu.as_ref()).map_err(|error| anyhow::anyhow!("WebGPU adapter: {error:?}"))?;
    Ok((owner, format!("{report} {info:?}")))
}

async fn fill() -> Result<(DynamicDevice, String)> {
    let (owner, info) = webgpu().await?;
    let device = owner.erased();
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
    Ok((owner, info))
}
