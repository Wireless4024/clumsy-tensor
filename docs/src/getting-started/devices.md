# Devices

A device is an execution owner. Clone it to share its stream/queue and retained
resources. Reopening the same ordinal or registered provider creates another owner. Explicit transfers can
move values between owners; matching physical hardware is not a substitute for
matching execution identity. See [environment variables](environment.md) for SDK
and visibility controls.

For [browser WebGPU](../backends/wgpu.md#browser-webgpu), enable `wgpu` and
call `Device::webgpu().await?` in a dedicated Web Worker. The browser selects
the adapter; native enumeration, environment selection and registration do not apply.

## List physical devices

```rust
use clumsy_tensor::{Device,DeviceSelector,Result};

fn main()->Result<()> {
    let listing=Device::list();
    print!("{listing}");
    for info in &listing.devices {
        println!("{}: {}",info.selector,info.name);
    }
    let device=DeviceSelector::Cpu.open()?;
    Ok(())
}
```

`Device::list()` always includes CPU and queries each enabled native backend.
It returns `DeviceListing { devices, unavailable }`: one missing or failed
driver does not hide devices found by another backend. Disabled features
are omitted. An enabled backend returning no devices contributes an empty list.

`CudaDevice::list()` and `HipDevice::list()` each return
`Result<Vec<DeviceInfo>>` when their feature is enabled. Entries contain a
typed selector, a name, the kernel-image target and the integrated flag the
driver reports, preserving the driver's original ordinal order.
CUDA/HIP discovery initializes the driver and queries device metadata; it
does not create contexts, streams or kernel modules.

## Select from the environment

Applications opt in by calling `Device::from_env()?` during startup.

| `CLUMSY_DEVICE` | Selection |
| --- | --- |
| Unset or `cpu` | CPU |
| `cuda` or `cuda(0)` | CUDA ordinal 0 |
| `cuda(2)` | CUDA ordinal 2 |
| `hip` or `hip(0)` | HIP ordinal 0 |
| `wgpu`, `wgpu(adapter=0)` or `wgpu(adapter=0,features=none)` | Native Vulkan provider, or Metal on an Apple platform without MoltenVK, when `clumsy-wgpu-backend` is linked; Tensor's `wgpu` feature supplies the anchor |
| `name(arguments)` | Linked dynamic provider, with the `dynamic` feature |
| `cuda(0);hip(0)` | Try CUDA, then HIP; fail if neither opens |
| `cuda(0);hip(0);cpu` | Try CUDA, then HIP, then explicitly allow CPU |

Ordinals must be nonnegative decimal integers. Unknown/malformed selectors,
out-of-range ordinals, disabled features and construction failures return
errors. A single explicit GPU selection never falls back. An ordered list tries
only the candidates written, stops at the first successful open, and reports
each attempted selector and its failure reason if all fail. CPU is a fallback
only when `cpu` appears in the list. This is startup selection: later failures
while loading a model or running operations do not retry another device.

List syntax requires balanced parentheses: separate candidates with semicolons
outside them. Nested parentheses and semicolons inside a candidate's arguments
are passed through. A value with unmatched parentheses remains one selector
and reaches the ordinary parser unchanged, so provider-owned text is not cut
into partial arguments. In balanced text, a top-level semicolon selects list
syntax: `name(a);name(b)` means two candidates, even though direct `Device`
parsing can treat it as one provider with the opaque argument `a);name(b`.
Quote the whole value in a shell: an unquoted semicolon separates commands.

`CLUMSY_KERNEL_IMAGES=<directory>` additionally supplies prebuilt images
(`<module>.sm_<N>.cubin`, `<module>.<gfx>.hsaco`) to a selected CUDA or HIP
owner, which then loads lazily and prefers them for its exact target. The
directory is read only for those selections, so CPU and dynamic owners never touch it; for a
GPU selection an unreadable directory or duplicate target is an error. See the
kernels README for the selection and check rules.

[`CLUMSY_AUTO_TRANSFER=1`](environment.md#application-and-model-settings) makes
`from_env()` also permit [automatic input transfers](../runtime/transfers.md#automatic-input-transfers)
on the calling thread, before it opens the owner.

`DeviceSelector` parses native CPU/CUDA/HIP selections without opening a device;
its `open()` method constructs one. Parsing directly as `Device` both selects
and constructs, for example `"hip(0)".parse::<Device>()?`. Dynamic provider names
are accepted by `Device` parsing and `from_env`, not by `DeviceSelector`.

With `CLUMSY_DEVICE_LIST=1`, `from_env()` prints discovery and exits with
status zero before parsing `CLUMSY_DEVICE` or constructing an execution owner.
Printing errors are returned. This exit behavior belongs only to the explicit
startup helper: ordinary constructors and Tensor operations do not read these
environment variables. Each native row lists the selector, the device name and
the kernel-image target its driver reports (`sm_89`, `gfx1201`), which is the
value `cargo xtask cuda --sm` and `cargo xtask amdgpu --gfx` take. A HIP device
the driver reports as integrated with the host processor is marked `integrated`.

List devices without building or embedding Tensor kernel images:

```sh
CLUMSY_DEVICE_LIST=1 cargo run -p clumsy-tensor --no-default-features --features cuda,hip --example device
```

Without `CLUMSY_DEVICE_LIST=1`, the [device example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/device.rs)
also adds two tensors. Keep the default `built-in` feature for that operation.
Before running the HIP example, [prepare the HIP images](../backends/hip.md)
for the processor reported above.

```sh
cargo run -p clumsy-tensor --example device
CLUMSY_DEVICE='cuda(0)' cargo run -p clumsy-tensor --features cuda --example device
CLUMSY_DEVICE='hip(0)' cargo run -p clumsy-tensor --features hip --example device
CLUMSY_DEVICE='cuda(0);hip(0)' cargo run -p clumsy-tensor --features cuda,hip --example device
CLUMSY_DEVICE='cuda(0);hip(0);cpu' cargo run -p clumsy-tensor --features cuda,hip --example device
```

Backend features without `built-in` also permit custom kernels. Runtime
discovery itself does not load Tensor family modules.

## Registered providers

On native hosts enable Tensor's `dynamic` feature and link a provider crate with an explicit
anchor such as `extern crate clumsy_backend_example as _;`. A Cargo dependency
alone may be removed by the linker. `Device::dynamic(name, arguments)?` opens the
provider directly. `"name(arguments)".parse::<Device>()?` always opens one
selector; `from_env()` first applies the list syntax above. Each resulting
provider selection passes the text inside its outer parentheses unchanged.
The provider defines its own argument grammar and initialization errors propagate.

Built-in selectors resolve before dynamic discovery. Linked provider descriptors
are constructed once per thread; opening a selected provider initializes a fresh
owner later. A cloned Dynamic device shares that initialized identity. Equal
provider names or arguments do not make independent owners interchangeable.

Tensor supports format-aware upload/readback, provider-admitted binary and matmul
operations, and kernel launches through the generic interface.
A provider can implement only selected operations. Loading it does not imply
support for every Tensor method, autograd rule, native graph, or model placement.
See the [dynamic backend guide](../backends/dynamic.md) and its separate provider
example for the registration and operation contracts.

The optional [WGPU provider](../backends/wgpu.md) runs embedded kernels
through this interface. Check the [Tensor capability tables](../features/clumsy-tensor.md)
for supported operations and dtypes, including F32 reductions and softmax.
Adapter indices belong to WGPU, so do not assume that they match CUDA/HIP
ordinals. Use an explicit shared lock path when both select the same physical GPU.

`device.selector()?` exposes a native physical selection and returns an error
for Dynamic. For [memory preflight](../models/resource-preflight.md#allocator-aware-gpu-capacity),
use `device.memory_domain()`. A provider can report availability or leave
it unmeasured; WGPU needs an explicit budget to verify a fit.
