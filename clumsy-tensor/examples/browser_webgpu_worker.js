import init, { check_cpu, check_smollm3, check_webgpu } from "./browser_webgpu.js";

// The shader qualification corpus: endpoints, both tails and arbitrary F32 bits.
function activationInputs() {
  const max = (2 - 2 ** -23) * 2 ** 127;
  const values = new Float32Array(16 + 14081 + 8192);
  values.set([NaN, Infinity, -Infinity, 0, -0, max, -max, 2 ** -126, -(2 ** -126),
    2 ** -149, -(2 ** -149), 2 ** -23, 88.72, -87.33, -103.97, -104]);
  let at = 16;
  for (let i = -7040; i <= 7040; ++i) values[at++] = i / 64;
  const bits = new Uint32Array(values.buffer);
  let state = 0x9e3779b9;
  while (at < bits.length) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    bits[at++] = state;
  }
  return values;
}

const params = new URLSearchParams(self.location.search);
const cpu = params.has("cpu");
const model = params.has("smollm3");
const cases = cpu || model ? null : activationInputs();

// Compile the mathematical definition separately on Tensor's own GPUDevice.
// A CPU exp has different rounding and underflow, especially in the tails.
async function reference(device) {
  const size = cases.byteLength;
  const input = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    const module = device.createShaderModule({ code: `
      @group(0) @binding(0) var<storage, read> src: array<f32>;
      @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) id: vec3u) {
        let i = id.x;
        if (i >= arrayLength(&src)) { return; }
        let x = src[i];
        let e = exp(-abs(x));
        if (x >= 0.0) { dst[i] = x / (1.0 + e); }
        else { dst[i] = (x * e) / (1.0 + e); }
      }` });
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module } });
    device.queue.writeBuffer(input, 0, cases);
    const commands = device.createCommandEncoder();
    const pass = commands.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [input, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
    }));
    pass.dispatchWorkgroups(Math.ceil(cases.length / 64));
    pass.end();
    commands.copyBufferToBuffer(output, 0, staging, 0, size);
    device.queue.submit([commands.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return new Float32Array(staging.getMappedRange().slice(0));
  } finally {
    for (const buffer of [input, output, staging]) buffer.destroy();
  }
}

function ordered(bits) {
  return bits >= 0x80000000 ? 0xffffffff - bits : 0x80000000 + bits;
}

globalThis.verifyAdapter = device => {
  const { vendor, architecture, description, isFallbackAdapter } = device.adapterInfo;
  if (isFallbackAdapter !== false) throw Error("Expected a non-fallback WebGPU adapter");
  const { maxBufferSize, maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage,
    maxComputeWorkgroupStorageSize, maxComputeInvocationsPerWorkgroup } = device.limits;
  return JSON.stringify({ vendor, architecture, description, isFallbackAdapter,
    maxBufferSize, maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage,
    maxComputeWorkgroupStorageSize, maxComputeInvocationsPerWorkgroup });
};

globalThis.verifySilu = async (device, native, accurate) => {
  if (native.length !== cases.length || accurate.length !== cases.length) throw Error("Wrong SiLU length");
  const ref = await reference(device);
  const actualBits = new Uint32Array(accurate.buffer, accurate.byteOffset, accurate.length);
  const refBits = new Uint32Array(ref.buffer);
  let maxDeviceUlp = 0, maxScaledNative = 0, tails = 0, droppedNan = 0;
  for (let i = 0; i < cases.length; ++i) {
    const x = cases[i], a = accurate[i], b = native[i];
    if (Number.isNaN(x)) {
      // The portable record does not promise NaN preservation.
      droppedNan += Number(!Number.isNaN(a)) + Number(!Number.isNaN(b));
    } else if (x === -Infinity) {
      if (!Object.is(a, -0)) throw Error(`Accurate SiLU(-Infinity) returned ${a}, expected -0`);
      droppedNan += Number(!Number.isNaN(b));
    } else if (x === Infinity) {
      if (a !== Infinity || b !== Infinity) throw Error("SiLU lost positive infinity");
    } else {
      const ulp = Math.abs(ordered(actualBits[i]) - ordered(refBits[i]));
      if (!Number.isFinite(a) || !Number.isFinite(ref[i]) || ulp > 4 || (ref[i] === 0 && a !== 0)) {
        throw Error(`Accurate SiLU(${x}): ${a} vs device ${ref[i]}, ${ulp} ULP`);
      }
      maxDeviceUlp = Math.max(maxDeviceUlp, ulp);
      const e = Math.exp(-Math.abs(x));
      const expected = Math.fround(x * (x >= 0 ? 1 / (1 + e) : e / (1 + e)));
      if (Math.abs(expected) < 2 ** -126 || Math.exp(x) < 2 ** -126) {
        ++tails;
      } else {
        const scaled = Math.abs(b - expected) / Math.max(1, Math.abs(x));
        if (!(scaled <= 2 ** -10)) throw Error(`Native SiLU(${x}): ${b} vs ${expected}`);
        maxScaledNative = Math.max(maxScaledNative, scaled);
      }
    }
  }
  return JSON.stringify({ rows: cases.length,
    maxDeviceUlp, maxScaledNative, tails, droppedNan, negativeInfinity: "-0" });
};

try {
  const wasm = await init();
  if (model) {
    // performance.now() is relative to the worker's time origin, including module loading.
    const initMs = performance.now();
    const initBytes = wasm.memory.buffer.byteLength;
    const response = await fetch("./smollm3.safetensors");
    if (!response.ok) throw Error(`SmolLM3 fixture: HTTP ${response.status}`);
    const data = new Uint8Array(await response.arrayBuffer());
    const report = await check_smollm3(cpu, data, params.has("bench"));
    self.postMessage(`${report}\nwasm_init_ms=${initMs.toFixed(1)} ` +
      `wasm_init_bytes=${initBytes} wasm_final_bytes=${wasm.memory.buffer.byteLength}`);
  } else {
    self.postMessage(cpu ? await check_cpu() : await check_webgpu(cases));
  }
} catch (error) {
  self.postMessage(`${cpu ? "CPU" : "WebGPU"} failed: ${error}`);
} finally {
  self.close();
}
