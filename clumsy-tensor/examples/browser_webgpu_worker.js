import init, { check_webgpu } from "./browser_webgpu.js";

try {
  await init();
  self.postMessage(await check_webgpu());
} catch (error) {
  self.postMessage(`WebGPU failed: ${error}`);
} finally {
  self.close();
}
