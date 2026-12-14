"""Seeded full RGBA encoder/decoder and original-width attention from Diffusers.

Calls the actual upstream modules with ordinary SDPA dispatch. Only original
checkpoint metadata/licenses are downloaded; all weights are locally seeded.
"""
import argparse
import json
from pathlib import Path
import urllib.request

import diffusers
from diffusers import AutoencoderKLQwenImage21
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.autoencoders import autoencoder_kl_qwenimage21 as upstream
from safetensors.torch import load_file, save_file
import torch

from qwen_image21_dit import DIFFUSERS_REVISION, verify_installation

MODEL_REVISION = "d26bb61231c349cf6b7896fa83353113880e1ba3"
RECIPE = 1
ENCODER_RECIPE = 1


def metadata(directory):
    root = directory / "upstream"
    root.mkdir(exist_ok=True)
    base = f"https://huggingface.co/Qwen/Qwen-Image-2.1/resolve/{MODEL_REVISION}"
    for filename, url in (
            ("config.json", f"{base}/vae/config.json"),
            ("QWEN-RESEARCH-LICENSE", f"{base}/LICENSE"),
            ("DIFFUSERS-LICENSE", f"https://raw.githubusercontent.com/huggingface/diffusers/{DIFFUSERS_REVISION}/LICENSE")):
        path = root / filename
        if not path.is_file():
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
    return json.loads((root / "config.json").read_text())


def seed_parameters(model, dtype=torch.bfloat16):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("gamma"):
                parameter.add_(torch.linspace(-0.15, 0.19, parameter.numel()).reshape(parameter.shape))
            parameter.data = parameter.data.to(dtype)


def create_checkpoint(directory):
    config = metadata(directory)
    config.update(base_dim=8, decoder_base_dim=8)
    torch.manual_seed(937)
    model = AutoencoderKLQwenImage21.from_config(config).eval()
    seed_parameters(model, torch.float32)
    # The released VAE stores F32 weights; Diffusers rounds parameters when
    # loading it for BF16 execution. Keep both artifacts to qualify preparation.
    model.save_pretrained(directory / "vae-f32", safe_serialization=True)
    model = model.to(dtype=torch.bfloat16)
    model.save_pretrained(directory / "reference-vae", safe_serialization=True)
    target = directory / "vae"
    target.mkdir(exist_ok=True)
    model.save_config(target)
    # Only the first-frame decoder participates in the public Clumsy component.
    weights = {name: value.contiguous() for name, value in model.state_dict().items()
               if name.startswith(("post_quant_conv.", "decoder.")) and ".time_conv." not in name}
    save_file(weights, str(target / "diffusion_pytorch_model.safetensors"))
    torch.manual_seed(938)
    wide = upstream.QwenImage21AttentionBlock(1152).eval()
    seed_parameters(wide)
    save_file(dict(wide.state_dict()), str(directory / "wide-attention.safetensors"))
    (directory / "fixture.json").write_text(json.dumps({"recipe": RECIPE}) + "\n")


def reference(directory, device):
    model, loading = AutoencoderKLQwenImage21.from_pretrained(
        directory / "reference-vae", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False, local_files_only=True, output_loading_info=True)
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"incomplete fixture load: {loading}")
    model = model.to(device=device).eval()
    expected_device = torch.device(device)
    tensors, trace, cases, handles, attention_ops = {}, {}, [], [], set()

    def save(name, value):
        assert value.device == expected_device, (name, value.device, expected_device)
        assert value.shape[0] == 1, (name, value.shape)
        value = value[0]
        if value.ndim == 4:
            assert value.shape[1] == 1, (name, value.shape)
            value = value[:, 0]
        trace[name] = value.detach().cpu().contiguous().clone()

    watched = (torch.nn.Conv2d, upstream.QwenImage21RMS_norm,
               upstream.QwenImage21ResidualBlock, upstream.QwenImage21AttentionBlock,
               upstream.QwenImage21ResidualUpBlock, upstream.QwenImage21DupUp3D,
               upstream.QwenImage21Upsample)
    for name, module in model.named_modules():
        if name.startswith(("post_quant_conv", "decoder.")) and isinstance(module, watched):
            handles.append(module.register_forward_hook(
                lambda m, a, out, name=name: save(name, out)))
    with torch.inference_mode():
        for name, height, width in (("rect2x4", 2, 4), ("odd3x2", 3, 2)):
            generator = torch.Generator().manual_seed(940 + height)
            latents = torch.randn(1, 64, 1, height, width, generator=generator).to(
                dtype=torch.bfloat16, device=device)
            mean = torch.tensor(model.config.latents_mean).view(1, 64, 1, 1, 1).to(latents)
            std = torch.tensor(model.config.latents_std).view(1, 64, 1, 1, 1).to(latents)
            trace.clear()
            save("latents", latents)
            decoded_latents = latents * std + mean
            save("denormalized", decoded_latents)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                decoded = model.decode(decoded_latents, return_dict=False)[0]
            attention_ops.update(event.key for event in profile.key_averages()
                                 if event.key.startswith("aten::_scaled_dot_product_"))
            save("decoded", decoded)
            save("rgba", (decoded * 0.5 + 0.5).clamp(0, 1))
            assert decoded.shape == (1, 4, 1, height * 16, width * 16)
            tensors.update({f"{name}.{key}": value for key, value in trace.items()})
            cases.append({"name": name, "trace": list(trace)})
            print(f"IMAGE21_VAE_REFERENCE {name} device={device} trace={len(trace)}", flush=True)
    for handle in handles:
        handle.remove()

    # Independent architectural edge cases, including the actual original width.
    with torch.inference_mode():
        # Exact binary coefficients distinguish the CPU fused-bias boundary
        # from materializing BF16 convolution output before bias on CUDA.
        x = torch.ones(1, 2, 2, 3, dtype=torch.bfloat16, device=device)
        weight = torch.zeros(1, 2, 3, 3, dtype=torch.bfloat16, device=device)
        weight[0, 0, 1, 1] = 1
        weight[0, 1, 1, 1] = 1 / 256
        bias = torch.tensor([1 / 256], dtype=torch.bfloat16, device=device)
        convolution = torch.nn.functional.conv2d(x.float(), weight.float(), padding=1)
        tensors["conv_probe.input"] = x[0].cpu().contiguous()
        tensors["conv_probe.weight"] = weight.cpu().contiguous()
        tensors["conv_probe.bias"] = bias.cpu().contiguous()
        tensors["conv_probe.bias_then_cast"] = (convolution + bias.float().view(1, 1, 1, 1)).to(
            torch.bfloat16)[0].cpu().contiguous()
        tensors["conv_probe.cast_then_bias"] = (convolution.to(torch.bfloat16) + bias.view(
            1, 1, 1, 1))[0].cpu().contiguous()
        for channels in (64, 1152):
            norm = upstream.QwenImage21RMS_norm(channels).to(device=device, dtype=torch.bfloat16)
            norm.gamma.copy_(torch.linspace(0.8, 1.2, channels, device=device).reshape(channels, 1, 1))
            generator = torch.Generator().manual_seed(951 + channels)
            x = torch.randn(1, channels, 2, 3, generator=generator).to(dtype=torch.bfloat16, device=device)
            x[:, :, 0, 0] = 0
            x[:, :, 0, 1] *= 1e-14
            tensors[f"norm{channels}.input"] = x[0].cpu().contiguous()
            tensors[f"norm{channels}.gamma"] = norm.gamma.cpu().contiguous()
            tensors[f"norm{channels}.output"] = norm(x)[0].cpu().contiguous()
        for name, inputs, outputs, factor_t in (("same", 8, 8, 2), ("temporal_half", 8, 4, 2),
                                                ("spatial_half", 8, 4, 1)):
            x = torch.arange(inputs * 6, dtype=torch.float32, device=device).reshape(1, inputs, 1, 2, 3)
            module = upstream.QwenImage21DupUp3D(inputs, outputs, factor_t, 2)
            tensors[f"shortcut.{name}.input"] = x[0, :, 0].to(torch.bfloat16).cpu().contiguous()
            tensors[f"shortcut.{name}.output"] = module(x, first_chunk=True)[0, :, 0].to(
                torch.bfloat16).cpu().contiguous()
        wide = upstream.QwenImage21AttentionBlock(1152).to(dtype=torch.bfloat16)
        wide.load_state_dict(load_file(str(directory / "wide-attention.safetensors")))
        wide = wide.to(device=device).eval()
        wide_cases = []
        for name, height, width in (("wide2x3", 2, 3), ("wide5x17", 5, 17)):
            generator = torch.Generator().manual_seed(962 + height)
            x = torch.randn(1, 1152, 1, height, width, generator=generator).to(
                dtype=torch.bfloat16, device=device)
            trace.clear()
            save("input", x)
            handles = []
            for label, module in wide.named_modules():
                if isinstance(module, (torch.nn.Conv2d, upstream.QwenImage21RMS_norm)):
                    handles.append(module.register_forward_hook(
                        lambda m, a, out, label=label: save(label, out)))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                result = wide(x)
            attention_ops.update(event.key for event in profile.key_averages()
                                 if event.key.startswith("aten::_scaled_dot_product_"))
            save("output", result)
            for handle in handles:
                handle.remove()
            tensors.update({f"{name}.{key}": value for key, value in trace.items()})
            wide_cases.append({"name": name, "trace": list(trace)})
            print(f"IMAGE21_VAE_WIDE_REFERENCE {name} device={device} trace={len(trace)}", flush=True)

    backend = expected_device.type
    tensor_file = f"reference-bf16-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    record = {"recipe": RECIPE, "torch": torch.__version__, "diffusers": diffusers.__version__,
              "diffusers_revision": DIFFUSERS_REVISION, "model_revision": MODEL_REVISION,
              "device": str(expected_device), "gpu": torch.cuda.get_device_name(expected_device)
              if backend == "cuda" else None, "attention_ops": sorted(attention_ops),
              "tensor_file": tensor_file, "cases": cases, "wide_cases": wide_cases,
              "profile": "single frame, no tiling, original 16x residual RGBA decoder topology"}
    (directory / f"reference-bf16-{backend}.json").write_text(json.dumps(record, indent=2) + "\n")


def encoder_reference(directory, device):
    """Observe the actual encoder and deterministic posterior mode separately."""
    model, loading = AutoencoderKLQwenImage21.from_pretrained(
        directory / "reference-vae", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False, local_files_only=True, output_loading_info=True)
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"incomplete encoder fixture load: {loading}")
    target = directory / "encoder"
    target.mkdir(exist_ok=True)
    model.save_config(target)
    weights = {name: value.contiguous() for name, value in model.state_dict().items()
               if name.startswith(("quant_conv.", "encoder.")) and ".time_conv." not in name}
    assert len(weights) == 98, len(weights)
    save_file(weights, str(target / "diffusion_pytorch_model.safetensors"))

    torch.manual_seed(939)
    wide = upstream.QwenImage21AttentionBlock(768).eval()
    seed_parameters(wide)
    wide_path = directory / "encoder-wide-attention.safetensors"
    save_file(dict(wide.state_dict()), str(wide_path))

    model = model.to(device=device).eval()
    expected_device = torch.device(device)
    tensors, trace, cases, handles, attention_ops = {}, {}, [], [], set()

    def save(name, value):
        assert value.device == expected_device, (name, value.device, expected_device)
        assert value.shape[0] == 1, (name, value.shape)
        value = value[0]
        if value.ndim == 4:
            assert value.shape[1] == 1, (name, value.shape)
            value = value[:, 0]
        trace[name] = value.detach().cpu().contiguous().clone()

    watched = (torch.nn.Conv2d, upstream.QwenImage21RMS_norm,
               upstream.QwenImage21ResidualBlock, upstream.QwenImage21AttentionBlock,
               upstream.QwenImage21ResidualDownBlock, upstream.QwenImage21AvgDown3D)
    for name, module in model.named_modules():
        if name.startswith(("quant_conv", "encoder.")) and isinstance(module, watched):
            handles.append(module.register_forward_hook(
                lambda m, a, out, name=name: save(name, out)))
    with torch.inference_mode():
        for name, height, width in (("rect32x64", 32, 64), ("rect48x32", 48, 32)):
            generator = torch.Generator().manual_seed(970 + height)
            rgba = torch.randint(0, 256, (1, 4, 1, height, width), generator=generator).to(
                device=device, dtype=torch.float32) / 255.0
            trace.clear()
            save("rgba_input", rgba)
            normalized = VaeImageProcessor.normalize(rgba).to(torch.bfloat16)
            save("normalized", normalized)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                posterior = model.encode(normalized).latent_dist
                mode = posterior.mode()
            attention_ops.update(event.key for event in profile.key_averages()
                                 if event.key.startswith("aten::_scaled_dot_product_"))
            save("posterior_mode", mode)
            mean = torch.tensor(model.config.latents_mean).view(1, 64, 1, 1, 1).to(mode)
            std = torch.tensor(model.config.latents_std).view(1, 64, 1, 1, 1).to(mode)
            save("normalized_latents", (mode - mean) / std)
            assert mode.shape == (1, 64, 1, height // 16, width // 16)
            tensors.update({f"{name}.{key}": value for key, value in trace.items()})
            cases.append({"name": name, "trace": list(trace)})
            print(f"IMAGE21_VAE_ENCODER_REFERENCE {name} device={device} trace={len(trace)}", flush=True)
    for handle in handles:
        handle.remove()

    with torch.inference_mode():
        # Every uint8 value exercises the F32 normalization boundary before the
        # first BF16 cast; the deliberately premature cast is a negative control.
        rgba = torch.arange(256, dtype=torch.float32, device=device).reshape(1, 4, 8, 8) / 255.0
        tensors["normalization.input"] = rgba[0].cpu().contiguous()
        tensors["normalization.output"] = VaeImageProcessor.normalize(rgba).to(
            torch.bfloat16)[0].cpu().contiguous()
        tensors["normalization.premature"] = VaeImageProcessor.normalize(rgba.to(
            torch.bfloat16))[0].cpu().contiguous()
        for name, outputs, temporal, spatial in (("spatial", 4, 1, 2), ("temporal", 8, 2, 2),
                                                  ("identity", 4, 1, 1)):
            x = (torch.arange(96, dtype=torch.float32, device=device).reshape(1, 4, 1, 4, 6) / 16 - 2).to(
                torch.bfloat16)
            shortcut = upstream.QwenImage21AvgDown3D(4, outputs, temporal, spatial)
            tensors[f"shortcut.{name}.input"] = x[0, :, 0].cpu().contiguous()
            tensors[f"shortcut.{name}.output"] = shortcut(x)[0, :, 0].cpu().contiguous()
        x = (torch.arange(48, dtype=torch.float32, device=device).reshape(1, 2, 4, 6) - 17).to(
            torch.bfloat16)
        weight = (torch.arange(36, dtype=torch.float32, device=device).reshape(2, 2, 3, 3) - 13).to(
            torch.bfloat16) / 16
        bias = torch.tensor([0.25, -0.5], dtype=torch.bfloat16, device=device)
        downsampled = torch.nn.functional.conv2d(
            torch.nn.functional.pad(x, (0, 1, 0, 1)), weight, bias, stride=2)
        tensors["downsample.input"] = x[0].cpu().contiguous()
        tensors["downsample.weight"] = weight.cpu().contiguous()
        tensors["downsample.bias"] = bias.cpu().contiguous()
        tensors["downsample.output"] = downsampled.to(torch.bfloat16)[0].cpu().contiguous()

        wide = upstream.QwenImage21AttentionBlock(768).to(dtype=torch.bfloat16)
        wide.load_state_dict(load_file(str(wide_path)))
        wide = wide.to(device=device).eval()
        wide_cases = []
        for name, height, width in (("wide2x3", 2, 3), ("wide5x17", 5, 17)):
            generator = torch.Generator().manual_seed(980 + height)
            x = torch.randn(1, 768, 1, height, width, generator=generator).to(
                dtype=torch.bfloat16, device=device)
            trace.clear()
            save("input", x)
            handles = []
            for label, module in wide.named_modules():
                if isinstance(module, (torch.nn.Conv2d, upstream.QwenImage21RMS_norm)):
                    handles.append(module.register_forward_hook(
                        lambda m, a, out, label=label: save(label, out)))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                result = wide(x)
            attention_ops.update(event.key for event in profile.key_averages()
                                 if event.key.startswith("aten::_scaled_dot_product_"))
            save("output", result)
            for handle in handles:
                handle.remove()
            tensors.update({f"{name}.{key}": value for key, value in trace.items()})
            wide_cases.append({"name": name, "trace": list(trace)})
            print(f"IMAGE21_VAE_ENCODER_WIDE_REFERENCE {name} device={device} trace={len(trace)}", flush=True)

    backend = expected_device.type
    tensor_file = f"encoder-reference-bf16-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    record = {"recipe": ENCODER_RECIPE, "torch": torch.__version__, "diffusers": diffusers.__version__,
              "diffusers_revision": DIFFUSERS_REVISION, "model_revision": MODEL_REVISION,
              "device": str(expected_device), "gpu": torch.cuda.get_device_name(expected_device)
              if backend == "cuda" else None, "attention_ops": sorted(attention_ops),
              "tensor_file": tensor_file, "cases": cases, "wide_cases": wide_cases,
              "profile": "single-frame untiled RGBA encoder, actual posterior mode, original 16x residual topology"}
    (directory / f"encoder-reference-bf16-{backend}.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--encoder-only", action="store_true")
    args = parser.parse_args()
    verify_installation()
    torch.set_num_threads(4)
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.create:
        create_checkpoint(args.directory)
    if not args.encoder_only:
        reference(args.directory, args.device)
    encoder_reference(args.directory, args.device)


if __name__ == "__main__":
    main()
