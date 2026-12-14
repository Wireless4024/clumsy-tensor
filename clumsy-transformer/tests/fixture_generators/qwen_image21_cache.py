"""Actual pinned Qwen-Image 2.1 prefix extraction and cached velocity calls.

Uses the existing seeded DiT checkpoint and inputs. Observation wrappers call
the unchanged upstream numerical methods; no pretrained weights are downloaded.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import diffusers
from diffusers import QwenImage21Transformer2DModel
from diffusers.models.transformers import transformer_qwenimage21 as upstream
from safetensors.torch import load_file, save_file
import torch

from qwen_image21_dit import DIFFUSERS_REVISION, verify_installation
from qwen_image21_scheduler import MODEL_REVISION, make_schedule, pipeline_helpers

RECIPE = 1


def reference(directory, dit_directory, scheduler_directory, device):
    model, loading = QwenImage21Transformer2DModel.from_pretrained(
        dit_directory / "transformer", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False, local_files_only=True, output_loading_info=True)
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"incomplete fixture load: {loading}")
    assert model.time_text_embed.time_proj.freqs.dtype == torch.float32
    model = model.to(device=device).eval()
    source = load_file(str(dit_directory / "reference-bf16-cpu.safetensors"))
    cases = json.loads((dit_directory / "reference-bf16-cpu.json").read_text())["cases"]
    expected_device = torch.device(device)
    tensors, trace, records, attention_ops, handles = {}, {}, [], set(), []
    rotary_index = 0

    def save(name, value):
        assert value.device == expected_device, (name, value.device)
        assert value.shape[0] == 1, (name, value.shape)
        trace[name] = value[0].detach().cpu().contiguous().clone()

    names = {"img_in", "norm_out.norm", "norm_out", "proj_out"}
    for i in range(model.config.num_layers):
        prefix = f"transformer_blocks.{i}"
        names.add(prefix)
        names.update(f"{prefix}.{suffix}" for suffix in (
            "img_norm1", "img_norm2", "attn.to_q", "attn.to_k", "attn.to_v", "attn.norm_q",
            "attn.norm_k", "attn.to_out.0", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"))
    for name, module in model.named_modules():
        if name in names:
            handles.append(module.register_forward_hook(
                lambda m, a, out, name=name: save(name, out)))
        if name == "transformer_blocks.0.img_norm1":
            handles.append(module.register_forward_pre_hook(lambda m, a: save("joint_input", a[0])))
        if name.endswith(".attn.to_out.0"):
            prefix = name.removesuffix(".to_out.0")
            handles.append(module.register_forward_pre_hook(
                lambda m, a, prefix=prefix: save(f"{prefix}.attention", a[0].unflatten(
                    -1, (model.config.num_attention_heads, model.config.attention_head_dim)))))
    original_rotary = upstream.apply_rotary_emb_qwen

    def rotary(*args, **kwargs):
        nonlocal rotary_index
        value = original_rotary(*args, **kwargs)
        save(f"transformer_blocks.{rotary_index // 2}.attn.rotary_{'q' if rotary_index % 2 == 0 else 'k'}", value)
        rotary_index += 1
        return value

    def forward(latents, conditioning, timestep, cache, mode):
        nonlocal rotary_index
        _, height, width = latents.shape
        text = conditioning.shape[0]
        packed = latents.permute(1, 2, 0).reshape(1, height * width, 64).contiguous()
        mask = torch.tensor([[False] * text + [True] * (height * width // 4)], device=device)
        trace.clear()
        rotary_index = 0
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            output = model(hidden_states=packed, encoder_hidden_states=conditioning.unsqueeze(0),
                           timestep=torch.tensor([timestep], device=device), img_mask=mask,
                           img_shapes=[[(1, height, width)]], kv_cache=cache, kv_cache_mode=mode,
                           return_dict=False)[0]
        attention_ops.update(event.key for event in profile.key_averages()
                             if event.key.startswith("aten::_scaled_dot_product_"))
        assert rotary_index == model.config.num_layers * 2
        rows = height * width + (text if mode == "extract" else 0)
        assert output.shape == (1, rows, 64)
        assert trace["joint_input"].shape[0] == rows
        velocity = output[0, -height * width:].reshape(height, width, 64).permute(2, 0, 1).contiguous()
        trace["velocity"] = velocity.detach().cpu().clone()
        return output[:, -height * width:]

    with torch.inference_mode(), patch.object(upstream, "apply_rotary_emb_qwen", rotary):
        for case in cases:
            name = case["name"]
            latents = source[f"{name}.latents"].to(device)
            conditioning = source[f"{name}.conditioning"].to(device)
            changed = latents.clone()
            changed.flatten()[0] += 0.25
            cache = upstream.QwenImage21KVCache(model.config.num_layers)
            snapshots, steps, retained_bytes = [], [], 0
            tensors[f"{name}.conditioning"] = conditioning.cpu().contiguous()
            for label, mode, x, timestep in (
                    ("prefill", "extract", latents, case["timestep"]),
                    ("retime", "cached", latents, 0.37),
                    ("changed", "cached", changed, 0.37)):
                forward(x, conditioning, timestep, cache, mode)
                key = f"{name}.{label}"
                tensors[f"{key}.latents"] = x.cpu().contiguous().clone()
                tensors.update({f"{key}.{field}": value for field, value in trace.items()})
                steps.append({"name": label, "mode": mode, "timestep": timestep, "trace": list(trace)})
                for index, layer in enumerate(cache.layer_caches):
                    for kind, value in (("key", layer.k), ("value", layer.v)):
                        assert value.shape == (1, conditioning.shape[0], model.config.num_attention_heads,
                                               model.config.attention_head_dim)
                        assert value.dtype == torch.bfloat16
                        assert value.untyped_storage().nbytes() == value.numel() * value.element_size()
                        if mode == "extract":
                            snapshots.append(value.clone())
                            retained_bytes += value.untyped_storage().nbytes()
                            tensors[f"{name}.cache.{index}.{kind}"] = value[0].cpu().contiguous()
                        else:
                            assert torch.equal(value, snapshots[index * 2 + (kind == "value")])
            if name == "rect2x4":
                for x, timestep in ((changed, case["timestep"]), (latents, 0.37)):
                    independent = upstream.QwenImage21KVCache(model.config.num_layers)
                    forward(x, conditioning, timestep, independent, "extract")
                    for index, layer in enumerate(independent.layer_caches):
                        assert torch.equal(layer.k, snapshots[index * 2])
                        assert torch.equal(layer.v, snapshots[index * 2 + 1])
            records.append({"name": name, "text_rows": conditioning.shape[0],
                            "height": latents.shape[1], "width": latents.shape[2],
                            "retained_bytes": retained_bytes, "steps": steps})
            print(f"IMAGE21_CACHE_REFERENCE {name} device={device} bytes={retained_bytes} calls=3", flush=True)
        config = json.loads((scheduler_directory / "scheduler/scheduler_config.json").read_text())
        scheduler, timesteps, _ = make_schedule(config, pipeline_helpers(), 2, 4, 40, device)
        latents = source["rect2x4.latents"].to(device)
        conditioning = source["rect2x4.conditioning"].to(device)
        sample = latents.permute(1, 2, 0).reshape(1, 8, 64).contiguous()
        samples, velocities = [latents.cpu().contiguous().clone()], []
        cache = upstream.QwenImage21KVCache(model.config.num_layers)
        for index, time in enumerate(timesteps):
            current = sample[0].reshape(2, 4, 64).permute(2, 0, 1)
            model_time = (time.expand(1).to(sample.dtype) / 1000).item()
            velocity = forward(current, conditioning, model_time, cache, "extract" if index == 0 else "cached")
            sample = scheduler.step(velocity, time, sample, return_dict=False)[0]
            velocities.append(velocity[0].reshape(2, 4, 64).permute(2, 0, 1).cpu().contiguous().clone())
            samples.append(sample[0].reshape(2, 4, 64).permute(2, 0, 1).cpu().contiguous().clone())
        tensors["denoising.conditioning"] = conditioning.cpu().contiguous().clone()
        tensors["denoising.velocities"] = torch.stack(velocities)
        tensors["denoising.samples"] = torch.stack(samples)
        print(f"IMAGE21_CACHED_DENOISING_REFERENCE steps=40 device={device}", flush=True)
    for handle in handles:
        handle.remove()
    backend = expected_device.type
    tensor_file = f"reference-bf16-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = {"recipe": RECIPE, "torch": torch.__version__, "diffusers": diffusers.__version__,
                "diffusers_revision": DIFFUSERS_REVISION, "device": str(expected_device),
                "model_revision": MODEL_REVISION,
                "gpu": torch.cuda.get_device_name(expected_device) if backend == "cuda" else None,
                "attention_ops": sorted(attention_ops), "tensor_file": tensor_file, "cases": records,
                "time_frequency_dtype": str(model.time_text_embed.time_proj.freqs.dtype),
                "profile": "actual upstream extract then cached calls, unpadded text, no CFG",
                "denoising": {"steps": 40, "use_kv_cache": True, "true_cfg_scale": 1.0},
                "invariance": "rect2x4: independently changed target values and timestep; exact prefix K/V"}
    (directory / f"reference-bf16-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dit-directory", type=Path, required=True)
    parser.add_argument("--scheduler-directory", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    verify_installation()
    torch.set_num_threads(4)
    args.directory.mkdir(parents=True, exist_ok=True)
    reference(args.directory, args.dit_directory, args.scheduler_directory, args.device)


if __name__ == "__main__":
    main()
