"""Observe ordered-reference full, prefix-extraction and cached pinned DiT calls.

Reuses the seeded qwen_image21_dit checkpoint. Hooks save actual donor outputs;
no transformer equation or attention mask implementation is replaced.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import diffusers
from diffusers import QwenImage21Transformer2DModel
from diffusers.models.transformers import transformer_qwenimage21 as upstream
from safetensors.torch import save_file
import torch

from qwen_image21_dit import DIFFUSERS_REVISION, verify_installation

RECIPE = 2


def reference(directory, dit_directory, device):
    model, loading = QwenImage21Transformer2DModel.from_pretrained(
        dit_directory / "transformer", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False, local_files_only=True, output_loading_info=True)
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"incomplete fixture load: {loading}")
    assert model.time_text_embed.time_proj.freqs.dtype == torch.float32
    model = model.to(device=device).eval()
    expected_device = torch.device(device)
    tensors, trace, records, handles, attention_ops = {}, {}, [], [], set()
    mode, target_rows, rotary_index = None, 0, 0
    heads = model.config.num_attention_heads
    head_dim = model.config.attention_head_dim

    def save(name, value, batch=True):
        assert value.device == expected_device, (name, value.device)
        if batch:
            assert value.shape[0] == 1, (name, value.shape)
            value = value[0]
        assert torch.isfinite(value).all(), name
        trace[name] = value.detach().cpu().contiguous().clone()

    names = {"txt_in.text_norm", "txt_in.in_layer", "txt_in.act", "txt_in.out_layer",
             "norm_out.norm", "norm_out", "proj_out"}
    for index in range(model.config.num_layers):
        prefix = f"transformer_blocks.{index}"
        names.add(prefix)
        names.update(f"{prefix}.{suffix}" for suffix in (
            "img_norm1", "img_norm2", "attn.to_q", "attn.to_k", "attn.to_v", "attn.norm_q",
            "attn.norm_k", "attn.to_out.0", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"))

    def module_output(name, value):
        # The donor projects reference/text inputs before slicing the cached
        # target. Clumsy skips those immutable projections, so record only the
        # active image projection and omit inactive text observations.
        if mode == "cached" and name.startswith("txt_in."):
            return
        if name == "img_in" and mode == "cached":
            value = value[:, -target_rows:]
        save(name, value)

    for name, module in model.named_modules():
        if name in names or name == "img_in":
            handles.append(module.register_forward_hook(
                lambda m, a, out, name=name: module_output(name, out)))
        if name == "pos_embed":
            def position_hook(m, a, out):
                if mode == "cached":
                    out = out[-target_rows:]
                save("rotary.cos", out.real.unsqueeze(1), False)
                save("rotary.sin", out.imag.unsqueeze(1), False)
            handles.append(module.register_forward_hook(position_hook))
        if name == "transformer_blocks.0.img_norm1":
            handles.append(module.register_forward_pre_hook(lambda m, a: save("joint_input", a[0])))
        if name.endswith(".attn.to_out.0"):
            prefix = name.removesuffix(".to_out.0")
            handles.append(module.register_forward_pre_hook(
                lambda m, a, prefix=prefix: save(f"{prefix}.attention", a[0].unflatten(-1, (heads, head_dim)))))

    original_rotary = upstream.apply_rotary_emb_qwen

    def rotary(*args, **kwargs):
        nonlocal rotary_index
        value = original_rotary(*args, **kwargs)
        axis = "q" if rotary_index % 2 == 0 else "k"
        save(f"transformer_blocks.{rotary_index // 2}.attn.rotary_{axis}", value)
        rotary_index += 1
        return value

    with torch.inference_mode(), patch.object(upstream, "apply_rotary_emb_qwen", rotary):
        # The first four cases retain their original seeds, draw order and inputs.
        # The reversed case reuses the same images, text runs and target, changing
        # only image order. Adjacent images must remain distinct attention blocks.
        for name, text_runs, source_shapes, order, target_shape, time, seed in (
                ("middle2x4", (2, 3), ((2, 4),), (0,), (4, 2), 0.73, 933),
                ("middle4x2", (3, 2), ((4, 2),), (0,), (2, 4), 0.37, 934),
                ("leading2x2", (0, 3), ((2, 2),), (0,), (2, 4), 0.5, 935),
                ("trailing2x2", (3, 0), ((2, 2),), (0,), (4, 2), 0.0, 936),
                ("separated2x4_4x6", (2, 3, 2), ((2, 4), (4, 6)), (0, 1), (4, 2), 0.61, 937),
                ("reversed4x6_2x4", (2, 3, 2), ((2, 4), (4, 6)), (1, 0), (4, 2), 0.61, 937),
                ("adjacent2x4_4x6", (2, 0, 3), ((2, 4), (4, 6)), (0, 1), (2, 4), 0.41, 938)):
            target_rows = target_shape[0] * target_shape[1]
            text_rows = sum(text_runs)
            source_rows = [height * width for height, width in source_shapes]
            prefix_rows = text_rows + sum(source_rows)
            generator = torch.Generator(device="cpu").manual_seed(seed)
            source_latents = [torch.randn(64, *shape, generator=generator).to(torch.bfloat16).to(device)
                              for shape in source_shapes]
            reference_latents = [source_latents[index] for index in order]
            reference_shapes = [source_shapes[index] for index in order]
            latents = torch.randn(64, *target_shape, generator=generator).to(torch.bfloat16).to(device)
            conditioning = torch.randn(text_rows + sum(source_rows) // 4, 64,
                                       generator=generator).to(torch.bfloat16).to(device)
            if order != tuple(range(len(order))):
                texts, slots, cursor = [], [], 0
                for count, rows in zip(text_runs, source_rows):
                    texts.append(conditioning[cursor:cursor + count])
                    cursor += count
                    slots.append(conditioning[cursor:cursor + rows // 4])
                    cursor += rows // 4
                texts.append(conditioning[cursor:])
                parts = [part for index, source in enumerate(order) for part in (texts[index], slots[source])]
                conditioning = torch.cat([*parts, texts[-1]], dim=0)
            changed = latents.clone()
            changed[:, -1, -1] += 0.5
            image_slots, images, reference_parts = [], [], []
            for index, (image, shape) in enumerate(zip(reference_latents, reference_shapes)):
                image_slots.extend([False] * text_runs[index])
                start = len(image_slots)
                rows = shape[0] * shape[1]
                image_slots.extend([True] * (rows // 4))
                tensor_name = f"{name}.reference_latents" if len(order) == 1 else f"{name}.reference.{index}.latents"
                tensors[tensor_name] = image.cpu().contiguous()
                images.append({"slots": [start, len(image_slots)], "geometry": list(shape), "tensor": tensor_name})
                reference_parts.append(image.permute(1, 2, 0).reshape(1, rows, 64).contiguous())
            image_slots.extend([False] * text_runs[-1])
            image_slots.extend([True] * (target_rows // 4))
            image_mask = torch.tensor([image_slots], device=device)
            image_shapes = [[(1, *shape) for shape in reference_shapes] + [(1, *target_shape)]]
            reference_packed = torch.cat(reference_parts, dim=1)
            tensors[f"{name}.conditioning"] = conditioning.cpu().contiguous()
            tensors[f"{name}.image_slots"] = image_mask[0].cpu().contiguous()

            def forward(value, timestep, cache, call_mode):
                nonlocal mode, rotary_index
                mode, rotary_index = call_mode, 0
                target_packed = value.permute(1, 2, 0).reshape(1, target_rows, 64).contiguous()
                packed = torch.cat([reference_packed, target_packed], dim=1)
                trace.clear()
                save("packed_latents", target_packed if mode == "cached" else packed)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                    output = model(
                        hidden_states=packed, encoder_hidden_states=conditioning.unsqueeze(0),
                        timestep=torch.tensor([timestep], device=device), img_mask=image_mask,
                        img_shapes=image_shapes, kv_cache=cache, kv_cache_mode=mode, return_dict=False)[0]
                attention_ops.update(event.key for event in profile.key_averages()
                                     if event.key.startswith("aten::_scaled_dot_product_"))
                assert rotary_index == 2 * model.config.num_layers
                active_rows = target_rows if mode == "cached" else prefix_rows + target_rows
                assert output.shape == (1, active_rows, 64)
                assert trace["joint_input"].shape[0] == active_rows
                velocity = output[0, -target_rows:].reshape(*target_shape, 64).permute(2, 0, 1).contiguous()
                save("velocity", velocity, False)
                return velocity

            cache = upstream.QwenImage21KVCache(model.config.num_layers)
            steps, snapshots, retained_bytes = [], [], 0
            for label, call_mode, value, timestep in (
                    ("prefill", "extract", latents, time),
                    ("retime", "cached", latents, 0.23),
                    ("changed", "cached", changed, 0.23)):
                velocity = forward(value, timestep, cache, call_mode)
                key = f"{name}.{label}"
                tensors[f"{key}.latents"] = value.cpu().contiguous().clone()
                tensors.update({f"{key}.{field}": tensor for field, tensor in trace.items()})
                steps.append({"name": label, "mode": call_mode, "timestep": timestep, "trace": list(trace)})
                for index, layer in enumerate(cache.layer_caches):
                    for kind, tensor in (("key", layer.k), ("value", layer.v)):
                        assert tensor.shape == (1, prefix_rows, heads, head_dim)
                        assert tensor.dtype == torch.bfloat16
                        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
                        if call_mode == "extract":
                            snapshots.append(tensor.clone())
                            retained_bytes += tensor.untyped_storage().nbytes()
                            tensors[f"{name}.cache.{index}.{kind}"] = tensor[0].cpu().contiguous()
                        else:
                            assert torch.equal(tensor, snapshots[index * 2 + (kind == "value")])
                full_velocity = forward(value, timestep, None, None)
                tensors[f"{key}.full_velocity"] = full_velocity.cpu().contiguous().clone()
                if call_mode == "extract":
                    assert torch.equal(velocity, full_velocity), "cache extraction changed the full pass"
            independent = upstream.QwenImage21KVCache(model.config.num_layers)
            forward(changed, 0.23, independent, "extract")
            for index, layer in enumerate(independent.layer_caches):
                assert torch.equal(layer.k, snapshots[index * 2]), "target/time changed prefix keys"
                assert torch.equal(layer.v, snapshots[index * 2 + 1]), "target/time changed prefix values"
            records.append({"name": name, "references": images, "reference_order": list(order),
                            "target_geometry": list(target_shape), "text_rows": text_rows,
                            "prefix_rows": prefix_rows, "retained_bytes": retained_bytes, "steps": steps})
            print(f"IMAGE21_EDIT_DIT_REFERENCE {name} device={device} prefix={prefix_rows} bytes={retained_bytes}",
                  flush=True)
    for handle in handles:
        handle.remove()
    backend = expected_device.type
    tensor_file = f"reference-bf16-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = {"recipe": RECIPE, "torch": torch.__version__, "diffusers": diffusers.__version__,
                "diffusers_revision": DIFFUSERS_REVISION, "device": str(expected_device),
                "attention_ops": sorted(attention_ops), "tensor_file": tensor_file, "cases": records,
                "time_frequency_dtype": str(model.time_text_embed.time_proj.freqs.dtype),
                "profile": "actual full/extract/cached donor calls, ordered references, unpadded conditioning, no CFG",
                "cached_observations": "target-only image projection and RoPE; inactive text projection omitted",
                "invariance": "every case: changed target values and timestep preserve exact prefix K/V"}
    (directory / f"reference-bf16-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dit-directory", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    verify_installation()
    torch.set_num_threads(4)
    args.directory.mkdir(parents=True, exist_ok=True)
    reference(args.directory, args.dit_directory, args.device)


if __name__ == "__main__":
    main()
