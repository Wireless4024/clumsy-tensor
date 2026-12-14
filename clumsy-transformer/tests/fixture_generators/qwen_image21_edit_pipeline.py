"""Observe the actual pinned ordered-reference edit pipeline end to end.

The seeded Qwen3-VL, DiT, full VAE and scheduler checkpoints are reused. Hooks
save ordinary boundaries; the upstream pixel processing, prompt, reference
encoding, cache, Euler updates, decoding and postprocessing remain unchanged.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import diffusers
from diffusers import (AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler,
                       QwenImage21Pipeline, QwenImage21Transformer2DModel)
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions
import numpy as np
from PIL import Image as PILImage
from safetensors.torch import load_file, save_file
import torch
import transformers
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from qwen_image21_dit import DIFFUSERS_REVISION, verify_installation
from qwen_image21_pipeline import checked_load
from qwen_image21_scheduler import MODEL_REVISION

RECIPE = 1
PROMPT = "Make it blue."
STEPS = 2
HEIGHT, WIDTH = 2, 4
REFERENCE_HEIGHT, REFERENCE_WIDTH = 64, 96
OUTPUT_RESOLUTION = 80


def reference(directory, components, device, multiple=False):
    sizes = [(REFERENCE_HEIGHT, REFERENCE_WIDTH)]
    if multiple:
        sizes.append((REFERENCE_WIDTH, REFERENCE_HEIGHT))
    latent_sizes = [(height // 16, width // 16) for height, width in sizes]
    visual_rows = [height * width // 4 for height, width in latent_sizes]
    reference_rows = sum(height * width for height, width in latent_sizes)
    for height, width in sizes:
        assert calculate_dimensions(OUTPUT_RESOLUTION**2, width / height)[:2] == (width, height)

    def reference_key(index, name):
        return f"reference.{index}.{name}" if multiple else f"reference.{name}"

    model_index = json.loads((components / "qwen_image21_scheduler/upstream/model_index.json").read_text())
    assert model_index.get("sample_sigmas") is None
    text = checked_load(Qwen3VLForConditionalGeneration, components / "qwen3_vl_visual/text_encoder",
                        dtype=torch.bfloat16, attn_implementation="sdpa").to(device=device)
    expected_device = next(text.parameters()).device
    processor = Qwen3VLProcessor.from_pretrained(components / "qwen3_vl_visual/processor", local_files_only=True)
    assert processor.image_processor.patch_size == 16 and processor.image_processor.merge_size == 2
    assert text.config.text_config.hidden_size == 64 and len(text.model.visual.deepstack_merger_list) == 3
    dit = checked_load(QwenImage21Transformer2DModel, components / "qwen_image21_dit/transformer",
                       torch_dtype=torch.bfloat16, low_cpu_mem_usage=False).to(device=device)
    vae = checked_load(AutoencoderKLQwenImage21, components / "qwen_image21_vae/reference-vae",
                       torch_dtype=torch.bfloat16, low_cpu_mem_usage=False).to(device=device)
    assert dit.time_text_embed.time_proj.freqs.dtype == torch.float32
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        components / "qwen_image21_scheduler/scheduler", local_files_only=True)
    pipeline = QwenImage21Pipeline(scheduler=scheduler, vae=vae, text_encoder=text,
        processor=processor, transformer=dit, sample_sigmas=None)
    pipeline.set_progress_bar_config(disable=True)
    initial = load_file(components / "qwen_image21_dit/reference-bf16-cpu.safetensors")["rect2x4.latents"]
    assert initial.shape == (64, HEIGHT, WIDTH) and initial.dtype == torch.bfloat16
    packed = pipeline._pack_latents(initial.unsqueeze(0), 1, 64, HEIGHT, WIDTH).contiguous().to(device)
    visual_inputs = load_file(components / "qwen3_vl_visual/reference-bf16-cpu.safetensors")
    tensors = {"initial": initial.clone()}
    source_images = []
    for index, (height, width) in enumerate(sizes):
        rgb = visual_inputs[f"image{index}.source"].numpy()
        assert rgb.shape == (height, width, 3)
        alpha = (((np.arange(height * width).reshape(height, width) + index) % 4) * 85).astype(np.uint8)
        rgba = np.concatenate([rgb, alpha[..., None]], axis=2)
        image = PILImage.fromarray(rgba)
        assert image.mode == "RGBA"
        source_images.append(image)
        tensors[reference_key(index, "rgba8")] = torch.from_numpy(rgba.copy())
        tensors[reference_key(index, "rgba")] = torch.from_numpy(rgba.copy()).permute(2, 0, 1).float().div(255).contiguous()
    tokens, modes, times, callbacks, masks = [], [], [], [], []
    encoded_inputs, encoded_references = [], []
    handles = []

    def snapshot(value, dtype=torch.bfloat16):
        assert value.device == expected_device, (value.device, expected_device)
        assert value.dtype == dtype and torch.isfinite(value).all(), value.dtype
        return value.detach().cpu().contiguous().clone()

    def chw(value):
        assert value.shape[0] == 1
        if value.ndim == 5:
            assert value.shape[2] == 1
            value = value[:, :, 0]
        return snapshot(value[0])

    def unpack(value, height=HEIGHT, width=WIDTH):
        assert value.shape == (1, height * width, 64), value.shape
        return snapshot(value[0].reshape(height, width, 64).permute(2, 0, 1))

    original_processor = type(processor).__call__

    def processor_call(owner, *args, **kwargs):
        if owner is processor and kwargs.get("images") is not None:
            images = kwargs["images"]
            assert len(images) == len(sizes)
            for index, (image, (height, width)) in enumerate(zip(images, sizes)):
                assert image.mode == "RGB" and image.size == (width, height)
                name = reference_key(index, "vision_rgb")
                assert name not in tensors
                # Actual ordered white-composited pixels supplied by the donor.
                tensors[name] = torch.from_numpy(np.asarray(image).copy())
        return original_processor(owner, *args, **kwargs)

    def text_input(module, args, kwargs):
        assert all(kwargs["attention_mask"][0].tolist())
        tokens.append(kwargs["input_ids"][0].cpu().tolist())
        tensors["vision.pixels"] = snapshot(kwargs["pixel_values"], torch.float32)
        tensors["vision.grid"] = kwargs["image_grid_thw"].detach().cpu().contiguous().clone()

    def vision_output(module, args, output):
        tensors["vision.main"] = snapshot(output.pooler_output)
        assert len(output.deepstack_features) == 3
        for index, features in enumerate(output.deepstack_features):
            tensors[f"vision.deepstack.{index}"] = snapshot(features)

    def dit_input(module, args, kwargs):
        index = len(modes)
        modes.append(kwargs["kv_cache_mode"])
        times.append(kwargs["timestep"].float().item())
        conditioning = snapshot(kwargs["encoder_hidden_states"][0])
        assert kwargs["encoder_hidden_states_mask"] is None
        mask = kwargs["img_mask"][0].cpu()
        assert mask.shape == (conditioning.shape[0] + HEIGHT * WIDTH // 4,)
        assert mask[-HEIGHT * WIDTH // 4:].all()
        assert kwargs["img_shapes"] == [[*[(1, h, w) for h, w in latent_sizes], (1, HEIGHT, WIDTH)]]
        masks.append(mask.tolist())
        input_latents = kwargs["hidden_states"]
        assert input_latents.shape == (1, reference_rows + HEIGHT * WIDTH, 64)
        offset = 0
        for reference_index, (height, width) in enumerate(latent_sizes):
            end = offset + height * width
            reference_latents = unpack(input_latents[:, offset:end], height, width)
            assert torch.equal(reference_latents, tensors[reference_key(reference_index, "latents")])
            offset = end
        current = unpack(input_latents[:, offset:])
        if index == 0:
            assert torch.equal(current, initial), "pipeline changed injected latent bits"
            tensors["conditioning"] = conditioning
            tensors["samples.0"] = current
        else:
            assert torch.equal(conditioning, tensors["conditioning"])
            assert torch.equal(current, tensors[f"samples.{index}"])

    def dit_output(module, args, kwargs, output):
        index = len(modes) - 1
        prefix_rows = tensors["conditioning"].shape[0] - sum(visual_rows) + reference_rows
        assert output[0].shape == (1, HEIGHT * WIDTH + (prefix_rows if index == 0 else 0), 64)
        tensors[f"velocities.{index}"] = unpack(output[0][:, -HEIGHT * WIDTH:])

    def step_end(pipe, index, timestep, values):
        assert index == len(callbacks) and len(modes) == index + 1
        callbacks.append(index)
        tensors[f"samples.{index + 1}"] = unpack(values["latents"])
        return {}

    original_encode, original_reference_encode, original_decode = vae.encode, pipeline._encode_vae_image, vae.decode

    def encode(*args, **kwargs):
        index = len(encoded_inputs)
        assert index < len(sizes)
        encoded_inputs.append(index)
        tensors[reference_key(index, "normalized")] = chw(args[0])
        result = original_encode(*args, **kwargs)
        tensors[reference_key(index, "posterior_mode")] = chw(result.latent_dist.mode())
        return result

    def encode_reference(*args, **kwargs):
        index = len(encoded_references)
        assert index < len(sizes)
        result = original_reference_encode(*args, **kwargs)
        tensors[reference_key(index, "latents")] = chw(result)
        encoded_references.append(index)
        return result

    def decode(*args, **kwargs):
        tensors["denormalized"] = chw(args[0])
        result = original_decode(*args, **kwargs)
        tensors["decoded"] = chw(result[0])
        return result

    handles.append(text.register_forward_pre_hook(text_input, with_kwargs=True))
    handles.append(text.model.visual.register_forward_hook(vision_output))
    handles.append(text.model.language_model.norm.register_forward_pre_hook(
        lambda module, args: tensors.__setitem__("pre_norm", snapshot(args[0][0]))))
    handles.append(dit.register_forward_pre_hook(dit_input, with_kwargs=True))
    handles.append(dit.register_forward_hook(dit_output, with_kwargs=True))
    handles.append(vae.decoder.conv_out.register_forward_hook(
        lambda module, args, output: tensors.__setitem__("decoder.conv_out", chw(output))))
    try:
        with torch.inference_mode(), patch.object(type(processor), "__call__", processor_call), \
                patch.object(vae, "encode", side_effect=encode), \
                patch.object(pipeline, "_encode_vae_image", side_effect=encode_reference), \
                patch.object(vae, "decode", side_effect=decode), \
                torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            output = pipeline(prompt=PROMPT, image=source_images if multiple else source_images[0],
                output_resolution=OUTPUT_RESOLUTION,
                height=HEIGHT * 16, width=WIDTH * 16, num_inference_steps=STEPS, latents=packed,
                true_cfg_scale=1.0, use_kv_cache=True, output_type="pt", return_dict=False,
                callback_on_step_end=step_end,
                callback_on_step_end_tensor_inputs=["latents", "prompt_embeds"])[0]
            tensors["rgba"] = chw(output)
    finally:
        for handle in handles:
            handle.remove()
    assert len(tokens) == 1 and len(masks) == STEPS and masks[0] == masks[1]
    assert modes == ["extract", "cached"] and callbacks == list(range(STEPS))
    assert encoded_inputs == encoded_references == list(range(len(sizes)))
    assert tensors["vision.grid"].tolist() == [[1, h, w] for h, w in latent_sizes]
    assert tensors["vision.main"].shape == (sum(visual_rows), 64)
    for index, (height, width) in enumerate(latent_sizes):
        assert tensors[reference_key(index, "latents")].shape == (64, height, width)
    assert tensors["rgba"].shape == (4, HEIGHT * 16, WIDTH * 16)
    assert ((tensors["rgba"] >= 0) & (tensors["rgba"] <= 1)).all()
    retained_ids = tokens[0][pipeline._drop_idx:]
    rows = [i for i, token in enumerate(retained_ids) if token == pipeline._img_token_id]
    image_ranges = []
    for row in rows:
        if image_ranges and image_ranges[-1][1] == row:
            image_ranges[-1][1] += 1
        else:
            image_ranges.append([row, row + 1])
    assert [end - start for start, end in image_ranges] == visual_rows
    assert masks[0][:len(retained_ids)] == [i in rows for i in range(len(retained_ids))]
    assert torch.equal(tensors["conditioning"], tensors["pre_norm"][pipeline._drop_idx:])
    with torch.inference_mode():
        norm = text.model.language_model.norm
        tensors["final_norm_weight"] = norm.weight.detach().cpu().contiguous()
        tensors["lm_head_weight"] = text.lm_head.weight.detach().cpu().contiguous()
        tensors["conditioning_logits"] = snapshot(text.lm_head(norm(tensors["conditioning"].to(device))))
    attention_ops = sorted(event.key for event in profile.key_averages()
        if event.key.startswith("aten::_scaled_dot_product_"))
    assert attention_ops
    backend = expected_device.type
    prefix = "multiple-" if multiple else ""
    tensor_file = f"{prefix}reference-bf16-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = dict(recipe=RECIPE, torch=torch.__version__, transformers=transformers.__version__,
        diffusers=diffusers.__version__, diffusers_revision=DIFFUSERS_REVISION, model_revision=MODEL_REVISION,
        device=str(expected_device), attention_ops=attention_ops, tensor_file=tensor_file,
        prompt=PROMPT, token_ids=tokens[0], system_tokens=pipeline._drop_idx,
        image_rows=image_ranges[0], conditioning_rows=len(retained_ids), steps=STEPS,
        reference_size=[REFERENCE_HEIGHT, REFERENCE_WIDTH], reference_latent_shape=[64, 4, 6],
        latent_shape=list(initial.shape), output_shape=list(tensors["rgba"].shape),
        output_resolution=OUTPUT_RESOLUTION, output_dtype=str(output.dtype),
        timesteps=scheduler.timesteps.cpu().tolist(), sigmas=scheduler.sigmas.cpu().tolist(),
        model_timesteps=times, cache_modes=modes, true_cfg_scale=1.0,
        reference_call=("actual QwenImage21Pipeline.__call__ with two ordered RGBA condition images and observation-only hooks"
            if multiple else "actual QwenImage21Pipeline.__call__ with one RGBA condition image and observation-only hooks"),
        components=dict(text="qwen3_vl_visual/text_encoder", processor="qwen3_vl_visual/processor",
            transformer="qwen_image21_dit/transformer", vae="qwen_image21_vae/reference-vae",
            scheduler="qwen_image21_scheduler/scheduler"))
    if multiple:
        metadata.update(image_ranges=image_ranges, reference_sizes=sizes,
            reference_latent_shapes=[[64, h, w] for h, w in latent_sizes])
    (directory / f"{prefix}reference-bf16-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"IMAGE21_EDIT_PIPELINE_REFERENCE device={expected_device} steps={STEPS} "
        f"conditioning={len(retained_ids)}x64 references={len(sizes)} target=64x2x4 rgba=4x32x64", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--multiple", action="store_true", help="Write the separate ordered two-reference fixture")
    args = parser.parse_args()
    verify_installation()
    torch.set_num_threads(4)
    args.directory.mkdir(parents=True, exist_ok=True)
    backend = torch.device(args.device).type
    prefix = "multiple-" if args.multiple else ""
    (args.directory / f"{prefix}reference-bf16-{backend}.json").unlink(missing_ok=True)
    reference(args.directory, args.components, args.device, args.multiple)


if __name__ == "__main__":
    main()
