"""Observe the actual pinned prompt-to-RGBA pipeline with injected latent bits.

Reuses locally seeded component checkpoints. Hooks only save observations; the
upstream prompt, cache, denoising, decode and postprocess methods stay unchanged.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import diffusers
from diffusers import (AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler,
                       QwenImage21Pipeline, QwenImage21Transformer2DModel)
from safetensors.torch import load_file, save_file
import torch
import transformers
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from qwen_image21_dit import DIFFUSERS_REVISION, verify_installation
from qwen_image21_scheduler import MODEL_REVISION

RECIPE = 1
PROMPT = "A red cube."
STEPS = 40
HEIGHT, WIDTH = 2, 4


def checked_load(cls, path, **kwargs):
    model, loading = cls.from_pretrained(
        path, local_files_only=True, output_loading_info=True, **kwargs)
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"incomplete fixture load at {path}: {loading}")
    return model.eval()


def reference(directory, components, device):
    for family, recipe in (("qwen3_vl", 2), ("qwen_image21_dit", 1), ("qwen_image21_vae", 1)):
        if json.loads((components / family / "fixture.json").read_text()).get("recipe") != recipe:
            raise RuntimeError(f"prepare the current {family} fixture first")
    model_index = json.loads((components / "qwen_image21_scheduler/upstream/model_index.json").read_text())
    assert model_index.get("sample_sigmas") is None, "requires the original uniform-sigma profile"
    expected_device = torch.device(device)
    text = checked_load(Qwen3VLForConditionalGeneration, components / "qwen3_vl/text_encoder",
                        dtype=torch.bfloat16, attn_implementation="sdpa").to(device=device)
    processor = Qwen3VLProcessor.from_pretrained(components / "qwen3_vl/processor", local_files_only=True)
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
    tensors = {"initial": initial.clone()}
    tokens, masks, modes, model_times, callbacks = [], [], [], [], []
    handles = []

    def snapshot(value):
        assert value.device == expected_device, (value.device, expected_device)
        assert value.dtype == torch.bfloat16 and torch.isfinite(value).all()
        return value.detach().cpu().contiguous().clone()

    def unpack(value):
        assert value.shape == (1, HEIGHT * WIDTH, 64), value.shape
        return snapshot(value[0].reshape(HEIGHT, WIDTH, 64).permute(2, 0, 1))

    def image(value):
        assert value.shape[0] == 1
        if value.ndim == 5:
            assert value.shape[2] == 1
            value = value[:, :, 0]
        return snapshot(value[0])

    def text_input(module, args, kwargs):
        assert kwargs["input_ids"].device == expected_device
        tokens.append(kwargs["input_ids"][0].cpu().tolist())
        masks.append(kwargs["attention_mask"][0].cpu().tolist())

    def dit_input(module, args, kwargs):
        index = len(modes)
        modes.append(kwargs["kv_cache_mode"])
        model_times.append(kwargs["timestep"].float().item())
        conditioning = snapshot(kwargs["encoder_hidden_states"][0])
        assert kwargs["encoder_hidden_states_mask"] is None
        mask = kwargs["img_mask"]
        text_rows = conditioning.shape[0]
        # Upstream appends one true mask slot per 2x2 target-latent group.
        assert mask.shape == (1, text_rows + HEIGHT * WIDTH // 4)
        assert not mask[:, :text_rows].any() and mask[:, text_rows:].all()
        current = unpack(kwargs["hidden_states"])
        if index == 0:
            assert torch.equal(current, initial), "pipeline changed injected latent bits"
            tensors["conditioning"] = conditioning
            tensors["samples.0"] = current
        else:
            assert torch.equal(conditioning, tensors["conditioning"])
            assert torch.equal(current, tensors[f"samples.{index}"])

    def dit_output(module, args, kwargs, output):
        index = len(modes) - 1
        rows = HEIGHT * WIDTH + (tensors["conditioning"].shape[0] if index == 0 else 0)
        assert output[0].shape == (1, rows, 64)
        tensors[f"velocities.{index}"] = unpack(output[0][:, -HEIGHT * WIDTH:])

    def step_end(pipe, index, time, values):
        assert index == len(callbacks) and len(modes) == index + 1
        callbacks.append(index)
        tensors[f"samples.{index + 1}"] = unpack(values["latents"])
        assert torch.equal(snapshot(values["prompt_embeds"][0]), tensors["conditioning"])
        return {}

    def conv_output(module, args, output):
        assert "decoder.conv_out" not in tensors
        tensors["decoder.conv_out"] = image(output)

    original_decode = vae.decode

    def decode(*args, **kwargs):
        assert "denormalized" not in tensors
        tensors["denormalized"] = image(args[0])
        result = original_decode(*args, **kwargs)
        tensors["decoded"] = image(result[0])
        return result

    handles.append(text.register_forward_pre_hook(text_input, with_kwargs=True))
    handles.append(dit.register_forward_pre_hook(dit_input, with_kwargs=True))
    handles.append(dit.register_forward_hook(dit_output, with_kwargs=True))
    handles.append(vae.decoder.conv_out.register_forward_hook(conv_output))
    try:
        with torch.inference_mode(), patch.object(vae, "decode", side_effect=decode), \
                torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            output = pipeline(
                prompt=PROMPT, height=HEIGHT * 16, width=WIDTH * 16,
                num_inference_steps=STEPS, latents=packed, true_cfg_scale=1.0,
                use_kv_cache=True, output_type="pt", return_dict=False,
                callback_on_step_end=step_end,
                callback_on_step_end_tensor_inputs=["latents", "prompt_embeds"])[0]
            tensors["rgba"] = image(output)
    finally:
        for handle in handles:
            handle.remove()
    assert len(tokens) == 1 and all(masks[0])
    assert modes == ["extract"] + ["cached"] * (STEPS - 1)
    assert callbacks == list(range(STEPS))
    assert tensors["conditioning"].shape == (12, 64)
    assert tensors["rgba"].shape == (4, HEIGHT * 16, WIDTH * 16)
    assert ((tensors["rgba"] >= 0) & (tensors["rgba"] <= 1)).all()
    attention_ops = sorted(event.key for event in profile.key_averages()
                           if event.key.startswith("aten::_scaled_dot_product_"))
    assert attention_ops
    backend = expected_device.type
    tensor_file = f"reference-bf16-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = {
        "recipe": RECIPE, "torch": torch.__version__, "transformers": transformers.__version__,
        "diffusers": diffusers.__version__, "diffusers_revision": DIFFUSERS_REVISION,
        "model_revision": MODEL_REVISION, "device": str(expected_device),
        "gpu": torch.cuda.get_device_name(expected_device) if backend == "cuda" else None,
        "attention_ops": attention_ops, "tensor_file": tensor_file, "tensor_keys": sorted(tensors),
        "prompt": PROMPT, "token_ids": tokens[0], "system_tokens": pipeline._drop_idx,
        "conditioning_rows": tensors["conditioning"].shape[0], "steps": STEPS,
        "latent_shape": list(initial.shape), "output_shape": list(tensors["rgba"].shape),
        "timesteps": scheduler.timesteps.cpu().tolist(), "sigmas": scheduler.sigmas.cpu().tolist(),
        "model_timesteps": model_times, "cache_modes": modes, "true_cfg_scale": 1.0,
        "time_frequency_dtype": str(dit.time_text_embed.time_proj.freqs.dtype),
        "reference_call": "actual QwenImage21Pipeline.__call__ with observation-only hooks",
        "output_type": "pt", "output_dtype": str(output.dtype),
        "initial_source": "qwen_image21_dit/reference-bf16-cpu.safetensors:rect2x4.latents",
        "components": {"text": "qwen3_vl/text_encoder", "processor": "qwen3_vl/processor",
                       "transformer": "qwen_image21_dit/transformer",
                       "vae": "qwen_image21_vae/reference-vae",
                       "scheduler": "qwen_image21_scheduler/scheduler"},
    }
    (directory / f"reference-bf16-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"IMAGE21_PIPELINE_REFERENCE device={device} steps={STEPS} conditioning=12x64 "
          f"latent=64x2x4 rgba=4x32x64 dtype={output.dtype} tensors={len(tensors)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    verify_installation()
    torch.set_num_threads(4)
    args.directory.mkdir(parents=True, exist_ok=True)
    # Never leave a completion marker for a failed regeneration.
    backend = torch.device(args.device).type
    (args.directory / f"reference-bf16-{backend}.json").unlink(missing_ok=True)
    reference(args.directory, args.components, args.device)


if __name__ == "__main__":
    main()
