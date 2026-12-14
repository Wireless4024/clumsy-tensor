"""Projected-image fixtures through the real Transformers multimodal wrappers.

These are seeded decoder-boundary experiments, not pixel/vision-tower fixtures.
The same saved BF16 features feed Transformers and Clumsy. No model mathematics
is reimplemented here; composition, positions, PLE and caches are upstream code.

`--yarn-of` writes the Qwen3.5 checkpoint of another directory with YaRN
rotations instead of creating one. The scaling leaves the fastest rotary pair
alone and slows the other three, among them the pairs that turn with an image
row's height and width. The tiny model's perplexity hardly notices, so the
logits have to lie a set distance from the unscaled reference's.
"""
import argparse
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import (
    Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig, Gemma4VisionConfig,
    Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig, Qwen3_5VisionConfig,
)
from transformers.modeling_outputs import BaseModelOutputWithPooling


YARN = {"rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4}
# Least distance of the unscaled logits from the scaled ones, relative to their
# norm. Nearer than this, a consumer that ignored the scaling could pass for one
# that applied it.
MINIMUM_DISTANCE = 0.02


def scale_checkpoint(directory, source):
    config = json.loads((source / "config.json").read_text())
    config["text_config"]["rope_parameters"] |= YARN
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in ("model.safetensors", "features.safetensors"):
        shutil.copyfile(source / name, directory / name)


def create_checkpoint(directory, family):
    torch.manual_seed(3504)
    if family == "qwen3_5":
        text = Qwen3_5TextConfig(
            vocab_size=32, hidden_size=32, intermediate_size=48,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
            max_position_embeddings=32, layer_types=["linear_attention", "full_attention"],
            tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=0,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                             "partial_rotary_factor": 1.0, "mrope_section": [2, 1, 1],
                             "mrope_interleaved": True})
        vision = Qwen3_5VisionConfig(depth=1, hidden_size=16, intermediate_size=32,
            num_heads=2, out_hidden_size=32, num_position_embeddings=16,
            patch_size=2, temporal_patch_size=1, spatial_merge_size=2)
        config = Qwen3_5Config(text_config=text, vision_config=vision,
            image_token_id=30, video_token_id=31, vision_start_token_id=28, vision_end_token_id=29)
        model = Qwen3_5ForConditionalGeneration(config)
    else:
        text = Gemma4TextConfig(
            vocab_size=32, vocab_size_per_layer_input=32, hidden_size=24,
            intermediate_size=48, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, global_head_dim=16,
            hidden_size_per_layer_input=8, num_kv_shared_layers=2,
            use_double_wide_mlp=True, attention_k_eq_v=False, sliding_window=4,
            max_position_embeddings=32, final_logit_softcapping=30.0,
            layer_types=["sliding_attention", "full_attention"] * 2,
            use_bidirectional_attention=None, bos_token_id=2, eos_token_id=1, pad_token_id=0)
        vision = Gemma4VisionConfig(hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            head_dim=8, pooling_kernel_size=2, patch_size=2, position_embedding_size=16)
        # Deliberately OOV: the multimodal wrapper must use PAD for lookup/PLE.
        config = Gemma4Config(text_config=text, vision_config=vision, audio_config=None,
            image_token_id=40, video_token_id=41, audio_token_id=42,
            boi_token_id=28, eoi_token_id=29)
        model = Gemma4ForConditionalGeneration(config)
    model = model.to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.add_(torch.linspace(-0.08, 0.08, parameter.numel()).reshape_as(parameter))
        if family == "gemma4":
            for layer in model.model.language_model.layers:
                layer.layer_scalar.fill_(0.875)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)
    features = torch.randn(6, text.hidden_size).to(torch.bfloat16) * 0.25
    save_file({"image": features, "image_b": features.flip(0).neg().contiguous()},
              str(directory / "features.safetensors"))


def write_reference(directory, family, device, unscaled=None):
    cls = Qwen3_5ForConditionalGeneration if family == "qwen3_5" else Gemma4ForConditionalGeneration
    model, loading = cls.from_pretrained(directory, dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"incomplete checkpoint load: {loading}")
    model = model.to(device).eval()
    text = model.model.language_model
    features = load_file(str(directory / "features.safetensors"), device=device)
    tokens = [2, 28] + [model.config.image_token_id] * 6 + [29, 7]
    continuation = [9]
    ids = torch.tensor([tokens], device=device)
    modality = torch.tensor([[0, 0] + [1] * 6 + [0, 0]], device=device)
    grid = torch.tensor([[1, 4, 6]], device=device)
    tensors = {}
    key = ""

    def save(name, value):
        if isinstance(value, torch.Tensor):
            tensors[name] = value.detach().cpu().contiguous().clone()

    def capture_input(module, args, kwargs):
        save(key + ".embedding", kwargs.get("inputs_embeds"))
        save(key + ".positions", kwargs.get("position_ids"))

    original_ple = getattr(text, "project_per_layer_inputs", None)

    def capture_ple(inputs_embeds, per_layer_inputs=None):
        save(key + ".ple_identity", per_layer_inputs)
        result = original_ple(inputs_embeds, per_layer_inputs)
        save(key + ".ple", result)
        return result

    handle = text.register_forward_pre_hook(capture_input, with_kwargs=True)
    identity_hook = text.embed_tokens.register_forward_pre_hook(
        lambda module, args: save(key + ".lookup_ids", args[0]))
    ple_patch = patch.object(text, "project_per_layer_inputs", capture_ple) if original_ple else None
    if ple_patch:
        ple_patch.start()
    schedules = {"fresh": [10, 1], "chunked": [3, 4, 3, 1], "alternate": [10, 1]}
    with torch.inference_mode():
        positions, delta = (None, None)
        if family == "qwen3_5":
            positions, delta = model.model.get_rope_index(
                input_ids=ids, image_grid_thw=grid, mm_token_type_ids=modality)
            save("positions", positions)
            save("rope_delta", delta)
        for schedule, counts in schedules.items():
            cache = None
            offset = 0
            if family == "qwen3_5":
                model.model.rope_deltas = None
                if schedule == "chunked":
                    positions = model.model.compute_3d_position_ids(
                        input_ids=ids, inputs_embeds=None, image_grid_thw=grid,
                        mm_token_type_ids=modality, past_key_values=None)
            for step, count in enumerate(counts):
                key = f"{schedule}.{step}"
                part = (tokens + continuation)[offset:offset + count]
                kwargs = {}
                begin, end = max(offset, 2), min(offset + count, 8)
                if begin < end:
                    image = features["image_b" if schedule == "alternate" else "image"][begin - 2:end - 2]
                    kwargs["mm_encoder_outputs"] = {
                        "image": BaseModelOutputWithPooling(pooler_output=(image,))}
                if family == "qwen3_5" and offset < len(tokens):
                    if schedule == "chunked":
                        kwargs["position_ids"] = positions[:, :, offset:offset + count]
                    else:
                        kwargs.update(image_grid_thw=grid, mm_token_type_ids=modality)
                result = model(input_ids=torch.tensor([part], device=device),
                    past_key_values=cache, use_cache=True, **kwargs)
                save(key + ".logits", result.logits)
                cache = result.past_key_values
                for index, layer in enumerate(cache.layers):
                    for kind in ("keys", "values"):
                        save(f"{key}.layer{index}.{kind}", getattr(layer, kind, None))
                    for kind in ("conv_states", "recurrent_states"):
                        for state_index, value in getattr(layer, kind, {}).items():
                            save(f"{key}.layer{index}.{kind}.{state_index}", value)
                offset += count
    handle.remove()
    identity_hook.remove()
    if ple_patch:
        ple_patch.stop()
    backend = "cuda" if device.startswith("cuda") else "cpu"
    save_file(tensors, str(directory / f"reference-bf16-{backend}.safetensors"))
    metadata = {"recipe": 1, "torch": torch.__version__, "transformers": transformers.__version__,
        "device": device, "dtype": "bfloat16", "attention": "HF SDPA",
        "boundary": "seeded projected image features; vision tower bypassed",
        "tokens": tokens, "continuation": continuation, "held_out": 11,
        "image_start": 2, "image_grid_thw": [1, 4, 6], "schedules": schedules,
        "tensor_file": f"reference-bf16-{backend}.safetensors"}
    if unscaled:
        scaled = tensors["fresh.0.logits"].float()
        plain = load_file(str(unscaled / f"reference-bf16-{backend}.safetensors"))["fresh.0.logits"].float()
        distance = ((scaled - plain).norm() / scaled.norm()).item()
        if distance < MINIMUM_DISTANCE:
            raise RuntimeError(f"YaRN moves the logits by {distance}, less than {MINIMUM_DISTANCE} of their norm")
        metadata |= {"rope_scaling": YARN, "attention_factor": text.rotary_emb.attention_scaling,
                     "unscaled_distance": distance}
        print(f"MULTIMODAL_YARN {backend}: unscaled_distance={distance:.6f} "
              f"attention_factor={text.rotary_emb.attention_scaling:.6f}", flush=True)
    (directory / f"reference-bf16-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    difference = (tensors["fresh.0.logits"].float() - tensors["alternate.0.logits"].float()).abs().max().item()
    print(f"MULTIMODAL_REFERENCE {family} {backend}: {len(tensors)} tensors, image logit effect={difference}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--family", required=True, choices=["qwen3_5", "gemma4"])
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--yarn-of", type=Path, help="Qwen3.5 fixture directory to scale with YaRN")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    if args.yarn_of:
        assert args.family == "qwen3_5" and not args.create
        scale_checkpoint(args.directory, args.yarn_of)
    if args.create:
        create_checkpoint(args.directory, args.family)
    write_reference(args.directory, args.family, args.device, args.yarn_of)


if __name__ == "__main__":
    main()
