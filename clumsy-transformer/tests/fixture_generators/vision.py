"""Seeded pixel-to-logit fixtures through actual HF vision towers and wrappers.

No model/processor mathematics is reimplemented. Module hooks retain intermediate
answers so a native discrepancy can be located before comparing decoder logits.
"""
import argparse
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import (
    Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig, Gemma4VisionConfig, Gemma4ImageProcessor,
    Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig, Qwen3_5VisionConfig, Qwen2VLImageProcessor,
)


GEMMA_IMAGE_PROCESSOR = dict(patch_size=2, pooling_kernel_size=3, max_soft_tokens=70, do_resize=False)


def create_model(directory, family, standardize=False, q8_compatible=False, *, gemma_vision_width=16):
    torch.manual_seed(3516)
    if family == "qwen3_5":
        text = Qwen3_5TextConfig(vocab_size=32, hidden_size=32, intermediate_size=64 if q8_compatible else 48,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
            linear_value_head_dim=8, linear_conv_kernel_dim=4, max_position_embeddings=64,
            layer_types=["linear_attention", "full_attention"], tie_word_embeddings=False,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0, "mrope_section": [2, 1, 1], "mrope_interleaved": True})
        vision = Qwen3_5VisionConfig(depth=2, hidden_size=16, intermediate_size=32,
            num_heads=2, out_hidden_size=32, num_position_embeddings=16,
            patch_size=2, temporal_patch_size=2, spatial_merge_size=2)
        model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision,
            image_token_id=30, video_token_id=31, vision_start_token_id=28, vision_end_token_id=29))
    else:
        text = Gemma4TextConfig(vocab_size=32, vocab_size_per_layer_input=32, hidden_size=32 if q8_compatible else 24,
            intermediate_size=64 if q8_compatible else 48, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, global_head_dim=16, hidden_size_per_layer_input=8,
            num_kv_shared_layers=2, use_double_wide_mlp=True, attention_k_eq_v=False,
            sliding_window=4, max_position_embeddings=64, final_logit_softcapping=30.0,
            layer_types=["sliding_attention", "full_attention"]*2, use_bidirectional_attention=None,
            bos_token_id=2, eos_token_id=1, pad_token_id=0)
        vision = Gemma4VisionConfig(hidden_size=gemma_vision_width, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, head_dim=8, pooling_kernel_size=3,
            patch_size=2, position_embedding_size=16, use_clipped_linears=True, standardize=standardize)
        model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=vision,
            audio_config=None, image_token_id=40, video_token_id=41, audio_token_id=42,
            boi_token_id=28, eoi_token_id=29))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight") or "layernorm.weight" in name:
                parameter.add_(torch.linspace(-0.08, 0.08, parameter.numel()).reshape_as(parameter))
            if family == "qwen3_5" and name.startswith("model.visual") and name.endswith("bias"):
                parameter.copy_(torch.linspace(-0.037, 0.023, parameter.numel()).reshape_as(parameter))
            if name.endswith("position_embedding_table"):
                parameter.copy_(torch.linspace(-0.09, 0.11, parameter.numel()).reshape_as(parameter))
        if family == "gemma4":
            for module in model.model.vision_tower.modules():
                if hasattr(module, "input_min"):
                    module.input_min.fill_(-0.83)
                    module.input_max.fill_(1.13)
                    module.output_min.fill_(-0.12)
                    module.output_max.fill_(0.17)
            if standardize:
                model.model.vision_tower.std_bias.copy_(torch.linspace(-0.3, 0.2, vision.hidden_size))
                model.model.vision_tower.std_scale.copy_(torch.linspace(0.7, 1.3, vision.hidden_size))
            for layer in model.model.language_model.layers:
                layer.layer_scalar.fill_(0.875)
    model = model.to(dtype=torch.bfloat16).eval()
    # Real checkpoints can preserve F32 scalar buffers independently of weights.
    # Keep one bound F32 to exercise that storage contract in the same fixture.
    if family == "gemma4":
        model.model.vision_tower.encoder.layers[0].self_attn.q_proj.input_min = model.model.vision_tower.encoder.layers[0].self_attn.q_proj.input_min.float()
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)


def create(directory, family, standardize=False, q8_compatible=False):
    create_model(directory, family, standardize, q8_compatible)
    processor = (Gemma4ImageProcessor(**GEMMA_IMAGE_PROCESSOR) if family == "gemma4" else
                 Qwen2VLImageProcessor(patch_size=2, temporal_patch_size=2, merge_size=2,
                     do_resize=False, image_mean=[0.5]*3, image_std=[0.5]*3))
    config = processor.to_dict()
    if family == "gemma4":
        config = {"processor_class": "Gemma4Processor", "image_processor": config}
    (directory / ("preprocessor_config.json" if family == "qwen3_5" else "processor_config.json")).write_text(json.dumps(config, indent=2)+"\n")


def reference(directory, family, device):
    cls = Qwen3_5ForConditionalGeneration if family == "qwen3_5" else Gemma4ForConditionalGeneration
    model, loading = cls.from_pretrained(directory, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"incomplete checkpoint: {loading}")
    model = model.to(device).eval()
    if family == "qwen3_5":
        processor = Qwen2VLImageProcessor.from_pretrained(directory, local_files_only=True)
        tower = model.model.visual
        sizes = [(8, 12), (4, 8)]
    else:
        processor = Gemma4ImageProcessor(**json.loads((directory / "processor_config.json").read_text())["image_processor"])
        tower = model.model.vision_tower
        sizes = [(6, 6), (12, 18)]
    tensors, inputs = {}, []
    for i, (height, width) in enumerate(sizes):
        y = torch.arange(height, dtype=torch.int64).reshape(height, 1, 1)
        x = torch.arange(width, dtype=torch.int64).reshape(1, width, 1)
        channel = torch.arange(3, dtype=torch.int64).reshape(1, 1, 3)
        image = ((y*43 + x*71 + channel*83 + (x > width//2)*97 + i*11) % 256).to(torch.uint8)
        inputs.append(image)
        tensors[f"source.{i}"] = image.contiguous()
    prepared = processor(images=inputs, input_data_format="channels_last", return_tensors="pt", device="cpu")
    tensors["pixels"] = prepared["pixel_values"].float().contiguous()
    position_name = "image_grid_thw" if family == "qwen3_5" else "image_position_ids"
    tensors["positions"] = prepared[position_name].contiguous()
    handles = []
    prefix = ""
    real_rows = 0
    visual_rows = 0

    def save(name, value, trim=True):
        if not isinstance(value, torch.Tensor):
            return
        if family == "gemma4" and trim and value.ndim >= 3 and value.shape[0] == 1:
            value = value[0, :real_rows]
        tensors[prefix + name] = value.detach().cpu().contiguous().clone()

    def hook(module, name, pre=False, transform=None):
        if pre:
            handles.append(module.register_forward_pre_hook(lambda m, args: save(name, args[0])))
        else:
            handles.append(module.register_forward_hook(lambda m, args, result: save(name, transform(result) if transform else result)))

    if family == "qwen3_5":
        hook(tower.patch_embed, "patch")
        hook(tower.blocks[0].norm1, "embedding", pre=True)
        hook(tower.rotary_pos_emb, "cos", transform=lambda result: result[0])
        hook(tower.rotary_pos_emb, "sin", transform=lambda result: result[1])
        for i, block in enumerate(tower.blocks):
            for module, name in [(block.norm1, "norm1"), (block.norm2, "norm2"),
                (block.attn.qkv, "qkv"), (block.attn.proj, "attention"),
                (block.mlp.linear_fc1, "fc1"), (block.mlp.linear_fc2, "mlp"), (block, "output")]:
                hook(module, f"block.{i}.{name}")
            hook(block.attn.proj, f"block.{i}.attention_raw", pre=True)
        hook(tower.merger.norm, "merger.norm")
        hook(tower.merger.linear_fc1, "merger.fc1")
        hook(tower.merger.linear_fc2, "features")
    else:
        hook(tower.patch_embedder.input_proj, "patch")
        hook(tower.patch_embedder, "embedding")
        hook(tower.encoder.rotary_emb, "cos", transform=lambda result: result[0])
        hook(tower.encoder.rotary_emb, "sin", transform=lambda result: result[1])
        for i, block in enumerate(tower.encoder.layers):
            for module, name in [(block.input_layernorm, "norm1"), (block.pre_feedforward_layernorm, "norm2"),
                (block.self_attn.q_proj, "q_proj"), (block.self_attn.k_proj, "k_proj"),
                (block.self_attn.v_proj, "v_proj"), (block.self_attn.q_norm, "q_norm"),
                (block.self_attn.k_norm, "k_norm"), (block.self_attn.v_norm, "v_norm"),
                (block.self_attn.o_proj, "attention"), (block.mlp.gate_proj, "gate"),
                (block.mlp.up_proj, "up"), (block.mlp.down_proj, "mlp"), (block, "output")]:
                hook(module, f"block.{i}.{name}")
            hook(block.self_attn.o_proj, f"block.{i}.attention_raw", pre=True)
            hook(block.pre_feedforward_layernorm, f"block.{i}.residual", pre=True)
        hook(tower.pooler, "pool", transform=lambda result: result[0][0, :visual_rows])
        hook(tower, "tower", transform=lambda result: result.last_hidden_state)
        hook(model.model.embed_vision.embedding_pre_projection_norm, "projector.norm")
        hook(model.model.embed_vision.embedding_projection, "features")
    metadata_images = []
    offset = 0
    continuation = [9]
    with torch.inference_mode():
        for i, (height, width) in enumerate(sizes):
            prefix = f"image.{i}."
            real_rows = height * width // 4
            visual_rows = real_rows // (4 if family == "qwen3_5" else 9)
            if family == "qwen3_5":
                pixels = prepared["pixel_values"][offset:offset+real_rows].to(device)
                positions = prepared[position_name][i:i+1].to(device)
            else:
                pixels = prepared["pixel_values"][i:i+1].to(device)
                positions = prepared[position_name][i:i+1].to(device)
            offset += real_rows
            result = model.get_image_features(pixel_values=pixels, **{position_name: positions}, return_dict=True)
            save("features", result.pooler_output[0], trim=False)
            # Every geometry reaches the full upstream wrapper and the CPU PPL
            # gate, including Gemma's multiple pooled rows and columns.
            tokens = [2, 28] + [model.config.image_token_id] * visual_rows + [29, 7]
            metadata_images.append({"size": [height, width], "grid": [height//2, width//2],
                "visual_rows": visual_rows, "tokens": tokens})
            kwargs = {"pixel_values": pixels, position_name: positions}
            if family == "qwen3_5":
                kwargs["mm_token_type_ids"] = torch.tensor([[0, 0] + [1]*visual_rows + [0, 0]], device=device)
            result = model(input_ids=torch.tensor([tokens], device=device), use_cache=True, **kwargs)
            prefix = ""
            save(f"prefill.{i}.logits", result.logits, trim=False)
            result = model(input_ids=torch.tensor([continuation], device=device), past_key_values=result.past_key_values, use_cache=True)
            save(f"continuation.{i}.logits", result.logits, trim=False)
    for handle in handles:
        handle.remove()
    backend = "cuda" if device.startswith("cuda") else "cpu"
    tensor_file = f"reference-bf16-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = {"recipe": 2, "torch": torch.__version__, "torch_git": torch.version.git_version,
        "transformers": transformers.__version__, "device": device, "attention": "HF SDPA",
        "boundary": "seeded pixels through actual HF towers and conditional-generation wrappers",
        "tensor_file": tensor_file, "images": metadata_images, "continuation": continuation,
        "image_start": 2, "held_out": 11, "standardize": bool(getattr(model.config.vision_config, "standardize", False))}
    (directory / f"reference-bf16-{backend}.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(f"VISION_REFERENCE {family} {backend}: {len(tensors)} tensors", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--family", required=True, choices=["qwen3_5", "gemma4"])
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument("--q8-compatible", action="store_true",
                        help="create text projections with complete 32-value GGML Q8 rows")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    if args.create:
        create(args.directory, args.family, args.standardize, args.q8_compatible)
    reference(args.directory, args.family, args.device)


if __name__ == "__main__":
    main()
