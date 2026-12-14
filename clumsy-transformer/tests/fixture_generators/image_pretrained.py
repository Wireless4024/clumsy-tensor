#!/usr/bin/env python3
"""Save bounded real-checkpoint image-chat answers through installed HF owners.

Uses the actual processor, checkpoint template, visual tower and conditional
generation model. Checkpoints are opened locally and never copied or rewritten.
RGB8 preprocessing runs on CPU, matching Clumsy's canonical RGB8 resize contract;
the model reference defaults to CUDA BF16 with SDPA for text and vision. Gemma's
retained audio tower uses its supported eager implementation.
"""
import argparse
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoProcessor, Gemma4ForConditionalGeneration, Qwen3_5ForConditionalGeneration


def canonical_image(height, width):
    image = torch.full((height, width, 3), 240, dtype=torch.uint8)
    image[height // 5:4 * height // 5, width // 10:width // 3] = torch.tensor([220, 35, 35], dtype=torch.uint8)
    y = torch.arange(height).reshape(height, 1)
    x = torch.arange(width).reshape(1, width)
    circle = (x - 3 * width // 4) ** 2 + (y - height // 2) ** 2 <= (min(height, width) // 4) ** 2
    image[circle] = torch.tensor([35, 70, 220], dtype=torch.uint8)
    image[9 * height // 10:, :] = torch.tensor([40, 170, 70], dtype=torch.uint8)
    return image


def vision_hooks(model, family, prefix, tensors, real_rows, visual_rows, block_count):
    """Observe actual HF modules; keep the selected diagnostic trace bounded."""
    handles = []

    def save(name, value):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"vision hook {name} did not return a tensor")
        if family == "gemma4" and value.ndim >= 3 and value.shape[0] == 1:
            value = value[0, :real_rows]
        tensors[prefix + name] = value.detach().cpu().contiguous().clone()

    def hook(module, name, pre=False, transform=None):
        if pre:
            handles.append(module.register_forward_pre_hook(lambda _, args: save(name, args[0])))
        else:
            handles.append(module.register_forward_hook(
                lambda _, args, result: save(name, transform(result) if transform else result)))

    if family == "qwen3_5":
        tower = model.model.visual
        hook(tower.patch_embed, "patch")
        hook(tower.blocks[0].norm1, "embedding", pre=True)
        hook(tower.rotary_pos_emb, "cos", transform=lambda result: result[0])
        hook(tower.rotary_pos_emb, "sin", transform=lambda result: result[1])
        for i, block in enumerate(tower.blocks[:block_count]):
            for module, name in [(block.norm1, "norm1"), (block.norm2, "norm2"),
                                 (block.attn.qkv, "qkv"), (block.attn.proj, "attention"),
                                 (block.mlp.linear_fc1, "fc1"), (block.mlp.linear_fc2, "mlp"),
                                 (block.mlp.act_fn, "activation"),
                                 (block, "output")]:
                hook(module, f"block.{i}.{name}")
            hook(block.attn.proj, f"block.{i}.attention_raw", pre=True)
        hook(tower.merger.norm, "merger.norm")
        hook(tower.merger.linear_fc1, "merger.fc1")
        hook(tower.merger.act_fn, "merger.activation")
        hook(tower.merger.linear_fc2, "features")
    else:
        tower = model.model.vision_tower
        hook(tower.patch_embedder.input_proj, "patch")
        hook(tower.patch_embedder, "embedding")
        hook(tower.encoder.rotary_emb, "cos", transform=lambda result: result[0])
        hook(tower.encoder.rotary_emb, "sin", transform=lambda result: result[1])
        for i, block in enumerate(tower.encoder.layers[:block_count]):
            for module, name in [(block.input_layernorm, "norm1"),
                                 (block.pre_feedforward_layernorm, "norm2"),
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
    return handles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--labels", type=int, default=8)
    parser.add_argument("--trace-vision", type=int, nargs="?", const=1, default=0,
                        help="save vision boundaries and the first N blocks (default when set: 1)")
    args = parser.parse_args()
    if not 2 <= args.labels <= 16:
        parser.error("--labels must be between 2 and 16 to keep reference logits bounded")
    if not 0 <= args.trace_vision <= 32:
        parser.error("--trace-vision must be between 0 and 32")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA reference requested but unavailable; select --device cpu explicitly")
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    model_path = args.model.resolve(strict=True)
    document = json.loads((model_path / "config.json").read_text())
    family = document.get("model_type")
    attention = "sdpa"
    if family == "qwen3_5":
        model_class = Qwen3_5ForConditionalGeneration
    elif family == "gemma4":
        text = document["text_config"]
        if text.get("use_bidirectional_attention") is not None or text.get("enable_moe_block", False):
            raise ValueError("reference requires the checkpoint's actual dense causal Gemma configuration")
        if document["vision_config"].get("pooling_kernel_size", 3) != 3:
            raise ValueError("reference requires the supported Gemma E2B image pool")
        model_class = Gemma4ForConditionalGeneration
        # Keep the complete checkpoint wrapper: its audio tower only supports
        # eager attention, while the image path retains text and vision SDPA.
        attention = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
    else:
        raise ValueError(f"unsupported real-checkpoint image family: {family}")
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model, loading = model_class.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation=attention,
        local_files_only=True, output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"incomplete model checkpoint: {loading}")
    model = model.to(args.device).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    # Required by the Rust renderer API; neither paired checkpoint template reads it.
    today = "01 January 2000"
    question = "Describe the colors and shapes in this image briefly."
    label_text = "The image contains red and blue shapes on a light background with a green stripe."
    labels = processor.tokenizer(label_text, add_special_tokens=False)["input_ids"][:args.labels]
    if len(labels) != args.labels:
        raise ValueError("reference answer does not contain enough teacher-forced tokens")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    rendered_tokens = processor.tokenizer(rendered, add_special_tokens=False)["input_ids"]
    tensors, cases = {}, []
    with torch.inference_mode():
        for name, (height, width) in [("square", (256, 256)), ("rectangle", (192, 320))]:
            image = canonical_image(height, width)
            rgb_file = f"{name}.rgb"
            (args.output / rgb_file).write_bytes(image.numpy().tobytes())
            processed = processor(
                text=[rendered], images=[image],
                text_kwargs={"add_special_tokens": False, "return_tensors": "pt", "return_token_type_ids": False,
                             "return_mm_token_type_ids": True},
                images_kwargs={"device": "cpu", "input_data_format": "channels_last"},
            )
            expanded = processed["input_ids"][0].tolist()
            image_token = int(document["image_token_id"])
            visual_rows = expanded.count(image_token)
            if visual_rows == 0:
                raise RuntimeError("actual processor did not expand an image placeholder")
            for key in ["pixel_values", "image_grid_thw", "image_position_ids", "mm_token_type_ids"]:
                if key in processed:
                    tensors[f"{name}.{key}"] = processed[key].detach().cpu().contiguous().clone()
            inputs = {key: value.to(args.device) if isinstance(value, torch.Tensor) else value
                      for key, value in processed.items()}
            handles = []
            if args.trace_vision:
                real_rows = (int(processed["image_grid_thw"].prod()) if family == "qwen3_5" else
                             int((processed["image_position_ids"][0, :, 0] >= 0).sum()))
                handles = vision_hooks(model, family, f"{name}.vision.image.0.", tensors,
                                       real_rows, visual_rows, args.trace_vision)
            first = model(**inputs, use_cache=True, logits_to_keep=1)
            for handle in handles:
                handle.remove()
            tensors[f"{name}.prefill"] = first.logits[0].detach().cpu().contiguous().clone()
            teacher = torch.tensor([labels[:-1]], dtype=torch.long, device=args.device)
            continued = model(input_ids=teacher, past_key_values=first.past_key_values,
                              use_cache=True, logits_to_keep=0)
            tensors[f"{name}.continuation"] = continued.logits[0].detach().cpu().contiguous().clone()
            # A fresh whole-sequence replay is independent of the populated cache.
            replay = dict(inputs)
            replay["input_ids"] = torch.cat([inputs["input_ids"], teacher], dim=1)
            replay["attention_mask"] = torch.ones_like(replay["input_ids"])
            if "mm_token_type_ids" in replay:
                replay["mm_token_type_ids"] = torch.cat([
                    replay["mm_token_type_ids"], torch.zeros_like(teacher)
                ], dim=1)
            fresh = model(**replay, use_cache=False, logits_to_keep=1)
            tensors[f"{name}.replay"] = fresh.logits[0].detach().cpu().contiguous().clone()
            cases.append({"name": name, "size": [height, width], "rgb_file": rgb_file,
                          "question": question, "rendered": rendered, "rendered_tokens": rendered_tokens,
                          "tokens": expanded, "labels": labels, "visual_rows": visual_rows,
                          "pixel_shape": list(processed["pixel_values"].shape)})
            print(f"IMAGE_PRETRAINED_REFERENCE {name}: prompt={len(expanded)} visual_rows={visual_rows} labels={len(labels)}", flush=True)
            del first, continued, fresh, replay, inputs, processed
    tensor_file = "reference.safetensors"
    save_file(tensors, str(args.output / tensor_file))
    metadata = {
        "format_version": 1, "source_model": str(model_path),
        "model_type": document["text_config"]["model_type"],
        "vocab_size": document["text_config"]["vocab_size"],
        "torch": torch.__version__, "torch_git": torch.version.git_version,
        "transformers": transformers.__version__, "device": args.device,
        "device_name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else "CPU",
        "attention": {"": model.config._attn_implementation, **{
            name: getattr(model.config, name)._attn_implementation
            for name in model.config.sub_configs if getattr(model.config, name, None) is not None
        }},
        "dtype": "bfloat16", "processor": type(processor).__name__,
        "image_processor": type(processor.image_processor).__name__,
        "pixel_device": "cpu", "boundary": "actual checkpoint processor/template through full conditional-generation wrapper",
        "unexpected_checkpoint_keys": sorted(loading["unexpected_keys"]),
        "today": today, "tensor_file": tensor_file, "vision_trace_blocks": args.trace_vision, "cases": cases,
    }
    (args.output / "reference.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"IMAGE_PRETRAINED_REFERENCE complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
