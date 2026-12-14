"""Independent ordered-image Qwen3-VL/DeepStack and Image 2.1 conditioning reference.

Uses a small seeded actual Transformers wrapper, the native HF image processor,
and unchanged prompt methods from the pinned Diffusers pipeline. No pretrained
model weights are downloaded. Processor assets retain their upstream license.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image as PILImage
import torch
import transformers
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from qwen3_vl import DIFFUSERS_REVISION, MODEL_REVISION, pipeline_class, prepare_assets


def create_checkpoint(directory):
    torch.manual_seed(832)
    config = Qwen3VLConfig(
        text_config=dict(vocab_size=151936, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=1,
            head_dim=16, max_position_embeddings=256, rms_norm_eps=1e-6,
            hidden_act="silu", attention_bias=False, pad_token_id=151643,
            use_cache=False, rope_parameters=dict(rope_type="default", rope_theta=5000000.,
                mrope_section=[4, 2, 2], mrope_interleaved=True)),
        vision_config=dict(depth=3, hidden_size=16, intermediate_size=32,
            num_heads=2, out_hidden_size=64, num_position_embeddings=16,
            patch_size=16, temporal_patch_size=2, spatial_merge_size=2,
            deepstack_visual_indexes=[0, 1, 2]),
        tie_word_embeddings=False,
    )
    model = Qwen3VLForConditionalGeneration(config).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("norm.weight", "layernorm.weight", "norm1.weight", "norm2.weight")):
                parameter.add_(torch.linspace(-0.15, 0.19, parameter.numel()).reshape_as(parameter))
        model.model.language_model.norm.weight.mul_(1.7)
    model.save_pretrained(directory / "text_encoder", safe_serialization=True)
    # Only fixture geometry changes; checkpoint tokenizer/template assets stay
    # intact. Small divisible images avoid resizing while exercising packing.
    path = directory / "processor/preprocessor_config.json"
    processor = json.loads(path.read_text())
    processor.update(patch_size=16, temporal_patch_size=2, merge_size=2,
                     do_resize=False, min_pixels=None, max_pixels=None,
                     size={"shortest_edge": 1024, "longest_edge": 16384})
    path.write_text(json.dumps(processor, indent=2) + "\n")
    for backend in ("cpu", "cuda"):
        (directory / f"reference-bf16-{backend}.json").unlink(missing_ok=True)


def reference(directory, device):
    model, loading = Qwen3VLForConditionalGeneration.from_pretrained(
        directory / "text_encoder", dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"incomplete fixture load: {loading}")
    model = model.to(device).eval()
    device = str(next(model.parameters()).device)
    text, visual = model.model.language_model, model.model.visual
    processor = Qwen3VLProcessor.from_pretrained(directory / "processor", local_files_only=True)
    cls = pipeline_class(directory / "reference-pipeline.py")
    cls._get_qwen_prompt_embeds.__globals__["PILImage"] = PILImage
    pipeline = cls(scheduler=None, vae=None, text_encoder=model, processor=processor, transformer=None)
    pipeline._execution_device = torch.device(device)
    tensors, cases, multi_cases, trace, handles = {}, [], [], {}, []
    deepstack_index = 0
    visual_patch_rows = []
    captured_inputs = {}

    def save(name, value, strip_batch=False):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} did not produce a tensor")
        if value.device != torch.device(device):
            raise RuntimeError(f"{name} ran on {value.device}, expected {device}")
        if strip_batch:
            value = value[0]
        trace[name] = value.detach().cpu().contiguous().clone()

    def output_hook(module, name, strip_batch=False):
        handles.append(module.register_forward_hook(
            lambda m, args, output, name=name: save(name, output, strip_batch)))

    def capture_inputs(module, args, kwargs):
        captured_inputs.clear()
        for name in ("input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw"):
            if name in kwargs:
                captured_inputs[name] = kwargs[name].detach().clone()

    handles.append(model.register_forward_pre_hook(capture_inputs, with_kwargs=True))

    def capture_grids(module, args, kwargs):
        nonlocal visual_patch_rows
        visual_patch_rows = kwargs["grid_thw"].prod(-1).tolist()

    handles.append(visual.register_forward_pre_hook(capture_grids, with_kwargs=True))

    def visual_output_hook(module, name, merged=False):
        def hook(module, args, output):
            divisor = visual.spatial_merge_size ** 2 if merged else 1
            rows = [count // divisor for count in visual_patch_rows]
            assert output.shape[0] == sum(rows)
            for index, value in enumerate(torch.split(output, rows, dim=0)):
                save(f"image.{index}.{name}", value)
        handles.append(module.register_forward_hook(hook))

    visual_output_hook(visual.patch_embed, "patch")
    for index, block in enumerate(visual.blocks):
        visual_output_hook(block, f"block.{index}.output")
    for name, merger in [("merger", visual.merger)] + [
            (f"deepstack.{i}", value) for i, value in enumerate(visual.deepstack_merger_list)]:
        visual_output_hook(merger.norm, f"{name}.norm", merger.use_postshuffle_norm)
        visual_output_hook(merger.linear_fc1, f"{name}.fc1", True)
        visual_output_hook(merger.act_fn, f"{name}.activation", True)
        visual_output_hook(merger, "features" if name == "merger" else f"{name}.features", True)
    output_hook(text.embed_tokens, "embed_tokens", True)
    for index, layer in enumerate(text.layers):
        output_hook(layer, f"layers.{index}", True)
    handles.append(text.layers[0].register_forward_pre_hook(
        lambda module, args: save("visual_embeddings", args[0], True)))
    handles.append(text.norm.register_forward_pre_hook(
        lambda module, args: save("pre_norm", args[0], True)))

    def rotary_hook(module, args, output):
        half = text.config.head_dim // 2
        save("rotary.cos", output[0][0, :, :half].unsqueeze(1))
        save("rotary.sin", output[1][0, :, :half].unsqueeze(1))

    handles.append(text.rotary_emb.register_forward_hook(rotary_hook))
    original_deepstack = text._deepstack_process

    def deepstack_hook(hidden, mask, features):
        nonlocal deepstack_index
        output = original_deepstack(hidden, mask, features)
        save(f"layers.{deepstack_index}.deepstack", output, True)
        deepstack_index += 1
        return output

    def attention_context():
        if device.startswith("cuda"):
            from torch.nn.attention import SDPBackend, sdpa_kernel
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)
        return nullcontext()

    with torch.inference_mode(), patch.object(text, "_deepstack_process", deepstack_hook):
        tensors["final_norm_weight"] = text.norm.weight.detach().cpu().contiguous()
        tensors["lm_head_weight"] = model.lm_head.weight.detach().cpu().contiguous()
        for index, (size, prompt) in enumerate([((64, 96), ""), ((96, 64), "Make it blue.")]):
            height, width = size
            values = ((np.arange(height * width * 3).reshape(height, width, 3) * 31 + index * 19) % 256).astype(np.uint8)
            image = PILImage.fromarray(values, mode="RGB")
            name = f"image{index}"
            trace.clear()
            deepstack_index = 0
            with attention_context():
                embeds, mask, image_mask = pipeline._get_qwen_prompt_embeds(
                    prompt, image=[image], device=torch.device(device))
            assert deepstack_index == 3 and bool(mask.all())
            before_norm = trace["pre_norm"].clone()
            assert torch.equal(embeds[0].cpu(), before_norm[pipeline._drop_idx:])
            inputs = processor(text=[pipeline.prompt_template_ti2i.format(prompt or " ")],
                images=[image], padding=True, padding_side="left", return_tensors="pt").to(device)
            positions, _ = model.model.get_rope_index(inputs.input_ids, inputs.mm_token_type_ids,
                image_grid_thw=inputs.image_grid_thw, attention_mask=inputs.attention_mask)
            ids = inputs.input_ids[0].tolist()
            rows = [i for i, token in enumerate(ids) if token == pipeline._img_token_id]
            assert rows == list(range(rows[0], rows[-1] + 1))
            assert image_mask[0].tolist() == [token == pipeline._img_token_id for token in ids[pipeline._drop_idx:]]
            for key, value in trace.items():
                tensors[f"{name}.{key}"] = value
            tensors[f"{name}.source"] = torch.from_numpy(values.copy())
            tensors[f"{name}.pixels"] = inputs.pixel_values.detach().cpu().contiguous()
            tensors[f"{name}.grid"] = inputs.image_grid_thw.detach().cpu().contiguous()
            tensors[f"{name}.conditioning"] = embeds[0].cpu().contiguous()
            tensors[f"{name}.positions"] = positions[:, 0].T.cpu().contiguous()
            # Restore the ordinary HF norm/LM-head endpoint for the CPU
            # perplexity gate, separate from Image 2.1's pre-norm contract.
            normalized = text.norm(before_norm.to(device))
            tensors[f"{name}.logits"] = model.lm_head(normalized).cpu().contiguous()
            cases.append(dict(name=name, size=size, prompt=prompt, tokens=ids,
                system_tokens=pipeline._drop_idx, image_rows=[rows[0], rows[-1] + 1],
                grid=inputs.image_grid_thw[0].tolist(), trace=[key for key in tensors
                    if key.startswith(name + ".") and key[len(name)+1:] not in
                    ("source", "pixels", "grid", "conditioning", "positions", "logits", "pre_norm")]))
            print(f"QWEN3_VL_VISUAL_REFERENCE {name} grid={cases[-1]['grid']} rows={len(rows)} device={device}", flush=True)
        # Unequal merged areas make slot/feature order observable independently
        # of image contents. Keep every original one-image case and tensor key.
        background = tensors["image0.source"].numpy().copy()
        person = ((np.arange(96 * 128 * 3).reshape(96, 128, 3) * 31 + 38) % 256).astype(np.uint8)
        sources = [background, person]
        prompt = "Place the person from image 2 into image 1."
        for name, order in (("ordered", [0, 1]), ("reversed", [1, 0])):
            images = [PILImage.fromarray(sources[index], mode="RGB") for index in order]
            trace.clear()
            deepstack_index = 0
            with attention_context():
                embeds, mask, image_mask = pipeline._get_qwen_prompt_embeds(
                    prompt, image=images, device=torch.device(device))
            assert deepstack_index == 3 and bool(mask.all())
            before_norm = trace["pre_norm"].clone()
            assert torch.equal(embeds[0].cpu(), before_norm[pipeline._drop_idx:])
            # Observe actual arguments produced by the unchanged pipeline. Do
            # not reconstruct its plural prompt template in the fixture driver.
            inputs = captured_inputs
            ids = inputs["input_ids"][0].tolist()
            grids = inputs["image_grid_thw"].tolist()
            ranges = []
            for index, token in enumerate(ids):
                if token == pipeline._img_token_id:
                    if ranges and ranges[-1][1] == index:
                        ranges[-1][1] += 1
                    else:
                        ranges.append([index, index + 1])
            assert len(ranges) == len(images) == len(grids)
            assert [end - start for start, end in ranges] == [
                int(np.prod(grid)) // visual.spatial_merge_size ** 2 for grid in grids]
            assert image_mask[0].tolist() == [token == pipeline._img_token_id for token in ids[pipeline._drop_idx:]]
            positions, _ = model.model.get_rope_index(inputs["input_ids"], inputs["mm_token_type_ids"],
                image_grid_thw=inputs["image_grid_thw"], attention_mask=inputs["attention_mask"])
            for key, value in trace.items():
                tensors[f"{name}.{key}"] = value
            for index, source in enumerate(order):
                tensors[f"{name}.source.{index}"] = torch.from_numpy(sources[source].copy())
            tensors[f"{name}.pixels"] = inputs["pixel_values"].detach().cpu().contiguous()
            tensors[f"{name}.grid"] = inputs["image_grid_thw"].detach().cpu().contiguous()
            tensors[f"{name}.conditioning"] = embeds[0].cpu().contiguous()
            tensors[f"{name}.positions"] = positions[:, 0].T.cpu().contiguous()
            trace_names = [f"{name}.{key}" for key in trace if key != "pre_norm"]
            normalized = text.norm(before_norm.to(device))
            tensors[f"{name}.logits"] = model.lm_head(normalized).cpu().contiguous()
            multi_cases.append(dict(name=name, sizes=[list(sources[index].shape[:2]) for index in order],
                prompt=prompt, tokens=ids, system_tokens=pipeline._drop_idx,
                image_ranges=ranges, grids=grids, trace=trace_names))
            print(f"QWEN3_VL_VISUAL_REFERENCE {name} grids={grids} ranges={ranges} device={device}", flush=True)
        trace.clear()
        with attention_context():
            embeds, mask, image_mask = pipeline._get_qwen_prompt_embeds("A red cube.", device=torch.device(device))
        text_ids = processor(text=[pipeline.prompt_template_t2i.format("A red cube.")], return_tensors="pt").input_ids[0].tolist()
        assert bool(mask.all()) and not bool(image_mask.any())
        tensors["text.pre_norm"] = trace["pre_norm"].clone()
        tensors["text.conditioning"] = embeds[0].cpu().contiguous()
    for handle in handles:
        handle.remove()
    backend = "cuda" if device.startswith("cuda") else "cpu"
    tensor_file = f"reference-bf16-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = dict(recipe=2, torch=torch.__version__, transformers=transformers.__version__,
        device=str(torch.device(device)), dtype="bfloat16", tensor_file=tensor_file,
        attention="HF SDPA / forced CUDA Flash" if backend == "cuda" else "HF CPU SDPA",
        model_revision=MODEL_REVISION, diffusers_revision=DIFFUSERS_REVISION,
        cases=cases, multi_cases=multi_cases, text_tokens=text_ids)
    (directory / f"reference-bf16-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--processor", type=Path)
    parser.add_argument("--pipeline", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.directory.mkdir(parents=True, exist_ok=True)
    prepare_assets(args.directory, args.processor, args.pipeline)
    if args.create:
        create_checkpoint(args.directory)
    reference(args.directory, args.device)


if __name__ == "__main__":
    main()
