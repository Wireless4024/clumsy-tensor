"""Independent Qwen3-VL pre-norm and Image 2.1 prompt references.

Calls installed Transformers and selected methods from pinned Diffusers source.
All model weights are locally seeded. Only processor assets and reference source
are acquired; no pretrained checkpoint weights are downloaded.
"""
import argparse
import ast
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import urllib.request
from unittest.mock import patch

import torch
import transformers
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from transformers.models.qwen3_vl import modeling_qwen3_vl

MODEL_REVISION = "d26bb61231c349cf6b7896fa83353113880e1ba3"
DIFFUSERS_REVISION = "d9586a3dc62cce5091bdb7cff981d725f4a6dfe5"
PIPELINE_PATH = "src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py"
ASSETS = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
          "preprocessor_config.json", "video_preprocessor_config.json",
          "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"]


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        path.write_bytes(response.read())


def prepare_assets(directory, source=None, pipeline_source=None):
    processor = directory / "processor"
    processor.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        destination = processor / name
        if destination.exists():
            continue
        if source and (source / name).is_file():
            shutil.copyfile(source / name, destination)
        else:
            download(f"https://huggingface.co/Qwen/Qwen-Image-2.1/resolve/{MODEL_REVISION}/processor/{name}",
                     destination)
    license_path = processor / "QWEN-RESEARCH-LICENSE"
    if not license_path.exists():
        download(f"https://huggingface.co/Qwen/Qwen-Image-2.1/resolve/{MODEL_REVISION}/LICENSE", license_path)
    pipeline = directory / "reference-pipeline.py"
    if not pipeline.exists():
        if pipeline_source:
            shutil.copyfile(pipeline_source, pipeline)
        else:
            download(f"https://raw.githubusercontent.com/huggingface/diffusers/{DIFFUSERS_REVISION}/{PIPELINE_PATH}",
                     pipeline)
    license_path = directory / "DIFFUSERS-LICENSE"
    if not license_path.exists():
        download(f"https://raw.githubusercontent.com/huggingface/diffusers/{DIFFUSERS_REVISION}/LICENSE", license_path)


def create_checkpoint(directory):
    for backend in ("cpu", "cuda"):
        (directory / f"reference-bf16-{backend}.json").unlink(missing_ok=True)
    torch.manual_seed(321)
    config = Qwen3VLConfig(
        text_config=dict(vocab_size=151936, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1,
            head_dim=128, max_position_embeddings=256, rms_norm_eps=1e-6,
            hidden_act="silu", attention_bias=False, pad_token_id=151643,
            rope_parameters=dict(rope_type="default", rope_theta=5000000.,
                mrope_section=[24, 20, 20], mrope_interleaved=True)),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32,
            num_heads=2, out_hidden_size=64, num_position_embeddings=16,
            patch_size=2, temporal_patch_size=2, spatial_merge_size=2,
            deepstack_visual_indexes=[]),
        tie_word_embeddings=False,
    )
    model = Qwen3VLForConditionalGeneration(config).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for name, parameter in model.model.language_model.named_parameters():
            if name.endswith(("norm.weight", "layernorm.weight")):
                parameter.add_(torch.linspace(-0.15, 0.19, parameter.numel()).reshape_as(parameter))
        # Make final normalization visibly different from the required endpoint.
        model.model.language_model.norm.weight.mul_(1.7)
    model.save_pretrained(directory / "text_encoder", safe_serialization=True)
    (directory / "fixture.json").write_text(json.dumps({"recipe": 2}) + "\n")


class ReferenceBase:
    """Only pipeline registration; numerical and prompt methods remain upstream."""
    def register_modules(self, **modules):
        self.__dict__.update(modules)

    def register_to_config(self, **values):
        self.config = values


def pipeline_class(path):
    source = ast.parse(path.read_text())
    upstream = next(node for node in source.body if isinstance(node, ast.ClassDef)
                    and node.name == "QwenImage21Pipeline")
    methods = [node for node in upstream.body if isinstance(node, ast.FunctionDef)
               and node.name in ("__init__", "_extract_masked_hidden", "_get_qwen_prompt_embeds")]
    assert len(methods) == 3
    # Avoid importing unrelated VAE/DiT pipelines or installing Diffusers. Execute
    # the pinned methods unchanged; their text path uses the actual HF processor/model.
    cls = ast.ClassDef(name="ReferencePipeline", bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())],
                       keywords=[], body=methods, decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                              cls], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"torch": torch, "ReferenceBase": ReferenceBase,
                 "VaeImageProcessor": lambda **kwargs: None}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["ReferencePipeline"]


def reference(directory, device):
    model, loading = Qwen3VLForConditionalGeneration.from_pretrained(
        directory / "text_encoder", dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"incomplete fixture load: {loading}")
    model = model.to(device).eval()
    text = model.model.language_model
    processor = Qwen3VLProcessor.from_pretrained(directory / "processor", local_files_only=True)
    pipeline = pipeline_class(directory / "reference-pipeline.py")(
        scheduler=None, vae=None, text_encoder=model, processor=processor, transformer=None)
    pipeline._execution_device = torch.device(device)
    tensors = {}
    cases = []
    trace = {}
    handles = []

    def save(name, value):
        if isinstance(value, torch.Tensor):
            if value.device != torch.device(device):
                raise RuntimeError(f"{name} ran on {value.device}, expected {device}")
            if value.ndim > 1 and value.shape[0] == 1:
                value = value[0]
            trace[name] = value.detach().cpu().contiguous().clone()

    for name, module in text.named_modules():
        if name == "embed_tokens" or name.startswith("layers.") and (
                isinstance(module, (torch.nn.Linear, modeling_qwen3_vl.Qwen3VLTextRMSNorm,
                                    modeling_qwen3_vl.Qwen3VLTextDecoderLayer))):
            handles.append(module.register_forward_hook(lambda m, a, out, name=name: save(name, out)))
        if name.endswith("self_attn.o_proj"):
            def attention_input(module, args, name=name):
                save(name.removesuffix("o_proj") + "attention",
                     args[0].reshape(1, -1, text.config.num_attention_heads, text.config.head_dim))
            handles.append(module.register_forward_pre_hook(attention_input))
    handles.append(text.norm.register_forward_pre_hook(lambda m, args: save("pre_norm", args[0])))
    original_rotary = modeling_qwen3_vl.apply_rotary_pos_emb
    attention_index = 0

    def rotary(query, key, cos, sin, *args, **kwargs):
        nonlocal attention_index
        q, k = original_rotary(query, key, cos, sin, *args, **kwargs)
        save(f"layers.{attention_index}.self_attn.rotary_q", q.transpose(1, 2))
        save(f"layers.{attention_index}.self_attn.rotary_k", k.transpose(1, 2))
        half = text.config.head_dim // 2
        save("rotary.cos", cos[..., :half].unsqueeze(-2))
        save("rotary.sin", sin[..., :half].unsqueeze(-2))
        attention_index += 1
        return q, k

    def attention_context():
        if device.startswith("cuda"):
            from torch.nn.attention import SDPBackend, sdpa_kernel
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)
        return nullcontext()

    sequence = [1 + (i * 73 + 11) % 1000 for i in range(70)]
    with torch.inference_mode(), patch.object(modeling_qwen3_vl, "apply_rotary_pos_emb", rotary):
        for count in (1, 9, 70):
            name = f"tokens{count}"
            trace.clear()
            attention_index = 0
            with attention_context():
                output = text(input_ids=torch.tensor([sequence[:count]], device=device),
                              use_cache=False, output_hidden_states=True)
            pre = trace["pre_norm"]
            assert torch.equal(pre, trace[f"layers.{text.config.num_hidden_layers - 1}"])
            assert not torch.allclose(pre.float(), output.last_hidden_state[0].float().cpu())
            torch.testing.assert_close(text.norm(pre.to(device).unsqueeze(0))[0].cpu(), output.last_hidden_state[0].cpu(),
                                       rtol=0, atol=0)
            for key, value in trace.items():
                tensors[f"{name}.{key}"] = value
            tensors[f"{name}.normalized"] = output.last_hidden_state[0].cpu().contiguous()
            cases.append({"name": name, "tokens": sequence[:count], "trace": list(trace)})
            print(f"QWEN3_VL_REFERENCE {name} device={device} trace={len(trace)}", flush=True)
        prompt_cases = []
        for index, prompt in enumerate(["A red cube.", "", "  blue\n birds  ", "แมวสีส้ม 🐈"]):
            name = f"prompt{index}"
            trace.clear()
            attention_index = 0
            with attention_context():
                embeds, mask, image_mask = pipeline._get_qwen_prompt_embeds(prompt, device=torch.device(device))
            normalized = " " if not prompt else prompt
            ids = processor(text=[pipeline.prompt_template_t2i.format(normalized)], padding=True,
                            padding_side="left", return_tensors="pt").input_ids[0].tolist()
            assert torch.equal(embeds[0].cpu(), trace["pre_norm"][pipeline._drop_idx:])
            assert bool(mask.all()) and not bool(image_mask.any())
            tensors[f"{name}.conditioning"] = embeds[0].cpu().contiguous()
            tensors[f"{name}.pre_norm"] = trace["pre_norm"]
            prompt_cases.append({"name": name, "prompt": prompt, "tokens": ids,
                                 "system_tokens": pipeline._drop_idx,
                                 "conditioning_tokens": ids[pipeline._drop_idx:]})
            print(f"QWEN_IMAGE21_REFERENCE {name} tokens={len(ids)} drop={pipeline._drop_idx}", flush=True)
    for handle in handles:
        handle.remove()
    backend = "cuda" if device.startswith("cuda") else "cpu"
    tensor_file = f"reference-bf16-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = {"recipe": 2, "torch": torch.__version__, "transformers": transformers.__version__,
                "device": str(torch.device(device)), "dtype": "bfloat16",
                "attention": "HF SDPA / forced CUDA Flash" if backend == "cuda" else "HF CPU SDPA",
                "model_revision": MODEL_REVISION, "diffusers_revision": DIFFUSERS_REVISION,
                "tensor_file": tensor_file, "cases": cases, "prompts": prompt_cases}
    (directory / f"reference-bf16-{backend}.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"QWEN3_VL_REFERENCE_WRITTEN {directory} {backend}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--processor", type=Path, help="reuse already acquired official processor assets")
    parser.add_argument("--pipeline", type=Path, help="reuse the pinned Diffusers source file")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.directory.mkdir(parents=True, exist_ok=True)
    prepare_assets(args.directory, args.processor, args.pipeline)
    if args.create:
        create_checkpoint(args.directory)
    reference(args.directory, args.device)


if __name__ == "__main__":
    main()
