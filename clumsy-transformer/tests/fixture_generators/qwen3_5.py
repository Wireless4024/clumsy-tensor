"""Qwen3.5 reference calculations used by tests/fixture.py.

This original reference driver calls Transformers, not a reimplementation of its
model math. Run offline with the version recorded in THIRD_PARTY_NOTICES.md.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from safetensors.torch import save_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5


def create_checkpoint(directory):
    torch.manual_seed(35)
    config = Qwen3_5TextConfig(
        vocab_size=32, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        max_position_embeddings=128, layer_types=["linear_attention", "full_attention"],
        tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=0,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0],
                         "mrope_interleaved": True})
    model = Qwen3_5ForCausalLM(config).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")):
                # Match the checkpoint's stored F32 parameters, including values
                # that visibly round when from_pretrained requests BF16.
                parameter.data = parameter.float() + 0.0013
            elif name.endswith("norm.weight"):
                parameter.add_(torch.linspace(-0.08, 0.08, parameter.numel()).reshape_as(parameter))
    directory.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(directory)
    save_file({name: value.contiguous() for name, value in model.state_dict().items()},
              str(directory / "model.safetensors"))


def write_reference(directory, device, output_dir=None, cpu_offload=False, prompt=None, continuation=None):
    config = json.loads((directory / "config.json").read_text())
    composite = "text_config" in config
    config = Qwen3_5TextConfig.from_dict(config.get("text_config", config))
    model, loading = Qwen3_5ForCausalLM.from_pretrained(directory, config=config, dtype=torch.bfloat16,
        key_mapping={r"^model\.language_model\.": "model."} if composite else None,
        attn_implementation="sdpa", local_files_only=True, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"incomplete checkpoint load: {loading}")
    model.eval()
    if cpu_offload:
        from accelerate import cpu_offload as offload
        offload(model, execution_device=torch.device(device))
    else:
        model.to(device)
    if prompt is None:
        sequence = [1] + [(i * 7 + 3) % 32 for i in range(70)]
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        sequence = tokenizer.encode(prompt + continuation, add_special_tokens=True)
        if sequence[:-1] != tokenizer.encode(prompt, add_special_tokens=True) or len(sequence) != 9:
            raise ValueError("trained 5+1+2 qualification needs eight prompt tokens plus one held-out token")
    tokens, held_out = sequence[:-1], sequence[-1]
    schedules = {"fresh": [len(tokens)], "cached": [5, 1, len(tokens)-6], "single": [1]}
    destination = output_dir or directory
    destination.mkdir(parents=True, exist_ok=True)
    tensors = {}
    trace = {}
    handles = []
    delta_layer = 0

    def save(name, tensor, into):
        if isinstance(tensor, torch.Tensor):
            if tensor.device != torch.device(device):
                raise RuntimeError(f"{name} executed on {tensor.device}, expected {device}")
            into[name] = tensor.detach().cpu().contiguous().clone()

    def hook(name):
        def capture(module, args, output):
            save(name + ".input", args[0], trace)
            save(name + ".output", output, trace)
        return capture

    def save_step(key, output):
        save(key + ".logits", output.logits, tensors)
        for index, layer in enumerate(output.past_key_values.layers):
            for kind in ("conv_states", "recurrent_states"):
                for state_index, state in getattr(layer, kind, {}).items():
                    save(f"{key}.layer{index}.{kind}.{state_index}", state, tensors)
            for kind in ("keys", "values"):
                save(f"{key}.layer{index}.{kind}", getattr(layer, kind, None), tensors)

    original_delta = modeling_qwen3_5.torch_chunk_gated_delta_rule

    def select_delta(module, args):
        nonlocal delta_layer
        delta_layer = module.layer_idx

    def capture_delta(query, key, value, **kwargs):
        prefix = "delta." if delta_layer == 0 else f"delta.{delta_layer}."
        for name, tensor in dict(query=query, key=key, value=value, **kwargs).items():
            save(prefix + name, tensor, trace)
        output, state = original_delta(query, key, value, **kwargs)
        save(prefix + "output", output, trace)
        save(prefix + "state", state, trace)
        return output, state

    with torch.inference_mode():
        for schedule, chunks in schedules.items():
            cache = None
            offset = 0
            for step, count in enumerate(chunks):
                key = f"{schedule}.{step}"
                if key == "fresh.0":
                    for name, module in model.named_modules():
                        if name and (isinstance(module, (torch.nn.Linear, torch.nn.Conv1d,
                                                         modeling_qwen3_5.Qwen3_5DecoderLayer))
                                     or name.endswith("norm")):
                            handles.append(module.register_forward_hook(hook(name)))
                        if isinstance(module, modeling_qwen3_5.Qwen3_5GatedDeltaNet):
                            handles.append(module.register_forward_pre_hook(select_delta))
                with patch.object(modeling_qwen3_5, "torch_chunk_gated_delta_rule",
                                  capture_delta if key == "fresh.0" else original_delta):
                    ids = torch.tensor([tokens[offset:offset + count]], device=device)
                    if prompt is not None and device.startswith("cuda") and offset and count > 1:
                        # An unpadded chunk sees the entire prefix and its own causal
                        # triangle. Let PyTorch Flash SDPA use that mask symbolically.
                        # Keep stock HF's materialized-mask run and cache independent.
                        from torch.nn.attention import SDPBackend, sdpa_kernel
                        from torch.nn.attention.bias import causal_lower_right
                        masks = {"full_attention": causal_lower_right(count, offset + count),
                                 "linear_attention": None}
                        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                            aligned = model(input_ids=ids, attention_mask=masks,
                                            past_key_values=deepcopy(cache), use_cache=True)
                        save_step(f"flash.{key}", aligned)
                        del aligned
                    output = model(input_ids=ids, past_key_values=cache, use_cache=True)
                for handle in handles:
                    handle.remove()
                handles.clear()
                save_step(key, output)
                cache = output.past_key_values
                offset += count
                print(f"QWEN3_5_REFERENCE_PASS {key} tokens={count} device={device} cpu_offload={cpu_offload}", flush=True)
    backend = "cuda" if device.startswith("cuda") else "cpu"
    save_file(tensors, str(destination / f"reference-bf16-{backend}.safetensors"))
    save_file(trace, str(destination / f"trace-bf16-{backend}.safetensors"))
    result = {"torch": torch.__version__, "transformers": transformers.__version__,
              "device": str(torch.device(device)), "dtype": "bfloat16", "attention": "HF SDPA",
              "weight_placement": "CPU offload" if cpu_offload else "resident",
              "delta": "torch_chunk_gated_delta_rule / torch_recurrent_gated_delta_rule",
              "tokens": tokens, "continuation": held_out, "schedules": schedules,
              "tensor_file": f"reference-bf16-{backend}.safetensors",
              "trace_file": f"trace-bf16-{backend}.safetensors"}
    if "flash.cached.2.logits" in tensors:
        result["cached_chunk_reference"] = "stock HF SDPA and lower-right Flash SDPA"
    (destination / f"reference-bf16-{backend}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"QWEN3_5_REFERENCE_WRITTEN {destination} {backend}: {len(tensors)} results, {len(trace)} trace tensors",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--create", action="store_true", help="create the seeded tiny checkpoint first")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="write references outside the source checkpoint")
    parser.add_argument("--cpu-offload", action="store_true", help="use installed Accelerate's CPU weight offload; arithmetic stays on --device")
    parser.add_argument("--prompt", help="tokenize this full-checkpoint prompt instead of using the tiny fixture schedule")
    parser.add_argument("--continuation", help="one known next token of text, scored but never forwarded")
    args = parser.parse_args()
    if (args.prompt is None) != (args.continuation is None):
        parser.error("--prompt and --continuation must be supplied together")
    if args.create and (args.output or args.prompt or args.cpu_offload):
        parser.error("--create is separate from full-checkpoint/offload qualification")
    if args.cpu_offload and not args.device.startswith("cuda"):
        parser.error("--cpu-offload qualification requires CUDA")
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    if args.create:
        create_checkpoint(args.directory)
    write_reference(args.directory, args.device, args.output, args.cpu_offload, args.prompt, args.continuation)


if __name__ == "__main__":
    main()
