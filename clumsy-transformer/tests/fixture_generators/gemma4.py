"""Gemma 4 reference calculations used by tests/fixture.py.

Original reference driver; no model math is reimplemented here. The fixture
compresses E2B's layer schedule while retaining PLE, local/global head geometry,
shared-tail KV, double-width suffix MLPs and final-logit softcapping.
"""
import argparse
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import Gemma4ForCausalLM, Gemma4TextConfig


def create_checkpoint(directory, hidden_size=24):
    torch.manual_seed(42)
    config = Gemma4TextConfig(
        vocab_size=32, vocab_size_per_layer_input=32, hidden_size=hidden_size,
        intermediate_size=48, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, global_head_dim=16,
        hidden_size_per_layer_input=8, num_kv_shared_layers=2,
        use_double_wide_mlp=True, attention_k_eq_v=False, sliding_window=4,
        max_position_embeddings=32, final_logit_softcapping=30.0,
        layer_types=["sliding_attention", "full_attention"] * 2,
        use_bidirectional_attention=None, bos_token_id=2, eos_token_id=1, pad_token_id=0)
    model = Gemma4ForCausalLM(config).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.add_(torch.linspace(-0.1, 0.1, parameter.numel()).reshape_as(parameter))
        for layer in model.model.layers:
            layer.layer_scalar.fill_(0.875)
    directory.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(directory)
    save_file({name: value.contiguous() for name, value in model.state_dict().items()
               if name != "lm_head.weight"}, str(directory / "model.safetensors"))


def load_model(directory, device):
    config = json.loads((directory / "config.json").read_text())
    composite = "text_config" in config
    config = Gemma4TextConfig.from_dict(config.get("text_config", config))
    model, loading = Gemma4ForCausalLM.from_pretrained(directory, config=config, dtype=torch.bfloat16,
        key_mapping={r"^model\.language_model\.": "model."} if composite else None,
        attn_implementation="sdpa", local_files_only=True, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"incomplete checkpoint load: {loading}")
    return model.to(device).eval()


def write_training_reference(directory, device):
    model = load_model(directory, device)
    tokens = torch.tensor([[1, 7, 13, 4, 9, 2]], device=device)
    labels = torch.tensor([[-100, -100, -100, 4, 9, 2]], device=device)
    logits = model(input_ids=tokens, use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(logits[0, :-1].float(), labels[0, 1:])
    loss.backward()
    tensors = {"loss": loss.detach().cpu(), "logits": logits[0].detach().cpu().contiguous()}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            raise RuntimeError(f"missing gradient: {name}")
        tensors["grad." + name] = parameter.grad.detach().cpu().contiguous()
    save_file(tensors, str(directory / f"training-{device}.safetensors"),
              metadata={"torch": torch.__version__, "transformers": transformers.__version__, "device": device})


def write_reference(directory, device, output=None):
    model = load_model(directory, device)
    if output is None:
        output = directory
        tokens = [2, 7, 13, 4, 9, 21, 3, 8, 19, 12, 1]
        schedules = {"fresh": [11], "cached": [6, 1, 4], "single": [1]}
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        tokens = tokenizer.encode("The capital of France is", add_special_tokens=True)
        assert len(tokens) >= 4
        schedules = {"fresh": [len(tokens)], "cached": [2, 1, len(tokens)-3], "single": [1]}
    output.mkdir(parents=True, exist_ok=True)
    tensors = {}
    trace = {}

    def save(name, value, into):
        if isinstance(value, torch.Tensor):
            into[name] = value.detach().cpu().contiguous().clone()

    def hook(name):
        def capture(module, args, output):
            if args:
                save(name + ".input", args[0], trace)
            save(name + ".output", output, trace)
        return capture

    with torch.inference_mode():
        for schedule, chunks in schedules.items():
            cache = None
            offset = 0
            for step, count in enumerate(chunks):
                key = f"{schedule}.{step}"
                handles = []
                if key == "fresh.0":
                    for name, module in model.named_modules():
                        if name and not name.endswith(("rotary_emb", "self_attn")):
                            handles.append(module.register_forward_hook(hook(name)))
                result = model(input_ids=torch.tensor([tokens[offset:offset + count]], device=device),
                               past_key_values=cache, use_cache=True)
                for handle in handles:
                    handle.remove()
                save(key + ".logits", result.logits, tensors)
                cache = result.past_key_values
                for index, layer in enumerate(cache.layers):
                    for kind in ("keys", "values"):
                        save(f"{key}.layer{index}.{kind}", getattr(layer, kind, None), tensors)
                offset += count
    backend = "cuda" if device.startswith("cuda") else "cpu"
    save_file(tensors, str(output / f"reference-bf16-{backend}.safetensors"))
    save_file(trace, str(output / f"trace-bf16-{backend}.safetensors"))
    result = {"torch": torch.__version__, "transformers": transformers.__version__,
              "device": str(model.device), "dtype": "bfloat16", "attention": "HF SDPA",
              "tokens": tokens, "schedules": schedules,
              "tensor_file": f"reference-bf16-{backend}.safetensors",
              "trace_file": f"trace-bf16-{backend}.safetensors"}
    (output / f"reference-bf16-{backend}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"GEMMA4_REFERENCE_WRITTEN {output} {backend}: {len(tensors)} results, {len(trace)} trace tensors",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--training", action="store_true", help="write tiny-fixture loss and named gradients")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="qualify a full checkpoint, writing reference data here")
    args = parser.parse_args()
    if args.output and (args.create or args.training):
        parser.error("--output is only for full-checkpoint forward qualification")
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    if args.create:
        create_checkpoint(args.directory)
    if args.training:
        write_training_reference(args.directory, args.device)
    else:
        write_reference(args.directory, args.device, args.output)


if __name__ == "__main__":
    main()
