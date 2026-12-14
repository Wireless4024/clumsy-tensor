"""Tiny Qwen3.5 logits with a LoRA adapter applied by PEFT, used by tests/fixture.py.

This original reference driver calls Transformers and PEFT, not a
reimplementation of their math. Run offline with the versions recorded in
THIRD_PARTY_NOTICES.md. PEFT creates and saves the adapter, over every decoder
projection of the checkpoint; only its factor values are chosen here, seeded in
place of the zero initialization that would leave the model unchanged. The saved
answers are the adapted model's logits for one token sequence, fresh and through
its cache, and the same checkpoint's logits without the adapter.
"""
import argparse
import json
from pathlib import Path

import peft
import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import save_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

# Every Linear of a Qwen3.5 decoder layer: gated-delta and full attention, and the MLP.
PROJECTIONS = ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
               "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# The consumers allow one percent of perplexity. A reference whose adapter moves
# the labels' perplexity by less than twice that could not show the adapter was applied.
MINIMUM_PERPLEXITY_CHANGE = 0.02


def load(directory, device):
    config = Qwen3_5TextConfig.from_dict(json.loads((directory / "config.json").read_text()))
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        directory, config=config, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"incomplete checkpoint load: {loading}")
    return model.eval().to(device)


def create_adapter(directory, destination):
    """Save an adapter the way PEFT writes one."""
    model = get_peft_model(load(directory, "cpu"), LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.05, target_modules=PROJECTIONS, task_type="CAUSAL_LM"))
    generator = torch.Generator().manual_seed(3522)
    with torch.no_grad():
        for name, parameter in sorted(model.named_parameters()):
            if "lora_" in name:
                parameter.copy_(torch.rand(parameter.shape, generator=generator) - 0.5)
    model.save_pretrained(destination)


def write_reference(directory, adapter, destination, device):
    sequence = [1] + [(i * 7 + 3) % 32 for i in range(70)]
    tokens, held_out = sequence[:-1], sequence[-1]
    # A prefill followed by single-token steps, as a decoder serves a request.
    schedules = {"fresh": [len(tokens)], "cached": [len(tokens) - 2, 1, 1]}
    tensors = {}

    def logits(output):
        if output.logits.device != torch.device(device):
            raise RuntimeError(f"logits executed on {output.logits.device}, expected {device}")
        return output.logits[0].detach().cpu().contiguous().clone()

    with torch.inference_mode():
        adapted = PeftModel.from_pretrained(load(directory, device), adapter, local_files_only=True).eval()
        modules = sum(hasattr(module, "lora_A") for module in adapted.modules())
        for schedule, chunks in schedules.items():
            cache, offset = None, 0
            for step, count in enumerate(chunks):
                ids = torch.tensor([tokens[offset:offset + count]], device=device)
                output = adapted(input_ids=ids, past_key_values=cache, use_cache=True)
                tensors[f"{schedule}.{step}.logits"] = logits(output)
                cache = output.past_key_values
                offset += count
                print(f"QWEN3_5_PEFT_REFERENCE_PASS {schedule}.{step} tokens={count} device={device}", flush=True)
        del adapted, output, cache
        # A second load: PEFT wraps the projections of the model it is given.
        plain = load(directory, device)
        tensors["plain.logits"] = logits(plain(input_ids=torch.tensor([tokens], device=device), use_cache=True))
    labels = torch.tensor(tokens[1:] + [held_out])
    perplexity = {name: torch.nn.functional.cross_entropy(tensors[key].float(), labels).exp().item()
                  for name, key in (("adapted", "fresh.0.logits"), ("plain", "plain.logits"))}
    if abs(perplexity["plain"] / perplexity["adapted"] - 1) < MINIMUM_PERPLEXITY_CHANGE:
        raise RuntimeError(f"the adapter barely moves the labels' perplexity: {perplexity}")
    backend = "cuda" if device.startswith("cuda") else "cpu"
    save_file(tensors, str(destination / f"reference-bf16-{backend}.safetensors"))
    config = json.loads((adapter / "adapter_config.json").read_text())
    result = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
              "device": str(torch.device(device)), "dtype": "bfloat16", "attention": "HF SDPA",
              "rank": config["r"], "alpha": config["lora_alpha"], "modules": modules,
              "perplexity": perplexity, "tokens": tokens, "continuation": held_out, "schedules": schedules,
              "tensor_file": f"reference-bf16-{backend}.safetensors"}
    (destination / f"reference-bf16-{backend}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"QWEN3_5_PEFT_REFERENCE_WRITTEN {destination} {backend}: {len(tokens)} tokens, "
          f"{modules} adapted modules, perplexity {perplexity}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="tiny Qwen3.5 checkpoint directory")
    parser.add_argument("--output", type=Path, required=True,
                        help="directory for the references and the adapter, which is created when absent")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    adapter = args.output / "adapter"
    if not (adapter / "adapter_model.safetensors").is_file():
        create_adapter(args.directory, adapter)
    write_reference(args.directory, adapter, args.output, args.device)


if __name__ == "__main__":
    main()
