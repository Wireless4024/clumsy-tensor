"""Same-weight scaled and unscaled HF logits for full and cached text YaRN checks."""
import argparse
import json
import math
from pathlib import Path
import shutil

import torch
from safetensors.torch import save_file
from transformers import Gemma4TextConfig, Gemma4ForCausalLM
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig, SmolLM3Config, SmolLM3ForCausalLM, __version__

SCALING = {"rope_type": "yarn", "factor": 8.0, "original_max_position_embeddings": 16}
# Least distance of the unscaled logits from the scaled ones, relative to their
# norm. Nearer than this, a consumer that ignored the scaling could pass for one
# that applied it.
MINIMUM_DISTANCE = 0.02


def load(directory, device, raw=None):
    if raw is None:
        raw = json.loads((directory / "config.json").read_text())
    config_type, model_type = {
        "qwen3_5_text": (Qwen3_5TextConfig, Qwen3_5ForCausalLM),
        "smollm3": (SmolLM3Config, SmolLM3ForCausalLM),
        "gemma4_text": (Gemma4TextConfig, Gemma4ForCausalLM),
    }[raw["model_type"]]
    config = config_type.from_dict(raw)
    model, loading = model_type.from_pretrained(
        directory, config=config, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"incomplete checkpoint load: {loading}")
    return model.eval().to(device)


def perplexity(logits, labels):
    return math.exp(torch.nn.functional.cross_entropy(logits.float(), torch.tensor(labels)).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="tiny text checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="directory for the YaRN checkpoint and reference")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gemma-kind", choices=("sliding_attention", "full_attention"))
    args = parser.parse_args()
    backend = torch.device(args.device).type
    config = json.loads((args.directory / "config.json").read_text())
    plain_config = None
    if config["model_type"] == "smollm3":
        # The small seeded weights produce nearly uniform attention. An explicit
        # coefficient scale makes incorrect rotations visible in the final logits.
        config["rope_parameters"] = dict(SCALING, rope_theta=config.pop("rope_theta"), attention_factor=8.0)
    elif config["model_type"] == "gemma4_text":
        if not args.gemma_kind:
            parser.error("select a Gemma attention kind")
        # Match the selected head width in the control. Only the rotary rule,
        # not the size of the rotating head or the other kind, may differ.
        plain_config = json.loads((args.directory / "config.json").read_text())
        theta = config["rope_parameters"][args.gemma_kind]["rope_theta"]
        plain_config["rope_parameters"][args.gemma_kind] = dict(rope_type="default", rope_theta=theta)
        config["rope_parameters"][args.gemma_kind] = dict(SCALING, rope_theta=theta, attention_factor=2.0)
    else:
        config["rope_parameters"] |= SCALING
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copyfile(args.directory / "model.safetensors", args.output / "model.safetensors")

    sequence = [1] + [(i * 7 + 3) % 32 for i in range(min(70, config["max_position_embeddings"]))]
    tokens, held_out = sequence[:-1], sequence[-1]
    schedules = {"fresh": [len(tokens)], "cached": [len(tokens) - 2, 1, 1]}
    ids = torch.tensor([tokens], device=args.device)
    tensors = {}

    def logits(output):
        if output.logits.device != torch.device(args.device):
            raise RuntimeError(f"logits executed on {output.logits.device}, expected {args.device}")
        return output.logits[0].detach().cpu().contiguous().clone()

    with torch.no_grad():
        tensors["plain.logits"] = logits(load(args.directory, args.device, plain_config)(input_ids=ids))
        model = load(args.output, args.device)
        field = f"{args.gemma_kind}_attention_scaling" if args.gemma_kind else "attention_scaling"
        scaling = getattr(model.model.rotary_emb, field)
        for schedule, chunks in schedules.items():
            past, offset = None, 0
            for step, count in enumerate(chunks):
                output = model(input_ids=ids[:, offset:offset + count], past_key_values=past, use_cache=True)
                past, offset = output.past_key_values, offset + count
                tensors[f"{schedule}.{step}.logits"] = logits(output)
    labels = tokens[1:] + [held_out]
    scaled, plain = perplexity(tensors["fresh.0.logits"], labels), perplexity(tensors["plain.logits"], labels)
    reference = tensors["fresh.0.logits"].float()
    distance = ((tensors["plain.logits"].float() - reference).norm() / reference.norm()).item()
    if distance < MINIMUM_DISTANCE:
        raise RuntimeError(f"YaRN moved the logits by only {distance} of their norm")
    save_file(tensors, str(args.output / f"reference-bf16-{backend}.safetensors"))
    record = {"device": str(torch.device(args.device)), "dtype": "bfloat16", "attention": "HF SDPA",
              "torch": torch.__version__, "transformers": __version__, "rope_parameters": config["rope_parameters"], "attention_factor": scaling,
              "perplexity": scaled, "unscaled_perplexity": plain, "unscaled_distance": distance, "tokens": tokens, "continuation": held_out,
              "schedules": schedules, "tensor_file": f"reference-bf16-{backend}.safetensors"}
    (args.output / f"reference-bf16-{backend}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"YARN_REFERENCE_WRITTEN {args.output} {backend}: perplexity={scaled:.4f} unscaled={plain:.4f} "
          f"unscaled_distance={distance:.4f} attention_factor={scaling:.6f}", flush=True)


if __name__ == "__main__":
    main()
