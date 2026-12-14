"""Tiny seeded DSpark draft model for the tiny Qwen3.5 checkpoint, used by tests/fixture.py.

The draft model has the layout the `speculators` library writes: a `config.json`
and unprefixed BF16 tensors. Its weights are random, so it proposes tokens the
tiny model rarely keeps; consumers check that drafting with it leaves the
model's own tokens unchanged. Its sliding window is shorter than the test
prompts, and its draft vocabulary is a strict subset of the target's.
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

SEED = 3517
LAYERS = 2
HEADS, KV_HEADS, HEAD_DIM = 4, 2, 8
INTERMEDIATE = 48
RANK = 4
BLOCK = 4
WINDOW = 6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="tiny Qwen3.5 checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="directory for the draft model")
    args = parser.parse_args()
    target = json.loads((args.directory / "config.json").read_text())
    width, vocab, layers = target["hidden_size"], target["vocab_size"], target["num_hidden_layers"]
    draft_vocab = vocab // 2
    taps = list(range(1, layers + 1))
    torch.manual_seed(SEED)

    def matrix(rows, columns):
        return (torch.randn(rows, columns) / columns ** 0.5).to(torch.bfloat16)

    def norm(size):
        return (1 + 0.1 * torch.randn(size)).to(torch.bfloat16)

    tensors = {"fc.weight": matrix(width, len(taps) * width), "hidden_norm.weight": norm(width),
               "norm.weight": norm(width), "lm_head.weight": matrix(draft_vocab, width),
               "markov_head.markov_w1.weight": matrix(vocab, RANK),
               "markov_head.markov_w2.weight": matrix(draft_vocab, RANK)}
    for layer in range(LAYERS):
        scope = f"layers.{layer}"
        tensors |= {f"{scope}.input_layernorm.weight": norm(width),
                    f"{scope}.post_attention_layernorm.weight": norm(width),
                    f"{scope}.self_attn.q_proj.weight": matrix(HEADS * HEAD_DIM, width),
                    f"{scope}.self_attn.k_proj.weight": matrix(KV_HEADS * HEAD_DIM, width),
                    f"{scope}.self_attn.v_proj.weight": matrix(KV_HEADS * HEAD_DIM, width),
                    f"{scope}.self_attn.o_proj.weight": matrix(width, HEADS * HEAD_DIM),
                    f"{scope}.self_attn.q_norm.weight": norm(HEAD_DIM),
                    f"{scope}.self_attn.k_norm.weight": norm(HEAD_DIM),
                    f"{scope}.mlp.gate_proj.weight": matrix(INTERMEDIATE, width),
                    f"{scope}.mlp.up_proj.weight": matrix(INTERMEDIATE, width),
                    f"{scope}.mlp.down_proj.weight": matrix(width, INTERMEDIATE)}
    # Draft ID i is target ID 2 * i + 1: every odd token, as an offset from the draft ID.
    targets = 2 * torch.arange(draft_vocab) + 1
    tensors["d2t"] = targets - torch.arange(draft_vocab)
    tensors["t2d"] = torch.zeros(vocab, dtype=torch.bool).index_fill(0, targets, True)
    config = {"speculators_model_type": "dspark", "aux_hidden_state_layer_ids": taps, "block_size": BLOCK,
              "draft_vocab_size": draft_vocab, "mask_token_id": vocab - 1, "markov_rank": RANK,
              "markov_head_type": "vanilla", "sample_from_anchor": True, "target_hidden_size": None,
              "transformer_layer_config": {
                  "model_type": "qwen3", "vocab_size": vocab, "hidden_size": width, "intermediate_size": INTERMEDIATE,
                  "num_hidden_layers": LAYERS, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
                  "head_dim": HEAD_DIM, "max_position_embeddings": target["max_position_embeddings"],
                  "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
                  "attention_bias": False, "hidden_act": "silu", "layer_types": ["sliding_attention"] * LAYERS,
                  "sliding_window": WINDOW}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, str(args.output / "model.safetensors"))
    print(f"QWEN3_5_DSPARK_FIXTURE_WRITTEN {args.output}: {len(tensors)} tensors", flush=True)


if __name__ == "__main__":
    main()
