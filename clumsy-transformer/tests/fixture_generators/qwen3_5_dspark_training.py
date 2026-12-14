"""PyTorch's loss and gradients for the tiny DSpark draft model, used by tests/fixture.py.

Transformers does not implement the draft model. This original reference driver
runs every query block through the actual Transformers Qwen3 decoder stack over
an attention cache it fills with the context keys and values, composed as vLLM
does; THIRD_PARTY_NOTICES.md records that source. Run offline with the versions
recorded there.

The inputs are seeded values in place of a target model's layer outputs and
embeddings, so a consumer checks the draft model without running a target. A
block at anchor `p` reads the context of the positions before `p`, takes the
embedding of token `p` and mask embeddings as its queries, and scores the
choices after `p`, `p + 1` and so on; the Markov head adds the bias of the
sequence's own token before each score. The loss is the mean cross-entropy
over the rows whose choice the draft vocabulary holds. The anchors put blocks
inside, across and past the sliding window.

The F32 answers are the reference. The BF16 answers show how far that dtype's
rounding alone moves the same arithmetic.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import DynamicCache, Qwen3Config, Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, apply_rotary_pos_emb

SEED = 9241
TOKENS = 24
ANCHORS = [1, 3, 9, 14, 20]
HEADS = ("fc.weight", "hidden_norm.weight", "lm_head.weight", "markov_head.markov_w1.weight",
         "markov_head.markov_w2.weight")


class Draft(torch.nn.Module):
    def __init__(self, config, weights):
        super().__init__()
        # The draft's sliding layers take their window from `sliding_window` alone.
        layers = Qwen3Config(**config["transformer_layer_config"], use_sliding_window=True,
                             attn_implementation="eager")
        self.block, self.head_dim = config["block_size"], layers.head_dim
        self.stack = Qwen3Model(layers)
        # Queries arrive as embeddings of the target; the stack's own table is unused.
        del self.stack.embed_tokens
        self.hidden_norm = Qwen3RMSNorm(layers.hidden_size, eps=layers.rms_norm_eps)
        self.heads = torch.nn.ParameterDict({name.replace(".", "/"): torch.nn.Parameter(weights[name].float())
                                             for name in HEADS if name != "hidden_norm.weight"})
        stack = {name: value.float() for name, value in weights.items()
                 if name.startswith("layers.") or name == "norm.weight"}
        assert set(stack) == set(self.stack.state_dict()), set(stack) ^ set(self.stack.state_dict())
        self.stack.load_state_dict(stack)
        self.hidden_norm.load_state_dict({"weight": weights["hidden_norm.weight"].float()})

    def named_weights(self):
        """Every trained tensor under its checkpoint name."""
        named = {name.replace("/", "."): value for name, value in self.heads.items()}
        named["hidden_norm.weight"] = self.hidden_norm.weight
        return named | dict(self.stack.named_parameters())

    def scores(self, taps, embeddings, mask, tokens, anchor):
        context = self.hidden_norm(F.linear(torch.cat(taps, -1), self.heads["fc/weight"]))[:anchor]
        cos, sin = self.stack.rotary_emb(context, torch.arange(anchor, device=context.device)[None])
        cache = DynamicCache(config=self.stack.config)
        for index, layer in enumerate(self.stack.layers):
            attention = layer.self_attn
            keys = attention.k_norm(attention.k_proj(context).view(1, anchor, -1, self.head_dim)).transpose(1, 2)
            values = attention.v_proj(context).view(1, anchor, -1, self.head_dim).transpose(1, 2)
            cache.update(apply_rotary_pos_emb(keys, keys, cos, sin)[1], values, index)
        queries = torch.cat([embeddings[anchor:anchor + 1], mask.expand(self.block - 1, -1)])
        hidden = self.stack(inputs_embeds=queries[None], past_key_values=cache, use_cache=True).last_hidden_state[0]
        previous = self.heads["markov_head/markov_w1/weight"][tokens[anchor:anchor + self.block]]
        bias = F.linear(previous, self.heads["markov_head/markov_w2/weight"])
        return F.linear(hidden, self.heads["lm_head/weight"]).float() + bias.float()


def answers(config, weights, inputs, tokens, labels, dtype, device):
    draft = Draft(config, weights).to(device=device, dtype=dtype)
    values = {name: value.to(device=device, dtype=dtype) for name, value in inputs.items()}
    taps = [values["tap.0"], values["tap.1"]]
    tokens = tokens.to(device)
    scores = torch.cat([draft.scores(taps, values["embeddings"], values["mask"], tokens, anchor) for anchor in ANCHORS])
    loss = F.cross_entropy(scores, labels.to(device), ignore_index=-100)
    loss.backward()
    gradients = {name: value.grad.float().cpu() for name, value in draft.named_weights().items()}
    return loss.item(), gradients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="tiny DSpark draft model directory")
    parser.add_argument("--output", type=Path, required=True, help="directory for the reference")
    parser.add_argument("--device", default="cpu", help="device of the BF16 answers")
    args = parser.parse_args()
    config = json.loads((args.directory / "config.json").read_text())
    stored = load_file(str(args.directory / "model.safetensors"))
    weights = {name: value for name, value in stored.items() if name not in ("d2t", "t2d")}
    layers = config["transformer_layer_config"]
    width, vocab, draft_vocab = layers["hidden_size"], layers["vocab_size"], config["draft_vocab_size"]
    assert len(config["aux_hidden_state_layer_ids"]) == 2 and ANCHORS[-1] + config["block_size"] == TOKENS

    torch.manual_seed(SEED)
    inputs = {name: torch.randn(rows, width).to(torch.bfloat16)
              for name, rows in (("tap.0", TOKENS), ("tap.1", TOKENS), ("embeddings", TOKENS), ("mask", 1))}
    tokens = torch.randint(vocab, (TOKENS,))
    targets = torch.arange(draft_vocab) + stored["d2t"]
    # Most choices are tokens the draft vocabulary holds; the rest are rows the loss skips.
    held = targets[torch.randint(draft_vocab, (TOKENS,))]
    choices = torch.where(torch.rand(TOKENS) < 0.8, held, torch.randint(vocab, (TOKENS,)))
    draft_ids = torch.full((vocab,), -100).index_put((targets,), torch.arange(draft_vocab))
    labels = torch.cat([draft_ids[choices[anchor:anchor + config["block_size"]]] for anchor in ANCHORS])
    rows = int((labels != -100).sum())
    assert 0 < rows < len(labels)

    loss, gradients = answers(config, weights, inputs, tokens, labels, torch.float32, "cpu")
    rounded_loss, rounded = answers(config, weights, inputs, tokens, labels, torch.bfloat16, args.device)
    assert set(gradients) == set(weights)
    tensors = dict(inputs) | {"tokens": tokens, "choices": choices, "anchors": torch.tensor(ANCHORS),
                              "loss": torch.tensor([loss]), "bf16.loss": torch.tensor([rounded_loss])}
    tensors |= {f"gradient.{name}": value for name, value in gradients.items()}
    tensors |= {f"bf16.gradient.{name}": value for name, value in rounded.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output / "reference.safetensors"))
    print(f"QWEN3_5_DSPARK_TRAINING_REFERENCE_WRITTEN {args.output}: loss={loss:.6f} bf16_loss={rounded_loss:.6f} "
          f"bf16_device={args.device} rows={rows}/{len(labels)}", flush=True)


if __name__ == "__main__":
    main()
