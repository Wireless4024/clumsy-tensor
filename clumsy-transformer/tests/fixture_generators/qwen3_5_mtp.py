"""Tiny Qwen3.5 checkpoint with a multi-token prediction head, and the head's drafts, used by tests/fixture.py.

Transformers does not implement the head. This original reference driver builds
it from the actual Transformers Qwen3.5 decoder layer and RMSNorm and composes
them as vLLM does; THIRD_PARTY_NOTICES.md records that source. Run offline with
the versions recorded there. The checkpoint is the tiny Qwen3.5 checkpoint with
seeded `mtp.*` weights beside its own.

Every input row of the head joins the embedding of a token with the model's
final hidden state at the position before it. The saved answers cover three
calls: the rows of a prompt, one row after every draft was rejected, and three
rows after two drafts were kept. Each call drafts three tokens, feeding the
head's own output back with the draft before. The sequence keeps drafts by
schedule, not by the model's agreement, which the head's arithmetic never
sees. The hidden states the head reads are saved too, so a consumer checks the
head without running the model.
"""
import argparse
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5

NORMS = ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm")
PROMPT = [1, 10, 17, 24, 31, 6]
DRAFTS = 3
SEED = 3516
# Drafts of a call that the sequence keeps before the next call.
KEPT = [0, 2]
# A draft is a logit maximum, which a consumer must reproduce from logits that
# pass its element tolerance: each may differ by this much absolutely and by
# this fraction of its value. The loosest consumer is the HIP check. A reference
# whose best two logits could meet inside that tolerance could name either token.
LOOSEST_TOLERANCE = 1e-2


def head_modules(config):
    """The head's modules under their checkpoint names, without the `mtp.` prefix."""
    width = config.hidden_size
    modules = {"fc": torch.nn.Linear(2 * width, width, bias=False),
               "layers.0": modeling_qwen3_5.Qwen3_5DecoderLayer(config, config.layer_types.index("full_attention"))}
    for name in NORMS:
        modules[name] = modeling_qwen3_5.Qwen3_5RMSNorm(width, eps=config.rms_norm_eps)
    return modules


def create_checkpoint(directory, destination):
    config = json.loads((directory / "config.json").read_text())
    config.update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
    torch.manual_seed(SEED)
    tensors = load_file(str(directory / "model.safetensors"))
    for scope, module in head_modules(Qwen3_5TextConfig.from_dict(config)).items():
        for name, parameter in module.state_dict().items():
            if parameter.dim() == 1:
                # Norm weights start at zero, where a norm that ignored its weight
                # or read another norm's would not show. Each gets its own values.
                parameter = parameter + torch.rand(parameter.numel()) * 0.16 - 0.08
            tensors[f"mtp.{scope}.{name}"] = parameter.to(torch.bfloat16).contiguous()
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, str(destination / "model.safetensors"))


def load(directory, device):
    config = Qwen3_5TextConfig.from_dict(json.loads((directory / "config.json").read_text()))
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        directory, config=config, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"incomplete checkpoint load: {loading}")
    # Transformers skips `mtp.*` by design, so the head's modules read the file themselves.
    stored = load_file(str(directory / "model.safetensors"))
    names = {name for name in stored if name.startswith("mtp.")}
    head = head_modules(model.config)
    for scope, module in head.items():
        prefix = f"mtp.{scope}."
        owned = {name for name in names if name.startswith(prefix)}
        module.load_state_dict({name[len(prefix):]: stored[name] for name in owned}, strict=True)
        module.to(device, torch.bfloat16).eval()
        names -= owned
    if names:
        raise RuntimeError(f"head tensors no module reads: {sorted(names)}")
    return model.eval().to(device), head, sum(len(module.state_dict()) for module in head.values())


def write_reference(directory, destination, device):
    model, head, stored = load(directory, device)
    text = model.model
    tensors = {}

    def run_layer(layer, rows):
        """One decoder layer over a whole sequence `[rows, width]`, as the text model calls it."""
        hidden = rows[None]
        positions = torch.arange(hidden.shape[1], device=device).view(1, 1, -1).expand(4, 1, -1)
        return layer(
            hidden,
            position_embeddings=text.rotary_emb(hidden, positions[1:]),
            attention_mask=modeling_qwen3_5.create_causal_mask(
                config=text.config, inputs_embeds=hidden, attention_mask=None, past_key_values=None,
                position_ids=positions[0]),
            position_ids=positions[0])[0]  # the only sequence of the batch

    def target(sequence):
        return text(input_ids=torch.tensor([sequence], device=device), use_cache=False, output_hidden_states=True)

    def row(token, hidden):
        embedding = text.embed_tokens(torch.tensor([token], device=device))[0]
        return head["fc"](torch.cat([head["pre_fc_norm_embedding"](embedding), head["pre_fc_norm_hidden"](hidden)], -1))

    def draft(rows, call, index):
        # The whole history again: a causal mask makes that equal to a cached row.
        state = head["norm"](run_layer(head["layers.0"], torch.stack(rows))[-1])
        logits = model.lm_head(state)
        tensors[f"call.{call}.mtp.{index}.norm.output"] = state[None]
        tensors[f"call.{call}.mtp.{index}.lm_head.output"] = logits[None]
        best = logits.float().topk(2)
        margin = float(best.values[0] - best.values[1])
        return state, int(best.indices[0]), margin - LOOSEST_TOLERANCE * (2 + float(best.values.abs().sum()))

    with torch.inference_mode():
        sequence = list(PROMPT)
        output = target(sequence)
        # The head's layer is called outside a model, so hold that call to the
        # model's own: its full-attention layer must reproduce its output there.
        index = text.config.layer_types.index("full_attention")
        alone = run_layer(text.layers[index], output.hidden_states[index][0])
        if index + 1 == text.config.num_hidden_layers:
            # The model reports its last layer's state after the final norm.
            alone = text.norm(alone)
        if not torch.equal(alone, output.hidden_states[index + 1][0]):
            raise RuntimeError("a decoder layer called alone differs from the same layer inside the model")
        hidden = output.last_hidden_state[0]
        chosen = int(model.lm_head(hidden[-1]).argmax())
        rows, start, calls = [], 0, []
        for call, kept in enumerate([*KEPT, None]):
            tokens = sequence[start + 1:] + [chosen]
            tensors[f"call.{call}.hidden"] = hidden[start:]
            rows += [row(token, state) for token, state in zip(tokens, hidden[start:], strict=True)]
            provisional, drafts, margins = [], [], []
            for index in range(DRAFTS):
                state, token, margin = draft(rows + provisional, call, index)
                provisional.append(row(token, state))
                drafts.append(token)
                margins.append(margin)
            if min(margins) <= 0:
                raise RuntimeError(f"call {call} drafts {drafts} within the loosest tolerance: {margins}; choose another seed")
            calls.append({"position": start, "tokens": tokens, "drafts": drafts, "margins": margins})
            print(f"QWEN3_5_MTP_REFERENCE_PASS call={call} position={start} rows={len(tokens)} drafts={drafts} "
                  f"margins={[round(margin, 4) for margin in margins]} device={device}", flush=True)
            if kept is None:
                break
            start = len(sequence)
            sequence += [chosen, *drafts[:kept]]
            hidden = target(sequence).last_hidden_state[0]
            chosen = int(model.lm_head(hidden[-1]).argmax())
    for name, tensor in tensors.items():
        if tensor.device != torch.device(device):
            raise RuntimeError(f"{name} executed on {tensor.device}, expected {device}")
    backend = "cuda" if device.startswith("cuda") else "cpu"
    save_file({name: tensor.detach().cpu().contiguous().clone() for name, tensor in tensors.items()},
              str(destination / f"reference-bf16-{backend}.safetensors"))
    result = {"torch": torch.__version__, "transformers": transformers.__version__,
              "device": str(torch.device(device)), "dtype": "bfloat16", "attention": "HF SDPA",
              "head_tensors": stored, "draft_count": DRAFTS, "calls": calls,
              "tensor_file": f"reference-bf16-{backend}.safetensors"}
    (destination / f"reference-bf16-{backend}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"QWEN3_5_MTP_REFERENCE_WRITTEN {destination} {backend}: {len(calls)} calls of {DRAFTS} drafts, "
          f"{stored} head tensors", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="tiny Qwen3.5 checkpoint directory")
    parser.add_argument("--output", type=Path, required=True,
                        help="directory for the checkpoint with the head, created when absent, and its references")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    if not (args.output / "model.safetensors").is_file():
        create_checkpoint(args.directory, args.output)
    write_reference(args.output, args.output, args.device)


if __name__ == "__main__":
    main()
