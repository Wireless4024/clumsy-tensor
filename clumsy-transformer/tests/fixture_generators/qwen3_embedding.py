"""Original reference driver calling unmodified Transformers Qwen3Model.

Writes an independent tiny checkpoint and a bounded trained BF16 CUDA reference.
The source model/tokenizer assets are acquired separately; no model source is copied.
"""
import argparse
import json
import re
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import AutoModel, AutoTokenizer, Qwen3Config, Qwen3Model


def capture(model, sequences, root, inputs):
    outputs = {}
    cases = []
    for index, sequence in enumerate(sequences):
        ids = torch.tensor([sequence], device="cuda", dtype=torch.long)
        with torch.inference_mode():
            hidden = model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
            vector = torch.nn.functional.normalize(hidden.float(), dim=0)
            reduced = torch.nn.functional.normalize(hidden[:32].float(), dim=0)
        outputs[f"case{index}.hidden"] = hidden.cpu().contiguous()
        outputs[f"case{index}.embedding"] = vector.cpu().contiguous()
        outputs[f"case{index}.reduced"] = reduced.cpu().contiguous()
        cases.append({"name": f"case{index}", "tokens": sequence, "input": inputs[index]})
    save_file(outputs, root / "reference.safetensors")
    (root / "reference.json").write_text(json.dumps({
        "torch": torch.__version__, "transformers": transformers.__version__,
        "backend": "cuda", "dtype": "bfloat16", "cases": cases,
    }, ensure_ascii=False, indent=2) + "\n")


def capture_stages(model, sequence, root):
    outputs = {}
    handles = []

    def save(name, value):
        outputs[name] = value.detach().squeeze(0).cpu().contiguous()

    for name, module in model.named_modules():
        if name in ("embed_tokens", "norm") or re.fullmatch(r"layers\.\d+", name) or name.endswith((
                ".input_layernorm", ".post_attention_layernorm", ".q_proj", ".k_proj", ".v_proj",
                ".q_norm", ".k_norm", ".o_proj", ".gate_proj", ".up_proj", ".down_proj")):
            handles.append(module.register_forward_hook(lambda module, args, output, name=name: save(name, output)))
        if name.endswith(".o_proj"):
            key = name.removesuffix("o_proj") + "attention"
            handles.append(module.register_forward_pre_hook(lambda module, args, key=key: save(
                key, args[0].reshape(1, len(sequence), model.config.num_attention_heads, model.config.head_dim))))
    handles.append(model.norm.register_forward_pre_hook(lambda module, args: save("pre_norm", args[0])))

    def rotary(module, args, output):
        for name, value in zip(("cos", "sin"), output):
            outputs["rotary." + name] = value[0, :, None, :model.config.head_dim // 2].detach().cpu().contiguous()
    handles.append(model.rotary_emb.register_forward_hook(rotary))
    with torch.inference_mode():
        model(input_ids=torch.tensor([sequence], device="cuda"), use_cache=False)
    for handle in handles:
        handle.remove()
    save_file(outputs, root / "stages.safetensors")
    print(json.dumps({"stages": str(root), "inv_freq_dtype": str(model.rotary_emb.inv_freq.dtype),
                      "inv_freq": model.rotary_emb.inv_freq.tolist()}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stages", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    tiny = args.output / "tiny"
    directory = tiny / "model"
    directory.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.source / "config.json").read_text())
    config.update(vocab_size=64, hidden_size=32, intermediate_size=96,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=16, max_position_embeddings=128, bos_token_id=63, eos_token_id=63)
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    model = Qwen3Model(Qwen3Config(**config)).to(device="cuda", dtype=torch.bfloat16).eval()
    save_file({key: value.detach().cpu().contiguous()
               for key, value in model.state_dict().items()}, directory / "model.safetensors")
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "alpha": 1, "beta": 2, "gamma": 3, "<|endoftext|>": 63}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(single="$A <|endoftext|>", special_tokens=[("<|endoftext|>", 63)])
    tokenizer.save(str(directory / "tokenizer.json"))
    inputs = ["alpha", "alpha beta gamma", "beta gamma alpha beta", "gamma"]
    capture(model, [tokenizer.encode(text, add_special_tokens=True).ids for text in inputs], tiny, inputs)
    del model
    torch.cuda.empty_cache()
    trained = args.output / "trained"
    trained.mkdir(exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    inputs = [
        "The Aurora research station uses access code cedar-731. Its emergency meeting point is the east greenhouse.",
        "The Meridian observatory uses access code violet-582. Its emergency meeting point is the north hangar.",
        "A banana bread recipe calls for ripe bananas, flour, eggs, and butter.",
        "Instruct: Given a question, retrieve relevant passages that answer the question\nQuery: What is the access code for the Aurora research station?",
        "Instruct: Given a question, retrieve relevant passages that answer the question\nQuery: จุดนัดพบฉุกเฉินของสถานีวิจัย Aurora อยู่ที่ไหน?",
    ]
    sequences = [tokenizer(text, add_special_tokens=True)["input_ids"] for text in inputs]
    assert all(sequence[-1] == 151643 for sequence in sequences), "expected checkpoint terminal token"
    model = AutoModel.from_pretrained(args.source, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    capture(model, sequences, trained, inputs)
    if args.stages:
        capture_stages(model, sequences[0], trained)
    print(json.dumps({"tiny": str(tiny), "trained": str(trained), "torch": torch.__version__, "transformers": transformers.__version__}), flush=True)


if __name__ == "__main__":
    main()
