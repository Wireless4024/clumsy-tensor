"""Capture normalized HTTP-vector references for a plain Qwen3-Embedding Q/V LoRA.

Usage: python qwen3_embedding_adapter.py CASE_DIR  (local base/ and adapter/)
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer


@torch.inference_mode()
def capture(root):
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs = ["Instruct: Retrieve a Lean theorem\nQuery: addition is commutative", "Nat.add_comm"]
    tok = AutoTokenizer.from_pretrained(root / "base", local_files_only=True)
    model = AutoModel.from_pretrained(root / "base", local_files_only=True, dtype=torch.bfloat16,
                                     attn_implementation="sdpa").eval().to("cuda")
    ids = [tok(s, return_tensors="pt").input_ids.to("cuda") for s in inputs]

    def vectors():
        return [F.normalize(model(input_ids=i, use_cache=False).last_hidden_state[0, -1].float(), dim=0).tolist()
                for i in ids]

    result = dict(input=inputs, bare=vectors(), torch=torch.__version__, transformers=transformers.__version__)
    cfg = json.loads((root / "adapter/adapter_config.json").read_text())
    assert cfg["peft_type"] == "LORA" and not any(cfg.get(k) for k in ("use_dora", "use_rslora", "modules_to_save"))
    weights = load_file(root / "adapter/adapter_model.safetensors", device="cuda")
    scale = cfg["lora_alpha"] / cfg["r"]
    for name in list(weights):
        if not name.endswith(".lora_A.weight"):
            continue
        scope = name.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        assert scope.startswith("layers.") and scope.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
        a, b = weights.pop(name).float(), weights.pop(name.replace(".lora_A.", ".lora_B.")).float()
        def add_delta(module, args, output, a=a, b=b):
            return (output.float() + F.linear(F.linear(args[0].float(), a), b) * scale).to(output.dtype)
        model.get_submodule(scope).register_forward_hook(add_delta)
    assert not weights
    result["adapted"] = vectors()
    (root / "reference.json").write_text(json.dumps(result) + "\n")
    print(result["torch"], result["transformers"], [len(v) for v in result["adapted"]])
    if "--stages" in sys.argv:
        from qwen3_embedding import capture_stages
        path = root / "adapted-stages"
        path.mkdir(exist_ok=True)
        tokens = ids[1][0].tolist()
        capture_stages(model, tokens, path)
        (path / "reference.json").write_text(json.dumps({"cases": [
            {"name": "document", "input": inputs[1], "tokens": tokens}]}))


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
