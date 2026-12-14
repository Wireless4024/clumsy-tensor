"""Write equivalent decoder projection and embedding weights in HF and llama.cpp ab76459b0 archives."""
import json
from pathlib import Path
import sys

import gguf
import torch
from conversion.gemma import Gemma4Model
from conversion.qwen import Qwen3_5TextModel
from safetensors.torch import save_file


def generate(root, arch, model_type, architecture, prefix):
    directory = root / arch
    directory.mkdir(parents=True, exist_ok=True)
    save_file({
        f"{prefix}.embed_tokens.weight": torch.arange(15, dtype=torch.float32).reshape(5, 3) - 7,
        f"{prefix}.layers.1.mlp.gate_proj.weight": torch.arange(12, dtype=torch.float32).reshape(4, 3) - 3,
        f"{prefix}.layers.1.mlp.up_proj.weight": torch.arange(12, dtype=torch.float32).reshape(4, 3) + 0.5,
        f"{prefix}.layers.1.mlp.down_proj.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4) + 12,
        **{f"{prefix}.layers.1.self_attn.{role}_proj.weight": torch.arange(9, dtype=torch.float32).reshape(3, 3) + i * 10
           for i, role in enumerate(("q", "k", "v", "o"))},
    }, directory / "model.safetensors")
    # Gemma's converter removes padded vocabulary rows. All five rows are real here.
    (directory / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {str(i): i for i in range(5)}}, "added_tokens": [],
    }))
    output = directory / "model.gguf"
    converter = model_type(directory, gguf.LlamaFileType.ALL_F32, output, eager=True,
                           hparams={"architectures": [architecture], "num_hidden_layers": 2})
    writer = converter.gguf_writer
    for name, value in converter.get_tensors():
        for key, wire in converter.modify_tensors(value, name, 1 if ".layers.1." in name else None):
            writer.add_tensor(key, wire.contiguous().numpy())
    writer.write_header_to_file(output)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    generate(root, "qwen35", Qwen3_5TextModel, "Qwen3_5ForCausalLM", "model")
    generate(root, "gemma4", Gemma4Model, "Gemma4ForConditionalGeneration", "model.language_model")
