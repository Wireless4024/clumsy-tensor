"""The tiny YaRN Qwen3.5 checkpoint as a GGUF with llama.cpp's own header fields.

An original driver. The converter of llama.cpp ab76459b0, which has to be on
PYTHONPATH with its gguf-py, writes the model parameters, among them the scaling
of the checkpoint's `rope_parameters` as `qwen35.rope.scaling.*` fields, and
lays out each tensor. The driver adds a placeholder vocabulary and stores the
matrices as the BF16 values they are and the rest as F32, so a consumer of the
file owes the logits PyTorch gives for the checkpoint directory. Run after
`tests/fixture.py qwen3-5-yarn`, which writes that directory.
"""
import argparse
import json
from pathlib import Path

import gguf
from conversion.qwen import Qwen3_5TextModel
from safetensors.torch import load_file

BF16 = gguf.GGMLQuantizationType.BF16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="YaRN checkpoint directory")
    parser.add_argument("output", type=Path, help="GGUF file to write")
    args = parser.parse_args()
    config = json.loads((args.directory / "config.json").read_text())
    scaling = config["rope_parameters"]
    assert scaling["rope_type"] == "yarn", scaling
    # The converter reads the layer pattern as an interval, which the checkpoint spells out per layer.
    hparams = config | {"architectures": ["Qwen3_5ForCausalLM"],
                        "full_attention_interval": config["layer_types"].index("full_attention") + 1}
    converter = Qwen3_5TextModel(args.directory, gguf.LlamaFileType.MOSTLY_BF16, args.output, hparams=hparams,
                                 eager=True)
    converter.set_gguf_parameters()
    writer = converter.gguf_writer
    writer.add_token_list([f"t{i}" for i in range(config["vocab_size"])])
    writer.add_eos_token_id(config["eos_token_id"])
    for name, tensor in load_file(str(args.directory / "model.safetensors")).items():
        block = int(name.split(".")[2]) if name.startswith("model.layers.") else None
        for key, wire in converter.modify_tensors(tensor.float(), name, block):
            values = wire.contiguous().numpy()
            # As the converter's BF16 output type does: matrices keep BF16, the rest is F32.
            if wire.ndim == 2 and not name.endswith("conv1d.weight"):
                writer.add_tensor(key, gguf.quants.quantize(values, BF16), raw_dtype=BF16)
            else:
                writer.add_tensor(key, values)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file(args.output)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    fields = gguf.GGUFReader(args.output).fields
    written = {name.removeprefix("qwen35.rope.scaling."): field.contents()
               for name, field in fields.items() if name.startswith("qwen35.rope.scaling.")}
    assert written["type"] == "yarn" and written["factor"] == scaling["factor"], written
    assert written["original_context_length"] == scaling["original_max_position_embeddings"], written
    print(f"QWEN3_5_YARN_GGUF_WRITTEN {args.output}: {written}", flush=True)


if __name__ == "__main__":
    main()
