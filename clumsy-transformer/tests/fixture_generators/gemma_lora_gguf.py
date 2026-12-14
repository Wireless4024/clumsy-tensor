"""Write a token-ID Gemma LoRA fixture from the generated tiny Gemma 4 checkpoint.

Use the same pinned llama.cpp root and gguf-py on PYTHONPATH as qwen_gguf.py.
The selected projection uses real Q8_0 blocks; all other matrices retain BF16.
"""
import argparse
import json
from pathlib import Path

import gguf
from conversion.gemma import Gemma4Model


def write(source, output, projection='blk.0.attn_output.weight', scoped_tokens=False):
    config = json.loads((source / 'config.json').read_text())
    config['architectures'] = ['Gemma4ForCausalLM']
    config['global_head_dim'] = config['per_layer_config']['1']['head_dim']
    model = Gemma4Model(source, gguf.LlamaFileType.MOSTLY_BF16, output,
                        hparams=config, eager=True)
    model.set_gguf_parameters()
    writer = model.gguf_writer
    writer.add_token_list([f't{i}' for i in range(config['vocab_size'])])
    writer.add_eos_token_id(config['eos_token_id'])
    for name, tensor in model.generate_extra_tensors():
        writer.add_tensor(name, tensor.numpy())
    for name, tensor in model.get_tensors():
        block = int(name.split('.')[2]) if name.startswith('model.layers.') else None
        # Token-ID fixture has no tokenizer or padded out-of-vocabulary rows to trim.
        if name == 'model.embed_tokens.weight':
            assert tensor.shape[0] == config['vocab_size']
            if scoped_tokens:
                # Only the text tower has the full vocabulary.
                entries = [(name, tensor[:1].float()), ('model.language_model.embed_tokens.weight', tensor.float())]
            else:
                entries = [(model.map_tensor_name(name), tensor.float())]
        else:
            entries = model.modify_tensors(tensor.float(), name, block)
        for key, wire in entries:
            values = wire.contiguous().numpy()
            if wire.ndim == 2:
                kind = (gguf.GGMLQuantizationType.Q8_0 if key == projection
                        else gguf.GGMLQuantizationType.BF16)
                writer.add_tensor(key, gguf.quantize(values, kind), raw_dtype=kind)
            else:
                writer.add_tensor(key, values)
    writer.write_header_to_file(output)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--scoped-tokens', action='store_true', help='store exact token-table names at both Gemma decoder scopes')
    parser.add_argument('--ple', action='store_true', help='create a block-aligned tiny checkpoint in a new source directory and pack its PLE projection')
    args = parser.parse_args()
    if args.ple:
        from gemma4 import create_checkpoint
        args.source.mkdir(parents=True, exist_ok=False)
        create_checkpoint(args.source, hidden_size=32)
        write(args.source, args.output, 'per_layer_model_proj.weight', args.scoped_tokens)
    else:
        write(args.source, args.output, scoped_tokens=args.scoped_tokens)
