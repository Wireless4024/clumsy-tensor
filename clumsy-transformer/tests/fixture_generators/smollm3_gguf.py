"""Convert seeded SmolLM3 HF weights for token-ID inference or selective QAT."""
import argparse
import json
from pathlib import Path

import gguf
from conversion.llama import SmolLM3Model


class PackedAttention(SmolLM3Model):
    model_arch = SmolLM3Model.model_arch

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if new_name in ('blk.0.attn_q.weight', 'blk.0.attn_k.weight'):
            return gguf.GGMLQuantizationType.Q8_0
        return super().tensor_force_quant(name, new_name, bid, n_dims)


def write(source, output, explicit_unscaled, converter):
    config = json.loads((source / 'config.json').read_text())
    config['architectures'] = ['SmolLM3ForCausalLM']
    # The converter reads architectures from config.json as well as hparams.
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp)
        (directory / 'config.json').write_text(json.dumps(config))
        (directory / 'model.safetensors').symlink_to((source / 'model.safetensors').resolve())
        model = converter(directory, gguf.LlamaFileType.MOSTLY_BF16, output,
                          hparams=config, eager=True)
        model.prepare_tensors()
    model.set_gguf_parameters()
    writer = model.gguf_writer
    if explicit_unscaled:
        writer.add_rope_scaling_type(gguf.RopeScalingType.NONE)
    writer.add_token_list([f't{i}' for i in range(config['vocab_size'])])
    writer.add_eos_token_id(config['eos_token_id'])
    writer.write_header_to_file(output)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--explicit-unscaled', action='store_true',
                        help='write the GGUF spelling of unscaled RoPE instead of omitting it')
    parser.add_argument('--qat', action='store_true',
                        help='generate block-aligned weights in a new source directory and pack layer 0 Q/K')
    args = parser.parse_args()
    if args.qat:
        from smollm3 import write_fixture
        args.source.mkdir(parents=True, exist_ok=False)
        write_fixture(args.source, hidden_size=32)
    write(args.source, args.output, args.explicit_unscaled, PackedAttention if args.qat else SmolLM3Model)
