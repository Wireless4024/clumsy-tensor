"""Local GGUF same-weight references. Numerical generation requires llama.cpp
ab76459b0 on PYTHONPATH (its root and gguf-py), libggml-base and PyTorch CUDA/HF.
The split-only mode reuses existing files with gguf-py and its dependencies.
Only generated test data is written; the 32/48 BF16 fixture is not modified.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path

import gguf
import numpy as np


def copy_fixture(reader, output, *, split=False, replacements=None):
    assert reader.endianess == gguf.GGUFEndian.LITTLE
    assert reader.alignment == gguf.GGUF_DEFAULT_ALIGNMENT
    assert len(reader.tensors) >= 2
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(
        output, arch=reader.fields['general.architecture'].contents(),
        endianess=reader.endianess,
        split_max_tensors=(len(reader.tensors) + 1) // 2 if split else 0,
    )
    metadata = {name: field for name, field in reader.fields.items()
                if not name.startswith(('GGUF.', 'split.'))}
    for name, field in metadata.items():
        if name == 'general.architecture':
            continue
        writer.add_key_value(
            name, field.contents(), field.types[0],
            sub_type=field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None,
        )
    for tensor in reader.tensors:
        if replacements and tensor.name in replacements:
            tensor = replacements[tensor.name]
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type,
                          tensor_endianess=reader.endianess)
    paths = writer.format_shard_names(output)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return paths


def split_existing(source, output):
    """Split the bounded reference fixture without decoding or requantizing."""
    reader = gguf.GGUFReader(source)
    paths = copy_fixture(reader, output, split=True)
    assert len(paths) == 2
    metadata = {name: field for name, field in reader.fields.items()
                if not name.startswith(('GGUF.', 'split.'))}

    parts = [gguf.GGUFReader(path) for path in paths]
    tensors = [tensor for part in parts for tensor in part.tensors]
    assert [tensor.name for tensor in tensors] == [tensor.name for tensor in reader.tensors]
    for before, after in zip(reader.tensors, tensors):
        assert before.tensor_type == after.tensor_type
        assert np.array_equal(before.shape, after.shape)
        assert before.data.tobytes() == after.data.tobytes()
    for name, field in metadata.items():
        after = parts[0].fields[name]
        assert field.types == after.types and np.array_equal(field.contents(), after.contents())
    for index, part in enumerate(parts):
        assert part.fields['split.no'].contents() == index
        assert part.fields['split.count'].contents() == len(parts)
        assert part.fields['split.tensors.count'].contents() == len(tensors)
        assert part.tensors[0].data_offset == part.data_offset
    print(f'{source}: {len(tensors)} unchanged tensors in {len(paths)} parts', flush=True)
    return paths


def main(directory, libpath):
    import torch
    from conversion.qwen import Qwen3_5TextModel
    from safetensors.torch import save_file
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    directory.mkdir(parents=True, exist_ok=True)
    config = Qwen3_5TextConfig.from_dict(json.loads((Path(__file__).parents[1] / 'fixtures/qwen3_5/config.json').read_text()))
    config.hidden_size = config.intermediate_size = 256
    config.head_dim = config.linear_key_head_dim = config.linear_value_head_dim = 64
    config.full_attention_interval = 2
    config.rope_parameters['mrope_section'] = [8, 8, 0]
    config._attn_implementation = 'sdpa'
    torch.manual_seed(35)
    model = Qwen3_5ForCausalLM(config).to(torch.bfloat16).eval()
    for name, parameter in model.named_parameters():
        if name.endswith('norm.weight'):
            parameter.add_(torch.linspace(-0.08, 0.08, parameter.numel()).reshape_as(parameter))
    original = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    source = directory / 'bf16'
    source.mkdir(exist_ok=True)
    model.save_pretrained(source)
    tokens = [1] + [(7 * i + 3) % config.vocab_size for i in range(69)]
    ids = torch.tensor([tokens], device='cuda')
    model.cuda()
    baseline = model(ids, use_cache=False).logits[0].cpu().contiguous()
    lib = ct.CDLL(str(libpath))
    quant = lib.ggml_quantize_chunk
    quant.restype = ct.c_size_t
    quant.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p]
    Q = gguf.GGMLQuantizationType
    for kind in [Q.Q4_K, Q.Q2_K, Q.Q8_0]:
        path = directory / (kind.name + '.gguf')
        cpp = Qwen3_5TextModel(source, gguf.LlamaFileType.MOSTLY_BF16, path, hparams=config.to_dict(), eager=True)
        cpp.set_gguf_parameters()
        w = cpp.gguf_writer
        w.add_token_list([f't{i}' for i in range(config.vocab_size)])
        w.add_eos_token_id(config.eos_token_id)
        projections = {}
        for name, tensor in original.items():
            block = int(name.split('.')[2]) if name.startswith('model.layers.') else None
            [(key, wire)] = cpp.modify_tensors(tensor.float(), name, block)
            a = wire.contiguous().numpy()
            if wire.ndim == 2 and not name.endswith('conv1d.weight') and a.shape[-1] % 256 == 0:
                rows, cols = a.shape
                block_size, block_bytes = gguf.GGML_QUANT_SIZES[kind]
                packed = np.empty((rows, cols // block_size * block_bytes), dtype=np.uint8)
                n = quant(kind.value, a.ctypes.data, packed.ctypes.data, 0, rows, cols, None)
                assert n == packed.nbytes
                w.add_tensor(key, packed, raw_dtype=kind)
                # Apply the upstream writer's actual row/column permutation to
                # unique HF element indices. This independently inverts it below.
                indices = torch.arange(tensor.numel()).reshape(tensor.shape)
                [(index_key, order)] = cpp.modify_tensors(indices, name, block)
                assert key == index_key
                projections[key] = (name, order.flatten())
            else:
                assert wire.ndim == 1 or name.endswith('conv1d.weight'), name
                w.add_tensor(key, a)
        w.write_header_to_file(path)
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        split_existing(path, directory / 'split' / path.name)
        state = dict(original)
        refs = {'bf16_logits': baseline}
        x = torch.linspace(-1, 1, 3 * 256).reshape(3, 256).bfloat16().cuda()
        refs['input'] = x.cpu()
        for t in gguf.GGUFReader(path).tensors:
            if t.name not in projections:
                continue
            name, order = projections.pop(t.name)
            wire = torch.from_numpy(gguf.dequantize(t.data, t.tensor_type).copy()).bfloat16()
            flat = torch.empty_like(original[name]).flatten()
            flat[order] = wire.flatten()
            state[name] = flat.reshape_as(original[name])
            if t.name in ('blk.0.ffn_gate.weight', 'blk.0.attn_qkv.weight'):
                refs[t.name] = torch.nn.functional.linear(x, wire.cuda()).cpu()
        assert not projections and len(refs) == 4
        model.load_state_dict(state, strict=True)
        refs['logits'] = model(ids, use_cache=False).logits[0].cpu().contiguous()
        save_file(refs, str(path.with_suffix('.safetensors')))
        path.with_suffix('.json').write_text(json.dumps(tokens))
        print(f'{path}: {len(tokens)} fixed IDs; BF16 and independently decoded HF CUDA logits', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('ggml_base', type=Path, nargs='?')
    p.add_argument('--split-only', action='store_true',
                   help='split existing generated GGUF fixtures without running HF or quantization')
    p.add_argument('--mixed-qat', type=Path, help='write a mixed-format decoder from existing Q4_K/Q8_0 fixtures')
    args = p.parse_args()
    if args.mixed_qat:
        q4 = gguf.GGUFReader(args.directory / 'Q4_K.gguf')
        q8 = gguf.GGUFReader(args.directory / 'Q8_0.gguf')
        key = 'blk.1.attn_v.weight'
        copy_fixture(q4, args.mixed_qat, replacements={key: next(t for t in q8.tensors if t.name == key)})
    elif args.split_only:
        sources = sorted(args.directory.glob('*.gguf'))
        if not sources:
            p.error('split-only requires existing monolithic GGUF fixtures')
        for source in sources:
            split_existing(source, args.directory / 'split' / source.name)
    else:
        if args.ggml_base is None:
            p.error('ggml_base is required when generating numerical references')
        import torch
        with torch.no_grad():
            main(args.directory, args.ggml_base)
