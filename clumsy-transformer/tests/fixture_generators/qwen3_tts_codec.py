"""Independent fixed-code references from unchanged, pinned Qwen3-TTS classes.

Run with Transformers 4.57.3 (separate from the text/Whisper fixture environment).
The decoder is constructed directly; no audio encoder is instantiated or loaded,
and no application wrapper is imported. Hooks only observe actual donor calls,
including its codebook decode.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import types
import urllib.request

import torch
import transformers
from safetensors.torch import load_file, save_file

REVISION = "022e286b98fbec7e1e916cb940cdf532cd9f488e"
BASE = f"https://raw.githubusercontent.com/QwenLM/Qwen3-TTS/{REVISION}"
FILES = {
    "configuration_qwen3_tts_tokenizer_v2.py": "qwen_tts/core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py",
    "modeling_qwen3_tts_tokenizer_v2.py": "qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py",
    "LICENSE": "LICENSE",
}


def donor(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    for name, relative in FILES.items():
        path = directory / name
        if not path.exists():
            with urllib.request.urlopen(f"{BASE}/{relative}", timeout=60) as response:
                path.write_bytes(response.read())
    package = types.ModuleType("_qwen3_tts_codec_reference")
    package.__path__ = [str(directory.resolve())]
    sys.modules[package.__name__] = package
    modules = []
    for filename in list(FILES)[:2]:
        name = f"{package.__name__}.{Path(filename).stem}"
        spec = importlib.util.spec_from_file_location(name, directory / filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


def seeded(config_module, model_module, bins=32):
    config = config_module.Qwen3TTSTokenizerV2DecoderConfig(
        codebook_size=bins, codebook_dim=32, latent_dim=32, hidden_size=16,
        intermediate_size=32, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, num_hidden_layers=2, num_quantizers=16,
        decoder_dim=32, sliding_window=4, max_position_embeddings=64,
        upsampling_ratios=[2, 2], upsample_rates=[8, 5, 4, 3],
        attn_implementation="eager", attention_bias=True, use_cache=False,
    )
    model = model_module.Qwen3TTSTokenizerV2Decoder(config).float().eval()
    with torch.no_grad():
        # Donor post_init's small Gaussian repeatedly attenuates this deep
        # vocoder. Fan-in seeding makes code errors visible at waveform output.
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.ConvTranspose1d):
                fan_in = module.in_channels * module.kernel_size[0] / module.stride[0]
                module.weight.normal_(0, 0.85 / fan_in**0.5)
            elif isinstance(module, torch.nn.Conv1d):
                fan_in = module.in_channels // module.groups * module.kernel_size[0]
                gain = 0.25 if name.endswith(("conv1.conv", "conv2.conv")) else 0.85
                module.weight.normal_(0, gain / fan_in**0.5)
            elif isinstance(module, torch.nn.Linear):
                module.weight.normal_(0, 0.8 / module.in_features**0.5)
        for name, parameter in model.named_parameters():
            if name.endswith("cluster_usage"):
                parameter.copy_(torch.linspace(0.4, 1.7, parameter.numel()))
                # Exercise clamp_min without producing a huge lookup value.
                parameter[0] = 0.0
            elif name.endswith("embedding_sum"):
                parameter.normal_(0, 0.25)
                parameter[0].mul_(1e-5)
            elif name.endswith(".gamma") or name.endswith(".scale"):
                parameter.uniform_(0.2, 0.6)
            elif name.endswith(".alpha") or name.endswith(".beta"):
                parameter.uniform_(-0.3, 0.3)
            elif name.endswith(".bias"):
                parameter.uniform_(-0.04, 0.04)
            elif parameter.ndim == 1 and name.endswith(".weight"):
                parameter.uniform_(0.8, 1.2)
    outer = {
        "model_type": "qwen3_tts_tokenizer_12hz",
        "architectures": ["Qwen3TTSTokenizerV2Model"],
        "decoder_config": config.to_dict(),
        "output_sample_rate": 24000, "decode_upsample_rate": 1920,
    }
    return model, outer


def code_cases(quantizers: int, bins: int, stock: bool):
    def codes(batch, frames):
        return ((torch.arange(batch * quantizers * frames).reshape(batch, quantizers, frames) * 7 + 3) % bins)
    if stock:
        return [("one", codes(1, 1)), ("three", codes(1, 3))]
    one = codes(1, 1)
    one[0, 0, 0] = 0
    one[0, -1, 0] = bins - 1
    three, nine = codes(1, 3), codes(1, 9)
    semantic, acoustic, tail = three.clone(), three.clone(), nine.clone()
    semantic[:, 0, :] = (semantic[:, 0, :] + 1) % bins
    acoustic[:, -1, :] = (acoustic[:, -1, :] + 1) % bins
    tail[:, :, 5:] = (tail[:, :, 5:] + 1) % bins
    return [("one", one), ("three", three), ("nine", nine),
            ("two_batch", codes(2, 3)), ("three_semantic", semantic),
            ("three_acoustic", acoustic), ("nine_changed_tail", tail)]


def capture(model, codes):
    captured = {}
    handles = []

    def keep(name, value):
        assert name not in captured, f"duplicate observation {name}"
        assert value.dtype == torch.float32 and torch.isfinite(value).all(), name
        captured[name] = value.detach().cpu().contiguous().clone()

    def hook(name):
        def observe(_module, _args, result):
            keep(name, result[0] if isinstance(result, tuple) else result)
        return observe

    for name, module in model.named_modules():
        selected = (
            name.endswith(".project_out")
            or name in {"quantizer.rvq_first.output_proj", "quantizer.rvq_rest.output_proj", "pre_conv"}
            or (name.startswith("pre_transformer.") and (
                name in {"pre_transformer.input_proj", "pre_transformer.output_proj", "pre_transformer.norm"}
                or name.endswith(("input_layernorm", "post_attention_layernorm", "self_attn", "mlp", "self_attn_layer_scale", "mlp_layer_scale"))
                or (name.startswith("pre_transformer.layers.") and len(name.split(".")) == 3)))
            or (name.startswith("upsample.") and (
                len(name.split(".")) == 3 or name.endswith(("dwconv", ".norm", "pwconv1", ".act", "pwconv2"))))
            or (name.startswith("decoder.") and not name.endswith(".conv") and (
                len(name.split(".")) == 2
                or (".block." in name and len(name.split(".")) in {4, 5})))
        )
        if selected:
            handles.append(module.register_forward_hook(hook(name.removesuffix(".project_out"))))
    handles.append(model.pre_conv.register_forward_pre_hook(lambda _m, args: keep("quantizer", args[0])))

    def mask(_m, _args, kwargs):
        keep("pre_transformer.mask", kwargs["attention_mask"])
    handles.append(model.pre_transformer.layers[0].self_attn.register_forward_pre_hook(mask, with_kwargs=True))

    def rotary(_m, _args, result):
        keep("pre_transformer.cos", result[0])
        keep("pre_transformer.sin", result[1])
    handles.append(model.pre_transformer.rotary_emb.register_forward_hook(rotary))
    try:
        with torch.inference_mode():
            waveform = model(codes)
        keep("waveform", waveform)
    finally:
        for handle in handles:
            handle.remove()
    assert waveform.shape == (codes.shape[0], 1, codes.shape[-1] * model.total_upsample)
    assert waveform.min() >= -1 and waveform.max() <= 1
    return captured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="actual speech_tokenizer directory; never copied")
    args = parser.parse_args()
    assert transformers.__version__ == "4.57.3", transformers.__version__
    torch.manual_seed(20261124)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.source or args.output / "upstream"
    configuration, modeling = donor(source)
    if args.checkpoint:
        outer = json.loads((args.checkpoint / "config.json").read_text())
        config = configuration.Qwen3TTSTokenizerV2DecoderConfig(**outer["decoder_config"])
        config._attn_implementation = "eager"
        config.use_cache = False
        model = modeling.Qwen3TTSTokenizerV2Decoder(config).float().eval()
        weights = {name.removeprefix("decoder."): value for name, value in
                   load_file(args.checkpoint / "model.safetensors").items() if name.startswith("decoder.")}
        assert all(value.dtype == torch.float32 for value in weights.values())
        model.load_state_dict(weights, strict=True)
    else:
        model, outer = seeded(configuration, modeling)
        path = args.output / "model.safetensors"
        state = {f"decoder.{name}": value.detach().contiguous() for name, value in model.state_dict().items()}
        if args.device == "cpu":
            save_file(state, path)
            (args.output / "config.json").write_text(json.dumps(outer, indent=2) + "\n")
        else:
            saved = load_file(path)
            assert saved.keys() == state.keys()
            assert all(torch.equal(saved[name], value) for name, value in state.items())
        # Reference execution uses reloaded serialized weights, exactly like native loading.
        model.load_state_dict({name.removeprefix("decoder."): value for name, value in load_file(path).items()}, strict=True)
    model = model.to(args.device)
    answers, cases = {}, []
    for name, codes in code_cases(model.config.num_quantizers, model.config.codebook_size, bool(args.checkpoint)):
        captured = capture(model, codes.to(args.device))
        answers.update({f"{name}.{key}": value for key, value in captured.items()})
        cases.append({"name": name, "batch": codes.shape[0], "frames": codes.shape[-1],
                      "codes": codes.reshape(-1).tolist(), "trace": list(captured)})
        waveform = captured["waveform"]
        print(name, "shape", list(waveform.shape), "range", float(waveform.min()), float(waveform.max()),
              "observations", len(captured), flush=True)
    if not args.checkpoint:
        base = answers["three.quantizer"]
        for name in ["three_semantic", "three_acoustic"]:
            assert (base - answers[f"{name}.quantizer"]).abs().max() > 1e-3, name
            assert (answers["three.waveform"] - answers[f"{name}.waveform"]).abs().max() > 1e-3, name
        assert (answers["nine.waveform"][:, :, :5*1920] - answers["nine_changed_tail.waveform"][:, :, :5*1920]).abs().max() < 3e-5
    tensor_file = f"reference-f32-{args.device}.safetensors"
    save_file(answers, args.output / tensor_file)
    metadata = {"recipe": 1, "tensor_file": tensor_file, "cases": cases,
                "source_revision": REVISION, "source_files": FILES,
                "source_directory": str(source.resolve()),
                "source_mode": "supplied-unchanged-pinned-files" if args.source else "pinned-download",
                "transformers": transformers.__version__, "torch": torch.__version__,
                "dtype": "float32", "attention": "eager", "tf32": False,
                "cudnn_deterministic": True, "output_sample_rate": outer["output_sample_rate"],
                "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else "seeded-saved-and-reloaded"}
    (args.output / f"reference-f32-{args.device}.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
