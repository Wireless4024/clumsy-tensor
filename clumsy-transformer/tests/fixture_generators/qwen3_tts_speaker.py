#!/usr/bin/env python3
"""Independent Qwen3-TTS speaker frontend/ECAPA reference fixtures.

Use the separate Transformers 4.57.3 reference environment. This driver executes
unchanged definitions selected from the locally supplied Qwen donor files. It
does not import the application, instantiate a talker/tokenizer, fetch assets,
or replace any speaker/frontend arithmetic with a handwritten reference.

Seeded example (coordinator runs under the shared device lock):
  python qwen3_tts_speaker.py --source PATH/reference-source --output FIXTURE \
      --device cpu --dtype bf16
  python qwen3_tts_speaker.py --source PATH/reference-source --output FIXTURE \
      --device cuda --dtype bf16

For an explicitly supplied local Base bundle, add --checkpoint PATH and omit
--dtype to retain its physical speaker tensor dtype. Only speaker_encoder.*
tensors are read and copied into the bounded fixture, including sharded files.

The upstream extraction wrapper computes the frontend on CPU, then transfers
and casts its result to the speaker model. --frontend-device defaults to cpu
for that contract; cuda is an explicit same-device frontend diagnostic.
Use a separate output directory for each dtype/model. CPU and CUDA runs of the
same seeded model may share it; reference filenames identify both backends.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import sys
import types
from unittest.mock import patch

import librosa
import torch
import transformers
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.overrides import TorchFunctionMode


REVISION = "022e286b98fbec7e1e916cb940cdf532cd9f488e"
TRANSFORMERS_VERSION = "4.57.3"
SEED = 20261126
DTYPES = {"f32": torch.float32, "bf16": torch.bfloat16}
CONFIG_FIELDS = (
    "mel_dim", "enc_dim", "enc_channels", "enc_kernel_sizes", "enc_dilations",
    "enc_attention_channels", "enc_res2net_scale", "enc_se_channels", "sample_rate",
)
MODEL_DEFINITIONS = (
    "Res2NetBlock", "SqueezeExcitationBlock", "AttentiveStatisticsPooling",
    "TimeDelayNetBlock", "SqueezeExcitationRes2NetBlock", "Qwen3TTSSpeakerEncoder",
    "dynamic_range_compression_torch", "mel_spectrogram",
)
FRONTEND_STAGES = (
    "window", "reflect_pad", "stft_real", "stft_imag", "magnitude",
    "mel_filters", "mel", "log_mel", "input_features",
)


def cpu(value):
    return value.detach().cpu().contiguous().clone()


def definitions(path, selected, namespace):
    """Execute original AST nodes; only unrelated imports/definitions are absent."""
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [node for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in selected]
    found = [node.name for node in nodes]
    if len(found) != len(selected) or set(found) != set(selected):
        raise ValueError(f"missing or duplicate donor definitions in {path}: {found}")
    # Preserve the original nodes, locations, function bodies and class methods.
    # There are no AST substitutions, formula translations or dependency stubs.
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec", dont_inherit=True), namespace)
    return {node.name: {"first_line": node.lineno, "last_line": node.end_lineno}
            for node in nodes}


def donor(source):
    record_path = source / "source-record.json"
    record = json.loads(record_path.read_text())
    if record.get("github_commit") != REVISION:
        raise ValueError(f"source record does not identify required Qwen revision {REVISION}")
    if not (source / "LICENSE").is_file():
        raise ValueError("the supplied donor directory must retain its LICENSE")
    module = types.ModuleType("_clumsy_qwen3_tts_speaker_reference")
    module.__dict__.update(torch=torch, nn=torch.nn, F=torch.nn.functional,
                           librosa_mel_fn=librosa.filters.mel,
                           PretrainedConfig=transformers.PretrainedConfig)
    sys.modules[module.__name__] = module
    selected = {}
    selected["configuration_qwen3_tts.py"] = definitions(
        source / "configuration_qwen3_tts.py", ("Qwen3TTSSpeakerEncoderConfig",), module.__dict__)
    selected["modeling_qwen3_tts.py"] = definitions(
        source / "modeling_qwen3_tts.py", MODEL_DEFINITIONS, module.__dict__)
    return module, selected


def speaker_config(config):
    return {name: getattr(config, name) for name in CONFIG_FIELDS}


def checkpoint_state(directory):
    """Read only the actual speaker submodel, retaining original tensor dtypes."""
    prefix = "speaker_encoder."
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        files = sorted({filename for name, filename in weight_map.items() if name.startswith(prefix)})
    else:
        files = ["model.safetensors"]
    state = {}
    for filename in files:
        with safe_open(str(directory / filename), framework="pt", device="cpu") as archive:
            for name in archive.keys():
                if name.startswith(prefix):
                    local = name.removeprefix(prefix)
                    if local in state:
                        raise ValueError(f"duplicate speaker tensor {name}")
                    state[local] = archive.get_tensor(name)
    if not state:
        raise ValueError("supplied checkpoint has no speaker_encoder.* tensors")
    return state


def model_fixture(args, donor_module):
    if args.checkpoint:
        outer = json.loads((args.checkpoint / "config.json").read_text())
        if outer.get("tts_model_type") != "base":
            raise ValueError("stock speaker fixtures require a Base checkpoint")
        section = outer.get("speaker_encoder_config")
        config = donor_module.Qwen3TTSSpeakerEncoderConfig(**({} if section is None else section))
        state = checkpoint_state(args.checkpoint)
        dtypes = {value.dtype for value in state.values()}
        if len(dtypes) != 1 or not dtypes <= set(DTYPES.values()):
            raise ValueError(f"unsupported physical speaker tensor dtypes: {dtypes}")
        dtype = next(iter(dtypes))
        if args.dtype is not None and DTYPES[args.dtype] != dtype:
            raise ValueError("--dtype disagrees with physical checkpoint storage; no cast is permitted")
        model = donor_module.Qwen3TTSSpeakerEncoder(config).to(dtype=dtype).eval()
        model.load_state_dict(state, strict=True)
        mode = "stock-speaker-submodel"
    else:
        if args.dtype is None:
            raise ValueError("seeded fixtures require an explicit --dtype f32 or bf16")
        dtype = DTYPES[args.dtype]
        config = donor_module.Qwen3TTSSpeakerEncoderConfig(
            mel_dim=128, enc_dim=args.embedding_dim,
            enc_channels=[16, 16, 16, 16, 48],
            enc_kernel_sizes=[5, 3, 3, 3, 1],
            enc_dilations=[1, 2, 3, 4, 1],
            enc_attention_channels=8, enc_res2net_scale=8, enc_se_channels=8,
            sample_rate=24000,
        )
        model = donor_module.Qwen3TTSSpeakerEncoder(config).float().eval()
        with torch.no_grad():
            # Preserve the real ECAPA graph and residual ordering. Fan-in-scaled
            # weights keep its small seeded case responsive through the pooling.
            for module in model.modules():
                if isinstance(module, torch.nn.Conv1d):
                    fan_in = module.in_channels * module.kernel_size[0] // module.groups
                    module.weight.normal_(0.0, 0.65 / math.sqrt(fan_in))
                    module.bias.uniform_(-0.05, 0.05)
        model.to(dtype=dtype)
        outer = {"model_type": "qwen3_tts", "tts_model_type": "base",
                 "speaker_encoder_config": speaker_config(config)}
        state = {name: cpu(value) for name, value in model.state_dict().items()}
        mode = "seeded-speaker-submodel"
    if config.mel_dim != 128 or config.sample_rate != 24000:
        raise ValueError("this fixture covers the 128-mel, 24-kHz speaker frontend")
    if any(not bool(torch.isfinite(value).all()) for value in state.values()):
        raise ValueError("speaker weights contain a nonfinite tensor")
    model_directory = args.output / "model"
    model_directory.mkdir(parents=True, exist_ok=True)
    weights_path = model_directory / "model.safetensors"
    save_file({"speaker_encoder." + name: cpu(value) for name, value in state.items()}, str(weights_path))
    (model_directory / "config.json").write_text(json.dumps(outer, indent=2) + "\n")
    (model_directory / "speaker-config.json").write_text(json.dumps(speaker_config(config), indent=2) + "\n")
    # The oracle executes the saved/reloaded weights used by the native loader.
    reloaded = load_file(str(weights_path))
    model.load_state_dict({name.removeprefix("speaker_encoder."): value
                           for name, value in reloaded.items()}, strict=True)
    del state, reloaded
    model.to(args.device)
    if {value.dtype for value in model.parameters()} != {dtype}:
        raise ValueError("speaker dtype changed during construction or transfer")
    return model, config, dtype, mode


class ObserveFrontend(TorchFunctionMode):
    """Observe actual donor calls; every Torch call returns its unchanged result."""

    def __init__(self):
        super().__init__()
        self.values = {}

    def keep(self, name, value):
        if name in self.values:
            raise ValueError(f"duplicate frontend stage {name}")
        self.values[name] = cpu(value)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = func.__name__
        if name == "hann_window":
            self.keep("window", result)
        elif name == "stft":
            self.keep("reflect_pad", args[0])
            self.keep("stft_real", result.real)
            self.keep("stft_imag", result.imag)
        elif name == "sqrt":
            self.keep("magnitude", result)
        elif name in ("matmul", "__matmul__"):
            self.keep("mel_filters", args[0])
            self.keep("mel", result)
        elif name == "log":
            self.keep("log_mel", result)
        return result


def capture_frontend(module, waveform, device):
    observer = ObserveFrontend()
    with torch.inference_mode(), observer:
        result = module.mel_spectrogram(
            waveform.to(device).unsqueeze(0), n_fft=1024, num_mels=128,
            sampling_rate=24000, hop_size=256, win_size=1024, fmin=0, fmax=12000,
        ).transpose(1, 2)
    observer.keep("input_features", result)
    if set(observer.values) != set(FRONTEND_STAGES):
        raise ValueError(f"donor frontend stages changed: {list(observer.values)}")
    for name, value in observer.values.items():
        if value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError(f"nonfinite or non-F32 frontend observation {name}")
    return result, {"frontend." + name: value for name, value in observer.values.items()}


def capture_speaker(model, features):
    values, handles = {}, []

    def keep(name, value):
        if name in values:
            raise ValueError(f"duplicate speaker observation {name}")
        if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"nonfinite or non-tensor speaker observation {name}")
        values[name] = cpu(value)

    def hook(name):
        def observe(_module, _args, result):
            # Clone before returning: the donor's SE ReLU mutates its input.
            keep(name, result)
        return observe

    for name, module in model.named_modules():
        if name and not isinstance(module, (torch.nn.ModuleList, torch.nn.ModuleDict)):
            handles.append(module.register_forward_hook(hook(name)))
    original_statistics = model.asp._compute_statistics
    statistics_calls = 0

    def statistics(x, weights, dim=2):
        nonlocal statistics_calls
        result = original_statistics(x, weights, dim=dim)
        if statistics_calls == 0:
            keep("asp.global_mean", result[0])
            keep("asp.global_std", result[1])
        elif statistics_calls == 1:
            keep("asp.attention", weights)
            keep("asp.mean", result[0])
            keep("asp.std", result[1])
        else:
            raise ValueError("donor ASP unexpectedly computed statistics more than twice")
        statistics_calls += 1
        return result

    try:
        with torch.inference_mode(), patch.object(model.asp, "_compute_statistics", statistics):
            keep("input", features)
            output = model(features)
            keep("output", output)
    finally:
        for handle in handles:
            handle.remove()
    if statistics_calls != 2:
        raise ValueError(f"donor ASP statistics call count changed: {statistics_calls}")
    return values


def waveforms():
    rng = torch.Generator().manual_seed(SEED + 1)
    for count in (385, 511, 512, 1279, 1280, 1281, 1535, 1536, 1537, 2303, 2304, 2305, 8192):
        time = torch.arange(count, dtype=torch.float32) / 24000
        signal = (0.16 * torch.sin(2 * torch.pi * 317.25 * time + 0.2)
                  + 0.07 * torch.sin(2 * torch.pi * 2391.5 * time)
                  + 0.02 * torch.randn(count, generator=rng))
        signal[0], signal[-1] = 0.55, -0.4
        yield f"samples_{count}", signal
    yield "silence_2304", torch.zeros(2304, dtype=torch.float32)


def direct_features(mel_dim):
    rng = torch.Generator().manual_seed(SEED + 2)
    for frames in (5, 6, 9, 17, 33, 257):
        yield f"features_{frames}", torch.randn(1, frames, mel_dim, generator=rng) * 0.65 - 1.1
    row = torch.linspace(-2.0, 1.0, mel_dim).reshape(1, 1, mel_dim)
    yield "constant_9", row.expand(1, 9, mel_dim).contiguous()


def fixed_clip_backward(model, module, args, dtype):
    """Gradient of a fixed embedding target; only ECAPA weights participate."""
    waveform = next(w for name, w in waveforms() if name == "samples_2304")
    features, _ = capture_frontend(module, waveform, args.frontend_device)
    features = features.to(device=args.device, dtype=dtype).clone()
    embedding = model(features)[0]
    target = (torch.arange(embedding.numel(), device=args.device) % 13 - 6).float() / 16
    loss = (embedding.float() - target).square().mean()
    loss.backward()
    answers = {"waveform": waveform, "features": features, "target": target,
               "embedding": embedding, "loss": loss}
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.dtype == dtype and p.grad.isfinite().all(), name
        answers["grad.speaker_encoder." + name] = p.grad
    path = args.output / "fixed-clip-gradients-cuda.safetensors"
    save_file({name: cpu(t) for name, t in answers.items()}, str(path),
              metadata={"source_revision": REVISION, "torch": str(torch.__version__),
                        "frontend_device": args.frontend_device, "speaker_device": args.device})
    print(f"TTS_SPEAKER_BACKWARD samples=2304 loss={loss.item():.9f} gradients={len(answers)-5} output={path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="existing flat pinned reference-source directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--frontend-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=list(DTYPES), help="required for seeded fixtures; stock must match storage")
    parser.add_argument("--checkpoint", type=Path, help="explicit existing local Base bundle; never downloaded")
    parser.add_argument("--checkpoint-revision", help="known revision of the supplied local stock checkpoint")
    parser.add_argument("--embedding-dim", type=int, default=32, help="seeded output dimension; 1024 tests Base0.6 width")
    parser.add_argument("--backward", action="store_true", help="write a seeded CUDA fixed-clip gradient fixture")
    args = parser.parse_args()
    if args.backward and (args.checkpoint or args.device != "cuda" or args.frontend_device != "cuda"):
        parser.error("--backward requires a seeded model, --device cuda and --frontend-device cuda")
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise ValueError(f"requires Transformers {TRANSFORMERS_VERSION}; got {transformers.__version__}")
    if args.embedding_dim <= 0:
        raise ValueError("embedding dimension must be positive")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.output.mkdir(parents=True, exist_ok=True)
    module, selection = donor(args.source)
    model, config, dtype, mode = model_fixture(args, module)
    if args.backward:
        fixed_clip_backward(model, module, args, dtype)
        return
    answers, cases = {}, []

    def store_case(name, category, observations, **metadata):
        answers.update({f"{name}.{stage}": value for stage, value in observations.items()})
        cases.append({"name": name, "category": category, "trace": list(observations), **metadata})
        print("TTS_SPEAKER_REFERENCE " + json.dumps({"name": name, "category": category,
              "observations": len(observations), **metadata}), flush=True)

    for name, waveform in waveforms():
        features, trace = capture_frontend(module, waveform, args.frontend_device)
        trace["waveform"] = waveform
        frames = features.shape[1]
        # Reflection with dilation four requires more than four mel frames.
        # Shorter cases exercise the frontend alone, not the preparation API.
        if frames >= 5:
            trace.update(capture_speaker(model, features.to(device=args.device, dtype=dtype)))
        store_case(name, "waveform" if frames >= 5 else "frontend_only", trace,
                   samples=waveform.numel(), frames=frames)
    for name, features in direct_features(config.mel_dim):
        trace = capture_speaker(model, features.to(device=args.device, dtype=dtype))
        store_case(name, "speaker", trace, frames=features.shape[1])

    dtype_name = next(name for name, value in DTYPES.items() if value == dtype)
    stem = f"reference-{dtype_name}-{args.device}-frontend-{args.frontend_device}"
    save_file(answers, str(args.output / f"{stem}.safetensors"))
    metadata = {
        "recipe": 1, "tensor_file": f"{stem}.safetensors", "cases": cases,
        "model_directory": "model", "speaker_config_file": "model/speaker-config.json",
        "state_prefix": "speaker_encoder.", "source_revision": REVISION,
        "source_directory": str(args.source.resolve()), "source_mode": "unchanged-selected-donor-definitions",
        "source_selection": selection, "checkpoint_mode": mode,
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "checkpoint_revision": args.checkpoint_revision,
        "seed": SEED if not args.checkpoint else None,
        "torch": torch.__version__, "torch_git": torch.version.git_version,
        "transformers": transformers.__version__, "librosa": librosa.__version__,
        "speaker_backend": args.device, "frontend_backend": args.frontend_device,
        "speaker_dtype": str(dtype), "frontend_dtype": "torch.float32",
        "cuda_device": torch.cuda.get_device_name() if "cuda" in (args.device, args.frontend_device) else None,
        "tf32": False, "cudnn_deterministic": True,
        "sample_rate": 24000, "n_fft": 1024, "hop_length": 256, "win_length": 1024,
        "mel_bins": 128, "fmin": 0, "fmax": 12000, "center": False,
        "frontend_padding": [384, 384], "minimum_encoder_frames": 5,
        "tensor_metadata": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                            for name, value in answers.items()},
    }
    (args.output / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("TTS_SPEAKER_REFERENCE_COMPLETE " + stem, flush=True)


if __name__ == "__main__":
    main()
