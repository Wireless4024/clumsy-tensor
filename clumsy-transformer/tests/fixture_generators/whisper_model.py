#!/usr/bin/env python3
"""Seeded F32 Whisper encoder/teacher-forced decoder references from actual HF.

The saved checkpoint is initialized locally; no pretrained weights are fetched.
Module hooks observe upstream outputs without replacing its forward functions.
See the package's third-party inventory for the installed Transformers donor.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import WhisperConfig, WhisperForConditionalGeneration


RECIPE = 2
SEED = 20261124
TRANSFORMERS_VERSION = "5.20.1"
TOKENS = [1, 3, 7, 11, 5, 19, 4]
CASES = [
    ("a1", "a", TOKENS[:1]),
    ("a3", "a", TOKENS[:3]),
    ("a7", "a", TOKENS),
    ("b7", "b", TOKENS),
    ("a7_changed_tail", "a", TOKENS[:3] + [23, 13, 9, 6]),
]


def create_checkpoint(directory):
    torch.manual_seed(SEED)
    config = WhisperConfig(
        vocab_size=32, num_mel_bins=80, d_model=32,
        encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_ffn_dim=64, decoder_ffn_dim=64,
        max_source_positions=17, max_target_positions=16,
        activation_function="gelu", dropout=0.0,
        attention_dropout=0.0, activation_dropout=0.0,
        encoder_layerdrop=0.0, decoder_layerdrop=0.0,
        scale_embedding=False, init_std=0.08,
        pad_token_id=2, bos_token_id=1, eos_token_id=2,
        decoder_start_token_id=1, max_length=16,
        suppress_tokens=[], begin_suppress_tokens=[],
        use_cache=False, apply_spec_augment=False,
    )
    config._attn_implementation = "eager"
    model = WhisperForConditionalGeneration(config).float().eval()
    with torch.no_grad():
        # Initial HF biases are zero and LayerNorm scales are one. Distinct
        # nontrivial values expose omitted bias/affine terms in native ports.
        for index, (name, parameter) in enumerate(model.named_parameters()):
            if name.endswith("bias"):
                parameter.copy_(torch.linspace(-0.025, 0.025, parameter.numel())
                                .reshape_as(parameter) + (index % 7 - 3) * 0.002)
            elif name.endswith("layer_norm.weight"):
                parameter.add_(torch.linspace(-0.07, 0.07, parameter.numel())
                               .reshape_as(parameter))
    if model.proj_out.weight is not model.model.decoder.embed_tokens.weight:
        raise RuntimeError("Whisper reference must retain tied decoder output embeddings")
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)
    generator = torch.Generator().manual_seed(SEED + 1)
    audio_a = torch.randn(80, 34, generator=generator) * 0.6
    audio_b = torch.randn(80, 34, generator=generator) * 0.6 - audio_a * 0.5
    save_file({"a": audio_a.contiguous(), "b": audio_b.contiguous()},
              str(directory / "features.safetensors"))


def attach_hooks(model, save):
    handles = []
    names = []

    def hook(module, name, pre=False, first=False):
        names.append(name)
        if pre:
            handles.append(module.register_forward_pre_hook(
                lambda _, args: save(name, args[0])))
        else:
            handles.append(module.register_forward_hook(
                lambda _, args, result: save(name, result[0] if first else result)))

    encoder, decoder = model.model.encoder, model.model.decoder
    hook(encoder.conv1, "encoder.conv1")
    hook(encoder.conv2, "encoder.conv1_gelu", pre=True)
    hook(encoder.conv2, "encoder.conv2")
    names.append("encoder.conv2_gelu")  # Actual functional GELU observed below.
    hook(encoder.layers[0].self_attn_layer_norm, "encoder.embedding", pre=True)
    for index, layer in enumerate(encoder.layers):
        prefix = f"encoder.layers.{index}."
        for field in ("self_attn_layer_norm", "final_layer_norm", "fc1", "fc2"):
            hook(getattr(layer, field), prefix + field)
        hook(layer.self_attn, prefix + "self_attn", first=True)
        hook(layer.fc2, prefix + "fc1_activation", pre=True)
        hook(layer, prefix + "output")
    hook(encoder.layer_norm, "encoder.layer_norm")
    hook(decoder.embed_tokens, "decoder.embed_tokens")
    hook(decoder.embed_positions, "decoder.embed_positions")
    hook(decoder.layers[0].self_attn_layer_norm, "decoder.embedding", pre=True)
    for index, layer in enumerate(decoder.layers):
        prefix = f"decoder.layers.{index}."
        for field in ("self_attn_layer_norm", "encoder_attn_layer_norm",
                      "final_layer_norm", "fc1", "fc2"):
            hook(getattr(layer, field), prefix + field)
        hook(layer.self_attn, prefix + "self_attn", first=True)
        hook(layer.encoder_attn, prefix + "encoder_attn", first=True)
        hook(layer.fc2, prefix + "fc1_activation", pre=True)
        hook(layer, prefix + "output")
    hook(decoder.layer_norm, "decoder.layer_norm")
    hook(model.proj_out, "logits")
    return handles, names


def load_model(directory, device):
    model, loading = WhisperForConditionalGeneration.from_pretrained(
        directory, dtype=torch.float32, attn_implementation="eager",
        local_files_only=True, output_loading_info=True,
    )
    if any(loading[key] for key in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys")):
        raise RuntimeError(f"incomplete or unexpected checkpoint load: {loading}")
    model = model.to(device).eval()
    if model.proj_out.weight is not model.model.decoder.embed_tokens.weight:
        raise RuntimeError("reloaded Whisper output embedding is not tied")
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise RuntimeError("Whisper fixture must remain F32")
    return model


def write_training_reference(directory, device):
    model = load_model(directory, device)
    audio = load_file(str(directory / "features.safetensors"), device=device)["a"]
    prefix = torch.tensor([TOKENS[:-1]], device=device)
    labels = torch.tensor([TOKENS[1:]], device=device)
    result = model(input_features=audio.unsqueeze(0), decoder_input_ids=prefix,
                   labels=labels, use_cache=False)
    result.loss.backward()
    tensors = {"loss": result.loss.detach().cpu(), "logits": result.logits[0].detach().cpu().contiguous()}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.grad is None:
                raise RuntimeError(f"missing Whisper gradient: {name}")
            tensors["grad." + name] = parameter.grad.detach().cpu().contiguous()
    backend = "cuda" if device.startswith("cuda") else "cpu"
    save_file(tensors, str(directory / f"training-f32-{backend}.safetensors"),
              metadata={"torch": torch.__version__, "transformers": transformers.__version__, "device": device})
    print(f"WHISPER_TRAINING_REFERENCE {backend}: {len(tensors)-2} parameters", flush=True)


def write_reference(directory, device):
    model = load_model(directory, device)
    features = load_file(str(directory / "features.safetensors"), device=device)
    tensors = {f"audio.{name}": value.detach().cpu().contiguous().clone()
               for name, value in features.items()}
    case_name = ""
    captured = set()

    def save(name, value):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Whisper hook {name} did not produce a tensor")
        if value.ndim < 2 or value.shape[0] != 1:
            raise ValueError(f"Whisper hook {name} must have a singleton batch: {tuple(value.shape)}")
        value = value[0]
        if value.dtype != torch.float32:
            raise ValueError(f"Whisper hook {name} is not F32: {value.dtype}")
        tensors[f"{case_name}.{name}"] = value.detach().cpu().contiguous().clone()
        captured.add(name)

    handles, trace_names = attach_hooks(model, save)
    cases = []
    upstream_gelu = torch.nn.functional.gelu
    gelu_calls = 0

    def observe_gelu(*args, **kwargs):
        nonlocal gelu_calls
        result = upstream_gelu(*args, **kwargs)
        gelu_calls += 1
        if gelu_calls == 2:
            save("encoder.conv2_gelu", result)
        return result

    try:
        with torch.inference_mode(), patch("torch.nn.functional.gelu", observe_gelu):
            for case_name, feature_name, tokens in CASES:
                captured.clear()
                gelu_calls = 0
                result = model(
                    input_features=features[feature_name].unsqueeze(0),
                    decoder_input_ids=torch.tensor([tokens], device=device, dtype=torch.long),
                    use_cache=False, return_dict=True,
                )
                if gelu_calls < 2 or captured != set(trace_names):
                    raise RuntimeError(f"incomplete upstream observations: {sorted(set(trace_names) - captured)}")
                if result.past_key_values is not None:
                    raise RuntimeError("full-forward fixture unexpectedly produced a cache")
                cases.append({"name": case_name, "tokens": tokens,
                              "input_features": f"audio.{feature_name}", "trace": trace_names})
    finally:
        for handle in handles:
            handle.remove()

    condition_effect = float((tensors["a7.logits"] - tensors["b7.logits"]).abs().max())
    if condition_effect <= 3e-4:
        raise RuntimeError(f"synthetic audio conditioning is too weak for the F32 gate: {condition_effect}")
    causal_prefix_difference = float((tensors["a7.logits"][:3]
                                     - tensors["a7_changed_tail.logits"][:3]).abs().max())
    if causal_prefix_difference != 0.0:
        raise RuntimeError(f"actual upstream causal prefix changed with future tokens: {causal_prefix_difference}")
    backend = "cuda" if device.startswith("cuda") else "cpu"
    tensor_file = f"reference-f32-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = {
        "recipe": RECIPE, "seed": SEED, "dtype": "float32", "attention": "eager",
        "torch": torch.__version__, "torch_git": torch.version.git_version,
        "transformers": transformers.__version__, "device": device,
        "device_name": torch.cuda.get_device_name(torch.device(device)) if backend == "cuda" else "CPU",
        "boundary": "actual HF Whisper encoder and complete teacher-forced decoder; no KV cache",
        "source": "https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/whisper/modeling_whisper.py",
        "tensor_file": tensor_file, "cases": cases,
        "conditioning_max_abs_effect": condition_effect,
        "changed_future_prefix_max_abs_difference": causal_prefix_difference,
        "atol": 3e-5, "rtol": 3e-5,
    }
    (directory / f"reference-f32-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"WHISPER_MODEL_REFERENCE {backend}: {len(tensors)} tensors, "
          f"audio logit effect={condition_effect:.8g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--training", action="store_true", help="write teacher-forced loss and named gradients")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if transformers.__version__ != TRANSFORMERS_VERSION or not torch.__version__.startswith("2.13.0"):
        parser.error("this reference requires the inspected Transformers 5.20.1 / PyTorch 2.13.0 donor")
    if args.device != "cpu" and not args.device.startswith("cuda"):
        parser.error("select --device cpu or cuda[:index]")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA reference requested but unavailable")
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if args.create:
        create_checkpoint(args.directory)
    if args.training:
        write_training_reference(args.directory, args.device)
    else:
        write_reference(args.directory, args.device)


if __name__ == "__main__":
    main()
