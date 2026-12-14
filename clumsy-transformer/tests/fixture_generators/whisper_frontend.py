#!/usr/bin/env python3
"""Observe the unchanged HF Whisper frontend and its actual Torch primitives.

The checkpoint's serialized mel table and the optional OpenAI table are compared
with the selected HF donor; neither is injected into that donor. The generator
does not fetch models, audio, source files or dependencies.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from torch.overrides import TorchFunctionMode
from transformers import WhisperFeatureExtractor


RECIPE = 1
CHECKPOINT_REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"
OPENAI_REVISION = "31243bad24cc746f07d4c8bfdd2d974872cb1803"
TRANSFORMERS_VERSION = "5.20.1"
STAGES = ["window", "padded_audio", "stft_real", "stft_imag", "magnitude",
          "power", "mel_filters", "mel", "clamped_mel", "log_mel",
          "clipped_log_mel", "input_features"]


def compare_coefficients(actual, expected):
    actual = np.ascontiguousarray(actual, dtype=np.float32)
    expected = np.ascontiguousarray(expected, dtype=np.float32)
    if actual.shape != expected.shape:
        raise ValueError(f"mel-bank shape mismatch: {actual.shape} vs {expected.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("mel coefficients must be finite")
    actual_bits, expected_bits = actual.view(np.uint32), expected.view(np.uint32)
    return {
        "shape": list(actual.shape),
        "equal_f32_bits": bool(np.array_equal(actual_bits, expected_bits)),
        "different_elements": int(np.count_nonzero(actual_bits != expected_bits)),
        "max_abs_difference": float(np.max(np.abs(actual.astype(np.float64) - expected))),
        # Mel coefficients are nonnegative, so unsigned F32 encodings are ordered.
        "max_ulp_difference": int(np.max(np.abs(actual_bits.astype(np.int64)
                                                - expected_bits.astype(np.int64)))),
    }


def write_coefficients(directory, extractor, checkpoint_document, openai_path):
    hf_bank = np.ascontiguousarray(extractor.mel_filters.T, dtype=np.float32)
    if hf_bank.shape != (80, 201):
        raise ValueError("the A1 coefficient fixture requires tiny.en's [80,201] mel bank")
    tensors = {"hf_mel_filters": torch.from_numpy(hf_bank),
               "openai_cpu_window": torch.hann_window(400, dtype=torch.float32)}
    checkpoint_comparison = None
    if checkpoint_document is not None:
        checkpoint_bank = np.asarray(checkpoint_document["mel_filters"], dtype=np.float32)
        checkpoint_comparison = compare_coefficients(checkpoint_bank, hf_bank)
        tensors["checkpoint_mel_filters"] = torch.from_numpy(np.ascontiguousarray(checkpoint_bank))
    # Keep an already saved checkpoint comparison intact when the self-contained
    # synthetic path is explicitly requested in the same output directory.
    report_stem = "coefficients" if checkpoint_document is not None else "coefficients-defaults"
    metadata = {
        "recipe": RECIPE, "torch": torch.__version__, "torch_git": torch.version.git_version,
        "transformers": transformers.__version__,
        "checkpoint": "openai/whisper-tiny.en" if checkpoint_document is not None else None,
        "checkpoint_revision": CHECKPOINT_REVISION if checkpoint_document is not None else None,
        "checkpoint_vs_hf": checkpoint_comparison,
        "configuration_source": "checkpoint preprocessor JSON" if checkpoint_document is not None else "explicit standard HF constructor parameters",
        "tensor_file": f"{report_stem}.safetensors",
        "selected_oracle": "unmodified installed HF WhisperFeatureExtractor",
        "hf_bank": "WhisperFeatureExtractor.mel_filters.T cast to F32; Slaney scale and normalization",
        "openai_window": "diagnostic torch.hann_window(400) created on CPU, matching OpenAI audio.py construction",
    }
    if openai_path is not None:
        with np.load(openai_path, allow_pickle=False) as archive:
            openai_bank = np.ascontiguousarray(archive["mel_80"], dtype=np.float32)
        tensors["openai_mel_filters"] = torch.from_numpy(openai_bank)
        metadata["openai_vs_hf"] = compare_coefficients(openai_bank, hf_bank)
        metadata["openai_revision"] = OPENAI_REVISION
        metadata["openai_source"] = (
            f"https://github.com/openai/whisper/blob/{OPENAI_REVISION}/whisper/assets/mel_filters.npz")
    directory.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(directory / metadata["tensor_file"]))
    (directory / f"{report_stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("WHISPER_MEL_COEFFICIENTS " + json.dumps(metadata, sort_keys=True), flush=True)
    return hf_bank, f"{report_stem}.json"


class ObserveFbank(TorchFunctionMode):
    """Pass through upstream Torch calls and retain their actual results."""

    def __init__(self, tensors, prefix, squeeze_batch):
        super().__init__()
        self.tensors = tensors
        self.prefix = prefix
        self.squeeze_batch = squeeze_batch
        self.captured = set()
        self.stft_input_stride = None

    def save(self, name, value):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"frontend observation {name} did not produce a tensor")
        if self.squeeze_batch and value.ndim >= 2 and value.shape[0] == 1:
            value = value[0]
        self.tensors[f"{self.prefix}.{name}"] = value.detach().cpu().contiguous().clone()
        self.captured.add(name)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = func.__name__
        if name == "hann_window":
            self.save("window", result)
        elif name == "stft":
            self.stft_input_stride = list(args[0].stride())
            self.save("padded_audio", args[0])
            self.save("stft_real", result.real)
            self.save("stft_imag", result.imag)
        elif name in ("abs", "absolute") and args[0].is_complex():
            self.save("magnitude", result)
        elif name in ("pow", "__pow__") and len(args) >= 2 and args[1] == 2:
            self.save("power", result)
        elif name in ("matmul", "__matmul__"):
            self.save("mel_filters", args[0])
            self.save("mel", result)
        elif name == "clamp":
            self.save("clamped_mel", result)
        elif name == "log10":
            self.save("log_mel", result)
        elif name == "maximum":
            self.save("clipped_log_mel", result)
        return result


def waveforms():
    generator = torch.Generator().manual_seed(20261125)
    boundary = torch.zeros(641, dtype=torch.float32)
    boundary[torch.tensor([0, 159, 199, 200, 640])] = torch.tensor([0.75, -0.5, 0.3, -0.125, 0.625])

    def tones(length):
        time = torch.arange(length, dtype=torch.float32) / 16000
        return (0.15 * torch.sin(2 * torch.pi * 440 * time)
                + 0.1 * torch.sin(2 * torch.pi * 333.25 * time + 0.3))

    backing = torch.randn(2, 1606, generator=generator) * 0.08
    backing[1] *= 0.001
    short = tones(16001) + 0.002 * torch.randn(16001, generator=generator)
    return [
        ("silence_short", torch.zeros(401), False),
        ("boundary_impulses", boundary, False),
        ("tones_nonhop", tones(801), False),
        ("noise_nonhop", torch.randn(1003, generator=generator) * 0.08, False),
        ("strided_noise", backing[0, ::2], False),
        ("strided_batch", backing[:, ::2], False),
        ("padded_short", short, True),
        ("exact_limit", tones(480000), True),
    ]


def write_reference(directory, extractor, hf_bank, device, coefficient_report):
    tensors = {"mel_filters": torch.from_numpy(hf_bank).clone()}
    cases = []
    with torch.inference_mode():
        for name, audio, bounded in waveforms():
            # NumPy preserves this source's stride. The donor itself chooses
            # whether its CPU/CUDA transfer retains that layout.
            waveform = audio.numpy()
            observer = ObserveFbank(tensors, name, squeeze_batch=bounded)
            with observer:
                if bounded:
                    prepared = extractor(
                        waveform, sampling_rate=16000, padding="max_length",
                        max_length=480000, truncation=False, do_normalize=False,
                        return_attention_mask=True, return_tensors="pt", device=device,
                    )
                    answer = prepared["input_features"]
                else:
                    answer = torch.from_numpy(extractor._torch_extract_fbank_features(waveform, device))
            observer.save("audio", audio)
            observer.save("input_features", answer)
            missing = set(STAGES) - observer.captured
            if missing:
                raise RuntimeError(f"actual HF frontend observation missed {name}: {sorted(missing)}")
            if any(tensors[f"{name}.{stage}"].dtype != torch.float32 for stage in STAGES):
                raise RuntimeError(f"frontend stage unexpectedly left F32: {name}")
            features = tensors[f"{name}.input_features"]
            expected_frames = 3000 if bounded else audio.shape[-1] // 160
            if tuple(features.shape[-2:]) != (80, expected_frames):
                raise RuntimeError(f"unexpected frontend dimensions for {name}: {tuple(features.shape)}")
            cases.append({
                "name": name, "bounded": bounded, "audio": f"{name}.audio",
                "input_samples": audio.shape[-1], "input_shape": list(audio.shape),
                "source_stride": list(audio.stride()), "stft_input_stride": observer.stft_input_stride,
                "retained_frames": expected_frames, "trace": STAGES,
                "input_features": f"{name}.input_features",
            })
            print(f"WHISPER_FRONTEND_REFERENCE {name}: {tuple(audio.shape)} -> {tuple(features.shape)}", flush=True)
    backend = "cuda" if device.startswith("cuda") else "cpu"
    tensor_file = f"reference-f32-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = {
        "recipe": RECIPE, "torch": torch.__version__, "torch_git": torch.version.git_version,
        "transformers": transformers.__version__, "device": device,
        "device_name": torch.cuda.get_device_name(torch.device(device)) if backend == "cuda" else "CPU",
        "dtype": "float32", "tensor_file": tensor_file, "cases": cases,
        "boundary": "unchanged HF WhisperFeatureExtractor and pass-through Torch observations",
        "source": "https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/whisper/feature_extraction_whisper.py",
        "window": "torch.hann_window(400) created on the selected backend; periodic=True",
        "stft": {"n_fft": 400, "hop_length": 160, "center": True, "pad_mode": "reflect",
                 "normalized": False, "onesided": True, "drop_final_time_frame": True},
        "mel_filters": "mel_filters", "coefficient_comparison": coefficient_report,
        "power": "actual Torch complex abs rounded to F32, then squared",
        "atol": 3e-5, "rtol": 3e-5,
    }
    (directory / f"reference-f32-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"WHISPER_FRONTEND_REFERENCE complete: {directory} ({backend})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    configuration = parser.add_mutually_exclusive_group(required=True)
    configuration.add_argument("--preprocessor-config", type=Path)
    configuration.add_argument("--defaults", action="store_true",
                               help="use explicit standard HF frontend parameters without a checkpoint or table comparison")
    parser.add_argument("--openai-mel-filters", type=Path)
    parser.add_argument("--coefficients-only", action="store_true")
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
    expected = {"feature_size": 80, "sampling_rate": 16000, "n_fft": 400,
                "hop_length": 160, "chunk_length": 30}
    if args.defaults:
        checkpoint_document = None
        extractor = WhisperFeatureExtractor(**expected)
    else:
        checkpoint_document = json.loads(args.preprocessor_config.read_text())
        if any(checkpoint_document.get(name) != value for name, value in expected.items()):
            parser.error("reference requires the selected tiny.en 80-bin/16-kHz/30-second processor")
        extractor = WhisperFeatureExtractor.from_pretrained(
            args.preprocessor_config.parent, local_files_only=True,
        )
    hf_bank, coefficient_report = write_coefficients(
        args.directory, extractor, checkpoint_document, args.openai_mel_filters)
    if not args.coefficients_only:
        write_reference(args.directory, extractor, hf_bank, args.device, coefficient_report)


if __name__ == "__main__":
    main()
