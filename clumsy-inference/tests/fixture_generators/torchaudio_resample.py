#!/usr/bin/env python3
"""Generate independent WAV-ingress goldens with actual TorchAudio v2.9.1 source.

Fetch functional.py and LICENSE from https://github.com/pytorch/audio/tree/v2.9.1
into local scratch. Pass --source functional.py; no compiled torchaudio import is
needed. Only original AST imports, _CPU and the three resample functions execute.
Requires PyTorch. The production Rust resampler is not imported or translated.
"""
import argparse
import ast
import json
import math
from pathlib import Path
import struct
import wave

import torch


def donor(path):
    tree = ast.parse(path.read_text())
    names = {"_get_sinc_resample_kernel", "_apply_sinc_resample_kernel", "resample"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Import) and all(x.name in {"math", "warnings", "torch"} for x in node.names):
            nodes.append(node)
        elif isinstance(node, ast.ImportFrom) and node.module in {"typing", "torch"}:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "_CPU" for x in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            nodes.append(node)
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["resample"]


def wav_f32(path, samples, rate):
    payload = struct.pack(f"<{len(samples)}f", *samples)
    header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(payload), b"WAVE", b"fmt ", 16,
                         3, 1, rate, rate * 4, 4, 32, b"data", len(payload))
    path.write_bytes(header + payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--speech-output-dir", type=Path)
    parser.add_argument("--speech-license", help="License supplied by the caller; not inferred from audio")
    parser.add_argument("--speech-attribution", help="Source attribution supplied by the caller")
    args = parser.parse_args()
    torch.set_num_threads(1)
    # F64 coefficients, accumulation and scalar target-length calculation.
    # TorchAudio's F32 default scalar can round a rational length down before ceil.
    torch.set_default_dtype(torch.float64)
    resample = donor(args.source)
    cases = []

    def add(name, rate, values):
        source = torch.tensor(values, dtype=torch.float32).double()
        raw = resample(source, rate, 16000, lowpass_filter_width=6, rolloff=0.99,
                       resampling_method="sinc_interp_hann")
        expected = raw.clamp(-1, 1).float()
        count = (len(values) * 16000 + rate - 1) // rate
        assert expected.numel() == count
        cases.append(dict(name=name, sample_rate=rate, target_sample_rate=16000,
                          source=source.tolist(), expected=expected.tolist(), expected_length=count,
                          unsaturated_min=raw.min().item(), unsaturated_max=raw.max().item(),
                          clipped_samples=((raw < -1) | (raw > 1)).sum().item()))

    for rate in [8000, 11025, 16000, 24000, 44100, 48000]:
        for length in [1, 2, 3, 67]:
            add(f"asymmetric-{rate}-{length}", rate, [((i * 37 + 19) % 97 - 48) / 64 for i in range(length)])
        add(f"silence-{rate}", rate, [0.] * 17)
        add(f"dc-{rate}", rate, [0.25] * 67)
        add(f"first-impulse-{rate}", rate, [0.75] + [0.] * 66)
        add(f"last-impulse-{rate}", rate, [0.] * 66 + [-0.75])
    # Exercise every rational phase and more than one full input-stride block.
    for rate in [11025, 44100]:
        add(f"complete-phase-cycles-{rate}", rate, [((i * 37 + 19) % 97 - 48) / 64 for i in range(1001)])
    add("mixed-tone-24000", 24000, [0.4 * math.sin(2 * math.pi * 1000 * i / 24000)
                                  + 0.4 * math.sin(2 * math.pi * 10000 * i / 24000) for i in range(241)])
    for rate in [24000, 48000]:
        add(f"overshoot-{rate}", rate, [-0.99] * 64 + [0.99] * 65)
        assert cases[-1]["clipped_samples"] > 0
    provenance = dict(donor="TorchAudio v2.9.1",
                      source="https://github.com/pytorch/audio/blob/v2.9.1/src/torchaudio/functional/functional.py",
                      license="BSD-2-Clause; see LICENSE-TORCHAUDIO",
                      torch=torch.__version__, device="cpu", dtype="float64 from exact float32 input",
                      default_scalar_dtype="float64", lowpass_filter_width=6, rolloff=0.99,
                      resampling_method="sinc_interp_hann", postprocessing="saturate [-1,1], cast float32",
                      omitted="Coprime dense donor kernels can allocate gigabytes; integer length/bounds tested separately.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(schema_version=1, provenance=provenance, cases=cases), indent=2) + "\n")
    print(json.dumps(dict(cases=len(cases), samples=sum(x["expected_length"] for x in cases),
                          clipped=sum(x["clipped_samples"] for x in cases))))
    if args.speech:
        assert args.speech_output_dir
        with wave.open(str(args.speech), "rb") as f:
            assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000)
            source = torch.tensor(struct.unpack(f"<{f.getnframes()}h", f.readframes(f.getnframes())), dtype=torch.float64) / 32768
        args.speech_output_dir.mkdir(parents=True, exist_ok=True)
        for rate in [24000, 48000]:
            native = resample(source, 16000, rate).clamp(-1, 1).float()
            normalized = resample(native.double(), rate, 16000).clamp(-1, 1).float()
            wav_f32(args.speech_output_dir / f"speech-{rate}.wav", native.tolist(), rate)
            wav_f32(args.speech_output_dir / f"speech-{rate}-reference-16000.wav", normalized.tolist(), 16000)
        (args.speech_output_dir / "provenance.json").write_text(json.dumps(dict(reference=provenance,
            speech_source=str(args.speech), source_samples=source.numel(), source_rate=16000,
            speech_license=args.speech_license, speech_attribution=args.speech_attribution,
            conversions=[24000, 48000]), indent=2) + "\n")


if __name__ == "__main__":
    main()
