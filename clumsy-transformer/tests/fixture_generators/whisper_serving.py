#!/usr/bin/env python3
"""Create a tiny-width genuine HF Whisper checkpoint for HTTP ownership tests.

The checkpoint retains standard English token/audio/context geometry, but has
zero synthetic parameters and makes no speech-accuracy claim. Bound requests to
two output tokens; generation is intentionally allowed to finish by length.
"""
import argparse
import json
from pathlib import Path
import shutil

import torch
import transformers
from transformers import GenerationConfig, WhisperConfig, WhisperForConditionalGeneration


REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"
PROCESSOR_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "normalizer.json", "vocab.json", "merges.txt",
                   "preprocessor_config.json"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if transformers.__version__ != "5.20.1" or not torch.__version__.startswith("2.13.0"):
        parser.error("requires the inspected Transformers 5.20.1 / PyTorch 2.13.0 donor")
    torch.set_num_threads(1)
    config = WhisperConfig.from_pretrained(args.snapshot, local_files_only=True)
    if (config.vocab_size, config.num_mel_bins, config.max_source_positions,
            config.max_target_positions) != (51864, 80, 1500, 448):
        parser.error("source must be the selected standard tiny.en checkpoint")
    config.d_model = 16
    config.encoder_layers = config.decoder_layers = 1
    config.encoder_attention_heads = config.decoder_attention_heads = 1
    config.encoder_ffn_dim = config.decoder_ffn_dim = 32
    config.use_cache = False
    config._attn_implementation = "eager"
    config._name_or_path = "synthetic-whisper-serving-fixture"
    model = WhisperForConditionalGeneration(config).float().eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name != "model.encoder.embed_positions.weight":
                parameter.zero_()
    model.generation_config = GenerationConfig.from_pretrained(args.snapshot, local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    for name in PROCESSOR_FILES:
        shutil.copy2(args.snapshot / name, args.output / name)
    shutil.copy2(args.snapshot / "README.md", args.output / "SOURCE_MODEL_CARD.md")
    metadata = {
        "recipe": 1, "torch": torch.__version__, "transformers": transformers.__version__,
        "source_processor": "openai/whisper-tiny.en", "source_revision": REVISION,
        "source_snapshot": str(args.snapshot.resolve()),
        "purpose": "two-token HTTP loading/admission/cancellation/retry ownership checks; no accuracy claim",
        "weights": "locally initialized actual HF model, then zeroed except canonical sinusoidal audio positions",
        "dtype": "float32", "d_model": 16, "encoder_layers": 1, "decoder_layers": 1,
        "max_new_tokens": 2, "expected_greedy_tokens": [0, 0], "expected_finish_reason": "length",
        "processor_assets": PROCESSOR_FILES,
    }
    (args.output / "fixture.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"output": str(args.output.resolve()), **metadata}, indent=2), flush=True)


if __name__ == "__main__":
    main()
