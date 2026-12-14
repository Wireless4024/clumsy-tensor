#!/usr/bin/env python3
"""Stage pinned, bounded Qwen3-TTS inputs for independent fixture producers.

Uses only Python's standard library. Downloads the exact source closure and
license plus four metadata/tokenizer files for each selected model. No model
weights, generated fixtures, Python packages or environment changes are made.

The destination must be new. A temporary sibling is published as one complete
directory only after every acquisition and provenance record succeeds:

  python qwen3_tts_sources.py --output PATH/tts-fixture-inputs

Resulting inputs:
  PATH/tts-fixture-inputs/talker-source
  PATH/tts-fixture-inputs/reference-source
  PATH/tts-fixture-inputs/voice-design-assets
  PATH/tts-fixture-inputs/base-assets

Speaker producer:
  python qwen3_tts_speaker.py \
      --source PATH/tts-fixture-inputs/reference-source --output FIXTURE \
      --device cpu --dtype bf16

VoiceDesign/Base producer (in the separate Transformers 4.57.3 environment):
  python qwen3_tts_voices.py \
      --source PATH/tts-fixture-inputs/talker-source \
      --inference-source PATH/tts-fixture-inputs/reference-source \
      --design-assets PATH/tts-fixture-inputs/voice-design-assets \
      --base-assets PATH/tts-fixture-inputs/base-assets \
      --helpers clumsy-transformer/tests/fixture_generators \
      --output FIXTURE --device cuda

Fixture execution retains the repository's shared device-lock requirements.
This acquisition script itself performs no model/device execution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen


REVISION = "022e286b98fbec7e1e916cb940cdf532cd9f488e"
REPOSITORY = "https://github.com/QwenLM/Qwen3-TTS"
RAW = f"https://raw.githubusercontent.com/QwenLM/Qwen3-TTS/{REVISION}"
SOURCE_LIMIT = 512 * 1024
ASSET_LIMIT = 8 * 1024 * 1024

# Complete closure imported by qwen3_tts_custom_voice.py::donor. The wrapper is
# additionally staged for unchanged AST-selected prompt formatting methods.
TREE_FILES = (
    "core/__init__.py",
    "core/models/configuration_qwen3_tts.py",
    "core/models/modeling_qwen3_tts.py",
    "inference/qwen3_tts_tokenizer.py",
    "core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py",
    "core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py",
    "core/tokenizer_25hz/configuration_qwen3_tts_tokenizer_v1.py",
    "core/tokenizer_25hz/modeling_qwen3_tts_tokenizer_v1.py",
    "core/tokenizer_25hz/vq/whisper_encoder.py",
    "core/tokenizer_25hz/vq/speech_vq.py",
    "core/tokenizer_25hz/vq/core_vq.py",
    "inference/qwen3_tts_model.py",
)
FLAT_ALIASES = {
    "configuration_qwen3_tts.py": "core/models/configuration_qwen3_tts.py",
    "modeling_qwen3_tts.py": "core/models/modeling_qwen3_tts.py",
    "qwen3_tts_model.py": "inference/qwen3_tts_model.py",
    "LICENSE": "LICENSE",
}
ASSET_FILES = ("config.json", "tokenizer_config.json", "vocab.json", "merges.txt")
MODELS = (
    (
        "voice-design-assets", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "5ecdb67327fd37bb2e042aab12ff7391903235d3", "voice_design",
    ),
    (
        "base-assets", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "5d83992436eae1d760afd27aff78a71d676296fc", "base",
    ),
)


def acquire(url: str, destination: Path, limit: int) -> dict:
    with urlopen(url, timeout=60) as response:
        length = response.headers.get("Content-Length")
        if length is not None and int(length) > limit:
            raise ValueError(f"file exceeds {limit}-byte acquisition bound: {url}")
        payload = response.read(limit + 1)
    if not payload or len(payload) > limit:
        raise ValueError(f"empty or oversized acquisition: {url}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return {"url": url, "bytes": len(payload)}


def write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def stage(output: Path) -> None:
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(
            f"{output} already exists; reuse the explicitly staged inputs "
            "or choose a new acquisition destination"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qwen3-tts-inputs-", dir=output.parent) as temporary:
        staged = Path(temporary) / "inputs"
        tree = staged / "talker-source"
        flat = staged / "reference-source"
        tree.mkdir(parents=True)
        flat.mkdir()
        source_origins = {}
        for relative in (*TREE_FILES, "LICENSE"):
            upstream = relative if relative == "LICENSE" else f"qwen_tts/{relative}"
            source_origins[relative] = acquire(f"{RAW}/{upstream}", tree / relative, SOURCE_LIMIT)
        flat_origins = {}
        for name, relative in FLAT_ALIASES.items():
            (flat / name).write_bytes((tree / relative).read_bytes())
            flat_origins[name] = dict(source_origins[relative], original=relative)

        asset_records = {}
        for directory, model, revision, kind in MODELS:
            destination = staged / directory
            origins = {}
            for filename in ASSET_FILES:
                url = f"https://huggingface.co/{model}/resolve/{revision}/{filename}"
                origins[filename] = acquire(url, destination / filename, ASSET_LIMIT)
            configuration = json.loads((destination / "config.json").read_text(encoding="utf-8"))
            if configuration.get("tts_model_type") != kind:
                raise ValueError(f"downloaded {model} config is not the expected {kind} model")
            for filename in ("tokenizer_config.json", "vocab.json"):
                json.loads((destination / filename).read_text(encoding="utf-8"))
            asset_records[directory] = {
                "source": model, "revision": revision, "files": origins,
            }

        # No acquisition record or visible output directory exists until all
        # required source and model metadata/tokenizer files have arrived.
        write_json(tree / "source-record.json", {
            "recipe": 1, "repository": REPOSITORY, "revision": REVISION,
            "files": source_origins,
        })
        write_json(flat / "source-record.json", {
            "recipe": 1, "repository": REPOSITORY, "github_commit": REVISION,
            "files": flat_origins,
        })
        for directory, record in asset_records.items():
            write_json(staged / directory / "source.json", record)
        write_json(staged / "inputs.json", {
            "recipe": 1,
            "source_revision": REVISION,
            "talker_source": "talker-source",
            "inference_source": "reference-source",
            "models": asset_records,
        })
        staged.rename(output)
    print(f"QWEN_TTS_INPUTS_COMPLETE {output} source_revision={REVISION}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new acquisition destination directory")
    stage(parser.parse_args().output)


if __name__ == "__main__":
    main()
