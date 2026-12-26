#!/usr/bin/env python3
"""Prepare tiny HF fixtures.

Pass fp8, multimodal, image-processors, vision, qwen3-5-peft, qwen3-5-mtp, qwen3-5-dspark, qwen3-5-yarn, smollm3-yarn, gemma4-yarn, qwen3-vl,
qwen3-vl-visual, qwen-image21-dit, qwen-image21-scheduler, qwen-image21-vae,
qwen-image21-cache, qwen-image21-pipeline, qwen-image21-edit-dit,
qwen-image21-edit-pipeline, whisper, whisper-frontend, whisper-serving,
qwen3-tts-codec, qwen3-tts-custom-voice, qwen3-tts-synthesis, rope-oracle, a Hub
URL, or a local model directory.
Whisper recipes never download pretrained weights; whisper-serving requires
--whisper-checkpoint with an existing local tiny.en snapshot. qwen3-5-peft
needs the peft package.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE / "fixtures" / "generated"
MODELS = {"smollm3": "HuggingFaceTB/SmolLM3-3B", "qwen3_5": "Qwen/Qwen3.5-0.8B"}
WHISPER_REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"
WHISPER_PROCESSOR_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "normalizer.json", "vocab.json", "merges.txt",
    "preprocessor_config.json",
)


def run(name, *args):
    command = [sys.executable, str(HERE / "fixture_generators" / f"{name}.py"), *map(str, args)]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def record(path, device, **metadata):
    packages = {p: importlib.metadata.version(p) for p in ("numpy", "torch", "transformers", "safetensors")}
    path.write_text(json.dumps({"python": sys.version, "packages": packages, "device": device, **metadata}, indent=2) + "\n")


def answer_keys(path):
    # Inspect the result header, not the weights or tensor payloads.
    if not path.is_file():
        return set()
    from safetensors import SafetensorError, safe_open
    try:
        with safe_open(path, framework="numpy") as answers:
            return set(answers.keys())
    except SafetensorError:
        return set()


def has_smollm3_training(directory):
    path = directory / "training.json"
    names = json.loads(path.read_text()).get("parameters", []) if path.is_file() else []
    keys = answer_keys(directory / "training.safetensors")
    roles = ("grad", "weight", "master", "exp_avg", "exp_avg_sq")
    return bool(names) and {"logits", "loss"} <= keys and all(
        f"{role}.{name}" in keys for name in names for role in roles)


def has_qwen_reference(directory, backend, *, trained=False):
    path = directory / f"reference-bf16-{backend}.json"
    metadata = json.loads(path.read_text()) if path.is_file() else {}
    if "continuation" not in metadata:
        return False
    if not all((directory / metadata.get(key, "")).is_file() for key in ("tensor_file", "trace_file")):
        return False
    if not trained:
        return True
    if "cached_chunk_reference" not in metadata or metadata.get("schedules", {}).get("cached") != [5, 1, 2]:
        return False
    keys = answer_keys(directory / metadata["tensor_file"])
    stock = {key for key in keys if key.startswith("cached.2.")}
    return "cached.2.logits" in stock and all(f"flash.{key}" in keys for key in stock)


def tiny():
    ROOT.mkdir(parents=True, exist_ok=True)
    visual = ROOT / "gemma4-image-smoke"
    if not all((visual / f).is_file() for f in ("model.safetensors", "config.json", "processor_config.json")):
        run("gemma_image_checkpoint", visual, "--smoke")
    if not (ROOT / "cpu.json").is_file():
        run("smollm3", "--fixture", ROOT / "smollm3")
        run("smollm3_mlp", "--model", ROOT / "smollm3", "--layer", "0",
            "--tokens", "1,7,13,4,9,2", "--lengths", "1,3,6", "--output", ROOT / "smollm3/mlp")
        for name in ("qwen3_5", "gemma4"):
            run(name, ROOT / name, "--create", "--device", "cpu")
        record(ROOT / "cpu.json", "cpu")
    elif not has_qwen_reference(ROOT / "qwen3_5", "cpu"):
        run("qwen3_5", ROOT / "qwen3_5", "--device", "cpu")
    cuda_ready = (ROOT / "cuda.json").is_file()
    qwen_ready = cuda_ready and has_qwen_reference(ROOT / "qwen3_5", "cuda")
    training_ready = cuda_ready and has_smollm3_training(ROOT / "smollm3")
    if qwen_ready and training_ready:
        print(f"Reusing HF fixtures: {ROOT}")
        return
    import torch
    if not torch.cuda.is_available():
        print("Tiny CPU checkpoints ready. Saved BF16 reference answers still need setup on an NVIDIA CUDA GPU.")
        return
    if not cuda_ready:
        run("smollm3", "--bf16-fixture", ROOT / "smollm3", "--device", "cuda:0",
            "--output", ROOT / "smollm3/reference-bf16-cuda.json")
    if not training_ready:
        run("smollm3", "--training-fixture", ROOT / "smollm3", "--device", "cuda:0",
            "--output", ROOT / "smollm3/training.json")
    if not qwen_ready:
        run("qwen3_5", ROOT / "qwen3_5", "--device", "cuda:0")
    if not cuda_ready:
        run("gemma4", ROOT / "gemma4", "--device", "cuda:0")
        record(ROOT / "cuda.json", torch.cuda.get_device_name(0))
    print(f"HF fixtures ready: {ROOT}")


def multimodal():
    """Separate completion records keep established text fixtures unchanged."""
    import torch
    source, scaled = ROOT / "multimodal" / "qwen3_5", ROOT / "multimodal" / "qwen3_5_yarn"
    # The last directory is the Qwen3.5 checkpoint again with YaRN rotations,
    # measured against the unscaled references written before it.
    for family, directory in (("qwen3_5", source), ("gemma4", ROOT / "multimodal" / "gemma4"), ("qwen3_5", scaled)):
        create = not all((directory / name).is_file() for name in ("config.json", "model.safetensors", "features.safetensors"))
        if create:
            # A recreated checkpoint invalidates every backend's completion
            # record, including CUDA when no GPU is available during this run,
            # and the scaled copy of it.
            for stale in {directory, scaled} if directory == source else {directory}:
                for backend in ("cpu", "cuda"):
                    (stale / f"reference-bf16-{backend}.json").unlink(missing_ok=True)
        origin = ["--yarn-of", source] if directory == scaled else ["--create"] if create else []
        for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
            if backend == "cuda" and not torch.cuda.is_available():
                continue
            record_path = directory / f"reference-bf16-{backend}.json"
            metadata = json.loads(record_path.read_text()) if record_path.is_file() else {}
            if not create and metadata.get("recipe") == 1 and (directory / metadata.get("tensor_file", "")).is_file():
                continue
            run("multimodal", directory, "--family", family, "--device", device, *origin)
            create = False
            origin = origin if directory == scaled else []


def full(source, parser):
    hub_prefix = "https://huggingface.co/"
    local = Path(source).expanduser()
    if not source.startswith(hub_prefix) and local.is_dir():
        if source.rstrip("/") in MODELS.values():
            parser.error(f"ambiguous checkpoint source: use ./{source} for local weights or {hub_prefix}{source} for the Hub")
        local = local.resolve()
        config = json.loads((local / "config.json").read_text())
        kind = config.get("text_config", config)["model_type"].removesuffix("_text")
        if kind not in MODELS:
            parser.error("local model must be SmolLM3 or Qwen3.5")
    else:
        repo = source.removeprefix(hub_prefix).rstrip("/")
        kind = next((k for k, v in MODELS.items() if v == repo), None)
        if kind is None:
            parser.error("supported Hub sources: " + ", ".join(MODELS.values()))
        local = None
    model = ROOT / MODELS[kind]
    output = ROOT / "references" / kind
    complete = output / "complete.json"
    previous = json.loads(complete.read_text()) if complete.is_file() else {}
    checkpoint = str(local or model.resolve())
    conflict = f"checkpoint source conflict for {model}; use the original source or prepare a new fixture"
    if model.is_symlink() and (local is None or not model.is_dir()):
        parser.error(conflict)
    if model.exists() and str(model.resolve()) != checkpoint:
        parser.error(conflict)
    if complete.exists() and (not model.is_dir() or previous.get("checkpoint", checkpoint) != checkpoint):
        parser.error(conflict)
    # A directory at the download destination is not itself evidence of Hub origin.
    hub_repo = MODELS[kind] if local is None else None
    if model.exists() and previous.get("hub_repo") != hub_repo:
        parser.error(conflict + "; for weights of unknown origin, pass their local directory")
    if local and not model.exists():
        model.parent.mkdir(parents=True, exist_ok=True)
        model.symlink_to(local, target_is_directory=True)
    if previous.get("checkpoint") == checkpoint and (kind != "qwen3_5" or has_qwen_reference(output, "cuda", trained=True)):
        print(f"Reusing full-model fixture: {model}")
        return
    import torch
    if not torch.cuda.is_available():
        parser.error("full-model reference generation requires CUDA PyTorch and an NVIDIA GPU")
    if not model.exists():
        from huggingface_hub import snapshot_download
        snapshot_download(MODELS[kind], local_dir=model,
                          allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model"])
    output.mkdir(parents=True, exist_ok=True)
    complete.unlink(missing_ok=True)
    if kind == "smollm3":
        run(kind, "--checkpoint", model, "--output", output, "--device", "cuda:0", "--bf16-attention")
    else:
        run(kind, model, "--output", output, "--device", "cuda:0",
            "--prompt", "The capital of France is the city of", "--continuation", " Paris")
    record(complete, torch.cuda.get_device_name(0), checkpoint=checkpoint, hub_repo=hub_repo)


def qwen3_5_peft():
    """Tiny Qwen3.5 logits under an adapter that PEFT saves and applies."""
    tiny()
    import torch
    directory = ROOT / "qwen3_5_peft"
    # The adapter and its answers belong to the tiny checkpoint as it is now,
    # so this small recipe rebuilds them instead of reusing a completion record.
    shutil.rmtree(directory, ignore_errors=True)
    devices = ["cpu", *(["cuda:0"] if torch.cuda.is_available() else [])]
    for device in devices:
        run("qwen3_5_peft", ROOT / "qwen3_5", "--output", directory, "--device", device)
    if "cuda:0" not in devices:
        print("PEFT adapter and CPU answers ready. The CUDA and HIP checks still need answers from an NVIDIA CUDA GPU.")


def qwen3_5_dspark():
    """Tiny seeded DSpark draft model for the tiny Qwen3.5 checkpoint, and PyTorch's training loss and gradients for it."""
    tiny()
    import torch
    directory = ROOT / "qwen3_5_dspark"
    shutil.rmtree(directory, ignore_errors=True)
    run("qwen3_5_dspark", ROOT / "qwen3_5", "--output", directory)
    # The reference belongs to the draft model as it is now, so it is rebuilt with it.
    reference = ROOT / "qwen3_5_dspark_training"
    shutil.rmtree(reference, ignore_errors=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    run("qwen3_5_dspark_training", directory, "--output", reference, "--device", device)
    record(reference / "reference.json", "cpu", bf16_device=device)


def text_yarn(family):
    """Apply YaRN to the seeded text checkpoint without changing its weights."""
    if family == "gemma4":
        if not (ROOT / family / "model.safetensors").exists():
            run("gemma4", ROOT / family, "--create", "--device", "cpu")
    elif family == "smollm3":
        if not (ROOT / family / "model.safetensors").exists():
            run("smollm3", "--fixture", ROOT / family)
    else:
        tiny()
    import torch
    devices = ["cpu", *(["cuda:0"] if torch.cuda.is_available() else [])]
    for kind in (("sliding_attention", "full_attention") if family == "gemma4" else (None,)):
        directory = ROOT / (f"{family}_yarn_{kind}" if kind else f"{family}_yarn")
        shutil.rmtree(directory, ignore_errors=True)
        for device in devices:
            run("text_yarn", ROOT / family, "--output", directory, "--device", device,
                *(["--gemma-kind", kind] if kind else []))
    if "cuda:0" not in devices:
        print("YaRN checkpoint and CPU answers ready. The CUDA and HIP checks still need answers from an NVIDIA CUDA GPU.")


def qwen3_5_mtp():
    """Tiny Qwen3.5 checkpoint with a multi-token prediction head, and the drafts PyTorch gives from it."""
    tiny()
    import torch
    directory = ROOT / "qwen3_5_mtp"
    # The head's checkpoint copies the tiny checkpoint as it is now, so this
    # small recipe rebuilds both instead of reusing a completion record.
    shutil.rmtree(directory, ignore_errors=True)
    devices = ["cpu", *(["cuda:0"] if torch.cuda.is_available() else [])]
    for device in devices:
        run("qwen3_5_mtp", ROOT / "qwen3_5", "--output", directory, "--device", device)
    if "cuda:0" not in devices:
        print("MTP checkpoint and CPU answers ready. The CUDA and HIP checks still need answers from an NVIDIA CUDA GPU.")


def vision():
    import torch
    for name, family, standardize in [("qwen3_5", "qwen3_5", False), ("gemma4", "gemma4", False), ("gemma4_standardize", "gemma4", True)]:
        directory = ROOT / "vision" / name
        processor = "preprocessor_config.json" if family == "qwen3_5" else "processor_config.json"
        create = not all((directory / name).is_file() for name in ("model.safetensors", "config.json", processor))
        if create:
            for backend in ("cpu", "cuda"):
                (directory / f"reference-bf16-{backend}.json").unlink(missing_ok=True)
        for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
            if backend == "cuda" and not torch.cuda.is_available():
                continue
            record = directory / f"reference-bf16-{backend}.json"
            metadata = json.loads(record.read_text()) if record.is_file() else {}
            if not create and metadata.get("recipe") == 2 and (directory / metadata.get("tensor_file", "")).is_file():
                continue
            run("vision", directory, "--family", family, "--device", device, *(["--create"] if create else []), *(["--standardize"] if standardize else []))
            create = False


def fp8():
    tiny()
    if not (ROOT / "cuda.json").is_file():
        raise RuntimeError("FP8 references require CUDA PyTorch and an NVIDIA GPU")
    output = ROOT / "fp8"
    output.mkdir(parents=True, exist_ok=True)
    for kind in ("e4", "e5"):
        metadata = output / f"{kind}-training.json"
        missing = [path for path in (metadata, metadata.with_suffix(".safetensors")) if not path.is_file()]
        if not missing:
            continue
        if len(missing) == 1:
            raise FileNotFoundError(f"Incomplete {kind} training fixture: missing {missing[0]}")
        run("smollm3", "--fp8-training-fixture", ROOT / "smollm3", "--fp8-format", kind,
            "--device", "cuda:0", "--output", metadata)
    if (output / "complete.json").is_file():
        print(f"Reusing FP8 fixtures: {output}")
        return
    exports = output / "exports"
    if not exports.is_dir():
        pending = output / "exports.pending"
        if pending.exists():
            shutil.rmtree(pending)
        run("fp8_exports", "--output", pending)
        pending.rename(exports)
    # Reuse the NN-owned compressor without regenerating its linear fixtures.
    sys.path.insert(0, str(HERE.parents[1] / "clumsy-nn/tests/fixture_generators"))
    from mxfp8 import SCHEMA, export_model
    mxfp8 = output / "mxfp8"
    mxfp8.mkdir(exist_ok=True)
    model_export = export_model(exports / "dense-bf16", mxfp8, "cuda:0")
    (mxfp8 / "manifest.json").write_text(json.dumps({"schema": SCHEMA, "model_export": model_export}, indent=2) + "\n")
    record(output / "complete.json", "cuda:0")


def qwen3_vl():
    """Seeded conditioning with actual 128-wide heads and official prompt assets."""
    import torch
    directory = ROOT / "qwen3_vl"
    marker = directory / "fixture.json"
    previous = json.loads(marker.read_text()) if marker.is_file() else {}
    create = previous.get("recipe") != 2 or not all(
        (directory / "text_encoder" / name).is_file() for name in ("config.json", "model.safetensors"))
    if create:
        for backend in ("cpu", "cuda"):
            (directory / f"reference-bf16-{backend}.json").unlink(missing_ok=True)
    for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
        if backend == "cuda" and not torch.cuda.is_available():
            continue
        record_path = directory / f"reference-bf16-{backend}.json"
        metadata = json.loads(record_path.read_text()) if record_path.is_file() else {}
        if not create and metadata.get("recipe") == 2 and (directory / metadata.get("tensor_file", "")).is_file():
            continue
        run("qwen3_vl", directory, "--device", device, *(["--create"] if create else []))
        create = False


def qwen_image21_dit():
    """Actual pinned Diffusers forward with seeded weights and no asset download."""
    import torch
    directory = ROOT / "qwen_image21_dit"
    marker = directory / "fixture.json"
    previous = json.loads(marker.read_text()) if marker.is_file() else {}
    create = previous.get("recipe") != 1 or not all(
        (directory / "transformer" / name).is_file()
        for name in ("config.json", "diffusion_pytorch_model.safetensors"))
    if create:
        for backend in ("cpu", "cuda"):
            (directory / f"reference-bf16-{backend}.json").unlink(missing_ok=True)
    for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
        if backend == "cuda" and not torch.cuda.is_available():
            continue
        record_path = directory / f"reference-bf16-{backend}.json"
        metadata = json.loads(record_path.read_text()) if record_path.is_file() else {}
        if not create and metadata.get("recipe") == 1 and metadata.get("attention_ops") and (
                directory / metadata.get("tensor_file", "")).is_file():
            continue
        run("qwen_image21_dit", directory, "--device", device, *(["--create"] if create else []))
        create = False


def qwen_image21_scheduler():
    """Actual pinned scheduler and a 40-step seeded no-CFG denoising reference."""
    import torch
    qwen_image21_dit()
    directory = ROOT / "qwen_image21_scheduler"
    for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
        if backend == "cuda" and not torch.cuda.is_available():
            continue
        record_path = directory / f"reference-{backend}.json"
        metadata = json.loads(record_path.read_text()) if record_path.is_file() else {}
        assets = ("scheduler/scheduler_config.json", "upstream/model_index.json",
                  "upstream/QWEN-RESEARCH-LICENSE", "upstream/DIFFUSERS-LICENSE")
        if metadata.get("recipe") == 1 and metadata.get("denoising", {}).get("use_kv_cache") is False and (
                directory / metadata.get("tensor_file", "")).is_file() and all(
                (directory / asset).is_file() for asset in assets):
            continue
        run("qwen_image21_scheduler", directory, "--dit-directory", ROOT / "qwen_image21_dit", "--device", device)


def qwen_image21_vae():
    """Actual pinned RGBA encoder/decoder and original-width attention."""
    import torch
    directory = ROOT / "qwen_image21_vae"
    marker = directory / "fixture.json"
    previous = json.loads(marker.read_text()) if marker.is_file() else {}
    assets = ("vae/config.json", "vae/diffusion_pytorch_model.safetensors",
              "vae-f32/config.json", "vae-f32/diffusion_pytorch_model.safetensors",
              "reference-vae/config.json", "reference-vae/diffusion_pytorch_model.safetensors",
              "wide-attention.safetensors", "upstream/config.json",
              "upstream/QWEN-RESEARCH-LICENSE", "upstream/DIFFUSERS-LICENSE")
    create = previous.get("recipe") != 1 or not all((directory / name).is_file() for name in assets)
    if create:
        for backend in ("cpu", "cuda"):
            (directory / f"reference-bf16-{backend}.json").unlink(missing_ok=True)
    for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
        if backend == "cuda" and not torch.cuda.is_available():
            continue
        record_path = directory / f"reference-bf16-{backend}.json"
        metadata = json.loads(record_path.read_text()) if record_path.is_file() else {}
        decoder_ready = not create and metadata.get("recipe") == 1 and metadata.get("attention_ops") and (
            directory / metadata.get("tensor_file", "")).is_file()
        encoder_path = directory / f"encoder-reference-bf16-{backend}.json"
        encoder = json.loads(encoder_path.read_text()) if encoder_path.is_file() else {}
        encoder_ready = not create and encoder.get("recipe") == 1 and encoder.get("attention_ops") and (
            directory / encoder.get("tensor_file", "")).is_file() and all(
                (directory / asset).is_file() for asset in (
                    "encoder/config.json", "encoder/diffusion_pytorch_model.safetensors",
                    "encoder-wide-attention.safetensors"))
        if decoder_ready and encoder_ready:
            continue
        options = ["--create"] if create else (["--encoder-only"] if decoder_ready else [])
        run("qwen_image21_vae", directory, "--device", device, *options)
        create = False


def qwen_image21_cache():
    """Actual pinned prefix extraction and target-only cached DiT calls."""
    import torch
    qwen_image21_scheduler()
    directory = ROOT / "qwen_image21_cache"
    for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
        if backend == "cuda" and not torch.cuda.is_available():
            continue
        record_path = directory / f"reference-bf16-{backend}.json"
        metadata = json.loads(record_path.read_text()) if record_path.is_file() else {}
        if (metadata.get("recipe") == 1 and metadata.get("attention_ops")
                and metadata.get("denoising", {}).get("use_kv_cache") is True) and (
                directory / metadata.get("tensor_file", "")).is_file():
            continue
        run("qwen_image21_cache", directory, "--dit-directory", ROOT / "qwen_image21_dit",
            "--scheduler-directory", ROOT / "qwen_image21_scheduler", "--device", device)


def qwen_image21_pipeline():
    """Actual full prompt-to-RGBA call using the seeded compatible components."""
    import torch
    qwen3_vl()
    qwen_image21_scheduler()
    qwen_image21_vae()
    directory = ROOT / "qwen_image21_pipeline"
    for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
        if backend == "cuda" and not torch.cuda.is_available():
            continue
        # The combined answer depends on several independently prepared inputs.
        # This small recipe regenerates it instead of reusing a stale completion
        # marker after any component has been recreated.
        run("qwen_image21_pipeline", directory, "--components", ROOT, "--device", device)


def qwen3_vl_visual():
    """Seeded single-image MRoPE/DeepStack and actual Image 2.1 prompt reference."""
    import torch
    qwen3_vl()
    directory = ROOT / "qwen3_vl_visual"
    create = not all((directory / name).is_file() for name in (
        "text_encoder/config.json", "text_encoder/model.safetensors",
        "processor/preprocessor_config.json"))
    for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
        if backend == "cuda" and not torch.cuda.is_available():
            continue
        record_path = directory / f"reference-bf16-{backend}.json"
        metadata = json.loads(record_path.read_text()) if record_path.is_file() else {}
        if not create and metadata.get("recipe") == 2 and (directory / metadata.get("tensor_file", "")).is_file():
            continue
        run("qwen3_vl_visual", directory, "--device", device,
            "--processor", ROOT / "qwen3_vl/processor",
            "--pipeline", ROOT / "qwen3_vl/reference-pipeline.py", *(["--create"] if create else []))
        create = False


def qwen_image21_edit_dit():
    """Actual reference-block extraction and target-only cached DiT calls."""
    import torch
    qwen_image21_dit()
    directory = ROOT / "qwen_image21_edit_dit"
    for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
        if backend == "cuda" and not torch.cuda.is_available():
            continue
        record_path = directory / f"reference-bf16-{backend}.json"
        metadata = json.loads(record_path.read_text()) if record_path.is_file() else {}
        if metadata.get("recipe") == 2 and metadata.get("attention_ops") and (
                directory / metadata.get("tensor_file", "")).is_file():
            continue
        run("qwen_image21_edit_dit", directory, "--dit-directory", ROOT / "qwen_image21_dit", "--device", device)


def qwen_image21_edit_pipeline():
    """Actual full one- and two-reference prompt-to-RGBA edits."""
    import torch
    qwen3_vl_visual()
    qwen_image21_scheduler()
    qwen_image21_vae()
    directory = ROOT / "qwen_image21_edit_pipeline"
    for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
        if backend == "cuda" and not torch.cuda.is_available():
            continue
        run("qwen_image21_edit_pipeline", directory, "--components", ROOT, "--device", device)
        run("qwen_image21_edit_pipeline", directory, "--components", ROOT, "--device", device, "--multiple")


def has_whisper_reference(directory, backend, *, frontend):
    path = directory / f"reference-f32-{backend}.json"
    metadata = json.loads(path.read_text()) if path.is_file() else {}
    ready = (
        metadata.get("recipe") == (1 if frontend else 2)
        and metadata.get("dtype") == "float32"
        and metadata.get("transformers") == "5.20.1"
        and metadata.get("torch", "").startswith("2.13.0")
        and metadata.get("device", "").split(":")[0] == backend
        and metadata.get("atol") == metadata.get("rtol") == 3e-5
        and bool(metadata.get("cases"))
        and (directory / metadata.get("tensor_file", "")).is_file()
    )
    if not ready:
        return False
    if frontend:
        comparison = directory / metadata.get("coefficient_comparison", "")
        return comparison.is_file() and comparison.with_suffix(".safetensors").is_file()
    return metadata.get("seed") == 20261124 and metadata.get("attention") == "eager"


def whisper(*, frontend=False):
    """Independent F32 CPU/CUDA answers; reuse complete evidence without imports."""
    directory = ROOT / ("whisper_frontend" if frontend else "whisper")
    assets = () if frontend else ("config.json", "generation_config.json", "model.safetensors", "features.safetensors")
    create = not all((directory / name).is_file() for name in assets)
    if create:
        # Recreating the shared checkpoint invalidates both backend records.
        for backend in ("cpu", "cuda"):
            (directory / f"reference-f32-{backend}.json").unlink(missing_ok=True)
    for backend, device in (("cpu", "cpu"), ("cuda", "cuda:0")):
        if not create and has_whisper_reference(directory, backend, frontend=frontend):
            print(f"Reusing Whisper {'frontend' if frontend else 'model'} {backend} fixture: {directory}")
            continue
        if backend == "cuda":
            import torch
            if not torch.cuda.is_available():
                print("Whisper CPU fixtures ready; CUDA answers still require CUDA PyTorch and an NVIDIA GPU.")
                continue
        if frontend:
            run("whisper_frontend", directory, "--defaults", "--device", device)
        else:
            run("whisper_model", directory, "--device", device, *(["--create"] if create else []))
            create = False


def whisper_serving(snapshot, parser):
    """Synthetic serving weights with explicitly supplied, local tokenizer assets."""
    if snapshot is None:
        parser.error("whisper-serving requires --whisper-checkpoint /path/to/local/tiny.en/snapshot; no download is performed")
    snapshot = snapshot.expanduser().resolve()
    required = ("config.json", "generation_config.json", "README.md", *WHISPER_PROCESSOR_FILES)
    missing = [name for name in required if not (snapshot / name).is_file()]
    if missing:
        parser.error(f"local Whisper snapshot is missing required assets: {', '.join(missing)}")
    directory = ROOT / "whisper-serving"
    marker = directory / "fixture.json"
    metadata = json.loads(marker.read_text()) if marker.is_file() else {}
    outputs = ("config.json", "generation_config.json", "model.safetensors", "SOURCE_MODEL_CARD.md", *WHISPER_PROCESSOR_FILES)
    if (metadata.get("recipe") == 1 and metadata.get("source_revision") == WHISPER_REVISION
            and metadata.get("source_snapshot") == str(snapshot)
            and metadata.get("transformers") == "5.20.1"
            and metadata.get("torch", "").startswith("2.13.0")
            and metadata.get("dtype") == "float32"
            and metadata.get("max_new_tokens") == 2
            and metadata.get("expected_greedy_tokens") == [0, 0]
            and metadata.get("expected_finish_reason") == "length"
            and all((directory / name).is_file() for name in outputs)):
        print(f"Reusing synthetic Whisper serving fixture: {directory}")
        return
    run("whisper_serving", "--snapshot", snapshot, "--output", directory)


def qwen3_tts_codec():
    if importlib.metadata.version("transformers") != "4.57.3":
        raise RuntimeError("qwen3-tts-codec needs a separate Transformers 4.57.3 reference environment; see MANUAL_TESTS.md")
    import torch
    directory = ROOT / "qwen3_tts_codec"
    run("qwen3_tts_codec", "--device", "cpu", "--output", directory)
    if torch.cuda.is_available():
        run("qwen3_tts_codec", "--device", "cuda", "--output", directory)


def qwen3_tts_custom_voice(synthesis=False):
    if importlib.metadata.version("transformers") != "4.57.3":
        raise RuntimeError("Qwen3-TTS needs a separate Transformers 4.57.3 reference environment; see MANUAL_TESTS.md")
    import torch
    directory = ROOT / "qwen3_tts_custom_voice"
    for device in ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]:
        run("qwen3_tts_custom_voice", directory, "--device", device)
        if synthesis:
            run("qwen3_tts_synthesis", ROOT / "qwen3_tts_synthesis", "--device", device,
                "--source", directory / "upstream",
                "--codec-source", ROOT / "qwen3_tts_codec" / "upstream",
                "--seeded-generator", directory / "model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="fp8, multimodal, image-processors, vision, rope-oracle, qwen3-5-peft, qwen3-5-mtp, qwen3-5-dspark, qwen3-5-yarn, smollm3-yarn, gemma4-yarn, qwen3-vl, qwen3-vl-visual, qwen-image21-dit, qwen-image21-scheduler, qwen-image21-vae, qwen-image21-cache, qwen-image21-pipeline, qwen-image21-edit-dit, qwen-image21-edit-pipeline, whisper, whisper-frontend, whisper-serving, qwen3-tts-codec, qwen3-tts-custom-voice, qwen3-tts-synthesis, a model URL, or an existing local model directory")
    parser.add_argument("--whisper-checkpoint", type=Path,
                        help="existing local tiny.en snapshot used only for whisper-serving tokenizer/configuration assets")
    args = parser.parse_args()
    source = args.source
    if args.whisper_checkpoint is not None and source != "whisper-serving":
        parser.error("--whisper-checkpoint is only used with whisper-serving")
    if source == "fp8":
        fp8()
    elif source == "multimodal":
        multimodal()
    elif source == "image-processors":
        run("image_processors", ROOT / "image_processors")
    elif source == "vision":
        vision()
    elif source == "rope-oracle":
        run("rope_oracle", HERE / "fixtures" / "rope_oracle.json")
    elif source == "qwen3-5-peft":
        qwen3_5_peft()
    elif source == "qwen3-5-mtp":
        qwen3_5_mtp()
    elif source == "qwen3-5-dspark":
        qwen3_5_dspark()
    elif source in ("qwen3-5-yarn", "smollm3-yarn", "gemma4-yarn"):
        text_yarn(source.removesuffix("-yarn").replace("qwen3-5", "qwen3_5"))
    elif source == "qwen3-vl":
        qwen3_vl()
    elif source == "qwen-image21-dit":
        qwen_image21_dit()
    elif source == "qwen-image21-scheduler":
        qwen_image21_scheduler()
    elif source == "qwen-image21-vae":
        qwen_image21_vae()
    elif source == "qwen-image21-cache":
        qwen_image21_cache()
    elif source == "qwen-image21-pipeline":
        qwen_image21_pipeline()
    elif source == "qwen3-vl-visual":
        qwen3_vl_visual()
    elif source == "qwen-image21-edit-dit":
        qwen_image21_edit_dit()
    elif source == "qwen-image21-edit-pipeline":
        qwen_image21_edit_pipeline()
    elif source == "whisper":
        whisper()
    elif source == "whisper-frontend":
        whisper(frontend=True)
    elif source == "whisper-serving":
        whisper_serving(args.whisper_checkpoint, parser)
    elif source == "qwen3-tts-codec":
        qwen3_tts_codec()
    elif source == "qwen3-tts-custom-voice":
        qwen3_tts_custom_voice()
    elif source == "qwen3-tts-synthesis":
        qwen3_tts_custom_voice(synthesis=True)
    elif source:
        full(source, parser)
    else:
        tiny()


if __name__ == "__main__":
    main()
