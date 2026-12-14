#!/usr/bin/env python3
"""Save a bounded real tiny.en frontend, encoder, teacher and greedy reference.

Uses a local pinned HF snapshot and mono 16-kHz PCM16 WAV. All model/frontend
arithmetic and generation processors are the actual installed HF implementation.
No checkpoint, audio, dependency or tokenizer asset is fetched by this script.
"""
import argparse
import copy
import json
from pathlib import Path
import resource
import time
import wave

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoProcessor, WhisperForConditionalGeneration


REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"
PREFIX = [50257, 50362]
EOS = 50256


def read_audio(path):
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getcomptype()) != (
                16000, 1, 2, "NONE"):
            raise ValueError("reference requires uncompressed mono16kHz PCM16 WAV")
        count = source.getnframes()
        if not 1 <= count <= 480000:
            raise ValueError("reference audio must contain 1–480000 samples")
        pcm = source.readframes(count)
    if len(pcm) != count * 2:
        raise ValueError("WAV ended before its declared sample count")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    if transformers.__version__ != "5.20.1" or not torch.__version__.startswith("2.13.0"):
        parser.error("reference requires the inspected Transformers5.20.1/PyTorch2.13.0 donor")
    if args.device != "cpu" and not args.device.startswith("cuda"):
        parser.error("select --device cpu or cuda[:index]")
    cuda = args.device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA reference requested but unavailable")
    if not 1 <= args.max_new_tokens <= 446:
        parser.error("--max-new-tokens plus the two-token prefix must not exceed448")
    torch.set_num_threads(1)
    if cuda:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def synchronize():
        if cuda:
            torch.cuda.synchronize(torch.device(args.device))

    def timed(call):
        synchronize()
        started = time.perf_counter()
        result = call()
        synchronize()
        return result, time.perf_counter() - started

    provenance = json.loads(args.provenance.read_text())
    waveform = read_audio(args.audio)
    if waveform.size != provenance["samples"] or provenance["sample_rate"] != 16000:
        raise ValueError("WAV geometry disagrees with its saved source provenance")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model_and_loading, loading_seconds = timed(lambda: WhisperForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager",
        local_files_only=True, output_loading_info=True,
    ))
    model, loading = model_and_loading
    if any(loading[key] for key in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys")):
        raise RuntimeError(f"incomplete or unexpected checkpoint load: {loading}")
    model, placement_seconds = timed(lambda: model.to(args.device).eval())
    config = model.config
    if (config.d_model, config.encoder_layers, config.decoder_layers, config.num_mel_bins,
            config.max_source_positions, config.max_target_positions, config.vocab_size) != (
                384, 4, 4, 80, 1500, 448, 51864):
        raise ValueError("qualification requires the selected actual tiny.en geometry")
    if model.proj_out.weight is not model.model.decoder.embed_tokens.weight:
        raise RuntimeError("selected checkpoint did not retain tied output embeddings")
    generation_config = copy.deepcopy(model.generation_config)
    if generation_config.is_multilingual or generation_config.eos_token_id != EOS:
        raise ValueError("qualification requires English-only tiny.en and its normal EOS")
    if generation_config.forced_decoder_ids != [[1, PREFIX[1]]]:
        raise ValueError("selected checkpoint's no-timestamps control prefix changed")
    if generation_config.begin_suppress_tokens != [220, EOS] or not generation_config.suppress_tokens:
        raise ValueError("selected checkpoint's normal suppression policy is missing")
    # Preserve checkpoint control/suppression fields; only bound the supported
    # deterministic single-segment path and disable the separately deferred KV cache.
    generation_options = {
        "do_sample": False, "num_beams": 1, "return_timestamps": False,
        "temperature": 0.0, "max_new_tokens": args.max_new_tokens,
        "use_cache": False, "return_dict_in_generate": True,
        "output_scores": True, "output_logits": True,
        "condition_on_prev_tokens": False,
    }
    if cuda:
        torch.cuda.reset_peak_memory_stats(torch.device(args.device))
    tensors = {"audio": torch.from_numpy(waveform).contiguous()}

    def save(name, value):
        if value.ndim >= 2 and value.shape[0] == 1:
            value = value[0]
        tensors[name] = value.detach().cpu().contiguous().clone()

    with torch.inference_mode():
        prepared, frontend_seconds = timed(lambda: processor.feature_extractor(
            waveform, sampling_rate=16000, padding="max_length", max_length=480000,
            truncation=False, do_normalize=False, return_attention_mask=True,
            return_tensors="pt", device=args.device,
        ))
        features = prepared["input_features"].to(args.device)
        if tuple(features.shape) != (1, 80, 3000) or features.dtype != torch.float32:
            raise RuntimeError("actual HF frontend returned unexpected tiny.en input features")
        save("input_features", features)
        encoder_output, encoder_seconds = timed(lambda: model.model.encoder(features, return_dict=True))
        save("encoder_hidden_states", encoder_output.last_hidden_state)
        teacher_text = provenance["reference_transcript"]
        labels = processor.tokenizer.encode(teacher_text, add_special_tokens=False) + [EOS]
        teacher_tokens = PREFIX + labels[:-1]
        if len(teacher_tokens) > config.max_target_positions:
            raise ValueError("human transcript exceeds the selected decoder context")
        handle = model.model.decoder.layer_norm.register_forward_hook(
            lambda _, inputs, output: save("teacher.decoder_hidden_states", output))
        try:
            teacher, teacher_seconds = timed(lambda: model(
                encoder_outputs=encoder_output,
                decoder_input_ids=torch.tensor([teacher_tokens], dtype=torch.long, device=args.device),
                use_cache=False, return_dict=True,
            ))
        finally:
            handle.remove()
        save("teacher.logits", teacher.logits)
        del teacher
        generation, generation_seconds = timed(lambda: model.generate(
            input_features=features, encoder_outputs=encoder_output,
            attention_mask=prepared["attention_mask"].to(args.device),
            generation_config=copy.deepcopy(generation_config), **generation_options,
        ))
        raw_sequence = generation.sequences[0].tolist()
        if raw_sequence[:2] != PREFIX:
            raise RuntimeError(f"actual HF raw generation prefix changed: {raw_sequence[:2]}")
        generated = raw_sequence[2:]
        if len(generation.scores) != len(generated) or len(generation.logits) != len(generated):
            raise RuntimeError("raw generated sequence and saved generation scores have different lengths")
        tensors["generation.logits"] = torch.stack([row[0].detach().cpu() for row in generation.logits]).contiguous()
        tensors["generation.scores"] = torch.stack([row[0].detach().cpu() for row in generation.scores]).contiguous()

    eos_reached = bool(generated and generated[-1] == EOS)
    if EOS in generated[:-1]:
        raise RuntimeError("unexpected nonterminal EOS in raw single-example HF generation")
    decoded = processor.tokenizer.decode(raw_sequence, skip_special_tokens=True)
    raw_decoded = processor.tokenizer.decode(raw_sequence, skip_special_tokens=False)
    normalized_source = processor.tokenizer.normalize(provenance["reference_transcript"])
    normalized_output = processor.tokenizer.normalize(decoded)
    backend = "cuda" if cuda else "cpu"
    tensor_file = f"reference-f32-{backend}.safetensors"
    metadata = {
        "recipe": 1, "source_model": str(args.model.resolve()), "checkpoint_revision": REVISION,
        "torch": torch.__version__, "torch_git": torch.version.git_version,
        "transformers": transformers.__version__, "device": args.device,
        "device_name": torch.cuda.get_device_name(torch.device(args.device)) if cuda else "CPU",
        "dtype": "float32", "attention": "eager", "use_cache": False,
        "tensor_file": tensor_file, "audio_source": provenance,
        "processor": type(processor).__name__, "feature_extractor": type(processor.feature_extractor).__name__,
        "decoder_prefix": PREFIX, "teacher_text": teacher_text,
        "teacher_tokens": teacher_tokens, "teacher_targets": [PREFIX[1]] + labels,
        "raw_sequence": raw_sequence, "generated_tokens": generated,
        "raw_decoded_text": raw_decoded, "text": decoded,
        "eos_reached": eos_reached, "finish_reason": "eos" if eos_reached else "length",
        "normalized_source": normalized_source, "normalized_output": normalized_output,
        "normalized_matches_source": normalized_source == normalized_output,
        "generation_options": generation_options,
        "suppress_tokens": generation_config.suppress_tokens,
        "begin_suppress_tokens": generation_config.begin_suppress_tokens,
        "seconds": {"model_load_cpu": loading_seconds, "model_placement": placement_seconds,
                    "frontend": frontend_seconds, "encoder": encoder_seconds,
                    "teacher_decoder": teacher_seconds, "greedy_decoder": generation_seconds},
        "timing_scope": "single observed execution; generation includes raw score/logit retention and device readbacks",
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(torch.device(args.device)) if cuda else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(torch.device(args.device)) if cuda else None,
        "atol": 3e-5, "rtol": 3e-5,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output / tensor_file))
    (args.output / f"reference-f32-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("WHISPER_PRETRAINED_REFERENCE " + json.dumps({
        "output": str(args.output), "device": args.device, "text": decoded,
        "raw_sequence": raw_sequence, "eos_reached": eos_reached,
        "normalized_matches_source": normalized_source == normalized_output,
        "seconds": metadata["seconds"], "peak_process_rss_bytes": metadata["peak_process_rss_bytes"],
        "peak_cuda_allocated_bytes": metadata["peak_cuda_allocated_bytes"],
    }), flush=True)
    if not eos_reached:
        raise RuntimeError("actual HF decoding hit the selected token bound before EOS; evidence was saved")


if __name__ == "__main__":
    main()
