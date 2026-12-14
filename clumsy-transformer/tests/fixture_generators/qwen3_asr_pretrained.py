#!/usr/bin/env python3
"""Capture independent native-checkpoint ASR evidence with Transformers 5.20.1.

The caller supplies the pinned, unmodified checkpoint and provenance-recorded
speech files. This recipe never imports or executes the Rust implementation.
CUDA invocations must hold the checkout's cooperative device lock externally.
"""
import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration


def read_wave(path):
    with wave.open(str(path), "rb") as stream:
        assert stream.getnchannels() == 1 and stream.getsampwidth() == 2
        rate = stream.getframerate()
        audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    assert rate == 16000, "Supply provenance-recorded 16 kHz PCM16 reference speech"
    assert 0 < audio.size <= 480000 and np.isfinite(audio).all()
    return audio, rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--english", type=Path, required=True)
    parser.add_argument("--chinese", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert transformers.__version__ == "5.20.1"
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((args.assets / "reference.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(args.assets, local_files_only=True)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(args.assets,
        dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).eval().to("cuda")
    tensors, cases = {}, []
    requests = [("english_auto", args.english, None, None),
        ("chinese_auto", args.chinese, None, None),
        ("chinese_forced", args.chinese, "zh", "人工智能")]
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for name, path, language, prompt in requests:
            waveform, source_rate = read_wave(path)
            inputs = processor.apply_transcription_request(audio=waveform,
                language=language, prompt=prompt, return_tensors="pt",
                processor_kwargs={"audio_kwargs": {"sampling_rate": 16000, "device": "cuda"}})
            tensors[f"{name}.waveform"] = torch.from_numpy(waveform.copy())
            tensors[f"{name}.features"] = inputs.input_features[0].detach().float().cpu().contiguous()
            valid = int(inputs.input_features_mask.sum())
            inputs = inputs.to("cuda", dtype=torch.bfloat16)
            ids = inputs.input_ids
            audio = model.get_audio_features(input_features=inputs.input_features,
                input_features_mask=inputs.input_features_mask).pooler_output
            tensors[f"{name}.audio"] = audio.cpu().contiguous()
            embeddings = model.get_input_embeddings()(ids)
            embeddings[ids == model.config.audio_token_id] = audio
            tensors[f"{name}.embeddings"] = embeddings[0].cpu().contiguous()
            torch.cuda.synchronize()
            start = time.monotonic()
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=96)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            suffix = generated[0, ids.shape[1]:]
            parsed = processor.decode(suffix, return_format="parsed")
            if language is not None:
                parsed["language"] = "Chinese"
            teacher = model.get_input_embeddings()(generated[:, :-1])
            teacher[:, :ids.shape[1]] = embeddings
            logits = model(inputs_embeds=teacher, use_cache=False,
                logits_to_keep=suffix.numel()).logits[0]
            tensors[f"{name}.teacher_logits"] = logits.cpu().contiguous()
            case = dict(name=name, source=str(path), source_rate=source_rate,
                sample_rate=16000, samples=waveform.size, valid_frames=valid,
                audio_rows=audio.shape[0], language=language, prompt=prompt,
                prompt_ids=ids[0].tolist(), tokens=suffix.tolist(),
                text=parsed["transcription"], detected_language=parsed["language"],
                finish_reason="stop" if suffix[-1].item() in model.config.eos_token_id else "length",
                elapsed_seconds=elapsed)
            cases.append(case)
            print(json.dumps(case, ensure_ascii=False), flush=True)
    save_file(tensors, str(args.output / "reference-bf16-cuda.safetensors"))
    (args.output / "reference-bf16-cuda.json").write_text(json.dumps(dict(
        checkpoint=provenance["repo"], revision=provenance["revision"],
        transformers=transformers.__version__, torch=torch.__version__,
        tensor_file="reference-bf16-cuda.safetensors", cases=cases), ensure_ascii=False, indent=2)+"\n")
    print("QWEN3_ASR_PRETRAINED_REFERENCE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
