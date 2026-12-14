#!/usr/bin/env python3
"""Independent native HF ASR frontend/prompt fixtures; no trained weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoProcessor
from whisper_frontend import ObserveFbank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert transformers.__version__ == "5.20.1"
    args.output.mkdir(parents=True, exist_ok=True)
    reference = json.loads((args.assets / "reference.json").read_text())
    processor = AutoProcessor.from_pretrained(args.assets, local_files_only=True)
    tensors, cases = {}, []
    rng = np.random.default_rng(20261126)
    controls = {"audio_kwargs": {"sampling_rate":16000, "device":"cuda"}, "return_tensors":"pt"}
    for count in (1,7999,8000,8001,15999,16000,16001,127999,128000,128001,480000):
        name = f"samples_{count}"
        audio = (rng.normal(size=count)*0.03).astype(np.float32)
        if count == 1:
            audio[:] = 0
        tensors[f"{name}.waveform"] = torch.from_numpy(audio)
        observed = {}
        with ObserveFbank(observed, name, True):
            inputs = processor.apply_transcription_request(audio, processor_kwargs=controls)
        for key, field in [("features","input_features"), ("mask","input_features_mask"), ("prompt_ids","input_ids")]:
            tensors[f"{name}.{key}"] = inputs[field][0].contiguous()
        if count in (8001,16000):
            tensors.update(observed)
        cases.append(dict(name=name, samples=count, valid_frames=int(inputs.input_features_mask.sum()),
            mel_frames=inputs.input_features.shape[-1],
            audio_tokens=int((inputs.input_ids==151676).sum()), prompt_ids=inputs.input_ids[0].tolist()))
        print(json.dumps(dict(name=name, valid_frames=cases[-1]["valid_frames"])), flush=True)
    for language in ("en","th"):
        inputs = processor.apply_transcription_request(np.zeros(8001,dtype=np.float32),
            language=language, prompt="Clumsy Tensor", processor_kwargs=controls)
        cases.append(dict(name=f"forced_{language}", language=language, context="Clumsy Tensor",
            prompt_ids=inputs.input_ids[0].tolist(),
            decoded_prompt=processor.tokenizer.decode(inputs.input_ids[0],skip_special_tokens=False)))
    save_file(tensors, str(args.output / "frontend-reference.safetensors"))
    marker = processor.tokenizer.convert_tokens_to_ids("<asr_text>")
    (args.output / "frontend-reference.json").write_text(json.dumps(dict(
        transformers=transformers.__version__,torch=torch.__version__,device=torch.cuda.get_device_name(),
        checkpoint=reference,cases=cases,delimiter_id=marker,
        delimiter_special=marker in processor.tokenizer.all_special_ids),indent=2)+"\n")
    print("QWEN3_ASR_FRONTEND_REFERENCE_COMPLETE",flush=True)


if __name__ == "__main__":
    main()
