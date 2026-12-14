"""Actual pinned CustomVoice generation and F32 codec waveform references.

Uses unchanged donor classes. The seeded EOS case changes real checkpoint
weights to make EOS highest; HF's real processors must suppress it twice.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch
import torch
import transformers
from safetensors.torch import load_file, save_file
import qwen3_tts_custom_voice as voice
import qwen3_tts_codec as codec


def load_generator(config_module, model_module, directory, device):
    config = config_module.Qwen3TTSConfig.from_dict(json.loads((directory / "config.json").read_text()))
    model = model_module.Qwen3TTSForConditionalGeneration._from_config(
        config, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.load_state_dict(load_file(str(directory / "model.safetensors")), strict=True)
    model.eval().to(device)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    assert {b.dtype for name, b in model.named_buffers() if "inv_freq" in name} == {torch.float32}
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--codec-source", type=Path, required=True)
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--checkpoint", type=Path)
    selected.add_argument("--seeded-generator", type=Path)
    args = parser.parse_args()
    assert transformers.__version__ == "4.57.3"
    torch.manual_seed(20261124)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.directory.mkdir(parents=True, exist_ok=True)
    cfg, models = voice.donor(args.source)
    codec_cfg, codec_models = codec.donor(args.codec_source)
    if args.checkpoint:
        bundle = args.checkpoint
        code_config = json.loads((bundle / "speech_tokenizer/config.json").read_text())
        config = codec_cfg.Qwen3TTSTokenizerV2DecoderConfig(**code_config["decoder_config"])
        config._attn_implementation = "eager"
        decoder = codec_models.Qwen3TTSTokenizerV2Decoder(config).float().eval()
        state = load_file(str(bundle / "speech_tokenizer/model.safetensors"))
        decoder.load_state_dict({k.removeprefix("decoder."): v for k, v in state.items() if k.startswith("decoder.")}, strict=True)
        del state
        specifications = [("speech", bundle, 125)]
    else:
        bundle = args.directory / "model"
        bundle.mkdir(exist_ok=True)
        for name in ["config.json", "model.safetensors", "vocab.json", "merges.txt", "tokenizer_config.json"]:
            shutil.copyfile(args.seeded_generator / name, bundle / name)
        decoder, code_config = codec.seeded(codec_cfg, codec_models, bins=2048)
        nested = bundle / "speech_tokenizer"
        nested.mkdir(exist_ok=True)
        (nested / "config.json").write_text(json.dumps(code_config, indent=2)+"\n")
        save_file({"decoder."+name: voice.cpu(value) for name, value in decoder.state_dict().items()}, str(nested / "model.safetensors"))
        eos_bundle = args.directory / "eos-model"
        eos_bundle.mkdir(exist_ok=True)
        for name in ["config.json", "vocab.json", "merges.txt", "tokenizer_config.json"]:
            shutil.copyfile(bundle / name, eos_bundle / name)
        state = load_file(str(bundle / "model.safetensors"))
        for value in state.values(): value.zero_()
        state["talker.model.codec_embedding.weight"].fill_(1.)
        state["talker.model.norm.weight"].fill_(1.)
        config = json.loads((bundle / "config.json").read_text())
        state["talker.codec_head.weight"][0].fill_(1.)
        state["talker.codec_head.weight"][config["talker_config"]["codec_eos_token_id"]].fill_(2.)
        save_file(state, str(eos_bundle / "model.safetensors"))
        del state
        if not (eos_bundle / "speech_tokenizer").exists():
            (eos_bundle / "speech_tokenizer").symlink_to("../model/speech_tokenizer", target_is_directory=True)
        specifications = [("one", bundle, 1), ("two", bundle, 2),
                          ("eos", eos_bundle, 4), ("eos_at_limit", eos_bundle, 2)]
    decoder.to(args.device)
    assert {p.dtype for p in decoder.parameters()} == {torch.float32}
    tokenizer = transformers.Qwen2TokenizerFast.from_pretrained(bundle, local_files_only=True, fix_mistral_regex=False)
    text, speaker, language = "Hello, this is a speech test.", "ryan", "english"
    ids = tokenizer(f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt")["input_ids"].to(args.device)
    tensors, cases = {}, []
    from torch.nn.attention import SDPBackend, sdpa_kernel
    for name, checkpoint, limit in specifications:
        model = load_generator(cfg, models, checkpoint, args.device)
        observed = {}
        talker_inputs, talker_hidden, talker_logits, predictor_logits = [], [], [], []
        handles = []
        def input_hook(_module, _args, kwargs):
            talker_inputs.append(voice.cpu(kwargs["inputs_embeds"][0]))
        def hidden_hook(_module, _args, result):
            talker_hidden.append(voice.cpu(result.last_hidden_state[0, -1]))
        def logit_hook(_module, _args, result):
            talker_logits.append(voice.cpu(result[0, -1]))
        handles.append(model.talker.model.register_forward_pre_hook(input_hook, with_kwargs=True))
        handles.append(model.talker.model.register_forward_hook(hidden_hook))
        handles.append(model.talker.codec_head.register_forward_hook(logit_hook))
        for index, head in enumerate(model.talker.code_predictor.lm_head):
            def predictor_hook(_module, _args, result, index=index):
                assert index == len(predictor_logits) % 15
                predictor_logits.append(voice.cpu(result[0, -1]))
            handles.append(head.register_forward_hook(predictor_hook))
        original = model.talker.generate
        def capture(*a, **kw):
            output = original(*a, **kw)
            observed["sequence"] = output.sequences[0].tolist()
            return output
        start = time.monotonic()
        with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION if args.device == "cuda" else SDPBackend.MATH):
            with patch.object(model.talker, "generate", capture):
                codes, _ = model.generate(input_ids=[ids], speakers=[speaker], languages=[language],
                    non_streaming_mode=True, max_new_tokens=limit+1, do_sample=False,
                    top_k=50, top_p=1., temperature=.9, repetition_penalty=1.05,
                    subtalker_dosample=False, subtalker_top_k=50, subtalker_top_p=1., subtalker_temperature=.9)
            tokens = codes[0]
            assert tokens.ndim == 2 and tokens.shape[1] == 16 and 0 < len(tokens) <= limit
            waveform = decoder(tokens.T.unsqueeze(0))
            assert waveform.shape == (1, 1, len(tokens)*1920)
            assert waveform.dtype == torch.float32 and torch.isfinite(waveform).all()
        eos = model.config.talker_config.codec_eos_token_id
        reason = "stop" if observed["sequence"][-1] == eos and len(tokens) < limit else "length"
        for handle in handles: handle.remove()
        tensors[f"{name}.waveform"] = voice.cpu(waveform)
        tensors[f"{name}.codes"] = voice.cpu(tokens)
        for step, value in enumerate(talker_inputs): tensors[f"{name}.step_input.{step}"] = value
        tensors[f"{name}.talker_hidden"] = torch.stack(talker_hidden)
        tensors[f"{name}.talker_logits"] = torch.stack(talker_logits)
        tensors[f"{name}.predictor_logits"] = torch.stack(predictor_logits).reshape(-1, 15, 2048)
        cases.append(dict(name=name, checkpoint=str(checkpoint.resolve()), text=text, speaker=speaker,
            language=language, max_frames=limit, frames=len(tokens), finish_reason=reason,
            codes=tokens.tolist(), semantic_sequence=observed["sequence"], elapsed_seconds=time.monotonic()-start))
        print(f"TTS_SYNTHESIS_REFERENCE {name}: frames={len(tokens)} reason={reason} samples={waveform.numel()}", flush=True)
        del model
    tensor_file = f"reference-{args.device}.safetensors"
    save_file(tensors, str(args.directory / tensor_file))
    record = dict(source_revision=voice.REVISION, model_revision=voice.MODEL_REVISION,
        torch=torch.__version__, transformers=transformers.__version__, backend=args.device,
        generator_dtype="bfloat16", generator_attention="flash" if args.device == "cuda" else "math",
        codec_dtype="float32", codec_attention="eager", sample_rate=24000,
        source_mode="stock" if args.checkpoint else "seeded", tensor_file=tensor_file, cases=cases)
    (args.directory / f"reference-{args.device}.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    main()
