#!/usr/bin/env python3
"""Independent Qwen3-ASR fixtures from unmodified Transformers 5.20.1.

Seeded tiny model boundaries and a zero-weight serving checkpoint share the
stock processor assets. No pretrained weight payload is read by this recipe.
Run external CUDA references under the checkout's cooperative device lock.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration


def tiny_config(stock, serving=False):
    config = copy.deepcopy(stock)
    config["audio_config"].update(d_model=32, encoder_layers=2,
        encoder_attention_heads=4, num_key_value_heads=4, encoder_ffn_dim=64,
        downsample_hidden_size=4, output_dim=32)
    config["text_config"].update(hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=2048, layer_types=["full_attention"]*2)
    if not serving:
        config.update(audio_token_id=120, pad_token_id=2, eos_token_id=[1, 2])
        config["text_config"]["vocab_size"] = 128
    return Qwen3ASRConfig.from_dict(config)


def model_for(config):
    return Qwen3ASRForConditionalGeneration._from_config(
        config, dtype=torch.bfloat16, attn_implementation="sdpa").eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()
    if transformers.__version__ != "5.20.1":
        raise RuntimeError("Use the qualified Transformers 5.20.1 reference environment")
    args.output.mkdir(parents=True, exist_ok=True)
    stock = json.loads((args.assets / "config.json").read_text())
    provenance = json.loads((args.assets / "reference.json").read_text())
    torch.manual_seed(20261126)
    model = model_for(tiny_config(stock))
    with torch.no_grad():
        for index, (name, parameter) in enumerate(model.named_parameters()):
            if name.endswith("bias"):
                parameter.copy_(torch.linspace(-0.02, 0.02, parameter.numel()).reshape_as(parameter)
                                + (index % 5 - 2)*0.002)
            elif name.endswith("norm.weight") or name.endswith("layer_norm.weight"):
                parameter.add_(torch.linspace(-0.05, 0.05, parameter.numel()).reshape_as(parameter))
    checkpoint = args.output / "model"
    model.save_pretrained(checkpoint, safe_serialization=True)
    model.to(args.device)
    tensors, cases = {}, []
    generator = torch.Generator().manual_seed(20261127)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION if args.device == "cuda" else SDPBackend.MATH):
        for valid in [7, 8, 9, 99, 100, 101, 799, 800, 801]:
            name = f"frames_{valid}"
            frames = ((valid+99)//100)*100
            features = torch.zeros(1, 128, frames, dtype=torch.bfloat16)
            features[:, :, :valid] = (torch.randn(1, 128, valid, generator=generator)*0.2).bfloat16()
            mask = torch.zeros(1, frames, dtype=torch.long, device=args.device)
            mask[:, :valid] = 1
            tensors[f"{name}.features"] = features[0].clone()
            features = features.to(args.device)
            trace, handles = [], []

            def save(key, value):
                tensors[f"{name}.{key}"] = value.detach().contiguous().cpu().clone()
                trace.append(key)

            def hook(module, key, before=False):
                if before:
                    handles.append(module.register_forward_pre_hook(lambda _, inputs: save(key, inputs[0])))
                else:
                    handles.append(module.register_forward_hook(lambda _, inputs, value:
                        save(key, value[0] if isinstance(value, tuple) else value)))

            encoder = model.model.audio_tower
            for index in range(1, 4):
                def chunk_hook(_, inputs, value, index=index):
                    for chunk in range(value.shape[0]):
                        save(f"chunk.{chunk}.conv{index}", value[chunk:chunk+1])
                handles.append(getattr(encoder, f"conv2d{index}").register_forward_hook(chunk_hook))
            def flatten_hook(_, inputs):
                for chunk in range(inputs[0].shape[0]):
                    save(f"chunk.{chunk}.flatten", inputs[0][chunk])
            handles.append(encoder.conv_out.register_forward_pre_hook(flatten_hook))
            def projection_hook(_, inputs, value):
                for chunk in range(value.shape[0]):
                    save(f"chunk.{chunk}.projection", value[chunk])
            handles.append(encoder.conv_out.register_forward_hook(projection_hook))
            hook(encoder.layers[0].self_attn_layer_norm, "packed", True)
            for index, layer in enumerate(encoder.layers):
                for key in ["self_attn_layer_norm", "final_layer_norm", "fc1", "fc2"]:
                    hook(getattr(layer, key), f"layers.{index}.{key}")
                for key in ["q_proj", "k_proj", "v_proj", "out_proj"]:
                    hook(getattr(layer.self_attn, key), f"layers.{index}.self_attn.{key}")
                hook(layer.self_attn.out_proj, f"layers.{index}.self_attn.attention", True)
                hook(layer.fc2, f"layers.{index}.activation", True)
                hook(layer, f"layers.{index}")
            hook(encoder.ln_post, "ln_post")
            hook(model.model.multi_modal_projector.linear_1, "projector.linear_1")
            hook(model.model.multi_modal_projector.linear_2, "projector.activation", True)
            hook(model.model.multi_modal_projector.linear_2, "projector.linear_2")
            audio = model.get_audio_features(input_features=features, input_features_mask=mask).pooler_output
            for handle in handles:
                handle.remove()
            rows = 13*(valid//100) + ((valid % 100)+7)//8
            assert audio.shape == (rows, 32)
            ids = torch.tensor([[4]+[120]*rows+[5, 6]], device=args.device)
            embeds = model.get_input_embeddings()(ids)
            embeds[:, 1:1+rows] = audio
            tensors[f"{name}.tokens"] = ids[0].cpu().contiguous()
            tensors[f"{name}.embeddings"] = embeds[0].cpu().contiguous()
            logits = model(inputs_embeds=embeds, use_cache=False).logits[0]
            tensors[f"{name}.logits"] = logits.cpu().contiguous()
            cached = model(inputs_embeds=embeds, use_cache=True)
            appended = []
            for token in [27, 31]:
                cached = model(input_ids=torch.tensor([[token]], device=args.device),
                    past_key_values=cached.past_key_values, use_cache=True)
                appended.append(cached.logits[0])
            following = torch.cat(appended)
            tensors[f"{name}.append_logits"] = following.cpu().contiguous()
            cases.append(dict(name=name, valid_frames=valid, rows=rows, trace=trace,
                labels=[(i*17+23) % 128 for i in range(ids.shape[1])]))
            print(json.dumps(dict(case=name, rows=rows, boundaries=len(trace))), flush=True)

        # A complete second window supplies a detectable attention contribution.
        # The tiny std=.02 CNN attenuates ordinary input changes below BF16
        # position/LN rounding, so this structural probe uses a larger signal.
        # The unwindowed negative control must demonstrate cross-window leakage.
        features = (torch.randn(1, 128, 1600, generator=generator)*0.2).bfloat16().to(args.device)
        changed = features.clone()
        changed[:, :, 800:] += (torch.randn(1, 128, 800, generator=generator)*4096).bfloat16().to(args.device)
        mask = torch.ones(1, 1600, dtype=torch.long, device=args.device)
        def encode(value, unwindowed=False):
            kwargs = dict(cu_seqlens=torch.tensor([0, 208], dtype=torch.int32, device=args.device),
                max_seqlen=208) if unwindowed else {}
            return model.get_audio_features(input_features=value, input_features_mask=mask, **kwargs).pooler_output
        audio, changed_audio = encode(features), encode(changed)
        assert torch.equal(audio[:104], changed_audio[:104]), "reference mixes attention windows"
        assert not torch.equal(audio[104:], changed_audio[104:]), "window probe is numerically invisible"
        full, changed_full = encode(features, True), encode(changed, True)
        assert not torch.equal(full[:104], changed_full[:104]), "negative control cannot detect full attention"
        for name, value in [("window.features", features[0]), ("window.audio", audio),
                ("window_changed.features", changed[0]), ("window_changed.audio", changed_audio)]:
            tensors[name] = value.cpu().contiguous()

    tensor_file = f"reference-bf16-{args.device}.safetensors"
    save_file(tensors, str(args.output / tensor_file))
    (args.output / f"reference-bf16-{args.device}.json").write_text(json.dumps(dict(
        transformers=transformers.__version__, torch=torch.__version__, device=args.device,
        dtype="bfloat16", seed=20261126, tensor_file=tensor_file, cases=cases,
        source_processor=provenance["repo"], source_revision=provenance["revision"],
        window_probe=dict(valid_frames=1600, rows=208, boundary=104, perturbation_scale=4096,
            unwindowed_negative_control=True)), indent=2)+"\n")

    serving = args.output / "serving"
    serving_model = model_for(tiny_config(stock, serving=True))
    with torch.no_grad():
        for parameter in serving_model.parameters():
            parameter.zero_()
    serving_model.save_pretrained(serving, safe_serialization=True)
    for filename in ["processor_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja"]:
        shutil.copyfile(args.assets / filename, serving / filename)
    (serving / "generation_config.json").write_text(json.dumps(dict(do_sample=False,
        eos_token_id=stock["eos_token_id"], pad_token_id=stock["pad_token_id"], max_new_tokens=512), indent=2)+"\n")
    (serving / "reference.json").write_text(json.dumps(dict(source_processor=provenance["repo"],
        source_revision=provenance["revision"], producer="qwen3_asr.py", weights="synthetic zero BF16"), indent=2)+"\n")
    print("QWEN3_ASR_REFERENCE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
