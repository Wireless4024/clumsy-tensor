"""BF16 references from unchanged pinned Qwen3-TTS CustomVoice classes.

Use the separate Transformers 4.57.3 environment. The actual donor constructor
keeps BF16 parameters and F32 rotary buffers. CUDA explicitly selects Flash SDPA.
Namespace shells bypass application initializers only; real codec modules import
transitively, but no audio encoder/decoder or application model is instantiated.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import json
from pathlib import Path
import shutil
import sys
import types
from unittest.mock import patch
from urllib.request import urlopen

import torch
import transformers
from safetensors.torch import load_file, save_file

REVISION = "022e286b98fbec7e1e916cb940cdf532cd9f488e"
MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
MODEL_REVISION = "85e237c12c027371202489a0ec509ded67b5e4b5"
FILES = [
    "core/__init__.py", "core/models/configuration_qwen3_tts.py",
    "core/models/modeling_qwen3_tts.py", "inference/qwen3_tts_tokenizer.py",
    "core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py",
    "core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py",
    "core/tokenizer_25hz/configuration_qwen3_tts_tokenizer_v1.py",
    "core/tokenizer_25hz/modeling_qwen3_tts_tokenizer_v1.py",
    "core/tokenizer_25hz/vq/whisper_encoder.py", "core/tokenizer_25hz/vq/speech_vq.py",
    "core/tokenizer_25hz/vq/core_vq.py",
]


def shell(name, path):
    module = types.ModuleType(name)
    module.__package__ = name
    module.__path__ = [str(path)]
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    sys.modules[name] = module
    return module


def donor(root):
    for relative in FILES + ["LICENSE"]:
        path = root / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            upstream = relative if relative == "LICENSE" else "qwen_tts/" + relative
            with urlopen(f"https://raw.githubusercontent.com/QwenLM/Qwen3-TTS/{REVISION}/{upstream}", timeout=60) as response:
                path.write_bytes(response.read())
    shell("_qwen3_tts_reference", root)
    core = importlib.import_module("_qwen3_tts_reference.core")
    core.models = shell("_qwen3_tts_reference.core.models", root / "core/models")
    return (
        importlib.import_module("_qwen3_tts_reference.core.models.configuration_qwen3_tts"),
        importlib.import_module("_qwen3_tts_reference.core.models.modeling_qwen3_tts"),
    )


def assets(root):
    root.mkdir(parents=True, exist_ok=True)
    for name in ["config.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        path = root / name
        if not path.exists():
            with urlopen(f"https://huggingface.co/{MODEL}/resolve/{MODEL_REVISION}/{name}", timeout=60) as response:
                path.write_bytes(response.read())


def cpu(value):
    return value.detach().cpu().contiguous().clone()


def projection_trace(model, run):
    """Observe the donor's predictor projection, including its identity case."""
    observed = {}

    def before(_module, arguments):
        observed["input"] = cpu(arguments[0][0])

    def after(_module, _arguments, result):
        observed["projected_input"] = cpu(result[0])

    projection = model.talker.code_predictor.small_to_mtp_projection
    handles = [projection.register_forward_pre_hook(before), projection.register_forward_hook(after)]
    try:
        result = run()
    finally:
        for handle in handles:
            handle.remove()
    if set(observed) != {"input", "projected_input"}:
        raise ValueError("predictor resize projection was not observed")
    return result, observed


def trace_stack(stack, modeling, run, is_talker):
    trace, handles = {}, []
    def save(name, value):
        trace[name] = cpu(value[0])
    for name, module in stack.named_modules():
        if isinstance(module, (torch.nn.Linear, modeling.Qwen3TTSRMSNorm)) or (
            name.startswith("layers.") and name.count(".") == 1
        ):
            def record(_module, _args, result, name=name):
                save(name, result if isinstance(result, torch.Tensor) else result[0])
            handles.append(module.register_forward_hook(record))
        if name.endswith("self_attn.o_proj"):
            def attention(_module, args, name=name):
                save(name.removesuffix("o_proj") + "attention", args[0].reshape(1, -1, stack.config.num_attention_heads, stack.config.head_dim))
            handles.append(module.register_forward_pre_hook(attention))
    handles.append(stack.norm.register_forward_pre_hook(lambda _module, args: save("pre_norm", args[0])))
    function = "apply_multimodal_rotary_pos_emb" if is_talker else "apply_rotary_pos_emb"
    original = getattr(modeling, function)
    layer = 0
    def rotary(q, k, cos, sin, *args, **kwargs):
        nonlocal layer
        result = original(q, k, cos, sin, *args, **kwargs)
        save(f"layers.{layer}.self_attn.rotary_q", result[0].transpose(1, 2))
        save(f"layers.{layer}.self_attn.rotary_k", result[1].transpose(1, 2))
        half = stack.config.head_dim // 2
        if is_talker:
            cos, sin = cos[0], sin[0]
        save("rotary.cos", cos[..., :half].unsqueeze(-2))
        save("rotary.sin", sin[..., :half].unsqueeze(-2))
        layer += 1
        return result
    try:
        with patch.object(modeling, function, rotary):
            result = run()
    finally:
        for handle in handles:
            handle.remove()
    return result, trace


def fixed_frame_gradients(model, metadata, saved, destination):
    """Differentiate the donor's prompt assembly and both stacks, without sampling."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    assert metadata["source_mode"] == "seeded" and metadata["source_revision"] == REVISION
    assert metadata["backend"] == "cuda" and metadata["sdpa_backend"] == "flash"
    assert metadata["torch"] == torch.__version__ and metadata["transformers"] == transformers.__version__
    prompt = next(p for p in metadata["prompts"] if p["name"] == "prompt0")
    frame = next(p for p in metadata["predictor_cases"] if p["name"] == "frame")
    ids = torch.tensor([prompt["tokens"]], device="cuda")
    codes = torch.tensor([frame["codes"]], device="cuda")

    class PrefillReady(Exception):
        pass

    def stop_before_sampling(*, inputs_embeds, attention_mask, **kwargs):
        raise PrefillReady(inputs_embeds, attention_mask)

    # Only the outer generation wrapper disables autograd for prompt assembly.
    # Stop at its handoff to the sampler; do not reconstruct embeddings from saved rows.
    with patch.object(model.talker, "generate", stop_before_sampling):
        try:
            model.generate.__wrapped__(model, input_ids=[ids], speakers=[prompt["speaker"]],
                                       languages=[prompt["language"]], non_streaming_mode=True)
        except PrefillReady as handoff:
            embeddings, mask = handoff.args
        else:
            raise ValueError("donor did not reach the talker prefill")

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        hidden = model.talker.model(inputs_embeds=embeddings, attention_mask=mask,
                                    use_cache=False, return_dict=True).last_hidden_state
        logits = model.talker.codec_head(hidden)
        residual, _ = model.talker.forward_sub_talker_finetune(codes, hidden[:, -1])
        for actual, key in [(embeddings, "prompt0.input"), (hidden, "prompt.norm"),
                            (logits, "prompt.logits"), (residual, "frame.logits")]:
            torch.testing.assert_close(cpu(actual[0]), saved[key], atol=0, rtol=0, msg=key)
        ce = torch.nn.functional.cross_entropy
        loss = ce(logits[:, -1].float(), codes[:, 0]) + ce(residual[0].float(), codes[0, 1:])
        loss.backward()
    grads = {}
    for name, param in model.named_parameters():
        if name == "talker.code_predictor.model.codec_embedding.14.weight":
            assert param.grad is None  # c15 is only a target.
            continue
        assert param.grad is not None and param.grad.dtype == torch.bfloat16, name
        grad = cpu(param.grad)
        assert grad.isfinite().all() and grad.any(), name
        grads[name] = grad
    assert len(grads) == 98
    save_file(grads, str(destination))
    print(f"TTS_BACKWARD prompt0/frame loss={loss.item():.9f} named_gradients={len(grads)} "
          f"forward=exact output={destination}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gradient-output", type=Path,
                        help="only differentiate an existing seeded CUDA fixture; write gradients here")
    args = parser.parse_args()
    if args.gradient_output:
        if args.device != "cuda" or args.checkpoint:
            parser.error("--gradient-output uses the seeded fixture's own checkpoint and CUDA")
        args.checkpoint = args.directory / "model"
    assert transformers.__version__ == "4.57.3"
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    source = args.source or directory / "upstream"
    configuration, modeling = donor(source)
    asset_path = args.assets or args.checkpoint or directory / "assets"
    assets(asset_path)
    original_config = json.loads((asset_path / "config.json").read_text())
    config_json = json.loads(json.dumps(original_config))
    torch.set_num_threads(6)
    torch.manual_seed(20261124)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.checkpoint is None:
        talker = config_json["talker_config"]
        for stack in [talker, talker["code_predictor_config"]]:
            stack.update(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         max_position_embeddings=256, attention_bias=True,
                         layer_types=["full_attention"] * 2)
        talker["text_hidden_size"] = 64
        talker["rope_scaling"]["mrope_section"] = [4, 2, 2]
    cfg = configuration.Qwen3TTSConfig.from_dict(config_json)
    model = modeling.Qwen3TTSForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    checkpoint = args.checkpoint or directory / "model"
    if args.checkpoint is None:
        checkpoint.mkdir(exist_ok=True)
        with torch.no_grad():
            for name, value in model.named_parameters():
                if name.endswith("bias"):
                    value.normal_(0., .07)
                elif "norm" in name:
                    value.uniform_(.8, 1.2)
                elif "embedding" in name:
                    value.normal_(0., .3)
        save_file({name: cpu(value) for name, value in model.state_dict().items()}, str(checkpoint / "model.safetensors"))
        (checkpoint / "config.json").write_text(json.dumps(config_json, indent=2)+"\n")
        for name in ["vocab.json", "merges.txt", "tokenizer_config.json"]:
            shutil.copyfile(asset_path / name, checkpoint / name)
    state = load_file(str(checkpoint / "model.safetensors"))
    assert {value.dtype for value in state.values()} == {torch.bfloat16}
    model.load_state_dict(state, strict=True)
    del state
    model.eval().to(args.device)
    assert {value.dtype for value in model.parameters()} == {torch.bfloat16}
    rotary_dtypes = {name: str(value.dtype) for name, value in model.named_buffers() if "inv_freq" in name}
    assert rotary_dtypes and set(rotary_dtypes.values()) == {"torch.float32"}
    if args.gradient_output:
        metadata = json.loads((directory / "reference-bf16-cuda.json").read_text())
        fixed_frame_gradients(model, metadata, load_file(directory / metadata["tensor_file"]), args.gradient_output)
        return
    # This reproduces the normal Qwen Hub-ID route. HF4.57.3 applies an unrelated
    # Mistral regex patch to local Qwen config files when that flag is true.
    tokenizer = transformers.Qwen2TokenizerFast.from_pretrained(asset_path, local_files_only=True, fix_mistral_regex=False)
    tokenizer.save_pretrained(directory / "processor")
    tensors, prompts, talker_cases, predictor_cases = {}, [], [], []
    def store_trace(name, trace):
        for key, value in trace.items():
            tensors[f"{name}.{key}"] = value
    from torch.nn.attention import SDPBackend, sdpa_kernel
    context = sdpa_kernel(SDPBackend.FLASH_ATTENTION if args.device == "cuda" else SDPBackend.MATH)
    with torch.inference_mode(), context:
        prompt_inputs = []
        specifications = [("Hello, this is a speech test.", "ryan", "english"),
                          ("你好，我叫小明。", "eric", "auto"),
                          ("แมวสีส้ม 🐈", "aiden", "auto")]
        for index, (text, speaker, language) in enumerate(specifications):
            name = f"prompt{index}"
            wrapped = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
            ids = tokenizer(wrapped, return_tensors="pt")["input_ids"].to(args.device)
            captured = {}
            def capture(_module, _args, kwargs):
                value = kwargs.get("inputs_embeds")
                if not captured and value is not None and value.shape[1] > 1:
                    for key in ["inputs_embeds", "attention_mask", "tts_pad_embed", "trailing_text_hidden"]:
                        captured[key] = kwargs[key].detach().clone()
                return None
            handle = model.talker.register_forward_pre_hook(capture, with_kwargs=True)
            try:
                codes, hiddens = model.generate(input_ids=[ids], speakers=[speaker], languages=[language],
                    non_streaming_mode=True, max_new_tokens=3, do_sample=False,
                    top_k=50, top_p=1., temperature=.9, repetition_penalty=1.05,
                    subtalker_dosample=False, subtalker_top_k=50, subtalker_top_p=1., subtalker_temperature=.9)
            finally:
                handle.remove()
            assert bool(captured["attention_mask"].all())
            assert torch.equal(captured["tts_pad_embed"], captured["trailing_text_hidden"])
            tensors[f"{name}.input"] = cpu(captured["inputs_embeds"][0])
            tensors[f"{name}.pad"] = cpu(captured["tts_pad_embed"][0])
            tensors[f"{name}.codes"] = cpu(codes[0])
            tensors[f"{name}.generation_hidden"] = cpu(hiddens[0])
            prompts.append(dict(name=name, text=text, speaker=speaker, language=language, tokens=ids[0].tolist()))
            prompt_inputs.append(captured["inputs_embeds"])
            print(f"TTS_REFERENCE {name} device={args.device} tokens={ids.shape[1]} positions={captured['inputs_embeds'].shape[1]} frames={codes[0].shape[0]}", flush=True)
        inputs = [("prompt", prompt_inputs[0]),
                  ("one", model.talker.get_input_embeddings()(torch.tensor([[37]], device=args.device))),
                  ("nine", model.talker.get_input_embeddings()(torch.tensor([[37 + 113*i for i in range(9)]], device=args.device)))]
        for name, value in inputs:
            # A 2D all-valid mask explicitly identifies an unpadded sequence.
            # HF4.57.3 otherwise constructs a packed-sequence 4D mask whenever
            # positions are present without a cache, preventing Flash dispatch.
            mask = torch.ones(value.shape[:2], dtype=torch.long, device=args.device)
            output, trace = trace_stack(model.talker.model, modeling,
                lambda: model.talker.model(inputs_embeds=value, attention_mask=mask, use_cache=False, return_dict=True), True)
            trace["logits"] = cpu(model.talker.codec_head(output.last_hidden_state)[0])
            store_trace(name, trace)
            tensors[f"{name}.input"] = cpu(value[0])
            cache = transformers.DynamicCache()
            chunks = [min(3, value.shape[1])] + [1] * max(0, value.shape[1] - 3)
            cached_logits = []
            start = 0
            for count in chunks:
                end = start + count
                cached = model.talker.model(inputs_embeds=value[:, start:end],
                    attention_mask=torch.ones((1, end), dtype=torch.long, device=args.device),
                    past_key_values=cache, use_cache=True, return_dict=True)
                cached_logits.append(model.talker.codec_head(cached.last_hidden_state))
                start = end
            tensors[f"{name}.cached_logits"] = cpu(torch.cat(cached_logits, 1)[0])
            labels = [int((37 + 113*i) % 2048) for i in range(value.shape[1])]
            talker_cases.append(dict(name=name, trace=list(trace), labels=labels, chunks=chunks))
            print(f"TTS_REFERENCE {name} device={args.device} trace={len(trace)}", flush=True)
        previous = tensors["prompt.norm"][-1:].to(args.device)
        codes = [int((31 + 137*i) % 2048) for i in range(16)]
        variants = [("frame", codes)]
        for index in [0, 1, 15]:
            changed = list(codes)
            changed[index] = (changed[index] + 13) % 2048
            variants.append((f"changed{index}", changed))
        for name, codes in variants:
            ids = torch.tensor([codes], device=args.device)
            ((logits, donor_loss), trace), projected = projection_trace(model,
                lambda: trace_stack(model.talker.code_predictor.model, modeling,
                    lambda: model.talker.forward_sub_talker_finetune(ids, previous), False))
            trace.update(projected)
            trace["logits"] = cpu(logits[0])
            for i in range(15): trace[f"head.{i}"] = cpu(logits[:, i])
            prefix = [previous.unsqueeze(1), model.talker.get_input_embeddings()(ids[:, :1])]
            prefix += [model.talker.code_predictor.get_input_embeddings()[i](ids[:, i+1:i+2]) for i in range(14)]
            store_trace(name, trace)
            cache = transformers.DynamicCache()
            cached_logits = []
            for i in range(15):
                arguments = dict(past_key_values=cache, use_cache=True, return_dict=True,
                    attention_mask=torch.ones((1, i+2), dtype=torch.long, device=args.device))
                if i == 0:
                    arguments["inputs_embeds"] = torch.cat(prefix[:2], 1)
                else:
                    arguments.update(input_ids=ids[:, i:i+1], generation_steps=i)
                step = model.talker.code_predictor(**arguments)
                cached_logits.append(step.logits[:, -1:])
            tensors[f"{name}.cached_logits"] = cpu(torch.cat(cached_logits, 1)[0])
            tensors[f"{name}.previous"] = cpu(previous)
            rows = [model.talker.get_input_embeddings()(ids[:, :1])]
            rows += [model.talker.code_predictor.get_input_embeddings()[i](ids[:, i+1:i+2]) for i in range(15)]
            tensors[f"{name}.embedding"] = cpu((torch.cat(rows, 1).sum(1) + tensors["prompt0.pad"].to(args.device)))
            # The helper's inherited causal loss shifts already-aligned labels.
            # Preserve it diagnostically, and score returned logits without a shift.
            aligned = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 2048), ids[:, 1:].reshape(-1))
            predictor_cases.append(dict(name=name, codes=codes, trace=list(trace),
                                        donor_shifted_loss=donor_loss.item(), aligned_loss=aligned.item()))
            print(f"TTS_REFERENCE {name} device={args.device} trace={len(trace)} aligned_loss={aligned.item():.8f}", flush=True)
    tensor_file = f"reference-bf16-{args.device}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = dict(source_revision=REVISION, source_directory=str(source), source_files=FILES,
        checkpoint=str(checkpoint), model=MODEL, model_revision=MODEL_REVISION,
        source_mode="stock" if args.checkpoint else "seeded", seed=20261124,
        torch=torch.__version__, transformers=transformers.__version__, backend=args.device,
        dtype="bfloat16", rotary_dtypes=rotary_dtypes, attention="sdpa",
        sdpa_backend="flash" if args.device == "cuda" else "math", tf32=False,
        tokenizer="Qwen2Converter with NFC; normal Hub-ID behavior; local Mistral patch disabled",
        tensor_file=tensor_file, prompts=prompts, talker_cases=talker_cases, predictor_cases=predictor_cases)
    (directory / f"reference-bf16-{args.device}.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+"\n")
    if args.device == "cuda" and args.checkpoint is None:
        fixed_frame_gradients(model, metadata, tensors, directory / "fixed-frame-gradients-cuda.safetensors")


if __name__ == "__main__":
    main()
