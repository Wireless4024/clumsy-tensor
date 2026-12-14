#!/usr/bin/env python3
"""Seeded VoiceDesign/Base conditioning and unequal-width predictor references.

Run in the existing Transformers 4.57.3 reference environment under the shared
device lock. All donor files/tokenizer assets must already exist; this driver
does not download anything. Prompt embeddings come from unchanged upstream
model.generate, observed at its first real talker call. Speech/instruction
wrappers are unchanged methods selected from the pinned inference source.

The two subfixtures retain canonical token/codebook IDs with talker width 64,
predictor width 32, text width 64 and explicit head dimension 16. They exercise
the learned resize projection, full/cached talker and predictor execution, and
Base x-vector-only conditioning without invoking any audio encoder/decoder.
CPU/CUDA outputs use separate files and the same saved/reloaded seeded model.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
from pathlib import Path
import shutil

import torch
import transformers
from safetensors.torch import load_file, save_file


REVISION = "022e286b98fbec7e1e916cb940cdf532cd9f488e"
SEED = 20261126
TOKENIZER_FILES = ("tokenizer_config.json", "vocab.json", "merges.txt")


def cpu(value):
    return value.detach().cpu().contiguous().clone()


def reference_helpers(directory):
    path = directory / "qwen3_tts_custom_voice.py"
    spec = importlib.util.spec_from_file_location("_clumsy_tts_reference_helpers", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import fixture helper {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.REVISION != REVISION:
        raise ValueError("CustomVoice helper donor revision changed")
    return module


def existing_donor(helpers, source):
    record = json.loads((source / "source-record.json").read_text())
    if record.get("revision") != REVISION:
        raise ValueError("complete donor source does not match the required revision")
    # The existing helper fetches absent files. Check the complete closure first
    # so invoking it here is strictly an import of already available source.
    missing = [relative for relative in helpers.FILES + ["LICENSE"]
               if not (source / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"missing local donor files (no download attempted): {missing}")
    return helpers.donor(source)


def wrapper_methods(source):
    record = json.loads((source / "source-record.json").read_text())
    if record.get("github_commit") != REVISION:
        raise ValueError("flat inference donor source does not match the required revision")
    path = source / "qwen3_tts_model.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Qwen3TTSModel")
    selected = ("_build_assistant_text", "_build_instruct_text")
    nodes = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    if {node.name for node in nodes} != set(selected):
        raise ValueError("pinned Qwen wrapper methods are missing")
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec", dont_inherit=True), namespace)
    return namespace, {node.name: {"first_line": node.lineno, "last_line": node.end_lineno} for node in nodes}


def seed_model(configuration, modeling, assets, directory, kind):
    original = json.loads((assets / "config.json").read_text())
    if original.get("tts_model_type") != kind:
        raise ValueError(f"{assets} is not the requested {kind} source")
    for name in TOKENIZER_FILES:
        if not (assets / name).is_file():
            raise FileNotFoundError(f"missing local tokenizer asset {assets / name}")
    document = json.loads(json.dumps(original))
    talker = document["talker_config"]
    predictor = talker["code_predictor_config"]
    for stack, width in ((talker, 64), (predictor, 32)):
        stack.update(hidden_size=width, intermediate_size=width * 2,
                     num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                     head_dim=16, max_position_embeddings=256,
                     attention_bias=True, attention_dropout=0.0,
                     layer_types=["full_attention", "full_attention"],
                     use_sliding_window=False, sliding_window=None)
    talker["text_hidden_size"] = 64
    talker["rope_scaling"]["mrope_section"] = [4, 2, 2]
    if kind == "base":
        # The donor constructs this unused submodel for Base. Keep it small and
        # consistent with the talker; no speaker extraction runs in this recipe.
        document["speaker_encoder_config"] = dict(
            mel_dim=128, enc_dim=64, enc_channels=[16, 16, 16, 16, 48],
            enc_kernel_sizes=[5, 3, 3, 3, 1], enc_dilations=[1, 2, 3, 4, 1],
            enc_attention_channels=8, enc_res2net_scale=8, enc_se_channels=8,
            sample_rate=24000,
        )
    config = configuration.Qwen3TTSConfig.from_dict(document)
    model = modeling.Qwen3TTSForConditionalGeneration._from_config(
        config, dtype=torch.bfloat16, attn_implementation="sdpa")
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.endswith("bias"):
                value.normal_(0.0, 0.07)
            elif "norm" in name:
                value.uniform_(0.8, 1.2)
            elif "embedding" in name:
                value.normal_(0.0, 0.3)
            elif name.endswith("small_to_mtp_projection.weight"):
                value.normal_(0.0, 0.7 / math.sqrt(value.shape[1]))
    checkpoint = directory / "model"
    checkpoint.mkdir(parents=True, exist_ok=True)
    weights = {name: cpu(value) for name, value in model.state_dict().items()}
    if {value.dtype for value in weights.values()} != {torch.bfloat16}:
        raise ValueError("seeded generator state is not uniformly BF16")
    save_file(weights, str(checkpoint / "model.safetensors"))
    (checkpoint / "config.json").write_text(json.dumps(document, indent=2) + "\n")
    for name in TOKENIZER_FILES:
        shutil.copyfile(assets / name, checkpoint / name)
    # Run the independently serialized state, including the real learned resize
    # projection; no helper-specific weight reconstruction is used.
    model.load_state_dict(load_file(str(checkpoint / "model.safetensors")), strict=True)
    model.eval()
    tokenizer = transformers.Qwen2TokenizerFast.from_pretrained(
        assets, local_files_only=True, fix_mistral_regex=False)
    tokenizer.save_pretrained(directory / "processor")
    source = json.loads((assets / "source.json").read_text()) if (assets / "source.json").is_file() else {}
    return model, tokenizer, checkpoint, source


def prompt_specs(kind, width):
    if kind == "voice_design":
        return [
            dict(name="design_en", text="Hello, this is a speech test.", language="english",
                 instruction="An adult speaker with a warm, clear voice and calm pacing."),
            dict(name="design_changed", text="Hello, this is a speech test.", language="english",
                 instruction="An adult speaker with a bright, sharp voice and quick pacing."),
            dict(name="design_auto", text="Hello, this is a speech test.", language="auto",
                 instruction="A bright, lively voice with crisp consonants and quick pacing."),
            dict(name="design_zh", text="你好，这是一个语音测试。", language="chinese",
                 instruction="用温暖清晰的声音，以平稳的语速朗读。"),
        ]
    indices = torch.arange(width, dtype=torch.float32)
    speaker = torch.linspace(-0.7, 0.9, width, dtype=torch.float32) + 0.0031 * torch.sin(indices)
    changed = speaker.clone()
    changed[:width // 4] += 0.25
    return [
        dict(name="base_en", text="Hello, this is a speech test.", language="english", speaker=speaker),
        dict(name="base_changed", text="Hello, this is a speech test.", language="english", speaker=changed),
        dict(name="base_auto", text="你好，这是一个语音测试。", language="auto", speaker=speaker),
    ]


def capture_prompt(model, tokenizer, wrappers, specification, device):
    text = wrappers["_build_assistant_text"](None, specification["text"])
    ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)
    kwargs = dict(input_ids=[ids], languages=[specification["language"]],
                  non_streaming_mode=True, max_new_tokens=3, do_sample=False,
                  top_k=50, top_p=1.0, temperature=0.9, repetition_penalty=1.05,
                  subtalker_dosample=False, subtalker_top_k=50,
                  subtalker_top_p=1.0, subtalker_temperature=0.9)
    instruction_ids = None
    if "instruction" in specification:
        instruction = wrappers["_build_instruct_text"](None, specification["instruction"])
        instruction_ids = tokenizer(instruction, return_tensors="pt")["input_ids"].to(device)
        kwargs["instruct_ids"] = [instruction_ids]
    else:
        # This is a host F32 vector by design. The unchanged donor casts it to
        # talker dtype/device inside generate_speaker_prompt.
        kwargs["voice_clone_prompt"] = dict(
            ref_spk_embedding=[specification["speaker"]], ref_code=[None],
            x_vector_only_mode=[True], icl_mode=[False],
        )
    captured = {}

    def prefill(_module, _args, call):
        value = call.get("inputs_embeds")
        if "input" not in captured and value is not None and value.shape[1] > 1:
            captured["input"] = cpu(value[0])
            captured["pad"] = cpu(call["tts_pad_embed"][0])
            captured["mask"] = cpu(call["attention_mask"][0])
            captured["trailing_text_hidden"] = cpu(call["trailing_text_hidden"][0])

    def instruction_projection(_module, _args, result):
        if instruction_ids is not None and "instruction" not in captured:
            captured["instruction"] = cpu(result[0])

    def prefill_output(_module, _args, call, result):
        value = call.get("inputs_embeds")
        if "logits" not in captured and value is not None and value.shape[1] > 1:
            captured["logits"] = cpu(result.logits[0])

    handles = [model.talker.register_forward_pre_hook(prefill, with_kwargs=True),
               model.talker.register_forward_hook(prefill_output, with_kwargs=True),
               model.talker.text_projection.register_forward_hook(instruction_projection)]
    try:
        codes, hidden = model.generate(**kwargs)
    finally:
        for handle in handles:
            handle.remove()
    if "input" not in captured or not bool(captured["mask"].all()):
        raise ValueError("expected a captured unpadded donor prefill")
    if "logits" not in captured or captured["logits"].shape[0] != captured["input"].shape[0]:
        raise ValueError("expected real donor logits for every prompt prefill position")
    if not torch.equal(captured["pad"], captured["trailing_text_hidden"]):
        raise ValueError("non-streaming donor text tail differs from the TTS pad embedding")
    captured["codes"] = cpu(codes[0])
    captured["generation_hidden"] = cpu(hidden[0])
    document = {name: value for name, value in specification.items() if name != "speaker"}
    document.update(tokens=ids[0].tolist(),
                    instruction_tokens=instruction_ids[0].tolist() if instruction_ids is not None else [],
                    positions=captured["input"].shape[0], frames=codes[0].shape[0])
    if "speaker" in specification:
        captured["speaker"] = cpu(specification["speaker"])
        document["speaker_tensor"] = specification["name"] + ".speaker"
    return captured, document


def references(args, helpers, configuration, modeling, wrappers, wrapper_selection, kind, assets):
    torch.manual_seed(SEED)
    directory = args.output / kind
    directory.mkdir(parents=True, exist_ok=True)
    model, tokenizer, checkpoint, origin = seed_model(configuration, modeling, assets, directory, kind)
    model.to(args.device)
    rotary_dtypes = {name: str(value.dtype) for name, value in model.named_buffers() if "inv_freq" in name}
    if not rotary_dtypes or set(rotary_dtypes.values()) != {"torch.float32"}:
        raise ValueError("donor rotary buffers must retain F32")
    if {value.dtype for value in model.parameters()} != {torch.bfloat16}:
        raise ValueError("donor parameters must retain BF16")
    tensors, prompts, talker_cases, predictor_cases = {}, [], [], []

    def store(name, trace):
        tensors.update({f"{name}.{stage}": value for stage, value in trace.items()})

    from torch.nn.attention import SDPBackend, sdpa_kernel
    backend = SDPBackend.FLASH_ATTENTION if args.device == "cuda" else SDPBackend.MATH
    with torch.inference_mode(), sdpa_kernel(backend):
        for specification in prompt_specs(kind, model.config.talker_config.hidden_size):
            captured, record = capture_prompt(model, tokenizer, wrappers, specification, args.device)
            store(record["name"], captured)
            prompts.append(record)
            print("TTS_VOICES_PROMPT " + json.dumps(dict(kind=kind, **record), ensure_ascii=False), flush=True)
        first_prompt = prompts[0]["name"]
        inputs = [("prompt", tensors[f"{first_prompt}.input"].unsqueeze(0).to(args.device))]
        if kind == "base":
            # Replay the captured generate input without replacing its oracle.
            inputs.append(("base_changed_talker", tensors["base_changed.input"].unsqueeze(0).to(args.device)))
        for count in (1, 17, 33):
            ids = ((torch.arange(count, device=args.device) * 113 + 37) % 2048).reshape(1, count)
            inputs.append((f"rows_{count}", model.talker.get_input_embeddings()(ids)))
        for name, value in inputs:
            mask = torch.ones(value.shape[:2], dtype=torch.long, device=args.device)
            output, trace = helpers.trace_stack(
                model.talker.model, modeling,
                lambda: model.talker.model(inputs_embeds=value, attention_mask=mask,
                                           use_cache=False, return_dict=True), True)
            trace["logits"] = cpu(model.talker.codec_head(output.last_hidden_state)[0])
            if name == "base_changed_talker":
                generated = tensors["base_changed.logits"]
                replayed = trace["logits"]
                difference = (replayed.float() - generated.float()).abs()
                failures = difference > (3e-5 + 3e-5 * generated.float().abs())
                print("TTS_VOICES_GENERATE_REPLAY " + json.dumps({
                    "name": name,
                    "bitwise_equal": torch.equal(replayed, generated),
                    "shape": list(generated.shape),
                    "mismatches": int(failures.sum()),
                    "max_abs": float(difference.max()),
                    "mismatches_by_row": failures.sum(dim=-1).tolist(),
                }), flush=True)
            store(name, trace)
            tensors[f"{name}.input"] = cpu(value[0])
            cache = transformers.DynamicCache()
            first = min(3, value.shape[1])
            chunks = [first] + [1] * (value.shape[1] - first)
            cached_logits, offset = [], 0
            for count in chunks:
                end = offset + count
                answer = model.talker.model(
                    inputs_embeds=value[:, offset:end],
                    attention_mask=torch.ones((1, end), dtype=torch.long, device=args.device),
                    past_key_values=cache, use_cache=True, return_dict=True)
                cached_logits.append(model.talker.codec_head(answer.last_hidden_state))
                offset = end
            tensors[f"{name}.cached_logits"] = cpu(torch.cat(cached_logits, 1)[0])
            talker_cases.append(dict(name=name, trace=list(trace), chunks=chunks,
                                     labels=[int((37 + 113 * i) % 2048) for i in range(value.shape[1])]))
        previous = tensors["prompt.norm"][-1:].to(args.device)
        teacher = [(31 + 137 * i) % 2048 for i in range(16)]
        variants = [("frame", teacher)]
        for index in (0, 1, 15):
            changed = list(teacher)
            changed[index] = (changed[index] + 13) % 2048
            variants.append((f"changed_{index}", changed))
        for name, codes in variants:
            ids = torch.tensor([codes], dtype=torch.long, device=args.device)

            def full():
                return helpers.trace_stack(
                    model.talker.code_predictor.model, modeling,
                    lambda: model.talker.forward_sub_talker_finetune(ids, previous), False)

            ((logits_and_loss, trace), projected) = helpers.projection_trace(model, full)
            logits, donor_loss = logits_and_loss
            trace.update(projected)
            trace["logits"] = cpu(logits[0])
            for index in range(15):
                trace[f"head.{index}"] = cpu(logits[:, index])
            store(name, trace)
            tensors[f"{name}.previous"] = cpu(previous)
            cache = transformers.DynamicCache()
            cached_logits, cached_names = [], []
            for index in range(15):
                arguments = dict(past_key_values=cache, use_cache=True, return_dict=True,
                                 attention_mask=torch.ones((1, index + 2), dtype=torch.long, device=args.device))
                if index == 0:
                    arguments["inputs_embeds"] = projected["input"][:2].unsqueeze(0).to(args.device)
                else:
                    arguments.update(input_ids=ids[:, index:index + 1], generation_steps=index)

                def step():
                    return helpers.trace_stack(
                        model.talker.code_predictor.model, modeling,
                        lambda: model.talker.code_predictor(**arguments), False)

                ((answer, step_trace), step_projection) = helpers.projection_trace(model, step)
                step_trace.update(step_projection)
                step_trace["logits"] = cpu(answer.logits[:, -1])
                store(f"{name}.step.{index}", step_trace)
                cached_names.extend(f"step.{index}.{stage}" for stage in step_trace)
                cached_logits.append(answer.logits[:, -1:])
            tensors[f"{name}.cached_logits"] = cpu(torch.cat(cached_logits, 1)[0])
            aligned = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 2048), ids[:, 1:].reshape(-1))
            predictor_cases.append(dict(name=name, codes=codes, trace=list(trace), cached_trace=cached_names,
                                        donor_shifted_loss=donor_loss.item(), aligned_loss=aligned.item()))
    tensor_file = f"reference-bf16-{args.device}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = dict(
        recipe=1, tensor_file=tensor_file, source_revision=REVISION,
        source_directory=str(args.source.resolve()), source_files=helpers.FILES,
        inference_source=str(args.inference_source.resolve()), wrapper_selection=wrapper_selection,
        checkpoint="model", checkpoint_mode="seeded-saved-and-reloaded", asset_source=origin,
        seed=SEED, model_kind=kind, dtype="bfloat16", rotary_dtypes=rotary_dtypes,
        torch=torch.__version__, torch_git=torch.version.git_version, transformers=transformers.__version__,
        backend=args.device, attention="sdpa", sdpa_backend="flash" if args.device == "cuda" else "math",
        tf32=False, tokenizer="Qwen2Converter with NFC; local Mistral repair disabled",
        prompts=prompts, talker_cases=talker_cases, predictor_cases=predictor_cases,
        tensor_metadata={name: dict(shape=list(value.shape), dtype=str(value.dtype)) for name, value in tensors.items()},
    )
    (directory / f"reference-bf16-{args.device}.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"TTS_VOICES_REFERENCE_COMPLETE kind={kind} device={args.device}", flush=True)
    return dict(kind=kind, directory=kind, reference=f"reference-bf16-{args.device}.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="existing complete talker-source directory")
    parser.add_argument("--inference-source", type=Path, required=True, help="existing flat reference-source directory")
    parser.add_argument("--helpers", type=Path, default=Path("clumsy-transformer/tests/fixture_generators"))
    parser.add_argument("--design-assets", type=Path, required=True)
    parser.add_argument("--base-assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()
    if transformers.__version__ != "4.57.3":
        raise ValueError("this fixture requires the separate Transformers 4.57.3 environment")
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    helpers = reference_helpers(args.helpers)
    configuration, modeling = existing_donor(helpers, args.source)
    wrappers, wrapper_selection = wrapper_methods(args.inference_source)
    args.output.mkdir(parents=True, exist_ok=True)
    index = [references(args, helpers, configuration, modeling, wrappers, wrapper_selection, kind, assets)
             for kind, assets in (("voice_design", args.design_assets), ("base", args.base_assets))]
    (args.output / f"voices-reference-{args.device}.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
