"""SmolLM3 reference calculations used by tests/fixture.py."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, SmolLM3Config, SmolLM3ForCausalLM


def reference(model, tokens):
    model.eval()
    result = []
    with torch.inference_mode():
        for end in range(1, len(tokens) + 1):
            logits = model(input_ids=torch.tensor([tokens[:end]], device=model.device), use_cache=False, logits_to_keep=1).logits[0, -1]
            result.append(logits.float().tolist())
    return result


def write_fixture(directory, *, hidden_size=16):
    torch.manual_seed(19)
    config = {
        "model_type": "smollm3",
        "hidden_size": hidden_size,
        "intermediate_size": 24,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 32,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "attention_bias": False,
        "mlp_bias": False,
        "use_sliding_window": False,
        "sliding_window": None,
        "rope_scaling": None,
        "no_rope_layer_interval": 4,
        "no_rope_layers": [1, 1, 1, 0],
        "layer_types": ["full_attention"] * 4,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "torch_dtype": "bfloat16",
    }
    settings = SmolLM3Config.from_dict(config)
    settings._attn_implementation = "eager"
    model = SmolLM3ForCausalLM(settings).to(torch.bfloat16)
    directory.mkdir(parents=True, exist_ok=True)
    # The output head is tied and is deliberately absent from the checkpoint.
    weights = {name: value.contiguous() for name, value in model.state_dict().items() if name != "lm_head.weight"}
    save_file(weights, str(directory / "model.safetensors"))
    model = model.to(torch.float32)
    tokens = [1, 7, 13, 4, 9, 2]
    import transformers
    result = {"torch": torch.__version__, "transformers": transformers.__version__,
              "tokens": tokens, "prefix_logits": reference(model, tokens)}
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (directory / "reference.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"SMOLLM3_REFERENCE_WRITTEN {directory}: {len(weights)} BF16 tensors, {len(tokens)} F32 prefixes")


def bf16_attention(model):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from torch.nn.attention import sdpa_kernel, SDPBackend

    def forward(module, query, key, value, attention_mask, **kwargs):
        if attention_mask is not None and attention_mask.is_floating_point():
            attention_mask = attention_mask.to(torch.bfloat16)
        # Preserve the model's activation dtype; the matrix boundary uses BF16.
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            output, weights = sdpa_attention_forward(module, query.to(torch.bfloat16),
                key.to(torch.bfloat16), value.to(torch.bfloat16), attention_mask, **kwargs)
        return output.to(query.dtype), weights

    name = "clumsy_bf16_flash_reference"
    ALL_ATTENTION_FUNCTIONS.register(name, forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.config._attn_implementation = name


class ScheduledReference:
    """HF model math on packed appends, with logical BF16 KV and shared full blocks.

    Only attention's sequence/cache transport changes. ATen's variable-length
    FlashAttention entry uses bottom-right causality for unequal Q/K lengths;
    unlike an explicit SDPA mask, it retains the CUDA FlashAttention backend.
    Prefix publication happens after forward, in append order, as in the decoder.
    This is not an allocator or graph-capture implementation.
    """
    def __init__(self, model):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.model = model
        self.original = model.config._attn_implementation
        self.name = "clumsy_bf16_flash_scheduled_reference"
        ALL_ATTENTION_FUNCTIONS.register(self.name, self.attention)
        model.config._attn_implementation = self.name
        self.logits = {}

    def clear(self, block_size):
        self.block_size = block_size
        self.tokens = {}
        self.cache = [{} for _ in self.model.model.layers]
        self.prefixes = {}

    def reset(self, lane):
        self.tokens.pop(lane, None)
        for layer in self.cache:
            layer.pop(lane, None)

    def reuse(self, lane, tokens):
        assert lane not in self.tokens and len(tokens) % self.block_size == 0
        blocks = [self.prefixes[tuple(tokens[:end])] for end in range(self.block_size, len(tokens) + 1, self.block_size)]
        for index, layer in enumerate(self.cache):
            layer[lane] = tuple(torch.cat([block[index][kv] for block in blocks]) for kv in range(2))
        self.tokens[lane] = list(tokens)

    def attention(self, module, query, key, value, attention_mask, **kwargs):
        assert attention_mask is None and kwargs.get("dropout", 0.0) == 0.0
        assert kwargs.get("sliding_window") is None
        dim = query.shape[-1]
        dtype = query.dtype
        # SDPA pads head widths to eight before entering this lower-level API.
        query, key, value = [torch.nn.functional.pad(tensor[0].transpose(0, 1).to(torch.bfloat16), (0, -dim % 8))
                            for tensor in (query, key, value)]
        layer = self.cache[module.layer_idx]
        keys, values = [], []
        offset = 0
        for lane, position, count in self.inputs:
            old = layer.get(lane)
            assert position == (0 if old is None else old[0].shape[0])
            current = (key[offset:offset + count], value[offset:offset + count])
            layer[lane] = tuple(torch.cat(([old[kv]] if old is not None else []) + [current[kv]]) for kv in range(2))
            keys.append(layer[lane][0]); values.append(layer[lane][1])
            offset += count
        output = torch.ops.aten._flash_attention_forward(query, torch.cat(keys), torch.cat(values),
            self.cu_q, self.cu_k, self.max_q, self.max_k, 0.0, True, False, scale=kwargs["scaling"])[0]
        return output[..., :dim].unsqueeze(0).to(dtype), None

    def append(self, name, inputs):
        packed, positions, last, cu_q, cu_k = [], [], [], [0], [0]
        self.inputs = []
        for lane, tokens in inputs:
            position = len(self.tokens.get(lane, []))
            self.inputs.append((lane, position, len(tokens)))
            packed.extend(tokens); positions.extend(range(position, position + len(tokens)))
            last.append(len(packed) - 1)
            cu_q.append(cu_q[-1] + len(tokens)); cu_k.append(cu_k[-1] + position + len(tokens))
        device = self.model.device
        self.cu_q = torch.tensor(cu_q, dtype=torch.int32, device=device)
        self.cu_k = torch.tensor(cu_k, dtype=torch.int32, device=device)
        self.max_q = max(count for _, _, count in self.inputs)
        self.max_k = max(position + count for _, position, count in self.inputs)
        output = self.model(input_ids=torch.tensor([packed], device=device),
            position_ids=torch.tensor([positions], device=device), attention_mask={"full_attention": None},
            use_cache=False, logits_to_keep=torch.tensor(last, device=device)).logits[0]
        self.logits[name] = output.float().tolist()
        for (lane, tokens), (_, position, _) in zip(inputs, self.inputs):
            history = self.tokens.setdefault(lane, [])
            history.extend(tokens)
            for end in range((position // self.block_size + 1) * self.block_size, len(history) + 1, self.block_size):
                start = end - self.block_size
                key = tuple(history[:end])
                if key not in self.prefixes:
                    self.prefixes[key] = [tuple(tensor[start:end].clone() for tensor in layer[lane]) for layer in self.cache]
                else:
                    for layer, block in zip(self.cache, self.prefixes[key]):
                        for tensor, canonical in zip(layer[lane], block):
                            tensor[start:end].copy_(canonical)
        return output


def scheduled_reference(model, tokens):
    """Execution schedules paired with check_model/check_batched_decoder/check_native_replay."""
    runner = ScheduledReference(model)
    try:
        with torch.inference_mode():
            runner.clear(16)
            for start, end in [(0, 2), (2, 3), (3, 5), (5, 6)]:
                runner.append(f"cached-{end}", [(0, tokens[start:end])])
            runner.reset(0)
            runner.append("reset-3", [(0, tokens[:3])])
            runner.append("reset-4", [(0, tokens[3:4])])

            runner.clear(2)
            runner.append("batch-prefill", [(0, tokens[:4]), (1, tokens[:2])])
            runner.append("batch-append", [(0, tokens[4:5]), (1, tokens[2:])])
            runner.reuse(2, tokens[:4])
            runner.append("batch-reuse", [(2, tokens[4:])])
            # The pressure probes use independent tokens and keep lanes 0/1 pinned.
            # Their allocator activity cannot change the surviving prefix bytes.
            runner.reset(2)
            runner.append("batch-tail", [(0, tokens[5:])])
            runner.reset(0); runner.reset(1)
            runner.reuse(1, tokens[:4])
            runner.append("batch-reset-reuse", [(1, tokens[4:])])

            runner.clear(4)
            runner.append("replay-prefill", [(0, tokens[:2]), (1, tokens[:1])])
            runner.append("replay-first", [(0, tokens[2:3]), (1, tokens[1:2])])
            runner.append("replay-second", [(0, tokens[3:4]), (1, tokens[2:3])])
            runner.append("replay-observed", [(0, tokens[4:5]), (1, tokens[3:4])])
            runner.append("replay-grown", [(0, tokens[5:]), (1, tokens[4:5])])
            runner.reset(0); runner.reuse(0, tokens[:4])
            runner.append("replay-reused", [(0, tokens[4:5]), (1, tokens[5:])])
        return runner.logits
    finally:
        model.config._attn_implementation = runner.original


def write_bf16_fixture(directory, output, device):
    model = SmolLM3ForCausalLM.from_pretrained(directory, dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True).to(device).eval()
    bf16_attention(model)
    tokens = json.loads((directory / "reference.json").read_text())["tokens"]
    import transformers
    result = {"torch": torch.__version__, "transformers": transformers.__version__,
              "device": str(model.device), "dtype": "bfloat16", "attention": "PyTorch FLASH_ATTENTION BF16; native BF16 model",
              "bf16_attention": True,
              "tokens": tokens, "prefix_logits": reference(model, tokens),
              "scheduled_logits": scheduled_reference(model, tokens)}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"SMOLLM3_BF16_REFERENCE_WRITTEN {output}", flush=True)


def write_browser_fixture(directory, output, device):
    """One self-contained F32 example, not the native BF16/FlashAttention fixture."""
    import transformers
    saved = json.loads((directory / "reference.json").read_text())
    tokens = torch.tensor([saved["tokens"]], device=device)
    model = SmolLM3ForCausalLM.from_pretrained(directory, dtype=torch.float32,
        attn_implementation="eager", local_files_only=True).to(device).eval()
    labels = tokens.clone()
    labels[:, :3] = -100
    result = model(input_ids=tokens, labels=labels, use_cache=False)
    # A single teacher-forced pass must agree with the independent fresh prefixes.
    prefixes = torch.tensor(saved["prefix_logits"])
    torch.testing.assert_close(result.logits[0].detach().cpu(), prefixes, atol=3e-5, rtol=3e-5)
    result.loss.backward()
    tensors = {"tokens": tokens[0].to(device="cpu", dtype=torch.uint32), "prefixes": prefixes,
               "loss": result.loss.detach().cpu()}
    for name, parameter in model.named_parameters():
        tensors[name] = parameter.detach().cpu().clone()
        tensors[f"grad.{name}"] = parameter.grad.detach().cpu()
    torch.optim.SGD(model.parameters(), lr=1 / 32, foreach=False).step()
    for name, parameter in model.named_parameters():
        tensors[f"updated.{name}"] = parameter.detach().cpu()
    with torch.no_grad():
        updated = model(input_ids=tokens, labels=labels, use_cache=False)
    tensors["updated.loss"] = updated.loss.cpu()
    tensors["updated.logits"] = updated.logits[0].cpu().contiguous()
    save_file(tensors, str(output))
    print(f"SMOLLM3_BROWSER_REFERENCE {output} torch={torch.__version__} transformers={transformers.__version__} "
          f"device={device} loss={result.loss.item()} updated={updated.loss.item()}", flush=True)


def write_training_fixture(directory, output, device):
    model = SmolLM3ForCausalLM.from_pretrained(directory, dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True).to(device).train()
    bf16_attention(model)
    tokens = json.loads((directory / "reference.json").read_text())["tokens"]
    labels = [-100] * 3 + tokens[3:]
    result = model(input_ids=torch.tensor([tokens], device=device),
                   labels=torch.tensor([labels], device=device), use_cache=False)
    result.loss.backward()
    tensors = {"logits": result.logits[0].detach().cpu().contiguous(), "loss": result.loss.detach().cpu()}
    masters = {}
    for name, parameter in model.named_parameters():
        assert parameter.dtype == torch.bfloat16 and parameter.grad is not None, name
        assert parameter.grad.dtype == torch.bfloat16, name
        tensors[f"grad.{name}"] = parameter.grad.detach().cpu().contiguous()
        master = parameter.detach().float()
        master.grad = parameter.grad.detach().float()
        masters[name] = master

    # Match AdamWConfig<f32> before PyTorch computes 1 - beta in Python precision.
    lr, beta1, beta2, eps, decay = torch.tensor([1e-3, 0.9, 0.999, 1e-8, 0.01], dtype=torch.float32).tolist()
    optimizer = torch.optim.AdamW(masters.values(), lr=lr, betas=(beta1, beta2), eps=eps,
                                  weight_decay=decay, foreach=False, fused=False)
    optimizer.step()
    for name, master in masters.items():
        state = optimizer.state[master]
        tensors[f"weight.{name}"] = master.bfloat16().cpu().contiguous()
        tensors[f"master.{name}"] = master.cpu().contiguous()
        tensors[f"exp_avg.{name}"] = state["exp_avg"].cpu().contiguous()
        tensors[f"exp_avg_sq.{name}"] = state["exp_avg_sq"].cpu().contiguous()
    save_file(tensors, str(output.with_suffix(".safetensors")))
    import transformers
    metadata = {"torch": torch.__version__, "revision": torch.version.git_version,
                "transformers": transformers.__version__, "device": str(model.device),
                "dtype": "bfloat16", "attention": "SDPBackend.FLASH_ATTENTION",
                "tokens": tokens, "labels": [2**32 - 1 if x == -100 else x for x in labels],
                "parameters": [name for name, _ in model.named_parameters()]}
    output.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"SMOLLM3_TRAINING_REFERENCE_WRITTEN {output}: loss={result.loss.item()}", flush=True)


def fp8_absmax(value, dtype):
    """Finite, tensor-wide F32 decode scale and saturated FP8 codepoints."""
    value = value.detach().float()
    if not torch.isfinite(value).all().item():
        raise ValueError("FP8 reference requires finite source values")
    maximum = torch.tensor(torch.finfo(dtype).max, dtype=torch.float32, device=value.device)
    peak = value.abs().amax()
    scale = torch.where(peak == 0, torch.ones_like(peak), (peak / maximum).clamp_min(2.0**-149))
    encoded = (value / scale).clamp(-maximum, maximum).to(dtype)
    return encoded.float(), scale


class Fp8LinearFunction(torch.autograd.Function):
    """Independent F32 raw-dot forward and saved-rounded-operand logical STE.

    The BF16 result gives this PyTorch graph BF16 intermediate cotangents;
    Clumsy's explicit FP8 matmul instead declares F32 output cotangents.
    This reference does not emulate reduced-precision native FP8 accumulation.
    """
    @staticmethod
    def forward(ctx, value, weight, dtype):
        activation, activation_scale = fp8_absmax(value, dtype)
        operand, weight_scale = fp8_absmax(weight, dtype)
        ctx.save_for_backward(activation * activation_scale, operand * weight_scale)
        ctx.input_dtype = value.dtype
        ctx.weight_dtype = weight.dtype
        output = activation.matmul(operand.t())
        return ((output * activation_scale) * weight_scale).to(value.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        activation, weight = ctx.saved_tensors
        grad = grad.float()
        input_grad = grad.matmul(weight).to(ctx.input_dtype) if ctx.needs_input_grad[0] else None
        weight_grad = None
        if ctx.needs_input_grad[1]:
            rows = grad.reshape(-1, weight.shape[0])
            weight_grad = rows.t().matmul(activation.reshape(-1, weight.shape[1])).to(ctx.weight_dtype)
        return input_grad, weight_grad, None


class Fp8LinearReference(torch.nn.Module):
    """Keep the actual HF parameters, including the tied output-head alias."""
    def __init__(self, linear, dtype):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.fp8_dtype = dtype
        self.train(linear.training)

    def forward(self, value):
        output = Fp8LinearFunction.apply(value, self.weight, self.fp8_dtype)
        return output if self.bias is None else output + self.bias


def write_fp8_training_fixture(directory, output, device, format):
    """Actual HF model with FP8 linear operands and unchanged BF16 FlashAttention."""
    if output.suffix != ".json":
        raise ValueError("FP8 reference --output must name a new .json file")
    tensor_path = output.with_suffix(".safetensors")
    if output.exists() or tensor_path.exists():
        raise FileExistsError("FP8 reference output files must be new")
    dtype = {"e4": torch.float8_e4m3fn, "e5": torch.float8_e5m2}[format]
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    model = SmolLM3ForCausalLM.from_pretrained(directory, dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True).to(device).train()
    bf16_attention(model)
    original_parameters = dict(model.named_parameters())
    linear_modules = []
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear):
            model.set_submodule(name, Fp8LinearReference(module, dtype))
            linear_modules.append(name)
    parameters = dict(model.named_parameters())
    assert parameters.keys() == original_parameters.keys()
    assert all(parameter is original_parameters[name] for name, parameter in parameters.items())
    assert model.lm_head.weight is model.model.embed_tokens.weight
    tokens = json.loads((directory / "reference.json").read_text())["tokens"]
    labels = [-100] * 3 + tokens[3:]
    result = model(input_ids=torch.tensor([tokens], device=device),
                   labels=torch.tensor([labels], device=device), use_cache=False)
    result.loss.backward()
    tensors = {"logits": result.logits[0].detach().cpu().contiguous(), "loss": result.loss.detach().cpu()}
    for name, parameter in parameters.items():
        assert parameter.dtype == torch.bfloat16 and parameter.grad is not None, name
        assert parameter.grad.dtype == torch.bfloat16, name
        tensors[f"grad.{name}"] = parameter.grad.detach().cpu().contiguous()
    for name, tensor in tensors.items():
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"nonfinite FP8 reference output: {name}")
    import transformers
    metadata = {"torch": torch.__version__, "revision": torch.version.git_version,
                "transformers": transformers.__version__, "device": str(model.device),
                "dtype": "bfloat16", "attention": "SDPBackend.FLASH_ATTENTION", "kv_format": "bf16",
                "fp8_format": {"e4": "e4m3fn", "e5": "e5m2"}[format],
                "activation_scale": "absmax", "weight_scale": "absmax",
                "fp8_dot": "raw-fp8-codepoints-f32-matmul",
                "fp8_epilogue": "(raw_dot * activation_decode_scale) * weight_decode_scale",
                "fp8_backward": "logical-ste-saved-rounded-operands-f32",
                "grad_output_dtype": "bfloat16", "parameter_gradient_dtype": "bfloat16",
                "gradient_reference": "BF16-boundary diagnostic; Clumsy propagates F32 intermediate cotangents",
                "matmul_working_dtype": "float32", "fp32_precision": "ieee", "tf32": False,
                "fp8_linear_modules": linear_modules,
                "numerical_reference": "independent F32 raw-dot reference; not native FP8 Tensor Core equivalence",
                "tokens": tokens, "labels": [2**32 - 1 if x == -100 else x for x in labels],
                "parameters": list(parameters)}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(tensor_path))
    output.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"SMOLLM3_FP8_TRAINING_REFERENCE_WRITTEN {output}: format={format} loss={result.loss.item()}", flush=True)


def write_checkpoint_reference(directory, output, device, use_bf16=False):
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    today = "26 October 2026"
    cases = [
        (False, [{"role": "user", "content": "What is 2 + 2? Answer briefly."}]),
        (True, [{"role": "user", "content": "Hello — café 🙂"},
                {"role": "assistant", "content": "\nHello!"}, {"role": "user", "content": "And now?"}]),
        (True, [{"role": "system", "content": "Be brief. /no_think   "},
                {"role": "assistant", "content": "\n\nHello!"}, {"role": "user", "content": "Hi"}]),
        (False, [{"role": "system", "content": "/system_override /think A test system.  "},
                 {"role": "user", "content": "Hi"}, {"role": "tool", "content": "A tool result."}]),
    ]
    chat = []
    for thinking, messages in cases:
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=thinking, strftime_now=lambda fmt: today)
        tokens = tokenizer.encode(rendered, add_special_tokens=False)
        chat.append({"messages": messages, "enable_thinking": thinking, "today": today,
                     "rendered": rendered, "tokens": tokens,
                     "decoded": tokenizer.decode(tokens, skip_special_tokens=True)})
    (output / "chat.json").write_text(json.dumps(chat, indent=2, ensure_ascii=False) + "\n")
    print("SMOLLM3_CHAT_REFERENCE_WRITTEN", flush=True)
    model = SmolLM3ForCausalLM.from_pretrained(directory, dtype=torch.bfloat16 if use_bf16 else torch.float32,
        attn_implementation="sdpa" if use_bf16 else "eager", local_files_only=True).to(device).eval()
    if use_bf16:
        bf16_attention(model)
    tokens = [model.config.bos_token_id] + tokenizer.encode("The capital of France is", add_special_tokens=False)
    assert len(tokens) == 6
    import transformers
    result = {"torch": torch.__version__, "transformers": transformers.__version__, "device": str(model.device),
              "dtype": "bfloat16" if use_bf16 else "float32",
              "attention": "PyTorch FLASH_ATTENTION BF16; native BF16 model" if use_bf16 else "HF eager F32",
              "bf16_attention": use_bf16,
              "tokens": tokens, "prefix_logits": reference(model, tokens)}
    if use_bf16:
        result["scheduled_logits"] = scheduled_reference(model, tokens)
    (output / "reference.json").write_text(json.dumps(result) + "\n")
    with torch.inference_mode():
        prompt = torch.tensor([chat[0]["tokens"]], device=model.device)
        generated = model.generate(prompt, attention_mask=torch.ones_like(prompt),
            do_sample=False, max_new_tokens=8, use_cache=True)[0, prompt.shape[1]:].tolist()
    smoke = {"tokens": generated, "text": tokenizer.decode(generated, skip_special_tokens=True)}
    (output / "generation.json").write_text(json.dumps(smoke, indent=2) + "\n")
    print(f"SMOLLM3_CHECKPOINT_REFERENCE_WRITTEN {output}; generation={smoke}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", type=Path)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--bf16-fixture", type=Path, help="read an existing tiny fixture and write BF16-attention reference logits")
    mode.add_argument("--training-fixture", type=Path, help="read a tiny fixture and write BF16 SFT and dense AdamW references")
    mode.add_argument("--browser-fixture", type=Path, help="read a tiny fixture and write F32 prefixes and one SGD step")
    mode.add_argument("--fp8-training-fixture", type=Path, help="read a tiny fixture and write FP8-linear/BF16-attention SFT reference values")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu", help="checkpoint reference backend, e.g. cpu or cuda:0")
    parser.add_argument("--bf16-attention", action="store_true", help="use BF16 FlashAttention for a checkpoint reference")
    parser.add_argument("--fp8-format", choices=("e4", "e5"), help="FP8 training reference operand format; requires --fp8-training-fixture")
    args = parser.parse_args()
    if args.fp8_format is not None and args.fp8_training_fixture is None:
        parser.error("--fp8-format requires --fp8-training-fixture")
    torch.set_num_threads(4 if args.checkpoint else 1)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    if args.fixture:
        if args.device != "cpu":
            parser.error("--fixture uses the seeded CPU reference backend")
        write_fixture(args.fixture)
    elif args.browser_fixture:
        if args.output is None:
            parser.error("--browser-fixture requires an --output safetensors file")
        write_browser_fixture(args.browser_fixture, args.output, args.device)
    elif args.fp8_training_fixture:
        if args.output is None or args.fp8_format is None or not args.device.startswith("cuda"):
            parser.error("--fp8-training-fixture requires --output, --fp8-format and the CUDA FlashAttention reference backend")
        write_fp8_training_fixture(args.fp8_training_fixture, args.output, args.device, args.fp8_format)
    elif args.training_fixture:
        if args.output is None or not args.device.startswith("cuda"):
            parser.error("--training-fixture requires --output and the CUDA FlashAttention reference backend")
        write_training_fixture(args.training_fixture, args.output, args.device)
    elif args.bf16_fixture:
        if args.output is None:
            parser.error("--bf16-fixture requires an --output JSON file")
        write_bf16_fixture(args.bf16_fixture, args.output, args.device)
    else:
        if args.output is None:
            parser.error("--checkpoint requires --output")
        write_checkpoint_reference(args.checkpoint, args.output, args.device, args.bf16_attention)


if __name__ == "__main__":
    main()
