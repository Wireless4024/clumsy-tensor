"""Export small seeded Qwen checkpoints through Transformers for load-only checks.

Requires Transformers 5.20.1, PyTorch with CUDA FP8 conversion, Accelerate, kernels
and safetensors. Exporting needs no forward or download. Optional short WikiText
pretraining uses UTF-8 bytes as the 256-token vocabulary and a held-out split.
Called by clumsy-transformer/tests/fixture.py fp8.
"""
import argparse
from collections import Counter
import gc
import importlib.metadata
import json
from pathlib import Path
import traceback
import time

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, FineGrainedFP8Config, Qwen3_5TextConfig


SCHEMA = "clumsy.fp8.hf-export-fixtures.v1"
EXCLUDED = ["lm_head", "model.layers.0.linear_attn.in_proj_a", "model.layers.0.linear_attn.in_proj_b"]


def inventory(directory):
    tensors = {}
    files = sorted(directory.glob("*.safetensors"))
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as source:
            for name in source.keys():
                if name in tensors:
                    raise ValueError(f"duplicate tensor {name}")
                value = source.get_tensor(name)
                item = {"dtype": str(value.dtype), "shape": list(value.shape)}
                if name.endswith("weight_scale_inv") or name.endswith("activation_scale"):
                    scales = value.float()
                    item.update(minimum=float(scales.min()), maximum=float(scales.max()),
                                finite=bool(scales.isfinite().all()), positive=bool((scales > 0).all()))
                tensors[name] = item
    if not files:
        raise ValueError("save_pretrained produced no safetensors")
    return {"files": [p.name for p in files], "bytes": sum(p.stat().st_size for p in files),
            "dtypes": dict(Counter(t["dtype"] for t in tensors.values())), "tensors": tensors}


def pretrain(model, args):
    if args.train_text is None or args.validation_text is None:
        raise ValueError("pretraining requires both --train-text and --validation-text")
    if args.train_text.resolve() == args.validation_text.resolve():
        raise ValueError("training and validation must use separate splits")
    def corpus(path):
        raw = path.read_bytes()
        raw.decode("utf-8")
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
    train, validation = corpus(args.train_text), corpus(args.validation_text)
    context, batch = 128, 4
    if len(train) < context or len(validation) < 4096:
        raise ValueError("corpus is too small for the bounded training probe")
    validation = validation[:4096].reshape(-1, context)
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("the short pretraining probe requires CUDA")
    model.to(device=device, dtype=torch.float32)
    model.config.use_cache = False
    before = model.get_input_embeddings().weight.detach().clone()
    def evaluate():
        model.eval()
        losses = []
        with torch.no_grad():
            for part in validation.split(batch):
                ids = part.to(device=device, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses.append(float(model(input_ids=ids, labels=ids, use_cache=False).loss))
        return sum(losses) / len(losses)
    initial = evaluate()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    generator = torch.Generator().manual_seed(20261116)
    steps = []
    started = time.monotonic()
    model.train()
    for step in range(args.pretrain_steps):
        if step and time.monotonic() - started >= args.max_train_seconds:
            break
        starts = torch.randint(len(train) - context + 1, (batch,), generator=generator).tolist()
        ids = torch.stack([train[start:start + context] for start in starts]).to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        row = {"step": step + 1, "loss": float(loss.detach()), "gradient_norm": float(norm)}
        steps.append(row)
        if step == 0 or (step + 1) % 10 == 0:
            print(json.dumps({"training": row, "elapsed_seconds": time.monotonic() - started}), flush=True)
    elapsed = time.monotonic() - started
    final = evaluate()
    update = float((model.get_input_embeddings().weight.detach() - before).abs().max())
    if not steps or update == 0.0:
        raise ValueError("training did not update the embedding")
    model.to(device="cpu", dtype=torch.bfloat16)
    return {"encoding": "UTF-8 bytes, IDs 0..255; no BOS/EOS/padding inserted",
            "train_text": str(args.train_text), "validation_text": str(args.validation_text),
            "train_bytes": len(train), "validation_targets": 32 * (context - 1),
            "context": context, "batch_size": batch, "requested_steps": args.pretrain_steps,
            "completed_steps": len(steps), "prediction_targets": len(steps) * batch * (context - 1),
            "optimizer": "AdamW", "learning_rate": 3e-4, "weight_decay": 0.01, "gradient_clip": 1.0,
            "parameter_dtype": "float32", "autocast_dtype": "bfloat16", "saved_dtype": "bfloat16",
            "validation_parameter_dtype": "float32 before BF16 save conversion",
            "initial_validation_nll": initial, "final_validation_nll": final,
            "embedding_max_abs_update": update, "training_seconds": elapsed, "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pretrain-steps", type=int, default=0)
    parser.add_argument("--train-text", type=Path)
    parser.add_argument("--validation-text", type=Path)
    parser.add_argument("--max-train-seconds", type=float, default=120.)
    args = parser.parse_args()
    if args.pretrain_steps < 0 or args.max_train_seconds <= 0:
        parser.error("pretraining steps must be nonnegative and time limit positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261116)
    config = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64,
        linear_value_head_dim=64, linear_conv_kernel_dim=4, max_position_embeddings=128,
        layer_types=["linear_attention", "full_attention"], tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": 0.5,
                         "mrope_interleaved": True, "mrope_section": [4, 6, 6]},
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    dense = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    parameter_count = sum(p.numel() for p in dense.parameters())
    training = pretrain(dense, args) if args.pretrain_steps else None
    dense_directory = args.output / "dense-bf16"
    dense.save_pretrained(dense_directory)
    if training is not None:
        with safe_open(dense_directory / "model.safetensors", framework="pt", device="cpu") as saved:
            if not torch.equal(saved.get_tensor("model.embed_tokens.weight"), dense.get_input_embeddings().weight):
                raise ValueError("saved checkpoint does not contain the trained embedding")
        training["saved_embedding_verified"] = True
        (args.output / "training.json").write_text(json.dumps(training, indent=2) + "\n")
    del dense
    report = {"schema": SCHEMA, "seed": 20261116, "parameters": parameter_count,
              "device": args.device, "forward_executed": training is not None,
              "export_forward_executed": False, "training": training,
              "versions": {name: importlib.metadata.version(name)
                           for name in ["torch", "transformers", "accelerate", "safetensors", "kernels"]},
              "cases": [{"name": "dense-bf16", "expected_load": True, "status": "exported",
                         "inventory": inventory(dense_directory)}]}
    variants = [
        ("block128", {}, True, None),
        ("block128-empty-extra", {"modules_to_convert": []}, True, None),
        ("block128-skip-gate", {"modules_to_not_convert": EXCLUDED + ["model.layers.0.mlp.gate_proj"]}, True, None),
        ("block64", {"weight_block_size": (64, 64)}, False, "128x128"),
        ("row128", {"weight_block_size": (1, 128)}, False, "128x128"),
        ("tensorwide", {"weight_block_size": None}, True, None),
        ("ue8m0", {"scale_fmt": "ue8m0"}, True, None),
        ("mxfp8", {"quant_method": "mxfp8", "weight_block_size": (1, 32), "scale_fmt": "ue8m0"}, False, "quantization method"),
        ("static", {"activation_scheme": "static"}, False, "dynamic activation"),
    ]
    for name, overrides, expected_load, error in variants:
        entry = {"name": name, "expected_load": expected_load, "expected_error": error}
        quantized = None
        try:
            options = {"modules_to_not_convert": EXCLUDED.copy()}
            options.update(overrides)
            quantized, info = AutoModelForCausalLM.from_pretrained(
                dense_directory, quantization_config=FineGrainedFP8Config(**options),
                dtype=torch.bfloat16, device_map=args.device, local_files_only=True,
                output_loading_info=True,
            )
            entry["loading_info"] = {key: sorted(value) if isinstance(value, set) else value
                                     for key, value in info.items()}
            if any(info.get(k) for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]):
                raise ValueError(f"HF loading diagnostics are not clean: {info}")
            directory = args.output / name
            quantized.save_pretrained(directory)
            entry.update(status="exported", inventory=inventory(directory),
                         quantization_config=json.loads((directory / "config.json").read_text())["quantization_config"])
            if name == "block128":
                sharded = args.output / "block128-sharded"
                quantized.save_pretrained(sharded, max_shard_size="200KB")
                report["cases"].append({"name": "block128-sharded", "expected_load": True,
                                         "status": "exported", "inventory": inventory(sharded),
                                         "quantization_config": entry["quantization_config"]})
        except Exception as exc:
            entry.update(status="export_error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        finally:
            del quantized
            gc.collect()
            torch.cuda.empty_cache()
        report["cases"].append(entry)
        (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"case": name, "status": entry["status"],
                          "dtypes": entry.get("inventory", {}).get("dtypes"), "error": entry.get("error")}), flush=True)
    if any(c["expected_load"] and c["status"] != "exported" for c in report["cases"]):
        raise SystemExit("a supported fixture could not be exported; see manifest.json")


if __name__ == "__main__":
    main()
