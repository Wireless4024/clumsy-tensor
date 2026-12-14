"""Original driver calling the pinned public HF image processors on RGB8 tensors.

CPU Torchvision is the canonical integer-pixel contract on all Clumsy devices.
No resize, normalization or patch-packing formulas are reproduced here.
"""
import argparse
import json
from pathlib import Path
import torch
import torchvision
import transformers
from safetensors.torch import save_file
from transformers import Gemma4ImageProcessor, Qwen2VLImageProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    qwen = dict(patch_size=2, temporal_patch_size=2, merge_size=2,
                size={"shortest_edge": 64, "longest_edge": 256},
                image_mean=[0.5, 0.25, 0.75], image_std=[0.5, 0.4, 0.3])
    gemma = dict(patch_size=2, pooling_kernel_size=3, max_soft_tokens=70)
    recipes = [
        ("qwen_mixed", "qwen", qwen, [(8, 12), (19, 29), (3, 5), (10, 14), (8, 12)]),
        ("qwen_rescale", "qwen", dict(qwen, do_resize=False, do_normalize=False), [(8, 12)]),
        ("qwen_normalize", "qwen", dict(qwen, do_resize=False, do_rescale=False), [(8, 12)]),
        ("qwen_raw", "qwen", dict(qwen, do_resize=False, do_normalize=False, do_rescale=False), [(8, 12)]),
        ("qwen_checkpoint_geometry", "qwen", dict(patch_size=16, temporal_patch_size=2, merge_size=2,
            size={"shortest_edge": 65536, "longest_edge": 16777216}, image_mean=[0.5]*3, image_std=[0.5]*3), [(37, 51)]),
        ("gemma_mixed", "gemma", gemma, [(24, 36), (1, 3200), (36, 24), (24, 36)]),
        ("gemma_no_resize", "gemma", dict(gemma, do_resize=False), [(12, 18)]),
        ("gemma_normalize", "gemma", dict(gemma, do_normalize=True, image_mean=[0.1, 0.2, 0.3], image_std=[0.7, 0.5, 0.9]), [(7, 11)]),
        ("gemma_raw", "gemma", dict(gemma, do_resize=False, do_rescale=False), [(12, 18)]),
        ("gemma_budget", "gemma", dict(gemma, max_soft_tokens=140), [(13, 7)]),
    ]
    tensors, cases = {}, []
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, family, options, sizes in recipes:
        processor = (Qwen2VLImageProcessor if family == "qwen" else Gemma4ImageProcessor)(**options)
        inputs = []
        for i, (h, w) in enumerate(sizes):
            y = torch.arange(h, dtype=torch.int64).reshape(h, 1, 1)
            x = torch.arange(w, dtype=torch.int64).reshape(1, w, 1)
            c = torch.arange(3, dtype=torch.int64).reshape(1, 1, 3)
            pixels = ((y * 43 + x * 71 + c * 83 + (x > w//2)*97 + i * 11) % 256).to(torch.uint8)
            inputs.append(pixels)
            tensors[f"{name}.source.{i}"] = pixels.contiguous()
        answer = processor(images=inputs, input_data_format="channels_last", return_tensors="pt", device="cpu")
        # Native processors always expose F32 patch values, also when transforms
        # are disabled. Position/grid tensors retain upstream I64 values.
        tensors[f"{name}.pixels"] = answer["pixel_values"].float().contiguous()
        positions = answer["image_grid_thw" if family == "qwen" else "image_position_ids"]
        tensors[f"{name}.positions"] = positions.contiguous()
        soft_tokens = answer.get("num_soft_tokens_per_image")
        if soft_tokens is not None:
            soft_tokens = soft_tokens.tolist() if isinstance(soft_tokens, torch.Tensor) else soft_tokens
        config = processor.to_dict()
        if family == "gemma":
            config = {"processor_class": "Gemma4Processor", "image_processor": config}
        directory = args.directory / name
        directory.mkdir(exist_ok=True)
        (directory / ("preprocessor_config.json" if family == "qwen" else "processor_config.json")).write_text(json.dumps(config, indent=2)+"\n")
        cases.append(dict(name=name, family=family, sizes=sizes, soft_tokens=soft_tokens))
        print(f"IMAGE_PROCESSOR_REFERENCE {name}: {tuple(answer['pixel_values'].shape)}", flush=True)
    save_file(tensors, str(args.directory / "reference.safetensors"))
    metadata = dict(recipe=1, torch=torch.__version__, torch_git=torch.version.git_version,
                    torchvision=torchvision.__version__, transformers=transformers.__version__,
                    backend="Torchvision CPU RGB8", tensor_file="reference.safetensors", cases=cases)
    (args.directory / "reference.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    main()
