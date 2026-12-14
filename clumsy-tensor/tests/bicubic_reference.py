"""Original reference driver: actual ATen antialiased bicubic forward/backward.

U8 deliberately uses ATen CPU semantics on every Clumsy owner. Floating references
are backend matched. No interpolation/filter mathematics is reproduced here.
"""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    geometries = [
        ((1, 3, 19, 29), (12, 16), False),
        ((1, 3, 3, 5), (8, 12), False),
        ((2, 2, 7, 13), (15, 4), True),
        ((1, 3, 8, 12), (8, 12), False),
        ((1, 1, 1, 17), (9, 5), False),
        ((1, 2, 11, 1), (4, 7), False),
        ((1, 1, 13, 17), (1, 1), False),
        ((1, 3, 257, 129), (5, 3), False),
        ((1, 3, 9, 13), (9, 5), False),
        ((1, 3, 9, 13), (17, 13), False),
    ]
    tensors, cases = {}, []
    for dtype in (torch.uint8, torch.float32, torch.float64):
        for case, (shape, size, strided) in enumerate(geometries):
            name = f"{str(dtype).split('.')[-1]}_{case}"
            raw_shape = (*shape[:2], shape[2] + 2, shape[3] + 3) if strided else shape
            count = 1
            for value in raw_shape:
                count *= value
            indices = torch.arange(count, dtype=torch.int64).reshape(raw_shape)
            raw = ((indices * 73 + (indices // 7) * 19) % 256).to(dtype)
            if dtype != torch.uint8:
                raw = (raw - 128) / 97
            tensors[name + ".source"] = raw.clone()
            device = "cpu" if dtype == torch.uint8 else args.device
            source = raw.to(device)
            if strided:
                source = source[:, :, 1:1 + shape[2], 2:2 + shape[3]]
            source = source.detach().requires_grad_(dtype != torch.uint8)
            limitation = None
            try:
                output = torch.nn.functional.interpolate(source, size=size, mode="bicubic", align_corners=False, antialias=True)
            except RuntimeError as error:
                if not device.startswith("cuda") or "Too much shared memory required" not in str(error):
                    raise
                limitation = str(error)
                device = "cpu"
                source = source.detach().cpu().requires_grad_(True)
                output = torch.nn.functional.interpolate(source, size=size, mode="bicubic", align_corners=False, antialias=True)
                print(f"BICUBIC_REFERENCE_LIMIT {name}: {limitation}; saved CPU oracle", flush=True)
            tensors[name + ".output"] = output.detach().cpu().contiguous()
            if dtype != torch.uint8:
                seed = torch.arange(output.numel(), dtype=dtype).reshape(output.shape).remainder(11).sub(5).div(7).to(device)
                gradient, = torch.autograd.grad(output, source, seed)
                tensors[name + ".seed"] = seed.cpu().contiguous()
                tensors[name + ".gradient"] = gradient.cpu().contiguous()
            cases.append({"name": name, "shape": shape, "size": size, "strided": strided,
                          "reference_device": device, "cuda_limitation": limitation})
    args.directory.mkdir(parents=True, exist_ok=True)
    backend = "cuda" if args.device.startswith("cuda") else "cpu"
    tensor_file = f"reference-{backend}.safetensors"
    save_file(tensors, str(args.directory / tensor_file))
    metadata = {"recipe": 1, "torch": torch.__version__, "torch_git": torch.version.git_version,
                "device": args.device, "u8_contract": "ATen CPU per-axis fixed-point",
                "tensor_file": tensor_file, "cases": cases}
    (args.directory / f"reference-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"BICUBIC_REFERENCE {backend}: {len(cases)} cases", flush=True)


if __name__ == "__main__":
    main()
