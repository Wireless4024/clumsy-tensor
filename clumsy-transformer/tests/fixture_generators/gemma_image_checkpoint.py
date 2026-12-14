"""Create a tiny seeded Gemma4 or Qwen3.5 image/text training checkpoint on CPU. No dataset or oracle."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers

import vision


def create(directory, family="gemma4"):
    vision.create(directory, family)
    bos_eos = ["[EOS]", "[BOS]"] if family == "gemma4" else ["[BOS]", "[EOS]"]
    words = ["[PAD]", *bos_eos, "[UNK]", "Which", "digit", "is", "shown", "?", "Answer", ":"] + list("0123456789")
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(directory / "tokenizer.json"))
    return tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new checkpoint directory")
    parser.add_argument("--family", choices=("gemma4", "qwen3_5"), default="gemma4")
    parser.add_argument("--smoke", nargs="?", type=int, const=16, metavar="VISION_WIDTH",
                        help="weights and raw-RGB settings only; optional Gemma vision width (default: 16)")
    args = parser.parse_args()
    if args.smoke is not None:
        if args.family != "gemma4":
            parser.error("--smoke is the Gemma CPU fixture")
        vision.create_model(args.output, "gemma4", gemma_vision_width=args.smoke)
        (args.output / "processor_config.json").write_text(json.dumps({"image_processor": vision.GEMMA_IMAGE_PROCESSOR}))
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        create(args.output, args.family)
