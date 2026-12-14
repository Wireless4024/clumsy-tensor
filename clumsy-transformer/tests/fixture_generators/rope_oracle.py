"""What Transformers makes of a config's rotary members: the standardized rule and the frequencies it builds."""
import argparse
import copy
import importlib.metadata
import json
import logging
import re
import struct
import sys
from pathlib import Path

import torch
import transformers
from transformers import (
    Gemma4TextConfig, Gemma4VisionConfig, Qwen3_5TextConfig, Qwen3_5VisionConfig, Qwen3ASRConfig, Qwen3Config,
    Qwen3VLTextConfig, Qwen3VLVisionConfig, SmolLM3Config,
)
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding, Gemma4VisionRotaryEmbedding
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding, Qwen3_5VisionRotaryEmbedding
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding, Qwen3VLVisionRotaryEmbedding
from transformers.models.smollm3.modeling_smollm3 import SmolLM3RotaryEmbedding

TEXT = {"hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "max_position_embeddings": 128, "vocab_size": 64}
VISION = {"hidden_size": 64, "num_heads": 4, "num_attention_heads": 4, "depth": 2, "num_hidden_layers": 2,
          "intermediate_size": 96}
# Config class, rotary module, geometry, and the key of a nested object that holds the rotary members.
CLASSES = {
    "smollm3": (SmolLM3Config, SmolLM3RotaryEmbedding, TEXT, None),
    "qwen3_5_text": (Qwen3_5TextConfig, Qwen3_5TextRotaryEmbedding, TEXT, None),
    "qwen3_vl_text": (Qwen3VLTextConfig, Qwen3VLTextRotaryEmbedding, TEXT, None),
    "qwen3": (Qwen3Config, Qwen3RotaryEmbedding, TEXT, None),
    "qwen3_asr": (Qwen3ASRConfig, Qwen3RotaryEmbedding, TEXT, "text_config"),
    "qwen3_vl_vision": (Qwen3VLVisionConfig, Qwen3VLVisionRotaryEmbedding, VISION, None),
    "qwen3_5_vision": (Qwen3_5VisionConfig, Qwen3_5VisionRotaryEmbedding, VISION, None),
    "gemma4_vision": (Gemma4VisionConfig, Gemma4VisionRotaryEmbedding, dict(VISION, head_dim=16), None),
    "gemma4_text": (Gemma4TextConfig, Gemma4TextRotaryEmbedding,
                    dict(TEXT, num_hidden_layers=6, global_head_dim=32), None),
}
YARN = {"rope_type": "yarn", "factor": 4, "original_max_position_embeddings": 32}
# A trained context whose blended range falls between channel pairs, so rounding that range changes the table.
WIDE = {"rope_type": "yarn", "factor": 4, "original_max_position_embeddings": 2048, "rope_theta": 1e4}
LLAMA3 = {"rope_type": "llama3", "factor": 8, "original_max_position_embeddings": 32, "low_freq_factor": 1,
          "high_freq_factor": 4, "rope_theta": 1e4}
PROPORTIONAL = {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25}
PAIR = {"full_attention": PROPORTIONAL, "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}
# (class, name, rotary members). Names are stable keys for the Rust tests.
PROBES = [
    ("smollm3", "none", {}),
    ("smollm3", "stock", {"rope_theta": 1e4, "rope_scaling": None}),
    ("smollm3", "object_base_fills_rule", {"rope_theta": 7, "rope_parameters": {"rope_type": "default"}}),
    ("smollm3", "rule_base_wins", {"rope_theta": 999, "rope_parameters": {"rope_theta": 7}}),
    ("smollm3", "scaling_replaces_keeps_object_base",
     {"rope_theta": 7, "rope_parameters": {"rope_theta": 9}, "rope_scaling": {"type": "default"}}),
    ("smollm3", "scaling_replaces_class_base", {"rope_parameters": {"rope_theta": 7}, "rope_scaling": {"type": "default"}}),
    ("smollm3", "empty_scaling", {"rope_parameters": {"rope_theta": 9}, "rope_scaling": {}}),
    ("smollm3", "false_scaling", {"rope_parameters": {"rope_theta": 9}, "rope_scaling": False}),
    ("smollm3", "rope_type_beats_type_in_scaling", {"rope_scaling": {"type": "yarn", "rope_type": "default", "factor": 8}}),
    ("smollm3", "rope_type_beats_type", {"rope_parameters": {"type": "yarn", "rope_type": "default"}}),
    ("smollm3", "yarn", {"rope_parameters": dict(YARN, rope_theta=1e4)}),
    ("smollm3", "yarn_legacy_trained_from_limit", {"rope_scaling": {"type": "yarn", "factor": 8}}),
    ("smollm3", "yarn_object_trained_overrides",
     {"original_max_position_embeddings": 16, "rope_parameters": dict(YARN, factor=8, original_max_position_embeddings=64)}),
    ("smollm3", "yarn_without_factor", {"rope_parameters": {"rope_type": "yarn"}}),
    ("smollm3", "yarn_null_factor", {"rope_parameters": dict(YARN, factor=None)}),
    ("smollm3", "yarn_small_factor", {"rope_parameters": dict(YARN, factor=0.5)}),
    ("smollm3", "yarn_unit_base", {"rope_parameters": dict(YARN, rope_theta=1)}),
    ("smollm3", "yarn_wide", {"rope_parameters": WIDE}),
    ("smollm3", "yarn_null_truncate", {"rope_parameters": dict(WIDE, truncate=None)}),
    ("smollm3", "yarn_false_truncate", {"rope_parameters": dict(WIDE, truncate=False)}),
    ("smollm3", "yarn_true_truncate", {"rope_parameters": dict(WIDE, truncate=True)}),
    ("smollm3", "yarn_zero_beta_fast", {"rope_parameters": dict(YARN, beta_fast=0)}),
    ("smollm3", "yarn_mscale", {"rope_parameters": dict(YARN, mscale=1, mscale_all_dim=0)}),
    ("smollm3", "yarn_attention_factor", {"rope_parameters": dict(YARN, attention_factor=2.5)}),
    ("smollm3", "yarn_partial", {"rope_parameters": dict(YARN, factor=2, partial_rotary_factor=0.5)}),
    ("smollm3", "rule_partial_ignored", {"rope_parameters": {"partial_rotary_factor": 0.5}}),
    ("smollm3", "object_partial_ignored", {"partial_rotary_factor": 0.5}),
    ("smollm3", "null_object_base", {"rope_theta": None}),
    ("smollm3", "null_rule_base", {"rope_parameters": {"rope_theta": None}}),
    ("smollm3", "unknown_kind", {"rope_parameters": {"rope_type": "bogus"}}),
    ("smollm3", "linear", {"rope_parameters": {"rope_type": "linear", "factor": 2}}),
    ("smollm3", "llama3", {"rope_parameters": LLAMA3}),
    ("smollm3", "nested_in_flat_class", {"rope_parameters": {"full_attention": {"rope_theta": 7}}}),
    ("qwen3_5_text", "none", {}),
    ("qwen3_5_text", "null_object_partial", {"partial_rotary_factor": None}),
    ("qwen3_5_text", "object_partial", {"partial_rotary_factor": 0.5}),
    ("qwen3_5_text", "rule_partial_wins", {"partial_rotary_factor": 0.5, "rope_parameters": {"partial_rotary_factor": 0.75}}),
    ("qwen3_5_text", "sections_default", {"rope_parameters": {"partial_rotary_factor": 1}}),
    ("qwen3_5_text", "sections_3_2_3", {"rope_parameters": {"partial_rotary_factor": 1, "mrope_section": [3, 2, 3]}}),
    ("qwen3_5_text", "sections_2_2_4", {"rope_parameters": {"partial_rotary_factor": 1, "mrope_section": [2, 2, 4]}}),
    ("qwen3_5_text", "sections_24_20_20", {"rope_parameters": {"partial_rotary_factor": 1, "mrope_section": [24, 20, 20]}}),
    ("qwen3_5_text", "wide_head_sections",
     {"head_dim": 64, "rope_parameters": {"partial_rotary_factor": 0.5, "mrope_section": [3, 2, 3]}}),
    ("qwen3_5_text", "wide_head_default_sections", {"head_dim": 64, "rope_parameters": {"partial_rotary_factor": 0.25}}),
    ("qwen3_5_text", "odd_rotated_width", {"head_dim": 6, "rope_parameters": {"partial_rotary_factor": 0.5}}),
    ("qwen3_5_text", "yarn_partial",
     {"rope_parameters": dict(YARN, partial_rotary_factor=0.5, rope_theta=1e7, original_max_position_embeddings=64)}),
    ("qwen3_5_text", "yarn_class_partial", {"rope_parameters": {"rope_type": "yarn", "factor": 4}}),
    ("qwen3_5_text", "scaling_replaces",
     {"rope_parameters": {"rope_theta": 5, "mrope_section": [2, 3, 3]},
      "rope_scaling": {"type": "default", "mrope_section": [3, 2, 3]}}),
    ("qwen3_vl_text", "none", {}),
    ("qwen3_vl_text", "scaling_base_wins", {"rope_theta": 100, "rope_scaling": {"rope_theta": 50}}),
    ("qwen3_vl_text", "scaling_takes_object_base", {"rope_theta": 100, "rope_scaling": {"type": "default"}}),
    ("qwen3_vl_text", "legacy_stock", {"rope_scaling": {"type": "default", "mrope_section": [2, 3, 3]}}),
    ("qwen3_vl_text", "scaling_replaces_with_yarn",
     {"rope_parameters": {"rope_type": "default", "rope_theta": 5}, "rope_scaling": {"rope_type": "yarn", "factor": 2}}),
    ("qwen3_vl_text", "rule_partial_ignored", {"rope_parameters": {"partial_rotary_factor": 0.5}}),
    ("qwen3", "none", {}),
    ("qwen3", "object_base", {"rope_theta": 1e6}),
    ("qwen3", "saved_rule", {"rope_parameters": {"rope_theta": 1e6, "rope_type": "default"}}),
    ("qwen3", "three_bases",
     {"rope_theta": 100, "rope_parameters": {"rope_theta": 200}, "rope_scaling": {"type": "default", "rope_theta": 300}}),
    ("qwen3", "scaling_drops_rule_base",
     {"rope_theta": 100, "rope_parameters": {"rope_theta": 200}, "rope_scaling": {"type": "default"}}),
    ("qwen3", "stock_tts_talker",
     {"rope_theta": 1e6, "rope_scaling": {"interleaved": True, "mrope_section": [4, 2, 2], "rope_type": "default",
                                          "type": "default"}}),
    ("qwen3_asr", "none", {}),
    ("qwen3_asr", "null_object_base", {"rope_theta": None}),
    ("qwen3_asr", "scaling_drops_rule_base",
     {"rope_theta": 100, "rope_parameters": {"rope_theta": 200}, "rope_scaling": {"type": "default"}}),
    ("qwen3_vl_vision", "none", {}),
    ("qwen3_vl_vision", "default_named", {"rope_parameters": {"rope_type": "default"}}),
    ("qwen3_vl_vision", "default_with_base", {"rope_parameters": {"rope_type": "default", "rope_theta": 50}}),
    ("qwen3_vl_vision", "yarn", {"rope_parameters": {"type": "yarn", "factor": 2}}),
    ("qwen3_vl_vision", "scaling_base", {"rope_scaling": {"rope_theta": 50}}),
    ("qwen3_vl_vision", "scaling_takes_object_base", {"rope_theta": 50, "rope_scaling": {"type": "default"}}),
    ("qwen3_5_vision", "none", {}),
    ("qwen3_5_vision", "default_with_base", {"rope_parameters": {"rope_type": "default", "rope_theta": 50}}),
    ("gemma4_vision", "none", {}),
    ("gemma4_vision", "object_base", {"rope_theta": 50, "rope_parameters": {"rope_type": "default"}}),
    ("gemma4_vision", "rule_base_wins", {"rope_theta": 50, "rope_parameters": {"rope_type": "default", "rope_theta": 70}}),
    ("gemma4_text", "none", {}),
    ("gemma4_text", "null_scaling", {"rope_scaling": None}),
    ("gemma4_text", "empty_scaling", {"rope_scaling": {}}),
    ("gemma4_text", "flat_scaling", {"rope_scaling": {"rope_type": "default"}}),
    ("gemma4_text", "flat_yarn_scaling", {"rope_scaling": {"type": "yarn"}}),
    ("gemma4_text", "pair_scaling", {"rope_scaling": PAIR}),
    ("gemma4_text", "type_spelling",
     {"rope_parameters": {"full_attention": {"type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25},
                          "sliding_attention": {"type": "default", "rope_theta": 1e4}}}),
    ("gemma4_text", "empty_kind_with_object_base",
     {"rope_theta": 7, "rope_parameters": {"full_attention": PROPORTIONAL, "sliding_attention": {}}}),
    ("gemma4_text", "empty_kind", {"rope_parameters": {"full_attention": PROPORTIONAL, "sliding_attention": {}}}),
    ("gemma4_text", "proportional_factor", {"rope_parameters": dict(PAIR, full_attention=dict(PROPORTIONAL, factor=2))}),
    ("gemma4_text", "full_yarn", {"rope_parameters": dict(PAIR, full_attention=WIDE)}),
    ("gemma4_text", "full_yarn_false_truncate", {"rope_parameters": dict(PAIR, full_attention=dict(WIDE, truncate=False))}),
    ("gemma4_text", "full_yarn_partial",
     {"rope_parameters": dict(PAIR, full_attention=dict(YARN, rope_theta=1e6, partial_rotary_factor=0.25))}),
    ("gemma4_text", "unknown_member", {"rope_parameters": dict(PAIR, full_attention=dict(PROPORTIONAL, wobble=3))}),
]
SAVED = ("rope_parameters", "rope_scaling", "rope_theta", "partial_rotary_factor", "original_max_position_embeddings")


def bits(tensor):
    """f32 bit patterns, so a reader compares exact values without a decimal round trip."""
    return [struct.unpack("<I", struct.pack("<f", value))[0] for value in tensor.flatten().tolist()]


def stable(message):
    """Transformers prints Python sets, whose order changes between runs; sort their members."""
    return re.sub(r"\{([^{}]*)\}", lambda found: "{" + ", ".join(sorted(found[1].split(", "))) + "}", message)


def failure(error):
    return {"error": type(error).__name__, "message": stable(str(error))}


def axes(rotary, pairs):
    """Which position axis (0 temporal, 1 height, 2 width) each channel pair of a multimodal table reads."""
    grid = torch.arange(3, dtype=torch.float).reshape(3, 1, 1, 1).expand(3, 1, 1, pairs).clone()
    return [int(axis) for axis in rotary.recomposition_frequencies(grid)[0, 0, :pairs].tolist()]


def built(rotary, config):
    if isinstance(rotary, Gemma4TextRotaryEmbedding):
        return {"kinds": {kind: {"rope_type": rotary.rope_type[kind],
                                 "inv_freq": bits(getattr(rotary, f"{kind}_inv_freq")),
                                 "attention_scaling": float(getattr(rotary, f"{kind}_attention_scaling"))}
                          for kind in rotary.rope_type}}
    result = {"rope_type": rotary.rope_type, "inv_freq": bits(rotary.inv_freq),
              "attention_scaling": float(rotary.attention_scaling)}
    if hasattr(rotary, "mrope_section"):
        result["mrope_section"] = list(rotary.mrope_section)
        result["axes"] = axes(rotary, rotary.inv_freq.numel())
    return result


def probe(family, members, records):
    config_type, rotary_type, geometry, nested = CLASSES[family]
    document = dict(geometry, **copy.deepcopy(members))
    result = {"members": copy.deepcopy(members)}
    records.clear()
    try:
        config = config_type.from_dict({nested: document} if nested else document)
        config = getattr(config, nested) if nested else config
    except Exception as error:
        return dict(result, config=failure(error), warnings=list(records))
    saved = config.to_dict()
    result.update(config="ok", rope_parameters=copy.deepcopy(config.rope_parameters),
                  saved={key: saved[key] for key in SAVED if key in saved})
    try:
        rotary = rotary_type(config)
        result.update(build="ok", built_rope_parameters=copy.deepcopy(config.rope_parameters), **built(rotary, config))
    except Exception as error:
        result.update(build=failure(error), built_rope_parameters=copy.deepcopy(config.rope_parameters))
    return dict(result, warnings=list(records))


class Collect(logging.Handler):
    def __init__(self, records):
        super().__init__()
        self.records = records

    def emit(self, record):
        self.records.append(stable(record.getMessage()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON reference to write")
    args = parser.parse_args()
    records = []
    transformers.logging.get_logger().addHandler(Collect(records))
    transformers.logging.set_verbosity_warning()
    probes = {}
    for family, name, members in PROBES:
        probes.setdefault(family, {})[name] = probe(family, members, records)
    reference = {"python": sys.version.split()[0],
                 "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers")},
                 "geometry": {family: dict(geometry, **({"nested": nested} if nested else {}))
                              for family, (_, _, geometry, nested) in CLASSES.items()},
                 "probes": probes}
    args.output.write_text(json.dumps(reference, indent=1) + "\n")


if __name__ == "__main__":
    main()
