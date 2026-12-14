"""Check real HF modules against tracked recipes and formatted Rust.

Requires the reference Python packages and the workspace rustfmt toolchain.
Rust/HF numerical checks live in tests/smollm3.rs.
"""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import unittest

import torch
from transformers import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import SmolLM3MLP

spec = importlib.util.spec_from_file_location(
    "smollm3_mlp", Path(__file__).resolve().parents[1] / "tests/fixture_generators/smollm3_mlp.py")
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class ExportTests(unittest.TestCase):
    def module(self, hidden_size=16, intermediate_size=24, **options):
        return SmolLM3MLP(SmolLM3Config(hidden_size=hidden_size, intermediate_size=intermediate_size, **options)).eval()

    def test_generated_source_is_current_and_constructor_bindings_are_symbolic(self):
        module = self.module()
        recipe = exporter.export_mlp(module)
        rust, typed = exporter.emit_rust_mlp(module, recipe)
        package = Path(__file__).resolve().parents[1]
        self.assertEqual(recipe, json.loads((package / "tests/fixtures/smollm3/mlp/recipe.json").read_text()))
        # Compare the emitted program in the checked-in artifact's formatting.
        formatted_rust = subprocess.run(
            ["rustfmt", "--edition", "2024", "--config-path", str(package.parent / "rustfmt.toml"),
             "--emit", "stdout"],
            input=rust, text=True, capture_output=True, check=True, cwd=package.parent,
        ).stdout
        self.assertEqual(formatted_rust, (package / "src/gated_mlp.rs").read_text())
        self.assertEqual(typed, json.loads((package / "tests/fixtures/smollm3/mlp/typed-recipe.json").read_text()))
        # Equal dimensions must not collapse two independent constructor parameters.
        other = self.module(8, 8)
        other_rust, other_typed = exporter.emit_rust_mlp(other, exporter.export_mlp(other))
        self.assertEqual(rust, other_rust)
        self.assertEqual(other_typed["config"]["hidden_size"], 8)
        self.assertEqual(other_typed["config"]["intermediate_size"], 8)

    def test_emission_uses_graph_edges_instead_of_a_handwritten_mlp_forward(self):
        module = self.module()
        recipe = exporter.export_mlp(module)
        rust, _ = exporter.emit_rust_mlp(module, recipe)
        changed = copy.deepcopy(recipe)
        mul = next(node for node in changed["config"]["nodes"] if node["module"]["kind"] == "clumsy.math.mul")
        mul["inputs"].reverse()
        changed_rust, _ = exporter.emit_rust_mlp(module, changed)
        self.assertIn("v1.mul(&v2).await?", rust)
        self.assertIn("v2.mul(&v1).await?", changed_rust)
        self.assertNotEqual(rust, changed_rust)

    def test_unsupported_operations_and_incorrect_constructor_bindings_are_rejected(self):
        for options in [{"mlp_bias": True}, {"hidden_act": "gelu"}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                exporter.export_mlp(self.module(**options))
        module = self.module()
        module.gate_proj = torch.nn.Linear(15, 24, bias=False)
        with self.assertRaisesRegex(ValueError, "constructor dimension binding"):
            exporter.emit_rust_mlp(module, exporter.export_mlp(module))
        module = self.module()
        recipe = exporter.export_mlp(module)
        recipe["config"]["nodes"][0]["module"]["scope"] = "unknown_projection"
        with self.assertRaisesRegex(ValueError, "missing constructor dimension binding"):
            exporter.emit_rust_mlp(module, recipe)


if __name__ == "__main__":
    unittest.main()
