"""Offline source selection and reference reuse regressions."""
import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from safetensors.numpy import save_file

import fixture


def results(path, *keys):
    save_file({key: np.zeros(1, dtype=np.float32) for key in keys}, path)


def prepare_answers(checkpoint):
    directory = fixture.ROOT / "references/qwen3_5"
    directory.mkdir(parents=True)
    (directory / "complete.json").write_text(json.dumps({"checkpoint": str(checkpoint)}))
    (directory / "reference-bf16-cuda.json").write_text(json.dumps({
        "continuation": 1, "schedules": {"cached": [5, 1, 2]}, "cached_chunk_reference": "Flash",
        "tensor_file": "answers.safetensors", "trace_file": "trace.safetensors"}))
    results(directory / "answers.safetensors", "cached.2.logits", "flash.cached.2.logits")
    (directory / "trace.safetensors").touch()
    return directory


def offline_cuda():
    # Restoring sys.modules after importing torch would unload its native extension from the cache.
    torch = Mock()
    torch.cuda.is_available.return_value = True
    torch.cuda.get_device_name.return_value = "test"
    return patch.dict(sys.modules, {"torch": torch, "huggingface_hub": None})


class TinyFixtureTest(unittest.TestCase):
    def test_gradient_only_answers_refresh_just_smollm3_training(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fixture, "ROOT", Path(tmp)), \
                patch.object(fixture, "has_qwen_reference", return_value=True), \
                offline_cuda(), patch.object(fixture, "run") as generate:
            for marker in ("cpu.json", "cuda.json"):
                (fixture.ROOT / marker).touch()
            visual = fixture.ROOT / "gemma4-image-smoke"
            visual.mkdir()
            for name in ("model.safetensors", "config.json", "processor_config.json"):
                (visual / name).touch()
            model = fixture.ROOT / "smollm3"
            model.mkdir()
            (model / "training.json").write_text(json.dumps({"parameters": ["p"]}))
            tensors = model / "training.safetensors"
            original = ("logits", "loss", "grad.p")
            results(tensors, *original)
            fixture.tiny()
            generate.assert_called_once()
            results(tensors, *original, "weight.p", "master.p", "exp_avg.p", "exp_avg_sq.p")
            fixture.tiny()
            generate.assert_called_once_with("smollm3", "--training-fixture", model, "--device", "cuda:0",
                                             "--output", model / "training.json")


class FullFixtureTest(unittest.TestCase):
    def test_prepared_answers_belong_to_the_original_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fixture, "ROOT", Path(tmp) / "generated"), \
                patch.dict(sys.modules, {"torch": None, "huggingface_hub": None}):
            first, second = (Path(tmp) / name for name in ("first", "second"))
            for source in (first, second):
                source.mkdir()
                (source / "config.json").write_text('{"model_type":"qwen3_5"}')
            repo = fixture.MODELS["qwen3_5"]
            model = fixture.ROOT / repo
            model.parent.mkdir(parents=True)
            model.symlink_to(first, target_is_directory=True)
            answers = prepare_answers(first)
            parser = argparse.ArgumentParser()
            fixture.full(str(first), parser)  # Reuse needs neither CUDA nor a Hub client.

            def rejects(source):
                with contextlib.redirect_stderr(io.StringIO()) as message, self.assertRaises(SystemExit):
                    fixture.full(str(source), parser)
                self.assertIn("checkpoint source conflict", message.getvalue())

            rejects(second)
            tensor = answers / "answers.safetensors"
            tensor.unlink()  # A missing answer must not trigger a download through the link.
            rejects("https://huggingface.co/" + repo)
            self.assertEqual(model.resolve(), first)
            model.unlink()
            model.symlink_to(second, target_is_directory=True)
            results(tensor, "cached.2.logits", "flash.cached.2.logits")
            rejects(second)  # Even an externally replaced link must not reuse the old answers.

            # An explicitly local model can already occupy the download destination.
            model.unlink()
            first.rename(model)
            complete = answers / "complete.json"
            complete.write_text(json.dumps({"checkpoint": str(model), "hub_repo": None}))
            fixture.full(str(model), parser)
            with contextlib.chdir(fixture.ROOT):
                with contextlib.redirect_stderr(io.StringIO()) as message, self.assertRaises(SystemExit):
                    fixture.full(repo, parser)
                self.assertIn("ambiguous checkpoint source", message.getvalue())
                fixture.full("./" + repo, parser)
            rejects("https://huggingface.co/" + repo)
            complete.write_text(json.dumps({"checkpoint": str(model), "hub_repo": repo}))
            fixture.full("https://huggingface.co/" + repo, parser)
            rejects(model)

    def test_missing_flash_answer_regenerates_from_prepared_weights(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fixture, "ROOT", Path(tmp) / "generated"), \
                offline_cuda():
            model = fixture.ROOT / fixture.MODELS["qwen3_5"]
            model.mkdir(parents=True)
            (model / "config.json").write_text('{"model_type":"qwen3_5"}')
            tensor = prepare_answers(model) / "answers.safetensors"
            stock = ["cached.2.logits", "cached.2.state"]
            results(tensor, *stock, "flash.cached.2.logits")  # Flash cache state is absent.

            def generate(kind, checkpoint, *args):
                self.assertEqual((kind, checkpoint.resolve()), ("qwen3_5", model))
                results(tensor, *stock, *(f"flash.{key}" for key in stock))

            with patch.object(fixture, "run", side_effect=generate) as generator:
                for _ in range(2):
                    fixture.full(str(model), argparse.ArgumentParser())
                generator.assert_called_once()


if __name__ == "__main__":
    unittest.main()
