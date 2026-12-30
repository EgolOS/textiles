"""Check the default exported package without a GPU or model weights."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    from loom.model import ModelCard
except ModuleNotFoundError:
    ModelCard = None


ROOT = Path(__file__).resolve().parents[1]
MEASURED = "a14f04453b42816661aeeb5cb65b19e2eb8996f26760180e36f6471aba7635bf"


def _selected_files(card_text: str, parsed: dict) -> list[str]:
    if ModelCard is not None:
        return list(ModelCard.parse(card_text).select(preset="chat").files)
    preset = parsed["presets"]["chat"]
    prog = parsed["programs"][preset["programs"]]
    svc = parsed["variants"][preset["variant"]]["services"][preset["service"]]
    files: list[str] = []
    for item in prog.get("inputs", []):
        if isinstance(item, str):
            files.append(item)
        else:
            files.append(item["path"])
            files.extend(item.get("data", []))
    files.extend(prog.get("libraries", []))
    for group in svc.get("parameters", {}).values():
        for f in group.get("files", []):
            files.append(f["path"])
    files.extend(svc.get("tokenizers", {}).values())
    return files


class PackageTests(unittest.TestCase):
    def _check_variant(self, variant: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "nemochonk"
            args = [sys.executable, "-B", ROOT / "variants/export.py", dest]
            if variant != "stock":
                args.extend(["--variant", variant])
            subprocess.run(args, check=True)
            card = (dest / "model.json").read_text()
            parsed = json.loads(card)
            selected = _selected_files(card, parsed)
            self.assertEqual(parsed["model"]["id"], "Quat3rnion/nemochonk")
            exec_cfg = parsed["presets"]["chat"]["execution"]
            self.assertEqual(exec_cfg["rows"], 8)
            self.assertEqual(exec_cfg["max_sessions"], 16)
            self.assertEqual(exec_cfg["context_capacity"], 1048576)
            self.assertEqual(exec_cfg["prefill_capacity"], 8192)
            self.assertEqual(exec_cfg["draft_depth"], 7)
            self.assertEqual(exec_cfg["prefix_cache_capacity"], 2)
            self.assertEqual(exec_cfg["session_cache_capacity"], 0)
            weights = [p for p in selected if p.startswith("parameter/")]
            self.assertEqual(weights.count("parameter/vision.safetensors"), 1)
            self.assertEqual(len(weights), 19)  # 18 text shards and Pixtral
            self.assertNotIn("parameter/ppw2.safetensors", weights)
            for p in selected:
                if p not in weights:
                    self.assertTrue((dest / p).is_file(), p)
            self.assertFalse((dest / "parameter").exists())
            for name in ("ATTENTION-LICENSE", "ATTENTION-CREDITS.md"):
                self.assertTrue((dest / name).is_file())
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                self.assertTrue((dest / "tekken" / name).is_file())
            program = (dest / "program/llm.loom").read_bytes()
            self.assertEqual(hashlib.sha256(program).hexdigest(), MEASURED)

    def test_default_package(self):
        self._check_variant("stock")

    def test_abliterated_package(self):
        self._check_variant("abliterated")

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            args = [sys.executable, "-B", ROOT / "variants/export.py", dest]
            dest.mkdir()
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertEqual(list(dest.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
