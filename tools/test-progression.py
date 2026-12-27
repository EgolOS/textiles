"""Test the progression graphics in a temporary repository."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

TOOLS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("progression", TOOLS / "progression.py")
progression = importlib.util.module_from_spec(spec)
spec.loader.exec_module(progression)


def data(values, **extra):
    return {"metric": "Decode", "unit": "tok/s", "milestones": [
        {"value": value, "date": f"2026-12-{day:02}", "pr": day, "author": "alice", "label": "A <fast> & small change"}
        for day, value in enumerate(values, 1)], **extra}


class ProgressionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.json = self.root / "docs/progression/alice/runner.json"
        self.json.parent.mkdir(parents=True)
        self.readme = self.root / "programs/alice/runner/README.md"
        self.readme.parent.mkdir(parents=True)
        self.readme.write_text("# Runner\n\nIntro.\n")

    def draw(self, content, *args, **more):
        self.json.write_text(json.dumps({"name": "Runner", "charts": {"decode": content, **more}}))
        self.errors = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(self.errors):
            return progression.main(["alice/runner", *args], self.root)

    def test_shapes_of_history(self):
        cases = {
            "rising": [10.5, 20, 30], "falling": [42.5, 21, 6.1], "mixed": [10, 30, 20], "flat": [5, 5],
            "zero": [0, 0], "small": [0.01, 0.02], "outlier": [1, 2, 3, 1200], "many": list(range(1, 10)),
        }
        for name, values in cases.items():
            for goal in (None, max(values) + 1, min(values)):
                with self.subTest(name, goal=goal):
                    self.assertEqual(self.draw(data(values, goal=goal)), 0, self.errors.getvalue())
                    root = ET.parse(self.json.with_name("runner-decode.svg")).getroot()
                    for text in root.iter("{http://www.w3.org/2000/svg}text"):
                        self.assertTrue(0 <= float(text.get("x")) <= progression.WIDTH)
                        self.assertTrue(0 <= float(text.get("y")) <= progression.HEIGHT)

    def test_text_never_overlaps(self):
        original, seen = progression.Canvas, []

        class Recorder(original):
            def __init__(self):
                super().__init__()
                seen.append(self)
        progression.Canvas = Recorder
        self.addCleanup(setattr, progression, "Canvas", original)
        callouts = [{"near": 2, "title": "A note", "text": "Some words about this step."}]
        for values in ([10, 20, 30], [30, 20, 10], [10, 30, 20], [100, 101, 102, 103, 200]):
            with self.subTest(values):
                self.assertEqual(self.draw(data(values, callouts=callouts, goal=25)), 0, self.errors.getvalue())
                boxes = seen[-1].boxes
                for i, (l1, t1, r1, b1) in enumerate(boxes):
                    for l2, t2, r2, b2 in boxes[i + 1:]:
                        self.assertFalse(l1 < r2 and l2 < r1 and t1 < b2 and t2 < b1,
                                         ((l1, t1, r1, b1), (l2, t2, r2, b2)))

    def test_embed_is_repeatable(self):
        self.assertEqual(self.draw(data([1, 2]), "--embed"), 0)
        first = self.readme.read_text()
        self.assertTrue(first.startswith("# Runner\n\n<!-- progression:start -->\n!["))
        self.assertIn("(../../../docs/progression/alice/runner-decode.svg)", first)
        self.assertTrue(first.endswith("\n\nIntro.\n"))
        self.draw(data([1, 2]), "--embed")
        self.assertEqual(self.readme.read_text(), first)
        self.draw(data([1, 3]), "--embed")
        self.assertEqual(self.readme.read_text(), first.replace("to 2 tok/s", "to 3 tok/s"))

    def test_decode_and_prefill(self):
        prefill = data([1000, 2000], metric="Prefill")
        self.assertEqual(self.draw(data([1, 2]), "--embed", prefill=prefill), 0)
        self.assertIn("Runner decode went", self.json.with_name("runner-decode.svg").read_text())
        self.assertIn("Runner prefill went", self.json.with_name("runner-prefill.svg").read_text())
        text = self.readme.read_text()
        self.assertLess(text.index("runner-decode.svg"), text.index("runner-prefill.svg"))
        self.assertEqual(text.count("progression:start"), 1)

    def test_one_bad_chart_changes_nothing(self):
        before = self.readme.read_text()
        self.assertEqual(self.draw(data([1, 2]), "--embed", prefill=data([1])), 1)
        self.assertIn("prefill: milestones needs at least two", self.errors.getvalue())
        self.assertEqual(self.readme.read_text(), before)
        self.assertEqual(list(self.json.parent.glob("*.svg")), [])

    def test_bad_data_is_reported(self):
        late = data([1, 2])
        late["milestones"].reverse()
        for content, message in (
            (data([1]), "at least two"), (late, "date order"), (data([1, "2"]), "must be a number"),
            (data([1, 2], callouts=[{"near": 99, "title": "x"}]), "no milestone"),
            (data(range(1, 25)), "too many milestones"),
        ):
            with self.subTest(message):
                self.assertEqual(self.draw(content), 1)
                self.assertIn(message, self.errors.getvalue())


if __name__ == "__main__":
    unittest.main()
