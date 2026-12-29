"""Compare two real saves made with the same up-to-date version."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("run_experiment.py").resolve()


class ValidationUpdateTests(unittest.TestCase):
    def test_output_does_not_overwrite_the_other_artifacts(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plan = root / "itinerary.md"
        page = root / "experience.html"
        for name in ("itinerary.md", "experience.html", "ITINERARY.MD..", "experience.html "):
            with self.subTest(name=name):
                plan.write_bytes(b"previous plan")
                page.write_bytes(b"previous page")
                run = subprocess.run([sys.executable, "-B", "-X", "utf8", str(SCRIPT),
                                      "--scenario", "omit-return", "--output", name],
                                     cwd=root, capture_output=True)
                self.assertEqual(run.returncode, 2)
                self.assertEqual(plan.read_bytes(), b"previous plan")
                self.assertEqual(page.read_bytes(), b"previous page")

    def test_only_the_last_revision_changes(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))

        def run(folder, *args):
            run = subprocess.run([sys.executable, "-B", "-X", "utf8", str(SCRIPT), *args],
                                 cwd=root, check=True, capture_output=True, encoding="utf-8")
            data = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            self.assertFalse(data["invalid_parameters"]["ok"])
            self.assertEqual(data["stale_write"]["error"], "version_conflict")
            self.assertIn("16:00", data["fresh_read"]["text"])
            save = data["events"][-2]["result"]
            self.assertTrue(save["ok"])
            self.assertEqual(save["version"], data["revised"]["version"])
            self.assertEqual((folder / "itinerary.md").read_text(encoding="utf-8"), data["revised"]["text"])
            return data, (folder / "experience.html").read_text(encoding="utf-8"), run.stdout

        merged, page, output = run(root)
        self.assertIn("16:00", merged["revised"]["text"])
        for text in (page, output):
            self.assertIn("保留了 16:00", text)
        originals = {p: p.read_bytes() for p in root.iterdir() if p.is_file()}
        changed, page, output = run(root / "runs" / "omit-return", "--scenario", "omit-return")
        self.assertEqual(changed["fresh_read"], merged["fresh_read"])
        self.assertEqual(changed["revised"]["text"], "下午改为室内活动。")
        for text in (page, output):
            self.assertIn("丢失了 16:00", text)
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
