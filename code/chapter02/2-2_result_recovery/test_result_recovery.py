"""Check the documented experiment commands without a model or network service."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("run_experiment.py").resolve()


class ResultRecoveryTests(unittest.TestCase):
    def run_case(self, scenario=None):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        args = ["--scenario", scenario] if scenario else []
        folder = root / "runs" / scenario if scenario else root
        run = subprocess.run([sys.executable, "-B", "-X", "utf8", str(SCRIPT), *args],
                             cwd=root, check=True, capture_output=True, encoding="utf-8")
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        page = (folder / "experience.html").read_text(encoding="utf-8")
        self.assertFalse(result["first_feedback"]["ok"])
        self.assertTrue(result["readback"]["ok"])
        self.assertIn("16:00", page)
        self.assertEqual(result["events"][-1]["result"], result["readback"])
        plan = folder / "itinerary.md"
        self.assertEqual(plan.exists(), result["readback"]["exists"])
        if plan.exists():
            self.assertEqual(plan.read_text(encoding="utf-8"), result["readback"]["text"])
        return result, page, run.stdout

    def test_lost_reply(self):
        result, page, output = self.run_case()
        self.assertEqual([e["tool"] for e in result["events"]], ["save_plan", "save_plan", "read_plan"])
        self.assertEqual(result["blind_retry"]["error"], "version_conflict")
        self.assertEqual(result["readback"]["text"], "第二天 16:00 前返程。")
        self.assertTrue(result["desired_state_reached"])
        for text in (page, output):
            self.assertIn("目标状态已经达到", text)

    def test_failure_before_write(self):
        result, page, output = self.run_case("before-write")
        self.assertEqual([e["tool"] for e in result["events"]], ["save_plan", "read_plan"])
        self.assertIsNone(result["blind_retry"])
        self.assertFalse(result["readback"]["exists"])
        self.assertEqual(result["readback"]["version"], "missing")
        self.assertFalse(result["desired_state_reached"])
        for text in (page, output):
            self.assertIn("文件不存在", text)
            self.assertNotIn("目标状态已经达到", text)

    def test_manual_edit_before_readback(self):
        result, page, output = self.run_case("manual-edit")
        self.assertEqual(result["blind_retry"]["error"], "version_conflict")
        self.assertTrue(result["readback"]["exists"])
        self.assertEqual(result["readback"]["text"], "第二天 15:00 前返程。")
        self.assertFalse(result["desired_state_reached"])
        for text in (page, output):
            self.assertIn("15:00", text)
            self.assertNotIn("目标状态已经达到", text)

    def test_before_write_preserves_an_existing_export(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        old = root / "itinerary.md"
        old.write_bytes(b"previous itinerary")
        command = [sys.executable, "-B", "-X", "utf8", str(SCRIPT), "--scenario", "before-write", "--output"]
        run = subprocess.run([*command, "result.json"], cwd=root, check=True, capture_output=True, encoding="utf-8")
        self.assertFalse(json.loads((root / "result.json").read_text(encoding="utf-8"))["readback"]["exists"])
        for text in (run.stdout, (root / "experience.html").read_text(encoding="utf-8")):
            self.assertIn("不属于本次结果", text)
        self.assertEqual(old.read_bytes(), b"previous itinerary")
        page = root / "experience.html"
        previous = page.read_bytes()
        for name in (old.name, "itinerary.md.", "Itinerary.md ", "experience.html. "):
            with self.subTest(name=name):
                collision = subprocess.run([*command, name], cwd=root, capture_output=True)
                self.assertEqual(collision.returncode, 2)
                self.assertIn(b"--output", collision.stderr)
                self.assertEqual(old.read_bytes(), b"previous itinerary")
                self.assertEqual(page.read_bytes(), previous)

    def test_output_link_to_existing_plan_is_rejected_before_export(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        old = root / "itinerary.md"
        old.write_bytes(b"previous itinerary")
        try:
            (root / "report.json").hardlink_to(old)
        except OSError as exc:
            self.skipTest(f"Hard links unavailable: {exc}")
        run = subprocess.run([sys.executable, "-B", "-X", "utf8", str(SCRIPT),
                              "--scenario", "before-write", "--output", "report.json"],
                             cwd=root, capture_output=True)
        self.assertEqual(run.returncode, 2)
        self.assertEqual(old.read_bytes(), b"previous itinerary")
        self.assertFalse((root / "experience.html").exists())


if __name__ == "__main__":
    unittest.main()
