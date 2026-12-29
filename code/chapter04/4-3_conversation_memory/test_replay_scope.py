"""Check the experiment's replay guard with real SQLite and no model calls."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "travel_assistant"))
import experience
from memory import confirm, database


class ReplayScopeTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "my trip.sqlite"
        self.output = root / "output"

    def launch(self, *args):
        # Stop at configuration so even allowed cases never read settings or call a model.
        argv = ["run_experiment.py", "memory", "--output", str(self.output), *args]
        error = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stderr(error), \
             patch.object(experience, "load_dotenv", side_effect=SystemExit(0)), \
             self.assertRaises(SystemExit) as stopped:
            experience.main()
        self.assertFalse(self.output.exists())
        return stopped.exception.code, error.getvalue()

    def test_replay_refuses_existing_and_retracted_preferences(self):
        for revision, value in enumerate((7, None)):
            confirm(self.path, "reader", "hangzhou", "walk_km_per_day", value, "测试", revision)
            before = self.path.read_bytes()
            code, error = self.launch("--replay", "--memory-path", str(self.path))
            self.assertEqual(code, 2)
            self.assertIn("--memory-path", error)
            self.assertEqual(self.path.read_bytes(), before)

    def test_replay_checks_table_name_like_sqlite_does(self):
        confirm(self.path, "reader", "hangzhou", "walk_km_per_day", 7, "测试", 0)
        with database(self.path) as db:
            db.execute("ALTER TABLE preferences RENAME TO old_table")
            db.execute("ALTER TABLE old_table RENAME TO Preferences")
        before = self.path.read_bytes()
        args = ["--replay", "--memory-path", str(self.path)]
        self.assertEqual(self.launch(*args)[0], 2)
        self.assertEqual(self.launch(*args, "--user", "Reader")[0], 0)
        self.assertEqual(self.path.read_bytes(), before)

    def test_only_replay_in_the_same_scope_is_blocked(self):
        confirm(self.path, "u", "trip", "budget_yuan", 80, "测试", 0,
                valid_from="2999-01-01T00:00:00+00:00")
        args = ["--memory-path", str(self.path), "--user", "u", "--trip", "trip"]
        self.assertEqual(self.launch("--replay", *args)[0], 2)
        self.assertEqual(self.launch(*args)[0], 0)
        self.assertEqual(self.launch("--replay", *args, "--user", "other")[0], 0)
        self.assertEqual(self.launch("--replay", *args, "--trip", "other")[0], 0)

    def test_default_fresh_path_and_empty_database(self):
        self.assertEqual(self.launch("--replay")[0], 0)
        args = ["--replay", "--memory-path", str(self.path)]
        self.assertEqual(self.launch(*args)[0], 0)
        self.assertFalse(self.path.exists())
        with database(self.path):
            pass
        self.assertEqual(self.launch(*args)[0], 0)


if __name__ == "__main__":
    unittest.main()
