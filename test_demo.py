"""Small deterministic tests. Never starts a solver or touches a real case."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import checkpoint
import demo


class ForceTests(unittest.TestCase):
    def test_irregular_spacing(self):
        # Linear y = t has mean 0.5 even with samples clustered at the start.
        t = [0.0, 0.05, 0.1, 1.0]
        self.assertAlmostEqual(demo.time_mean(t, t), 0.5)
        self.assertAlmostEqual(demo.mean_between(t, t, 0.03, 0.9), 0.465)

    def test_duplicate_timestamp(self):
        with self.assertRaises(ValueError):
            demo.time_mean([0, 1, 1], [1, 2, 3])

    def test_drift(self):
        self.assertFalse(demo.summarize(range(6), range(6), 0.01)["stable"])

    def test_archived_data(self):
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            demo.main()
        self.assertEqual(captured.getvalue().count("PASS"), 3)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.case = Path(folder.name)
        self.tag = "0.015"
        # Only the clock and footer under test are represented in these stubs.
        for rank in range(20):
            path = self.case / f"processor{rank}" / self.tag
            (path / "uniform").mkdir(parents=True)
            for key in checkpoint.FIELDS:
                header = "index 120;\ndeltaT 1e-7;\nvalue 0.015;\n" if key == "uniform/time" else ""
                (path / key).write_text(header + "// " + "*" * 110 + " //\n")

    def test_complete(self):
        self.assertEqual(checkpoint.time_stamp(self.case, self.tag), (120, 1e-7))

    def test_rank_out_of_sync(self):
        (self.case / "processor19" / self.tag / "uniform/time").write_text("index 119;")
        with self.assertRaisesRegex(ValueError, "rank clock mismatch"):
            checkpoint.time_stamp(self.case, self.tag)

    def test_truncated_field(self):
        (self.case / "processor7" / self.tag / "U").write_bytes(b"x" * 150)
        with self.assertRaisesRegex(ValueError, "truncated"):
            checkpoint.time_stamp(self.case, self.tag)


if __name__ == "__main__":
    unittest.main()
