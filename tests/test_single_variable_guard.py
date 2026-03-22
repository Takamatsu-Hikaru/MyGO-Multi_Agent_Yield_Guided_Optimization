from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from research_scout.pipeline import _evaluate_single_variable_guard


class SingleVariableGuardTests(unittest.TestCase):
    def test_guard_passes_for_small_whitelisted_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = root / "baseline"
            modified = root / "modified"
            (baseline / "src/flux/modules/cache_functions").mkdir(parents=True)
            (modified / "src/flux/modules/cache_functions").mkdir(parents=True)

            baseline_file = baseline / "src/flux/modules/cache_functions/cal_type.py"
            modified_file = modified / "src/flux/modules/cache_functions/cal_type.py"
            baseline_file.write_text("def f(x):\n    return x\n", encoding="utf-8")
            modified_file.write_text("def f(x):\n    return x + 1\n", encoding="utf-8")

            report = _evaluate_single_variable_guard(
                baseline_repo_root=baseline,
                modified_repo_root=modified,
            )
            self.assertTrue(report["passed"])
            self.assertEqual(report["changed_file_count"], 1)
            self.assertEqual(report["outside_whitelist"], [])

    def test_guard_blocks_non_whitelisted_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = root / "baseline"
            modified = root / "modified"
            (baseline / "docs").mkdir(parents=True)
            (modified / "docs").mkdir(parents=True)

            (baseline / "docs/readme.txt").write_text("a\n", encoding="utf-8")
            (modified / "docs/readme.txt").write_text("b\n", encoding="utf-8")

            report = _evaluate_single_variable_guard(
                baseline_repo_root=baseline,
                modified_repo_root=modified,
            )
            self.assertFalse(report["passed"])
            self.assertTrue(any("outside_whitelist" in item for item in report["violations"]))


if __name__ == "__main__":
    unittest.main()

