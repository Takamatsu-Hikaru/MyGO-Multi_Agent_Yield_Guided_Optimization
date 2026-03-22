from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from research_scout import runner
from research_scout.models import ExperimentWorkspace, SSHRemoteRequest


class RunnerTests(unittest.TestCase):
    def test_resolve_ssh_stage_command_falls_back_to_key_auth_without_password_env(self) -> None:
        request = SSHRemoteRequest(
            host="example.com",
            user="root",
            remote_workdir="/tmp/mygo",
            baseline_command="ssh baseline",
            baseline_command_with_password="sshpass baseline",
            password_env="AUTODL_PASSWORD",
        )
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("research_scout.runner.shutil.which", return_value="tool"):
                command, auth_mode = runner._resolve_ssh_stage_command(request, "baseline")
        self.assertEqual(command, "ssh baseline")
        self.assertEqual(auth_mode, "key_or_agent")

    def test_resolve_ssh_stage_command_prefers_password_auth_when_available(self) -> None:
        request = SSHRemoteRequest(
            host="example.com",
            user="root",
            remote_workdir="/tmp/mygo",
            baseline_command="ssh baseline",
            baseline_command_with_password="sshpass baseline",
            password_env="AUTODL_PASSWORD",
        )
        with mock.patch.dict(os.environ, {"AUTODL_PASSWORD": "secret"}, clear=True):
            with mock.patch("research_scout.runner.shutil.which", return_value="tool"):
                command, auth_mode = runner._resolve_ssh_stage_command(request, "baseline")
        self.assertEqual(command, "sshpass baseline")
        self.assertEqual(auth_mode, "password")

    def test_local_preflight_detects_missing_bash_dependency(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            scripts_dir = root / "scripts"
            worktree_dir = root / "worktree"
            scripts_dir.mkdir()
            worktree_dir.mkdir()
            script_path = scripts_dir / ("prepare_env.ps1" if os.name == "nt" else "prepare_env.sh")
            script_path.write_text("bash './run.sh'\n", encoding="utf-8")
            workspace = ExperimentWorkspace(
                experiment_id="exp-1",
                scouting_run_dir=str(root),
                hypothesis_id="hyp-1",
                root_dir=str(root),
                repo_cache_dir=str(root / "repos"),
                worktree_dir=str(worktree_dir),
                patches_dir=str(root / "patches"),
                run_dir=str(root / "runs"),
                reports_dir=str(root / "reports"),
                scripts_dir=str(scripts_dir),
                plan_path=str(root / "plan.json"),
                manifest_path=str(root / "manifest.json"),
                repo_manifest_path=str(root / "repo_manifest.json"),
                backend_request_path=str(root / "backend_request.json"),
            )

            def fake_which(name: str) -> str | None:
                if name in {"powershell", "powershell.exe"}:
                    return "powershell"
                return None

            with mock.patch("research_scout.runner.shutil.which", side_effect=fake_which):
                preflight = runner._local_preflight(workspace, "prepare")

        self.assertEqual(preflight["status"], "failed")
        self.assertTrue(any("bash" in item for item in preflight["issues"]))


if __name__ == "__main__":
    unittest.main()
