from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_scout.frontend_server import (
    RunSession,
    _apply_checkpoint_file_action,
    _build_run_command,
    _build_session_overview,
    _detect_checkpoint_kind,
    _read_active_checkpoint,
    _read_checkpoint_options,
    _read_session_artifact,
    _save_uploaded_repo,
    classify_event,
    detect_prompt_kind,
    safe_repo_name,
    safe_upload_name,
    _save_manual_paper,
)


class FrontendServerTests(unittest.TestCase):
    def test_detect_prompt_kind(self) -> None:
        self.assertEqual(detect_prompt_kind("checkpoint>"), "literature")
        self.assertEqual(detect_prompt_kind("idea>"), "idea")
        self.assertEqual(detect_prompt_kind("validator>"), "validator")
        self.assertEqual(detect_prompt_kind("human>"), "human")
        self.assertIsNone(detect_prompt_kind("normal log line"))

    def test_safe_upload_name(self) -> None:
        self.assertEqual(safe_upload_name("TaylorSeers Draft.pdf"), "TaylorSeers-Draft.md")
        self.assertEqual(safe_upload_name("..\\bad name!!.txt"), "bad-name.txt")

    def test_safe_repo_name(self) -> None:
        self.assertEqual(safe_repo_name("TaylorSeer Repo"), "TaylorSeer-Repo")
        self.assertEqual(safe_repo_name("..\\bad/repo"), "badrepo")

    def test_classify_event(self) -> None:
        self.assertEqual(classify_event("validator gate triggered", "stdout")["kind"], "validator")
        self.assertEqual(classify_event("warning: maybe weak baseline", "stdout")["kind"], "warning")
        self.assertEqual(classify_event("idea>", "stdout")["kind"], "checkpoint")
        self.assertEqual(classify_event("fatal", "stderr")["kind"], "error")

    def test_save_manual_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("research_scout.frontend_server.MANUAL_PAPERS_DIR", Path(tmpdir)):
                saved = _save_manual_paper(
                    {
                        "bucket": "domain_core",
                        "filename": "Tea Cache Notes.md",
                        "content": "title: TeaCache\n\nabstract body",
                    }
                )
                self.assertEqual(saved["bucket"], "domain_core")
                path = Path(tmpdir) / saved["relative_path"]
                self.assertTrue(path.exists())
                self.assertIn("abstract body", path.read_text(encoding="utf-8"))

    def test_save_uploaded_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("research_scout.frontend_server.REPO_UPLOADS_DIR", Path(tmpdir)):
                saved = _save_uploaded_repo(
                    {
                        "repo_name": "TaylorSeer Draft",
                        "files": [
                            {"relative_path": "src/main.py", "content": "print('hi')\n"},
                            {"relative_path": "README.md", "content": "# repo\n"},
                        ],
                    }
                )
                self.assertEqual(saved["repo_name"], "TaylorSeer-Draft")
                repo_root = Path(saved["full_path"])
                self.assertTrue((repo_root / "src" / "main.py").exists())
                self.assertTrue((repo_root / "README.md").exists())

    def test_build_run_command_includes_repo_root(self) -> None:
        command = _build_run_command(
            question="q",
            mock=True,
            interactive_checkpoints=True,
            repo_root="D:\\python\\gpugpugpu\\mygov5\\uploads\\repos\\demo",
        )
        self.assertIn("--repo-root", command)
        self.assertIn("D:\\python\\gpugpugpu\\mygov5\\uploads\\repos\\demo", command)
        self.assertIn("--mode", command)
        self.assertIn("manual_only", command)

    def test_build_run_command_accepts_explicit_mode_and_normalizes_invalid_mode(self) -> None:
        command = _build_run_command(
            question="q",
            mock=False,
            interactive_checkpoints=True,
            run_mode="benchmark",
        )
        self.assertIn("--mode", command)
        self.assertIn("benchmark", command)

        fallback_command = _build_run_command(
            question="q",
            mock=False,
            interactive_checkpoints=True,
            run_mode="invalid_mode",
        )
        mode_index = fallback_command.index("--mode")
        self.assertEqual(fallback_command[mode_index + 1], "manual_only")

    def test_read_session_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            artifact = run_dir / "summary.json"
            artifact.write_text('{"status":"ok"}', encoding="utf-8")
            session = RunSession(
                session_id="abc",
                question="q",
                command=["python"],
                run_dir=str(run_dir),
                process=None,
            )
            payload = _read_session_artifact(session, "summary.json")
            self.assertTrue(payload["is_text"])
            self.assertIn('"status":"ok"', payload["content"])

    def test_read_active_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = run_dir / "idea_checkpoint.json"
            checkpoint.write_text('{"status":"pending","selected_idea_ids":["idea-1"]}', encoding="utf-8")
            session = RunSession(
                session_id="abc",
                question="q",
                command=["python"],
                run_dir=str(run_dir),
                process=None,
                prompt_kind="idea",
            )
            payload = _read_active_checkpoint(session)
            self.assertIsNotNone(payload)
            self.assertEqual(payload["kind"], "idea")
            self.assertEqual(payload["payload"]["status"], "pending")

    def test_detect_checkpoint_kind_from_waiting_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "summary.json").write_text('{"status":"waiting_human_checkpoint","question":"q"}', encoding="utf-8")
            (run_dir / "human_checkpoint.json").write_text('{"status":"pending","questions":[]}', encoding="utf-8")
            session = RunSession(
                session_id="abc",
                question="q",
                command=["python"],
                run_dir=str(run_dir),
                process=None,
            )
            self.assertEqual(_detect_checkpoint_kind(session), "human")

    def test_read_checkpoint_options_for_idea(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "idea_checkpoint.json").write_text(
                '{"status":"pending","selected_idea_ids":["idea-1"],"pinned_idea_ids":["idea-2"],"dropped_idea_ids":["idea-3"]}',
                encoding="utf-8",
            )
            (run_dir / "candidate_ideas.json").write_text(
                '[{"idea_id":"idea-1","title":"One"},{"idea_id":"idea-2","title":"Two"},{"idea_id":"idea-3","title":"Three"}]',
                encoding="utf-8",
            )
            session = RunSession(
                session_id="abc",
                question="q",
                command=["python"],
                run_dir=str(run_dir),
                process=None,
                prompt_kind="idea",
            )
            payload = _read_checkpoint_options(session)
            self.assertIsNotNone(payload)
            self.assertEqual(payload["kind"], "idea")
            self.assertEqual(payload["ideas"][0]["ref"], "I1")
            self.assertTrue(payload["ideas"][0]["selected"])
            self.assertTrue(payload["ideas"][1]["pinned"])
            self.assertTrue(payload["ideas"][2]["dropped"])

    def test_apply_checkpoint_file_action_for_human(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "summary.json").write_text('{"question":"q","status":"waiting_human_checkpoint"}', encoding="utf-8")
            (run_dir / "human_checkpoint.json").write_text('{"status":"pending","summary":"wait","questions":[]}', encoding="utf-8")
            session = RunSession(
                session_id="abc",
                question="q",
                command=["python"],
                run_dir=str(run_dir),
                process=None,
            )
            payload = _apply_checkpoint_file_action(session, kind="human", payload={"action": "approve"})
            self.assertEqual(payload["status"], "approved")
            saved = (run_dir / "human_checkpoint.json").read_text(encoding="utf-8")
            self.assertIn('"approved"', saved)

    def test_build_session_overview(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "stage_contracts.json").write_text(
                '[{"stage_id":"query_rewrite","output_files":["query_plan.json"],"dod":"done","error_code":"E1"},'
                '{"stage_id":"literature_checkpoint","output_files":["literature_checkpoint.json"],"dod":"gate","error_code":"E2"}]',
                encoding="utf-8",
            )
            (run_dir / "query_plan.json").write_text("{}", encoding="utf-8")
            (run_dir / "literature_checkpoint.json").write_text('{"status":"pending","questions":[]}', encoding="utf-8")
            session = RunSession(
                session_id="abc",
                question="q",
                command=["python"],
                run_dir=str(run_dir),
                process=None,
                prompt_kind="literature",
            )
            session.append_output("stdout", "# Retrieval")
            session.append_output("stdout", "checkpoint>")
            overview = _build_session_overview(session)
            self.assertEqual(overview["stages"][0]["status"], "completed")
            self.assertEqual(overview["stages"][1]["status"], "waiting_human")
            self.assertTrue(len(overview["timeline"]) >= 1)
            self.assertIn("report_center", overview)

    def test_build_session_overview_includes_report_center_cards(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "stage_contracts.json").write_text(
                '[{"stage_id":"result_ingestion","output_files":["result_ingestion.json"],"dod":"done","error_code":"E8"},'
                '{"stage_id":"memory_writeback","output_files":["memory_writeback.json"],"dod":"done","error_code":"E9"}]',
                encoding="utf-8",
            )
            (run_dir / "summary.json").write_text('{"status":"waiting_human_checkpoint","question":"q"}', encoding="utf-8")
            (run_dir / "trace_digest.json").write_text(
                '{"total_events":4,"kind_counts":{"heading":2,"text":2},"recent_headings":["Input","Memory"],"recent_events":[{"preview":"Memory context loaded"}]}',
                encoding="utf-8",
            )
            (run_dir / "memory_writeback.json").write_text(
                '{"status":"complete","writeback_report":{"memory_health":{"tracked_runs":1,"tracked_mechanisms":1,"tracked_experiments":1,"latest_status":"complete"},"current_run":{"mechanism":{"title":"Cache reuse patch"}}}}',
                encoding="utf-8",
            )
            (run_dir / "result_ingestion.json").write_text('{"status":"complete","summary":"ok"}', encoding="utf-8")
            session = RunSession(
                session_id="abc",
                question="q",
                command=["python"],
                run_dir=str(run_dir),
                process=None,
            )
            overview = _build_session_overview(session)
            cards = overview["report_center"]["cards"]
            labels = [item["label"] for item in cards]
            self.assertIn("Run Summary", labels)
            self.assertIn("Trace Digest", labels)
            self.assertIn("Memory Writeback", labels)
            memory_card = next(item for item in cards if item["label"] == "Memory Writeback")
            self.assertEqual(memory_card["stage_id"], "memory_writeback")
            self.assertEqual(memory_card["stage_status"], "completed")


if __name__ == "__main__":
    unittest.main()
