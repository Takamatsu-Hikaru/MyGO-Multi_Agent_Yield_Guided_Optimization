from __future__ import annotations

import argparse
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from research_scout.checkpoint import write_checkpoint
from research_scout.manual_papers import sanitize_manual_paper_payload
from research_scout.utils import read_json, read_text, write_json


ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "frontend_static"
MANUAL_PAPERS_DIR = ROOT / "manual_papers"
REPO_UPLOADS_DIR = ROOT / "uploads" / "repos"
FRONTEND_RUNS_DIR = ROOT / "runs" / "frontend_runs"
VALID_BUCKETS = {"domain_core", "inspiration", "rejected"}
CHECKPOINT_FILES = {
    "literature": "literature_checkpoint.json",
    "idea": "idea_checkpoint.json",
    "validator": "validator_checkpoint.json",
    "human": "human_checkpoint.json",
}
WAITING_STATUS_TO_KIND = {
    "waiting_literature_checkpoint": "literature",
    "waiting_idea_checkpoint": "idea",
    "waiting_human_checkpoint": "human",
}
GATE_STAGE_NAMES = {
    "literature": "literature_checkpoint",
    "idea": "idea_checkpoint",
    "validator": "validator_checkpoint",
    "human": "human_checkpoint",
}

RUN_MODES = {"mixed", "sota", "benchmark", "missing_spot", "manual_only"}


def detect_prompt_kind(line: str) -> str | None:
    lowered = line.strip().lower()
    if lowered.endswith("checkpoint>") or lowered == "checkpoint>":
        return "literature"
    if lowered.endswith("idea>") or lowered == "idea>":
        return "idea"
    if lowered.endswith("validator>") or lowered == "validator>":
        return "validator"
    if lowered.endswith("human>") or lowered == "human>":
        return "human"
    return None


def classify_event(line: str, stream: str) -> dict[str, str]:
    stripped = line.strip()
    prompt_kind = detect_prompt_kind(stripped)
    if prompt_kind:
        return {"kind": "checkpoint", "label": f"{prompt_kind} checkpoint"}
    lowered = stripped.lower()
    if stream == "stderr":
        return {"kind": "error", "label": "stderr"}
    if "validator" in lowered:
        return {"kind": "validator", "label": "validator"}
    if "warning" in lowered or "risk" in lowered:
        return {"kind": "warning", "label": "warning"}
    if stripped.startswith("#"):
        return {"kind": "stage", "label": "stage"}
    if any(token in lowered for token in ["agent", "assessment", "critique", "hypothesis"]):
        return {"kind": "agent", "label": "agent"}
    if "run complete:" in lowered:
        return {"kind": "status", "label": "run complete"}
    return {"kind": "log", "label": stream}


def safe_upload_name(filename: str) -> str:
    path = Path(filename)
    stem = path.stem or "paper"
    suffix = path.suffix or ".md"
    allowed = []
    for ch in stem:
        if ch.isalnum() or ch in {"-", "_"}:
            allowed.append(ch)
        elif ch.isspace():
            allowed.append("-")
    cleaned = "".join(allowed).strip("-_") or "paper"
    if suffix.lower() not in {".md", ".txt", ".json"}:
        suffix = ".md"
    return f"{cleaned}{suffix.lower()}"


def safe_repo_name(name: str) -> str:
    allowed = []
    for ch in str(name).strip():
        if ch.isalnum() or ch in {"-", "_", "."}:
            allowed.append(ch)
        elif ch.isspace():
            allowed.append("-")
    cleaned = "".join(allowed).strip("-_.")
    return cleaned or "repo"


def _safe_repo_relative_path(relative_path: str) -> str:
    raw = str(relative_path or "").replace("\\", "/").strip().lstrip("/")
    if not raw:
        raise ValueError("relative_path is required")
    parts = [part for part in raw.split("/") if part not in {"", "."}]
    if not parts or any(part == ".." for part in parts):
        raise ValueError("invalid relative_path")
    return "/".join(parts)


@dataclass
class RunSession:
    session_id: str
    question: str
    command: list[str]
    run_dir: str | None
    process: Any
    repo_root: str | None = None
    run_mode: str = "manual_only"
    optimizer_fastpath: bool = False
    created_at: float = field(default_factory=time.time)
    output_buffer: list[dict[str, Any]] = field(default_factory=list)
    prompt_kind: str | None = None
    status: str = "running"
    exit_code: int | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def append_output(self, stream: str, text: str) -> None:
        text = text.rstrip("\r\n")
        event_meta = classify_event(text, stream)
        with self.lock:
            index = len(self.output_buffer)
            prompt_kind = detect_prompt_kind(text)
            if prompt_kind:
                self.prompt_kind = prompt_kind
            if "Run complete:" in text:
                candidate = text.split("Run complete:", 1)[1].strip()
                if candidate:
                    self.run_dir = candidate
            self.output_buffer.append(
                {
                    "index": index,
                    "timestamp": time.time(),
                    "stream": stream,
                    "text": text,
                    "prompt_kind": prompt_kind,
                    "kind": event_meta["kind"],
                    "label": event_meta["label"],
                }
            )

    def finish(self, exit_code: int) -> None:
        with self.lock:
            self.status = "finished"
            self.exit_code = exit_code

    def send_input(self, text: str) -> None:
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("session stdin is unavailable")
        self.process.stdin.write(text.rstrip("\n") + "\n")
        self.process.stdin.flush()

    def events_since(self, cursor: int) -> dict[str, Any]:
        with self.lock:
            events = self.output_buffer[cursor:]
            next_cursor = len(self.output_buffer)
            return {
                "events": events,
                "next_cursor": next_cursor,
                "status": self.status,
                "prompt_kind": self.prompt_kind,
                "exit_code": self.exit_code,
            }

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "session_id": self.session_id,
                "question": self.question,
                "created_at": self.created_at,
                "status": self.status,
                "exit_code": self.exit_code,
                "prompt_kind": self.prompt_kind,
                "run_dir": self.run_dir,
                "repo_root": self.repo_root,
                "run_mode": self.run_mode,
                "optimizer_fastpath": self.optimizer_fastpath,
                "command": self.command,
                "event_count": len(self.output_buffer),
            }


SESSIONS: dict[str, RunSession] = {}
SESSIONS_LOCK = threading.Lock()


def _spawn_reader(session: RunSession, stream_name: str, pipe: Any) -> None:
    def _reader() -> None:
        try:
            for line in iter(pipe.readline, ""):
                if not line:
                    break
                session.append_output(stream_name, line)
        finally:
            pipe.close()

    threading.Thread(target=_reader, daemon=True).start()


def _spawn_waiter(session: RunSession) -> None:
    def _waiter() -> None:
        exit_code = session.process.wait()
        session.finish(exit_code)

    threading.Thread(target=_waiter, daemon=True).start()


def _list_manual_papers() -> list[dict[str, Any]]:
    papers: list[dict[str, Any]] = []
    if not MANUAL_PAPERS_DIR.exists():
        return papers
    for bucket in VALID_BUCKETS:
        bucket_dir = MANUAL_PAPERS_DIR / bucket
        if not bucket_dir.exists():
            continue
        for path in sorted(bucket_dir.rglob("*")):
            if not path.is_file():
                continue
            papers.append(
                {
                    "bucket": bucket,
                    "name": path.name,
                    "relative_path": str(path.relative_to(MANUAL_PAPERS_DIR)).replace("\\", "/"),
                    "size": path.stat().st_size,
                    "modified_at": path.stat().st_mtime,
                }
            )
    return papers


def _list_uploaded_repos() -> list[dict[str, Any]]:
    repos: list[dict[str, Any]] = []
    if not REPO_UPLOADS_DIR.exists():
        return repos
    for repo_dir in sorted(REPO_UPLOADS_DIR.iterdir()):
        if not repo_dir.is_dir():
            continue
        files = [path for path in repo_dir.rglob("*") if path.is_file()]
        repos.append(
            {
                "name": repo_dir.name,
                "relative_path": _display_repo_path(repo_dir),
                "full_path": str(repo_dir),
                "file_count": len(files),
                "modified_at": repo_dir.stat().st_mtime,
            }
        )
    return repos


def _save_uploaded_repo(payload: dict[str, Any]) -> dict[str, Any]:
    repo_name = safe_repo_name(str(payload.get("repo_name", "")).strip())
    files = payload.get("files", [])
    if not isinstance(files, list) or not files:
        raise ValueError("files must be a non-empty list")
    repo_dir = REPO_UPLOADS_DIR / repo_name
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    for item in files:
        if not isinstance(item, dict):
            continue
        relative_path = _safe_repo_relative_path(str(item.get("relative_path", "")))
        content = item.get("content", "")
        if not isinstance(content, str):
            raise ValueError("uploaded file content must be text")
        target = repo_dir / Path(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        saved_count += 1
    if saved_count == 0:
        raise ValueError("no valid repo files were uploaded")
    return {
        "repo_name": repo_name,
        "relative_path": _display_repo_path(repo_dir),
        "full_path": str(repo_dir),
        "file_count": saved_count,
    }


def _display_repo_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return path.name


def _read_summary_payload_for_run_dir(run_dir: Path | None) -> dict[str, Any] | None:
    if run_dir is None:
        return None
    path = run_dir / "summary.json"
    if not path.exists():
        return None
    try:
        payload = read_json(path)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _detect_checkpoint_kind(session: RunSession, run_dir: Path | None = None) -> str | None:
    if session.prompt_kind:
        return session.prompt_kind
    run_dir = run_dir or _resolve_session_run_dir(session)
    summary_payload = _read_summary_payload_for_run_dir(run_dir)
    if isinstance(summary_payload, dict):
        status = str(summary_payload.get("status", "")).strip()
        if status in WAITING_STATUS_TO_KIND:
            return WAITING_STATUS_TO_KIND[status]
    if run_dir is None:
        return None
    for kind, filename in CHECKPOINT_FILES.items():
        path = run_dir / filename
        if not path.exists():
            continue
        try:
            payload = read_json(path)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and str(payload.get("status", "")).strip().lower() == "pending":
            return kind
    return None


def _question_for_run_dir(run_dir: Path | None) -> str:
    summary_payload = _read_summary_payload_for_run_dir(run_dir)
    if isinstance(summary_payload, dict):
        question = str(summary_payload.get("question", "")).strip()
        if question:
            return question
    checkpoint_path = (run_dir / "checkpoint.json") if run_dir is not None else None
    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            payload = read_json(checkpoint_path)
        except json.JSONDecodeError:
            payload = {}
        if isinstance(payload, dict):
            question = str(payload.get("question", "")).strip()
            if question:
                return question
    return ""


def _resolve_session_run_dir(session: RunSession) -> Path | None:
    if session.run_dir:
        path = Path(session.run_dir)
        if path.exists():
            return path
    if not FRONTEND_RUNS_DIR.exists():
        return None
    candidates = []
    for path in FRONTEND_RUNS_DIR.iterdir():
        if not path.is_dir():
            continue
        if path.stat().st_mtime >= session.created_at - 2:
            candidates.append(path)
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.stat().st_mtime)


def _list_session_artifacts(session: RunSession) -> list[dict[str, Any]]:
    run_dir = _resolve_session_run_dir(session)
    if run_dir is None:
        return []
    artifacts: list[dict[str, Any]] = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        artifacts.append(
            {
                "name": path.name,
                "relative_path": str(path.relative_to(run_dir)).replace("\\", "/"),
                "size": path.stat().st_size,
                "modified_at": path.stat().st_mtime,
            }
        )
    return artifacts


def _read_session_artifact(session: RunSession, relative_path: str) -> dict[str, Any]:
    target = _resolve_session_artifact_path(session, relative_path)
    text_extensions = {".json", ".md", ".txt", ".log", ".yaml", ".yml"}
    is_text = target.suffix.lower() in text_extensions
    run_dir = _resolve_session_run_dir(session)
    content = read_text(target, errors="replace") if is_text else ""
    return {
        "relative_path": str(target.relative_to(run_dir)).replace("\\", "/") if run_dir is not None else target.name,
        "is_text": is_text,
        "content": content,
        "size": target.stat().st_size,
    }


def _resolve_session_artifact_path(session: RunSession, relative_path: str) -> Path:
    run_dir = _resolve_session_run_dir(session)
    if run_dir is None:
        raise FileNotFoundError("run directory is not available yet")
    target = (run_dir / relative_path).resolve()
    if not str(target).startswith(str(run_dir.resolve())) or not target.exists() or not target.is_file():
        raise FileNotFoundError("artifact not found")
    return target


def _read_active_checkpoint(session: RunSession) -> dict[str, Any] | None:
    run_dir = _resolve_session_run_dir(session)
    kind = _detect_checkpoint_kind(session, run_dir=run_dir)
    if run_dir is None or not kind:
        return None
    filename = CHECKPOINT_FILES.get(kind)
    if not filename:
        return None
    path = run_dir / filename
    if not path.exists():
        return None
    try:
        payload = read_json(path)
    except json.JSONDecodeError:
        return None
    return {"kind": kind, "file": filename, "payload": payload}


def _load_json_file(path: Path) -> Any:
    return read_json(path)


def _read_checkpoint_options(session: RunSession) -> dict[str, Any] | None:
    checkpoint = _read_active_checkpoint(session)
    run_dir = _resolve_session_run_dir(session)
    if checkpoint is None or run_dir is None:
        return None
    kind = checkpoint["kind"]
    payload = checkpoint["payload"]
    if kind == "literature":
        domain_path = run_dir / "domain_core_papers.json"
        inspiration_path = run_dir / "cross_domain_inspiration_papers.json"
        if not domain_path.exists() or not inspiration_path.exists():
            return None
        domain_items = _load_json_file(domain_path)
        inspiration_items = _load_json_file(inspiration_path)
        selected_domain = set(payload.get("selected_domain_paper_ids", []))
        selected_inspiration = set(payload.get("selected_inspiration_paper_ids", []))
        pinned = set(payload.get("pinned_paper_ids", []))
        dropped = set(payload.get("dropped_paper_ids", []))
        return {
            "kind": kind,
            "domain": [
                {
                    "ref": f"D{index}",
                    "paper_id": item.get("paper_id", ""),
                    "title": item.get("title", "(untitled)"),
                    "abstract": item.get("abstract", ""),
                    "year": item.get("year"),
                    "venue": item.get("venue", ""),
                    "url": item.get("url", ""),
                    "source": item.get("source", ""),
                    "retrieval_reason": item.get("retrieval_reason", ""),
                    "bucket": "domain_core",
                    "selected": item.get("paper_id", "") in selected_domain,
                    "pinned": item.get("paper_id", "") in pinned,
                    "dropped": item.get("paper_id", "") in dropped,
                }
                for index, item in enumerate(domain_items, start=1)
            ],
            "inspiration": [
                {
                    "ref": f"I{index}",
                    "paper_id": item.get("paper_id", ""),
                    "title": item.get("title", "(untitled)"),
                    "abstract": item.get("abstract", ""),
                    "year": item.get("year"),
                    "venue": item.get("venue", ""),
                    "url": item.get("url", ""),
                    "source": item.get("source", ""),
                    "retrieval_reason": item.get("retrieval_reason", ""),
                    "bucket": "inspiration",
                    "selected": item.get("paper_id", "") in selected_inspiration,
                    "pinned": item.get("paper_id", "") in pinned,
                    "dropped": item.get("paper_id", "") in dropped,
                }
                for index, item in enumerate(inspiration_items, start=1)
            ],
            "manual": [
                {
                    "ref": f"M{index}",
                    "paper_id": cleaned.get("paper_id", ""),
                    "title": cleaned.get("title", "(untitled)"),
                    "abstract": cleaned.get("abstract", ""),
                    "year": cleaned.get("year"),
                    "venue": cleaned.get("venue", "manual"),
                    "url": cleaned.get("url", ""),
                    "source": cleaned.get("manual_source", "interactive"),
                    "retrieval_reason": cleaned.get("retrieval_reason", "user supplied paper"),
                    "bucket": cleaned.get("manual_bucket", cleaned.get("paper_role", "domain_core")),
                    "selected": cleaned.get("manual_bucket", cleaned.get("paper_role", "domain_core")) != "rejected",
                    "pinned": cleaned.get("paper_id", "") in pinned,
                    "dropped": cleaned.get("manual_bucket", cleaned.get("paper_role", "domain_core")) == "rejected",
                }
                for index, payload in enumerate(payload.get("manual_papers", []), start=1)
                for cleaned in [sanitize_manual_paper_payload(payload)]
            ],
        }
    if kind == "idea":
        ideas_path = run_dir / "candidate_ideas.json"
        if not ideas_path.exists():
            return None
        ideas = _load_json_file(ideas_path)
        selected = set(payload.get("selected_idea_ids", []))
        pinned = set(payload.get("pinned_idea_ids", []))
        dropped = set(payload.get("dropped_idea_ids", []))
        return {
            "kind": kind,
            "ideas": [
                {
                    "ref": f"I{index}",
                    "idea_id": item.get("idea_id", ""),
                    "title": item.get("title", "(untitled)"),
                    "idea_type": item.get("idea_type", ""),
                    "core_claim": item.get("core_claim", ""),
                    "mechanism": item.get("mechanism", ""),
                    "target_setting": item.get("target_setting", ""),
                    "minimal_test": item.get("minimal_test", ""),
                    "open_risks": item.get("open_risks", []),
                    "supporting_paper_ids": item.get("supporting_paper_ids", []),
                    "source_agent": item.get("natural_language_summary", {}).get("source_agent", ""),
                    "selected": item.get("idea_id", "") in selected,
                    "pinned": item.get("idea_id", "") in pinned,
                    "dropped": item.get("idea_id", "") in dropped,
                }
                for index, item in enumerate(ideas, start=1)
            ],
        }
    if kind == "validator":
        validator_path = run_dir / "pre_output_validator.json"
        decision_path = run_dir / "validator_gate_decision.json"
        validator_payload = _load_json_file(validator_path) if validator_path.exists() else {}
        decision_payload = _load_json_file(decision_path) if decision_path.exists() else {}
        issues = validator_payload.get("issues", []) if isinstance(validator_payload, dict) else []
        return {
            "kind": kind,
            "validator": validator_payload,
            "decision": decision_payload,
            "issues": issues if isinstance(issues, list) else [],
        }
    if kind == "human":
        critique = _load_json_file(run_dir / "critique.json") if (run_dir / "critique.json").exists() else {}
        readiness = _load_json_file(run_dir / "readiness.json") if (run_dir / "readiness.json").exists() else {}
        repo_binding = _load_json_file(run_dir / "repo_binding.json") if (run_dir / "repo_binding.json").exists() else {}
        hypotheses = _load_json_file(run_dir / "candidate_hypotheses.json") if (run_dir / "candidate_hypotheses.json").exists() else []
        return {
            "kind": kind,
            "critique": critique,
            "readiness": readiness,
            "repo_binding": repo_binding,
            "candidate_hypotheses": hypotheses if isinstance(hypotheses, list) else [],
        }
    return {"kind": kind}


def _read_stage_statuses(session: RunSession) -> list[dict[str, Any]]:
    run_dir = _resolve_session_run_dir(session)
    if run_dir is None:
        return []
    stage_contracts_path = run_dir / "stage_contracts.json"
    if not stage_contracts_path.exists():
        return []
    try:
        contracts = _load_json_file(stage_contracts_path)
    except json.JSONDecodeError:
        return []
    checkpoint_kind = _detect_checkpoint_kind(session, run_dir=run_dir)
    results: list[dict[str, Any]] = []
    for contract in contracts:
        stage_id = str(contract.get("stage_id", "unknown"))
        outputs = [str(item) for item in contract.get("output_files", [])]
        status = "pending"
        if checkpoint_kind == "literature" and stage_id == "literature_checkpoint":
            status = "waiting_human"
        elif checkpoint_kind == "idea" and stage_id == "idea_checkpoint":
            status = "waiting_human"
        elif checkpoint_kind == "validator" and stage_id == "validator_checkpoint":
            status = "waiting_human"
        elif checkpoint_kind == "human" and stage_id == "human_checkpoint":
            status = "waiting_human"
        elif outputs and all((run_dir / output).exists() for output in outputs):
            status = "completed"
        elif session.status == "running":
            status = "running" if results and results[-1]["status"] == "completed" else status
        elif session.status == "finished" and session.exit_code not in (None, 0) and status != "completed":
            status = "failed"
        results.append(
            {
                "stage_id": stage_id,
                "dod": str(contract.get("dod", "")),
                "error_code": str(contract.get("error_code", "")),
                "status": status,
            }
        )
    return results


def _build_timeline(session: RunSession) -> list[dict[str, Any]]:
    timeline: list[dict[str, Any]] = []
    with session.lock:
        for event in session.output_buffer:
            if event.get("kind") in {"stage", "checkpoint", "validator", "warning", "status", "error"}:
                timeline.append(
                    {
                        "timestamp": event["timestamp"],
                        "kind": event["kind"],
                        "label": event["label"],
                        "text": event["text"],
                    }
                )
    return timeline[-60:]


def _read_json_if_exists(path: Path) -> Any | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        return read_json(path)
    except (json.JSONDecodeError, OSError):
        return None


def _stringify_metric_map(payload: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for key, value in payload.items():
        lines.append(f"{key}: {value}")
    return lines[:6]


def _build_report_center(run_dir: Path | None, *, stages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if run_dir is None:
        return {"cards": []}

    cards: list[dict[str, Any]] = []
    stage_lookup = {
        str(item.get("stage_id", "")): str(item.get("status", "pending"))
        for item in (stages or [])
        if isinstance(item, dict)
    }

    def add_card(
        report_id: str,
        label: str,
        relative_path: str,
        summary_lines: list[str],
        *,
        tone: str = "neutral",
        stage_id: str | None = None,
    ) -> None:
        path = run_dir / relative_path
        if not path.exists():
            return
        cards.append(
            {
                "id": report_id,
                "label": label,
                "relative_path": relative_path,
                "tone": _resolve_report_tone(tone, stage_lookup.get(stage_id or "", "")),
                "stage_id": stage_id,
                "stage_status": stage_lookup.get(stage_id or "", ""),
                "summary_lines": [line for line in summary_lines if str(line).strip()][:6],
            }
        )

    summary_payload = _read_json_if_exists(run_dir / "summary.json")
    if isinstance(summary_payload, dict):
        lines = []
        if summary_payload.get("status"):
            lines.append(f"status: {summary_payload['status']}")
        if summary_payload.get("question"):
            lines.append(f"question: {str(summary_payload['question'])[:120]}")
        human_checkpoint = summary_payload.get("human_checkpoint", {})
        if isinstance(human_checkpoint, dict) and human_checkpoint.get("status"):
            lines.append(f"human checkpoint: {human_checkpoint['status']}")
        add_card("summary", "Run Summary", "summary.json", lines, tone="accent")

    trace_digest = _read_json_if_exists(run_dir / "trace_digest.json")
    if isinstance(trace_digest, dict):
        lines = [f"events: {trace_digest.get('total_events', 0)}"]
        kind_counts = trace_digest.get("kind_counts", {})
        if isinstance(kind_counts, dict) and kind_counts:
            lines.append("kinds: " + ", ".join(f"{key}={value}" for key, value in list(kind_counts.items())[:4]))
        headings = [str(item).strip() for item in trace_digest.get("recent_headings", []) if str(item).strip()]
        if headings:
            lines.append(f"latest heading: {headings[-1]}")
        recent_events = trace_digest.get("recent_events", [])
        if isinstance(recent_events, list) and recent_events:
            latest = recent_events[-1]
            if isinstance(latest, dict) and str(latest.get("preview", "")).strip():
                lines.append(f"latest event: {latest['preview']}")
        add_card("trace_digest", "Trace Digest", "trace_digest.json", lines)

    memory_writeback = _read_json_if_exists(run_dir / "memory_writeback.json")
    if isinstance(memory_writeback, dict):
        writeback_report = memory_writeback.get("writeback_report", {})
        health = writeback_report.get("memory_health", {}) if isinstance(writeback_report, dict) else {}
        lines = []
        if memory_writeback.get("status"):
            lines.append(f"writeback status: {memory_writeback['status']}")
        if isinstance(health, dict):
            lines.append(
                "tracked: "
                f"runs={health.get('tracked_runs', 0)}, "
                f"mechanisms={health.get('tracked_mechanisms', 0)}, "
                f"experiments={health.get('tracked_experiments', 0)}"
            )
            if health.get("latest_status"):
                lines.append(f"latest status: {health['latest_status']}")
        current_run = writeback_report.get("current_run", {}) if isinstance(writeback_report, dict) else {}
        mechanism = current_run.get("mechanism", {}) if isinstance(current_run, dict) else {}
        if isinstance(mechanism, dict) and mechanism.get("title"):
            lines.append(f"mechanism: {mechanism['title']}")
        add_card("memory_writeback", "Memory Writeback", "memory_writeback.json", lines, stage_id="memory_writeback")

    evolution_summary = _read_json_if_exists(run_dir / "evolution_summary.json")
    if isinstance(evolution_summary, dict):
        lines = []
        if evolution_summary.get("status"):
            lines.append(f"status: {evolution_summary['status']}")
        if evolution_summary.get("selected_idea_title"):
            lines.append(f"idea: {evolution_summary['selected_idea_title']}")
        if evolution_summary.get("selected_hypothesis_id"):
            lines.append(f"hypothesis: {evolution_summary['selected_hypothesis_id']}")
        if evolution_summary.get("next_action"):
            lines.append(f"next: {evolution_summary['next_action']}")
        add_card("evolution_summary", "Evolution Summary", "evolution_summary.json", lines, stage_id="memory_writeback")

    critique_payload = _read_json_if_exists(run_dir / "critique.json")
    if isinstance(critique_payload, dict):
        lines = []
        if critique_payload.get("recommendation"):
            lines.append(f"recommendation: {critique_payload['recommendation']}")
        if critique_payload.get("novelty_risk"):
            lines.append(f"novelty risk: {critique_payload['novelty_risk']}")
        if isinstance(critique_payload.get("must_fix_before_experiment"), list):
            fixes = [str(item).strip() for item in critique_payload["must_fix_before_experiment"] if str(item).strip()]
            if fixes:
                lines.append(f"must fix: {fixes[0]}")
        add_card("critique", "Critique", "critique.json", lines, tone="warning", stage_id="hypothesis_selection")

    readiness_payload = _read_json_if_exists(run_dir / "readiness.json")
    if isinstance(readiness_payload, dict):
        lines = []
        if "ready_for_planning" in readiness_payload:
            lines.append(f"ready: {readiness_payload['ready_for_planning']}")
        if readiness_payload.get("summary"):
            lines.append(f"summary: {readiness_payload['summary']}")
        if isinstance(readiness_payload.get("blocking_issues"), list) and readiness_payload["blocking_issues"]:
            lines.append(f"blocking: {readiness_payload['blocking_issues'][0]}")
        add_card("readiness", "Readiness", "readiness.json", lines, stage_id="hypothesis_selection")

    experiment_report = _read_json_if_exists(run_dir / "experiment_report.json")
    if isinstance(experiment_report, dict):
        lines = []
        if experiment_report.get("status"):
            lines.append(f"status: {experiment_report['status']}")
        if experiment_report.get("summary"):
            lines.append(f"summary: {experiment_report['summary']}")
        metrics = experiment_report.get("parsed_metrics", {})
        if isinstance(metrics, dict) and metrics:
            lines.extend(_stringify_metric_map(metrics))
        add_card("experiment_report", "Experiment Report", "experiment_report.json", lines, stage_id="result_ingestion")

    result_ingestion = _read_json_if_exists(run_dir / "result_ingestion.json")
    if isinstance(result_ingestion, dict):
        lines = []
        if result_ingestion.get("status"):
            lines.append(f"status: {result_ingestion['status']}")
        if result_ingestion.get("summary"):
            lines.append(f"summary: {result_ingestion['summary']}")
        metrics = result_ingestion.get("parsed_metrics", {})
        if isinstance(metrics, dict) and metrics:
            lines.extend(_stringify_metric_map(metrics))
        add_card("result_ingestion", "Result Ingestion", "result_ingestion.json", lines, tone="accent", stage_id="result_ingestion")

    flux_remote_execution = _read_json_if_exists(run_dir / "flux_remote_execution.json")
    if isinstance(flux_remote_execution, dict):
        lines = []
        if flux_remote_execution.get("model_name"):
            lines.append(f"model: {flux_remote_execution['model_name']}")
        if flux_remote_execution.get("steps") is not None:
            lines.append(f"steps: {flux_remote_execution['steps']}")
        report = flux_remote_execution.get("experiment_report", {})
        if isinstance(report, dict):
            if report.get("delta"):
                lines.append(f"delta: {report['delta']}")
            metrics = report.get("parsed_metrics", {})
            if isinstance(metrics, dict) and metrics:
                lines.extend(_stringify_metric_map(metrics))
        add_card("flux_remote_execution", "FLUX Closure", "flux_remote_execution.json", lines, tone="accent", stage_id="result_ingestion")

    return {"cards": cards}


def _resolve_report_tone(base_tone: str, stage_status: str) -> str:
    if stage_status == "waiting_human":
        return "warning"
    if stage_status == "failed":
        return "danger"
    if stage_status == "completed" and base_tone == "neutral":
        return "accent"
    return base_tone


def _build_session_overview(session: RunSession) -> dict[str, Any]:
    run_dir = _resolve_session_run_dir(session)
    stages = _read_stage_statuses(session)
    return {
        "snapshot": session.snapshot(),
        "run_dir": str(run_dir) if run_dir is not None else None,
        "summary": _read_summary_payload_for_run_dir(run_dir),
        "checkpoint": _read_active_checkpoint(session),
        "checkpoint_options": _read_checkpoint_options(session),
        "stages": stages,
        "timeline": _build_timeline(session),
        "report_center": _build_report_center(run_dir, stages=stages),
    }


def _save_manual_paper(payload: dict[str, Any]) -> dict[str, Any]:
    bucket = str(payload.get("bucket", "")).strip()
    if bucket not in VALID_BUCKETS:
        raise ValueError("bucket must be one of domain_core, inspiration, rejected")
    filename = safe_upload_name(str(payload.get("filename", "paper.md")))
    content = str(payload.get("content", ""))
    if not content.strip():
        raise ValueError("content must not be empty")
    target_dir = MANUAL_PAPERS_DIR / bucket
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    target_path.write_text(content, encoding="utf-8")
    return {
        "bucket": bucket,
        "filename": filename,
        "relative_path": str(target_path.relative_to(MANUAL_PAPERS_DIR)).replace("\\", "/"),
    }


def _build_run_command(
    *,
    question: str,
    mock: bool,
    interactive_checkpoints: bool,
    resume: bool = False,
    run_dir: Path | None = None,
    repo_root: str | None = None,
    run_mode: str = "manual_only",
    optimizer_fastpath: bool = False,
) -> list[str]:
    run_mode = _normalize_run_mode(run_mode)
    command = [
        sys.executable,
        "-u",
        "-m",
        "research_scout.cli",
        "run",
    ]
    if resume:
        command.extend(["--resume", "--run-dir", str(run_dir)])
    elif question.strip():
        command.extend(["--question", question.strip()])
    else:
        command.extend(["--question", ""])
    command.extend(["--output-root", str(FRONTEND_RUNS_DIR)])
    command.extend(["--mode", run_mode])
    if repo_root:
        command.extend(["--repo-root", repo_root])
    if mock:
        command.append("--mock")
    if interactive_checkpoints:
        command.append("--interactive-checkpoints")
    if optimizer_fastpath:
        command.append("--optimizer-fastpath")
    return command


def _normalize_run_mode(value: str) -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in RUN_MODES else "manual_only"


def _spawn_session(
    *,
    question: str,
    command: list[str],
    run_dir: str | None = None,
    repo_root: str | None = None,
    run_mode: str = "manual_only",
    optimizer_fastpath: bool = False,
) -> RunSession:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    session = RunSession(
        session_id=uuid.uuid4().hex[:12],
        question=question,
        command=command,
        run_dir=run_dir,
        process=process,
        repo_root=repo_root,
        run_mode=run_mode,
        optimizer_fastpath=optimizer_fastpath,
    )
    if process.stdout is not None:
        _spawn_reader(session, "stdout", process.stdout)
    if process.stderr is not None:
        _spawn_reader(session, "stderr", process.stderr)
    _spawn_waiter(session)
    with SESSIONS_LOCK:
        SESSIONS[session.session_id] = session
    return session


def _checkpoint_command_from_payload(kind: str, payload: dict[str, Any]) -> str:
    action = str(payload.get("action", "")).strip().lower()
    refs = " ".join(str(item).strip() for item in payload.get("refs", []) if str(item).strip())
    note = str(payload.get("note", "")).strip()
    if action in {"approve", "reject", "status", "list", "questions", "issues"}:
        return action
    if action in {"drop", "pin", "keep", "move"} and refs:
        return f"{action} {refs}"
    if action == "route" and refs:
        target = str(payload.get("target", "")).strip().lower()
        return f"route {refs} {target}"
    if action == "constraint":
        return f"constraint {str(payload.get('value', '')).strip()}"
    if action == "note":
        return f"note {note}"
    if action == "add_manual":
        manual_payload = sanitize_manual_paper_payload(payload.get("manual_paper", {}))
        return f"addjson {json.dumps(manual_payload, ensure_ascii=False)}"
    raise ValueError(f"unsupported checkpoint action for {kind}: {action}")


def _apply_checkpoint_file_action(session: RunSession, *, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    run_dir = _resolve_session_run_dir(session)
    if run_dir is None:
        raise ValueError("run directory is not available yet")
    path = run_dir / CHECKPOINT_FILES[kind]
    if not path.exists():
        raise ValueError(f"checkpoint file not found: {path.name}")
    checkpoint_payload = read_json(path)
    if not isinstance(checkpoint_payload, dict):
        raise ValueError("checkpoint payload is invalid")
    question = _question_for_run_dir(run_dir)
    action = str(payload.get("action", "")).strip().lower()

    if kind == "literature":
        _apply_literature_checkpoint_file_action(session, checkpoint_payload, payload)
    elif kind == "idea":
        _apply_idea_checkpoint_file_action(checkpoint_payload, payload)
    elif kind == "validator":
        _apply_validator_checkpoint_file_action(checkpoint_payload, payload)
    elif kind == "human":
        _apply_human_checkpoint_file_action(checkpoint_payload, payload)
    else:
        raise ValueError(f"unsupported checkpoint kind: {kind}")

    write_json(path, checkpoint_payload)
    if action in {"approve", "reject"}:
        checkpoint_status = "ok" if action == "approve" else "aborted"
        write_checkpoint(
            run_dir,
            GATE_STAGE_NAMES[kind],
            question=question,
            status=checkpoint_status,
            metadata={f"{kind}_checkpoint_status": checkpoint_payload.get("status", action)},
        )
    return checkpoint_payload


def _apply_literature_checkpoint_file_action(session: RunSession, checkpoint_payload: dict[str, Any], payload: dict[str, Any]) -> None:
    action = str(payload.get("action", "")).strip().lower()
    ref_map = _checkpoint_ref_lookup(session, kind="literature")
    refs = [str(item).strip().upper() for item in payload.get("refs", []) if str(item).strip()]
    if action == "note":
        checkpoint_payload["user_notes"] = str(payload.get("note", "")).strip()
        return
    if action == "add_manual":
        manual_payload = sanitize_manual_paper_payload(payload.get("manual_paper", {}))
        checkpoint_payload.setdefault("manual_papers", []).append(manual_payload)
        return
    if action in {"approve", "reject"}:
        checkpoint_payload["status"] = "approved" if action == "approve" else "rejected"
        checkpoint_payload["summary"] = (
            "Literature checkpoint approved from frontend."
            if action == "approve"
            else "Literature checkpoint rejected from frontend."
        )
        return
    if not refs:
        raise ValueError("one or more refs are required")
    for ref in refs:
        item = ref_map.get(ref)
        if item is None:
            continue
        if action == "pin":
            checkpoint_payload["pinned_paper_ids"] = _merge_unique_list(checkpoint_payload.get("pinned_paper_ids", []), [item["paper_id"]])
            checkpoint_payload["dropped_paper_ids"] = [paper_id for paper_id in checkpoint_payload.get("dropped_paper_ids", []) if paper_id != item["paper_id"]]
            continue
        target = "rejected" if action == "drop" else ("inspiration" if action == "move" else str(payload.get("target", "")).strip().lower() if action == "route" else "")
        if action == "keep":
            target = item["bucket"] if item["bucket"] in {"domain_core", "inspiration"} else "domain_core"
        if target not in {"domain_core", "inspiration", "rejected"}:
            raise ValueError("invalid literature target")
        _route_literature_item(checkpoint_payload, item=item, target=target)


def _apply_idea_checkpoint_file_action(checkpoint_payload: dict[str, Any], payload: dict[str, Any]) -> None:
    action = str(payload.get("action", "")).strip().lower()
    ids = [str(item).strip() for item in payload.get("idea_ids", []) if str(item).strip()]
    if not ids and payload.get("refs"):
        ids = [str(item).strip() for item in payload.get("idea_ids_from_refs", []) if str(item).strip()]
    if action == "note":
        checkpoint_payload["user_notes"] = str(payload.get("note", "")).strip()
        return
    if action == "constraint":
        value = str(payload.get("value", "")).strip()
        if value:
            checkpoint_payload.setdefault("user_constraints", []).append(value)
        return
    if action in {"approve", "reject"}:
        checkpoint_payload["status"] = "approved" if action == "approve" else "rejected"
        checkpoint_payload["summary"] = "Idea checkpoint updated from frontend."
        return
    if not ids:
        raise ValueError("one or more idea ids are required")
    if action == "drop":
        checkpoint_payload["dropped_idea_ids"] = _merge_unique_list(checkpoint_payload.get("dropped_idea_ids", []), ids)
        checkpoint_payload["selected_idea_ids"] = [idea_id for idea_id in checkpoint_payload.get("selected_idea_ids", []) if idea_id not in ids]
        checkpoint_payload["pinned_idea_ids"] = [idea_id for idea_id in checkpoint_payload.get("pinned_idea_ids", []) if idea_id not in ids]
        return
    if action == "pin":
        checkpoint_payload["pinned_idea_ids"] = _merge_unique_list(checkpoint_payload.get("pinned_idea_ids", []), ids)
        checkpoint_payload["selected_idea_ids"] = _merge_unique_list(checkpoint_payload.get("selected_idea_ids", []), ids)
        checkpoint_payload["dropped_idea_ids"] = [idea_id for idea_id in checkpoint_payload.get("dropped_idea_ids", []) if idea_id not in ids]
        return
    if action == "keep":
        checkpoint_payload["selected_idea_ids"] = _merge_unique_list(checkpoint_payload.get("selected_idea_ids", []), ids)
        checkpoint_payload["dropped_idea_ids"] = [idea_id for idea_id in checkpoint_payload.get("dropped_idea_ids", []) if idea_id not in ids]
        return
    raise ValueError(f"unsupported idea action: {action}")


def _apply_validator_checkpoint_file_action(checkpoint_payload: dict[str, Any], payload: dict[str, Any]) -> None:
    action = str(payload.get("action", "")).strip().lower()
    if action == "note":
        checkpoint_payload["user_notes"] = str(payload.get("note", "")).strip()
        return
    if action in {"approve", "reject"}:
        checkpoint_payload["status"] = "approved" if action == "approve" else "rejected"
        checkpoint_payload["summary"] = "Validator checkpoint updated from frontend."
        return
    raise ValueError(f"unsupported validator action: {action}")


def _apply_human_checkpoint_file_action(checkpoint_payload: dict[str, Any], payload: dict[str, Any]) -> None:
    action = str(payload.get("action", "")).strip().lower()
    if action == "note":
        checkpoint_payload["user_notes"] = str(payload.get("note", "")).strip()
        return
    if action in {"approve", "reject"}:
        checkpoint_payload["status"] = "approved" if action == "approve" else "rejected"
        checkpoint_payload["summary"] = (
            "Human checkpoint approved from frontend."
            if action == "approve"
            else "Human checkpoint rejected from frontend."
        )
        return
    raise ValueError(f"unsupported human checkpoint action: {action}")


def _checkpoint_ref_lookup(session: RunSession, *, kind: str) -> dict[str, dict[str, Any]]:
    options = _read_checkpoint_options(session) or {}
    lookup: dict[str, dict[str, Any]] = {}
    if kind == "literature":
        for bucket in ["domain", "inspiration", "manual"]:
            for item in options.get(bucket, []):
                if isinstance(item, dict) and str(item.get("ref", "")).strip():
                    lookup[str(item["ref"]).strip().upper()] = item
    return lookup


def _route_literature_item(checkpoint_payload: dict[str, Any], *, item: dict[str, Any], target: str) -> None:
    paper_id = str(item.get("paper_id", "")).strip()
    ref = str(item.get("ref", "")).strip().upper()
    is_manual = ref.startswith("M")
    if is_manual:
        for payload in checkpoint_payload.get("manual_papers", []):
            cleaned = sanitize_manual_paper_payload(payload)
            if str(cleaned.get("paper_id", "")).strip() != paper_id:
                continue
            payload["manual_bucket"] = target
            if target != "rejected":
                payload["paper_role"] = "inspiration" if target == "inspiration" else "domain_core"
            return
        return
    checkpoint_payload["selected_domain_paper_ids"] = [value for value in checkpoint_payload.get("selected_domain_paper_ids", []) if value != paper_id]
    checkpoint_payload["selected_inspiration_paper_ids"] = [value for value in checkpoint_payload.get("selected_inspiration_paper_ids", []) if value != paper_id]
    checkpoint_payload["dropped_paper_ids"] = [value for value in checkpoint_payload.get("dropped_paper_ids", []) if value != paper_id]
    if target == "domain_core":
        checkpoint_payload["selected_domain_paper_ids"] = _merge_unique_list(checkpoint_payload.get("selected_domain_paper_ids", []), [paper_id])
    elif target == "inspiration":
        checkpoint_payload["selected_inspiration_paper_ids"] = _merge_unique_list(checkpoint_payload.get("selected_inspiration_paper_ids", []), [paper_id])
        checkpoint_payload["pinned_paper_ids"] = [value for value in checkpoint_payload.get("pinned_paper_ids", []) if value != paper_id]
    else:
        checkpoint_payload["dropped_paper_ids"] = _merge_unique_list(checkpoint_payload.get("dropped_paper_ids", []), [paper_id])
        checkpoint_payload["pinned_paper_ids"] = [value for value in checkpoint_payload.get("pinned_paper_ids", []) if value != paper_id]


def _merge_unique_list(existing: list[Any], incoming: list[Any]) -> list[Any]:
    merged: list[Any] = []
    seen: set[str] = set()
    for item in [*existing, *incoming]:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True) if isinstance(item, dict) else str(item)
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


def _create_session(
    question: str,
    *,
    mock: bool,
    interactive_checkpoints: bool,
    repo_root: str | None = None,
    run_mode: str = "manual_only",
    optimizer_fastpath: bool = False,
) -> RunSession:
    FRONTEND_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_mode = _normalize_run_mode(run_mode)
    command = _build_run_command(
        question=question,
        mock=mock,
        interactive_checkpoints=interactive_checkpoints,
        repo_root=repo_root,
        run_mode=run_mode,
        optimizer_fastpath=optimizer_fastpath,
    )
    return _spawn_session(
        question=question,
        command=command,
        repo_root=repo_root,
        run_mode=run_mode,
        optimizer_fastpath=optimizer_fastpath,
    )


def _resume_session(
    session: RunSession,
    *,
    interactive_checkpoints: bool,
) -> RunSession:
    run_dir = _resolve_session_run_dir(session)
    if run_dir is None:
        raise ValueError("run directory is not available yet")
    question = _question_for_run_dir(run_dir)
    command = _build_run_command(
        question=question,
        mock=False,
        interactive_checkpoints=interactive_checkpoints,
        resume=True,
        run_dir=run_dir,
        run_mode=session.run_mode,
        optimizer_fastpath=session.optimizer_fastpath,
    )
    return _spawn_session(
        question=question,
        command=command,
        run_dir=str(run_dir),
        repo_root=session.repo_root,
        run_mode=session.run_mode,
        optimizer_fastpath=session.optimizer_fastpath,
    )


def _handle_checkpoint_action(session: RunSession, *, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    action = str(payload.get("action", "")).strip().lower()
    if not action:
        raise ValueError("checkpoint action is required")

    if kind == "idea":
        options = _read_checkpoint_options(session) or {}
        ref_lookup = {
            str(item.get("ref", "")).strip().upper(): str(item.get("idea_id", "")).strip()
            for item in options.get("ideas", [])
            if isinstance(item, dict)
        }
        if payload.get("refs") and not payload.get("idea_ids"):
            payload["idea_ids"] = [
                ref_lookup.get(str(ref).strip().upper(), "")
                for ref in payload.get("refs", [])
            ]
            payload["idea_ids"] = [item for item in payload["idea_ids"] if item]

    active_kind = _detect_checkpoint_kind(session)
    can_stream = session.status == "running" and session.process is not None and active_kind == kind and kind in {"literature", "idea", "validator"}
    if can_stream:
        command = _checkpoint_command_from_payload(kind, payload)
        session.send_input(command)
        return {
            "mode": "stdin",
            "command": command,
            "kind": kind,
        }

    updated = _apply_checkpoint_file_action(session, kind=kind, payload=payload)
    response: dict[str, Any] = {
        "mode": "file",
        "kind": kind,
        "checkpoint": updated,
    }
    if action == "approve" and bool(payload.get("auto_resume", False)):
        resumed = _resume_session(session, interactive_checkpoints=bool(payload.get("interactive_checkpoints", True)))
        response["resumed_session"] = resumed.snapshot()
    return response


class FrontendRequestHandler(BaseHTTPRequestHandler):
    server_version = "ResearchScoutFrontend/0.1"

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._serve_static("index.html", "text/html; charset=utf-8")
            return
        if parsed.path == "/api/health":
            self._send_json({"ok": True, "service": "research-scout-frontend"})
            return
        if parsed.path == "/api/sessions":
            with SESSIONS_LOCK:
                sessions = [session.snapshot() for session in SESSIONS.values()]
            sessions.sort(key=lambda item: item["created_at"], reverse=True)
            self._send_json({"sessions": sessions})
            return
        if parsed.path.startswith("/api/sessions/"):
            parts = parsed.path.strip("/").split("/")
            if len(parts) < 3:
                self._send_error_json(HTTPStatus.NOT_FOUND, "not found")
                return
            session_id = parts[2]
            session = self._get_session(session_id)
            if session is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "unknown session")
                return
            if len(parts) == 3:
                self._send_json(session.snapshot())
                return
            if len(parts) == 4 and parts[3] == "events":
                query = parse_qs(parsed.query)
                cursor = int(query.get("cursor", ["0"])[0])
                self._send_json(session.events_since(cursor))
                return
            if len(parts) == 4 and parts[3] == "artifacts":
                self._send_json({"artifacts": _list_session_artifacts(session)})
                return
            if len(parts) == 4 and parts[3] == "checkpoint":
                self._send_json({"checkpoint": _read_active_checkpoint(session)})
                return
            if len(parts) == 5 and parts[3] == "checkpoint" and parts[4] == "options":
                self._send_json({"options": _read_checkpoint_options(session)})
                return
            if len(parts) == 4 and parts[3] == "overview":
                self._send_json(_build_session_overview(session))
                return
            if len(parts) == 4 and parts[3] == "report":
                overview = _build_session_overview(session)
                self._send_json(
                    {
                        "run_dir": overview.get("run_dir"),
                        "summary": overview.get("summary"),
                        "report_center": overview.get("report_center"),
                    }
                )
                return
            if len(parts) == 5 and parts[3] == "artifacts" and parts[4] == "content":
                query = parse_qs(parsed.query)
                relative_path = query.get("path", [""])[0]
                try:
                    payload = _read_session_artifact(session, relative_path)
                except FileNotFoundError as exc:
                    self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
                    return
                self._send_json(payload)
                return
            if len(parts) == 5 and parts[3] == "artifacts" and parts[4] == "file":
                query = parse_qs(parsed.query)
                relative_path = query.get("path", [""])[0]
                try:
                    target = _resolve_session_artifact_path(session, relative_path)
                except FileNotFoundError as exc:
                    self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
                    return
                mime_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                body = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        if parsed.path == "/api/manual-papers":
            self._send_json({"papers": _list_manual_papers()})
            return
        if parsed.path == "/api/uploaded-repos":
            self._send_json({"repos": _list_uploaded_repos()})
            return
        if parsed.path.startswith("/static/"):
            relative = parsed.path.removeprefix("/static/")
            self._serve_static(relative)
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/sessions":
            payload = self._read_json_body()
            question = str(payload.get("question", "")).strip()
            if not question:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "question is required")
                return
            session = _create_session(
                question,
                mock=bool(payload.get("mock", False)),
                interactive_checkpoints=bool(payload.get("interactive_checkpoints", True)),
                repo_root=str(payload.get("repo_root", "")).strip() or None,
                run_mode=str(payload.get("mode", "manual_only")).strip() or "manual_only",
                optimizer_fastpath=bool(payload.get("optimizer_fastpath", False)),
            )
            self._send_json(session.snapshot(), status=HTTPStatus.CREATED)
            return
        if parsed.path.startswith("/api/sessions/") and parsed.path.endswith("/input"):
            parts = parsed.path.strip("/").split("/")
            if len(parts) != 4:
                self._send_error_json(HTTPStatus.NOT_FOUND, "not found")
                return
            session = self._get_session(parts[2])
            if session is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "unknown session")
                return
            payload = self._read_json_body()
            text = str(payload.get("text", "")).strip()
            if not text:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "text is required")
                return
            try:
                session.send_input(text)
            except Exception as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._send_json({"ok": True})
            return
        if parsed.path.startswith("/api/sessions/") and parsed.path.endswith("/checkpoint-action"):
            parts = parsed.path.strip("/").split("/")
            if len(parts) != 4:
                self._send_error_json(HTTPStatus.NOT_FOUND, "not found")
                return
            session = self._get_session(parts[2])
            if session is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "unknown session")
                return
            payload = self._read_json_body()
            kind = str(payload.get("kind") or _detect_checkpoint_kind(session) or "").strip().lower()
            if kind not in CHECKPOINT_FILES:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "active checkpoint kind is unavailable")
                return
            try:
                result = _handle_checkpoint_action(session, kind=kind, payload=payload)
            except Exception as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._send_json(result)
            return
        if parsed.path.startswith("/api/sessions/") and parsed.path.endswith("/resume"):
            parts = parsed.path.strip("/").split("/")
            if len(parts) != 4:
                self._send_error_json(HTTPStatus.NOT_FOUND, "not found")
                return
            session = self._get_session(parts[2])
            if session is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "unknown session")
                return
            payload = self._read_json_body()
            try:
                resumed = _resume_session(session, interactive_checkpoints=bool(payload.get("interactive_checkpoints", True)))
            except Exception as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._send_json({"session": resumed.snapshot()}, status=HTTPStatus.CREATED)
            return
        if parsed.path == "/api/manual-papers":
            payload = self._read_json_body()
            try:
                saved = _save_manual_paper(payload)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._send_json(saved, status=HTTPStatus.CREATED)
            return
        if parsed.path == "/api/uploaded-repos":
            payload = self._read_json_body()
            try:
                saved = _save_uploaded_repo(payload)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._send_json(saved, status=HTTPStatus.CREATED)
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, "not found")

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return

    def _get_session(self, session_id: str) -> RunSession | None:
        with SESSIONS_LOCK:
            return SESSIONS.get(session_id)

    def _serve_static(self, relative: str, content_type: str | None = None) -> None:
        path = (STATIC_DIR / relative).resolve()
        if not str(path).startswith(str(STATIC_DIR.resolve())) or not path.exists() or not path.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "static file not found")
            return
        if content_type is None:
            if path.suffix == ".js":
                content_type = "application/javascript; charset=utf-8"
            elif path.suffix == ".css":
                content_type = "text/css; charset=utf-8"
            else:
                content_type = "text/plain; charset=utf-8"
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _send_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status=status)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local frontend shell for research_scout workflow")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    MANUAL_PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    REPO_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    FRONTEND_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), FrontendRequestHandler)
    print(f"Frontend listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
