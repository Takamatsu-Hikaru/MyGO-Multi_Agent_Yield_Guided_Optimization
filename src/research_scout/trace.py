from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from research_scout.utils import read_json, read_text, safe_text, write_json, write_text


class TraceRecorder:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.trace_path = run_dir / "trace.md"
        self.trace_events_path = run_dir / "trace_events.json"
        self.trace_digest_path = run_dir / "trace_digest.json"
        self._lines = self._load_lines()
        self._events = self._load_events()
        self._next_event_index = int(self._events[-1].get("index", -1)) + 1 if self._events else 0
        self._flushed_line_count = len(self._lines)
        if not self.trace_path.exists():
            write_text(self.trace_path, "\n".join(self._lines))
        if not self.trace_events_path.exists():
            write_json(self.trace_events_path, self._events)
        self._write_digest()

    def heading(self, title: str, level: int = 2) -> None:
        self._append_lines([f'{"#" * level} {title}', ""])
        self._record_event("heading", title=title, level=level, preview=safe_text(title, limit=120))

    def text(self, label: str, content: str) -> None:
        rendered = content.strip()
        self._append_lines([f"**{label}**", "", rendered, ""])
        self._record_event("text", label=label, preview=safe_text(rendered, limit=200))

    def bullet_list(self, label: str, items: list[str]) -> None:
        lines = [f"**{label}**", ""]
        if not items:
            lines.append("- none")
        else:
            for item in items:
                lines.append(f"- {item}")
        lines.append("")
        self._append_lines(lines)
        self._record_event(
            "bullet_list",
            label=label,
            item_count=len(items),
            preview=safe_text("; ".join(items[:3]) if items else "none", limit=200),
        )

    def json_block(self, label: str, payload: Any) -> None:
        self._lines.extend([f"**{label}**", "", "```json"])
        if is_dataclass(payload):
            rendered = json.dumps(asdict(payload), indent=2, ensure_ascii=False)
        else:
            rendered = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
        self._lines.extend([rendered, "```", ""])
        self.flush()
        self._record_event(
            "json_block",
            label=label,
            payload_type=type(payload).__name__,
            preview=safe_text(rendered.replace("\n", " "), limit=240),
        )

    def flush(self) -> None:
        pending_lines = self._lines[self._flushed_line_count :]
        if not pending_lines:
            return
        if self._flushed_line_count == 0 or not self.trace_path.exists():
            write_text(self.trace_path, "\n".join(self._lines))
        else:
            with self.trace_path.open("a", encoding="utf-8") as handle:
                handle.write("\n" + "\n".join(pending_lines))
        self._flushed_line_count = len(self._lines)

    def _append_lines(self, lines: list[str]) -> None:
        self._lines.extend(lines)
        self.flush()

    def _record_event(self, kind: str, **payload: Any) -> None:
        event = {
            "index": self._next_event_index,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "kind": kind,
            **payload,
        }
        self._next_event_index += 1
        self._events.append(event)
        self._events = self._events[-240:]
        write_json(self.trace_events_path, self._events)
        self._write_digest()

    def _write_digest(self) -> None:
        kind_counts: dict[str, int] = {}
        for event in self._events:
            kind = str(event.get("kind", "unknown"))
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
        digest = {
            "trace_path": str(self.trace_path),
            "events_path": str(self.trace_events_path),
            "total_events": len(self._events),
            "kind_counts": kind_counts,
            "recent_headings": [event.get("title", "") for event in self._events if event.get("kind") == "heading"][-12:],
            "recent_events": [
                {
                    "index": event.get("index"),
                    "timestamp": event.get("timestamp"),
                    "kind": event.get("kind"),
                    "label": event.get("label") or event.get("title", ""),
                    "preview": event.get("preview", ""),
                }
                for event in self._events[-24:]
            ],
        }
        write_json(self.trace_digest_path, digest)

    def _load_events(self) -> list[dict[str, Any]]:
        if not self.trace_events_path.exists():
            return []
        try:
            payload = read_json(self.trace_events_path)
        except Exception:
            return []
        if not isinstance(payload, list):
            return []
        return [item for item in payload if isinstance(item, dict)]

    def _load_lines(self) -> list[str]:
        if not self.trace_path.exists():
            return ["# Research Scout Trace", ""]
        try:
            existing = read_text(self.trace_path)
        except Exception:
            return ["# Research Scout Trace", ""]
        lines = existing.splitlines()
        return lines if lines else ["# Research Scout Trace", ""]
