from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research_scout.utils import read_text, write_text


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_checkpoint(
    run_dir: Path,
    stage_id: str,
    *,
    question: str,
    status: str = "ok",
    metadata: dict[str, Any] | None = None,
) -> None:
    payload = {
        "last_completed_stage": stage_id,
        "question": question,
        "status": status,
        "updated_at": _utcnow(),
    }
    if metadata:
        payload["metadata"] = metadata
    write_text(run_dir / "checkpoint.json", json.dumps(payload, indent=2, ensure_ascii=False))


def read_checkpoint(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "checkpoint.json"
    if not path.exists():
        return None
    try:
        data = json.loads(read_text(path))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    return data
