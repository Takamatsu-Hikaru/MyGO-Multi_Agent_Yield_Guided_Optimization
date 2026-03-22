from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from research_scout.models import Assessment, CandidateHypothesis, CandidateIdea, Critique, ReadinessDecision, RepoContext, ResultIngestion
from research_scout.utils import ensure_dir, read_json, safe_text, write_json


def load_memory_store(project_root: Path) -> tuple[Path, dict[str, Any]]:
    path = ensure_dir(project_root / "memory") / "store.json"
    if path.exists():
        payload = read_json(path)
    else:
        payload = _default_store()
        write_json(path, payload)
    return path, _normalize_store(payload)


def save_memory_store(path: Path, store: dict[str, Any]) -> None:
    write_json(path, _normalize_store(store))


def build_memory_context(store: dict[str, Any], *, repo_id: str, question: str) -> dict[str, Any]:
    normalized = _normalize_store(store)
    repo_memory = _compact_repo_entry(normalized["repo_memory"].get(repo_id, {}))
    mechanism_memory = _build_recent_memory_slice(normalized["mechanism_memory"], repo_id=repo_id, limit=4, projector=_compact_mechanism_entry)
    experiment_memory = _build_recent_memory_slice(normalized["experiment_memory"], repo_id=repo_id, limit=4, projector=_compact_experiment_entry)
    reflection_memory = _build_recent_memory_slice(normalized["reflection_memory"], repo_id=repo_id, limit=3, projector=_compact_reflection_entry)
    heuristic_memory = _build_recent_memory_slice(normalized["heuristic_memory"], repo_id=repo_id, limit=4, projector=_compact_heuristic_entry)
    return {
        "repo_id": repo_id,
        "question": question,
        "repo_memory": repo_memory,
        "mechanism_stats": normalized.get("mechanism_stats", {}).get(repo_id, {}),
        "recent_mechanisms": mechanism_memory,
        "recent_experiments": experiment_memory,
        "recent_reflections": reflection_memory,
        "recent_heuristics": heuristic_memory,
        "run_history_tail": [item for item in normalized["run_history"] if item.get("repo_id") == repo_id][-8:],
        "memory_health": build_memory_health(normalized, repo_id=repo_id),
    }


def build_memory_writeback_report(store: dict[str, Any], *, repo_id: str, run_id: str) -> dict[str, Any]:
    normalized = _normalize_store(store)
    repo_memory = _compact_repo_entry(normalized["repo_memory"].get(repo_id, {}))
    repo_stats = normalized.get("mechanism_stats", {}).get(repo_id, {})
    return {
        "repo_id": repo_id,
        "run_id": run_id,
        "memory_health": build_memory_health(normalized, repo_id=repo_id),
        "repo_memory": repo_memory,
        "current_run": {
            "run_history": _find_first(normalized["run_history"], lambda item: item.get("repo_id") == repo_id and item.get("run_id") == run_id),
            "mechanism": _find_first(normalized["mechanism_memory"], lambda item: item.get("repo_id") == repo_id and item.get("run_id") == run_id),
            "experiment": _find_first(normalized["experiment_memory"], lambda item: item.get("repo_id") == repo_id and item.get("run_id") == run_id),
            "reflection": _find_first(normalized["reflection_memory"], lambda item: item.get("repo_id") == repo_id and item.get("run_id") == run_id),
            "heuristic": _find_first(normalized["heuristic_memory"], lambda item: item.get("repo_id") == repo_id and item.get("run_id") == run_id),
        },
        "mechanism_stat_highlights": [
            {
                "key": key,
                "title": safe_text(str(value.get("title", "")), limit=140),
                "last_status": value.get("last_status", ""),
                "success_count": int(value.get("success_count", 0)),
                "failure_count": int(value.get("failure_count", 0)),
            }
            for key, value in list(repo_stats.items())[-6:]
            if isinstance(value, dict)
        ],
    }


def build_memory_health(store: dict[str, Any], *, repo_id: str | None = None) -> dict[str, Any]:
    normalized = _normalize_store(store)
    if repo_id:
        mechanism_entries = [item for item in normalized["mechanism_memory"] if item.get("repo_id") == repo_id]
        experiment_entries = [item for item in normalized["experiment_memory"] if item.get("repo_id") == repo_id]
        reflection_entries = [item for item in normalized["reflection_memory"] if item.get("repo_id") == repo_id]
        heuristic_entries = [item for item in normalized["heuristic_memory"] if item.get("repo_id") == repo_id]
        run_entries = [item for item in normalized["run_history"] if item.get("repo_id") == repo_id]
    else:
        mechanism_entries = normalized["mechanism_memory"]
        experiment_entries = normalized["experiment_memory"]
        reflection_entries = normalized["reflection_memory"]
        heuristic_entries = normalized["heuristic_memory"]
        run_entries = normalized["run_history"]
    return {
        "schema_version": normalized.get("schema_version", 0),
        "repo_id": repo_id or "",
        "tracked_runs": len(run_entries),
        "tracked_mechanisms": len(mechanism_entries),
        "tracked_experiments": len(experiment_entries),
        "tracked_reflections": len(reflection_entries),
        "tracked_heuristics": len(heuristic_entries),
        "latest_status": run_entries[-1].get("status", "") if run_entries else "",
        "active_mechanism_titles": [item.get("title", "") for item in mechanism_entries[-3:] if item.get("title")],
    }


def update_memory_store(
    store: dict[str, Any],
    *,
    repo_id: str,
    run_id: str,
    question: str,
    status: str,
    selected_idea: CandidateIdea | None = None,
    selected_hypothesis: CandidateHypothesis | None = None,
    selected_reviews: list[Assessment] | None = None,
    critique: Critique | None = None,
    readiness: ReadinessDecision | None = None,
    repo_context: RepoContext | None = None,
    result_ingestion: ResultIngestion | None = None,
) -> dict[str, Any]:
    normalized = _normalize_store(store)
    timestamp = datetime.now().isoformat(timespec="seconds")
    _upsert_run_history(normalized["run_history"], repo_id=repo_id, run_id=run_id, question=question, status=status, timestamp=timestamp)
    grounded_repo_context = _is_grounded_repo_context(repo_context)

    repo_entry = normalized["repo_memory"].setdefault(
        repo_id,
        {
            "repo_id": repo_id,
            "high_leverage_files": [],
            "working_eval_entrypoints": [],
            "known_metric_paths": [],
            "baseline_commands": [],
            "notes": [],
            "last_updated": timestamp,
        },
    )

    if grounded_repo_context and repo_context is not None:
        repo_entry["high_leverage_files"] = _merge_unique(
            repo_entry.get("high_leverage_files", []),
            [item.path for item in repo_context.candidate_patch_sites if item.path],
            limit=12,
        )
        repo_entry["working_eval_entrypoints"] = _merge_unique(
            repo_entry.get("working_eval_entrypoints", []),
            repo_context.baseline_commands,
            limit=8,
        )
        repo_entry["known_metric_paths"] = _merge_unique(
            repo_entry.get("known_metric_paths", []),
            repo_context.available_metrics,
            limit=8,
        )
        repo_entry["baseline_commands"] = _merge_unique(
            repo_entry.get("baseline_commands", []),
            repo_context.baseline_commands,
            limit=8,
        )
        repo_entry["notes"] = _merge_unique(
            repo_entry.get("notes", []),
            [repo_context.repo_summary, *repo_context.code_reading_summary[:4]],
            limit=12,
        )
        repo_entry["last_updated"] = timestamp

    if selected_idea is not None:
        mechanism_status = result_ingestion.status if result_ingestion is not None else status
        verified_touchpoints = _extract_verified_touchpoints(selected_idea, repo_context if grounded_repo_context else None)
        _upsert_mechanism_entry(
            normalized["mechanism_memory"],
            {
                "run_id": run_id,
                "repo_id": repo_id,
                "timestamp": timestamp,
                "idea_id": selected_idea.idea_id,
                "idea_type": selected_idea.idea_type,
                "title": selected_idea.title,
                "mechanism": selected_idea.mechanism,
                "supporting_paper_ids": list(selected_idea.supporting_paper_ids),
                "touchpoints": verified_touchpoints,
                "open_risks": list(selected_idea.open_risks),
                "status": mechanism_status,
            },
        )
        repo_stats = normalized.setdefault("mechanism_stats", {}).setdefault(repo_id, {})
        stats_key = selected_idea.idea_id or selected_idea.idea_type
        stats = repo_stats.setdefault(
            stats_key,
            {
                "mechanism_name": selected_idea.mechanism,
                "idea_type": selected_idea.idea_type,
                "title": selected_idea.title,
                "success_count": 0,
                "failure_count": 0,
                "last_status": "",
                "last_run_id": "",
                "works_when": [],
                "fails_when": [],
                "touchpoints": [],
                "avg_speedup": None,
                "avg_quality_drop": None,
            },
        )
        stats["mechanism_name"] = selected_idea.mechanism
        stats["title"] = selected_idea.title
        stats["idea_type"] = selected_idea.idea_type
        stats["last_status"] = mechanism_status
        stats["last_run_id"] = run_id
        stats["touchpoints"] = _merge_unique(stats.get("touchpoints", []), verified_touchpoints, limit=12)
        if result_ingestion is not None and result_ingestion.status in {"results_ingested", "complete"}:
            stats["success_count"] = int(stats.get("success_count", 0)) + 1
        elif "aborted" in mechanism_status or "failed" in mechanism_status:
            stats["failure_count"] = int(stats.get("failure_count", 0)) + 1
        if critique is not None:
            stats["fails_when"] = _merge_unique(stats.get("fails_when", []), list(critique.major_weaknesses), limit=12)
            stats["works_when"] = _merge_unique(stats.get("works_when", []), list(critique.must_fix_before_experiment), limit=12)
        if readiness is not None:
            stats["fails_when"] = _merge_unique(stats.get("fails_when", []), list(readiness.blocking_issues), limit=12)
        if result_ingestion is not None:
            speedup = _maybe_float(result_ingestion.parsed_metrics.get("speedup"))
            if speedup is None:
                speedup = _maybe_float(result_ingestion.parsed_metrics.get("speedup_vs_baseline"))
            if speedup is not None:
                stats["avg_speedup"] = _rolling_average(stats.get("avg_speedup"), speedup, int(stats.get("success_count", 0)))
            quality_drop = _maybe_float(result_ingestion.parsed_metrics.get("quality_drop"))
            if quality_drop is not None:
                stats["avg_quality_drop"] = _rolling_average(stats.get("avg_quality_drop"), quality_drop, int(stats.get("success_count", 0)))

    if selected_hypothesis is not None or result_ingestion is not None:
        _upsert_experiment_entry(
            normalized["experiment_memory"],
            {
                "run_id": run_id,
                "repo_id": repo_id,
                "timestamp": timestamp,
                "hypothesis_id": selected_hypothesis.hypothesis_id if selected_hypothesis is not None else "",
                "objective": selected_hypothesis.core_claim if selected_hypothesis is not None else "",
                "status": result_ingestion.status if result_ingestion is not None else status,
                "summary": result_ingestion.summary if result_ingestion is not None else "",
                "parsed_metrics": dict(result_ingestion.parsed_metrics) if result_ingestion is not None else {},
                "next_action": result_ingestion.next_action if result_ingestion is not None else "",
                "metric_sources": list(result_ingestion.metric_sources) if result_ingestion is not None else [],
            },
        )

    if selected_reviews or critique or readiness:
        _upsert_reflection_entry(
            normalized["reflection_memory"],
            {
                "run_id": run_id,
                "repo_id": repo_id,
                "timestamp": timestamp,
                "selected_direction": selected_idea.title if selected_idea is not None else "",
                "selected_thoughts": [
                    {
                        "agent_name": review.agent_name,
                        "selected_thought": review.selected_thought,
                        "reflection": review.reflection,
                    }
                    for review in (selected_reviews or [])
                ],
                "critic_revised_claim": critique.revised_core_claim if critique is not None else "",
                "critic_revised_minimal_experiment": critique.revised_minimal_experiment if critique is not None else "",
                "readiness_summary": readiness.summary if readiness is not None else "",
                "blocking_issues": list(readiness.blocking_issues) if readiness is not None else [],
            },
        )

    if critique is not None:
        _upsert_heuristic_entry(
            normalized["heuristic_memory"],
            {
                "run_id": run_id,
                "repo_id": repo_id,
                "timestamp": timestamp,
                "pattern": critique.revised_core_claim,
                "recommended_action": critique.recommendation,
                "major_weaknesses": list(critique.major_weaknesses),
                "must_fix_before_experiment": list(critique.must_fix_before_experiment),
                "confidence": critique.verdict_confidence,
            },
        )

    _truncate_store(normalized)
    return normalized


def _is_grounded_repo_context(repo_context: RepoContext | None) -> bool:
    if repo_context is None:
        return False
    if repo_context.status != "ready":
        return False
    if not str(repo_context.repo_root).strip():
        return False
    return True


def _extract_verified_touchpoints(idea: CandidateIdea, repo_context: RepoContext | None) -> list[str]:
    if not _is_grounded_repo_context(repo_context):
        return []

    fit_paths: list[str] = []
    for item in repo_context.idea_repo_fit:
        if item.idea_id != idea.idea_id:
            continue
        fit_paths.extend([str(path).strip() for path in item.candidate_paths if str(path).strip()])
    if fit_paths:
        return _merge_unique([], fit_paths, limit=8)

    allowed_paths = {
        str(item.path).strip().lower()
        for item in repo_context.candidate_patch_sites
        if str(item.path).strip()
    }
    verified = [
        str(item).strip()
        for item in idea.evidence_links
        if str(item).strip().lower() in allowed_paths
    ]
    return _merge_unique([], verified, limit=8)


def _default_store() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "repo_memory": {},
        "mechanism_stats": {},
        "mechanism_memory": [],
        "experiment_memory": [],
        "reflection_memory": [],
        "heuristic_memory": [],
        "run_history": [],
    }


def _normalize_store(payload: dict[str, Any] | None) -> dict[str, Any]:
    base = _default_store()
    if not isinstance(payload, dict):
        return base
    normalized = dict(payload)
    for key, default_value in base.items():
        if key not in normalized:
            normalized[key] = default_value
    normalized["schema_version"] = 2
    if not isinstance(normalized.get("repo_memory"), dict):
        normalized["repo_memory"] = {}
    if not isinstance(normalized.get("mechanism_stats"), dict):
        normalized["mechanism_stats"] = {}
    for key in ["mechanism_memory", "experiment_memory", "reflection_memory", "heuristic_memory", "run_history"]:
        if not isinstance(normalized.get(key), list):
            normalized[key] = []
    normalized["repo_memory"] = {
        str(repo_key): _compact_repo_entry(repo_value if isinstance(repo_value, dict) else {"repo_id": str(repo_key)})
        for repo_key, repo_value in normalized["repo_memory"].items()
    }
    normalized["run_history"] = _compact_run_history(normalized["run_history"])
    normalized["mechanism_memory"] = _compact_mechanism_memory(normalized["mechanism_memory"])
    normalized["experiment_memory"] = _compact_experiment_memory(normalized["experiment_memory"])
    normalized["reflection_memory"] = _compact_reflection_memory(normalized["reflection_memory"])
    normalized["heuristic_memory"] = _compact_heuristic_memory(normalized["heuristic_memory"])
    _truncate_store(normalized)
    return normalized


def _build_recent_memory_slice(
    entries: list[dict[str, Any]],
    *,
    repo_id: str,
    limit: int,
    projector: Any,
) -> list[dict[str, Any]]:
    rendered: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for entry in reversed(entries):
        if entry.get("repo_id") != repo_id:
            continue
        compact = projector(entry)
        if not compact:
            continue
        signature = tuple(sorted(compact.items()))
        if signature in seen:
            continue
        seen.add(signature)
        rendered.append(compact)
        if len(rendered) >= limit:
            break
    return list(reversed(rendered))


def _compact_repo_entry(entry: dict[str, Any]) -> dict[str, Any]:
    repo_id = str(entry.get("repo_id", "")).strip()
    return {
        "repo_id": repo_id,
        "high_leverage_files": _merge_unique([], entry.get("high_leverage_files", []), limit=12),
        "working_eval_entrypoints": _merge_unique([], entry.get("working_eval_entrypoints", []), limit=8),
        "known_metric_paths": _merge_unique([], entry.get("known_metric_paths", []), limit=8),
        "baseline_commands": _merge_unique([], entry.get("baseline_commands", []), limit=8),
        "notes": _merge_unique([], [safe_text(str(item), limit=200) for item in entry.get("notes", [])], limit=12),
        "last_updated": str(entry.get("last_updated", "")),
    }


def _compact_mechanism_entry(entry: dict[str, Any]) -> dict[str, Any]:
    title = safe_text(str(entry.get("title", "")), limit=140)
    mechanism = safe_text(str(entry.get("mechanism", "")), limit=180)
    if not title and not mechanism:
        return {}
    return {
        "run_id": str(entry.get("run_id", "")),
        "idea_id": str(entry.get("idea_id", "")),
        "idea_type": str(entry.get("idea_type", "")),
        "title": title,
        "mechanism": mechanism,
        "status": str(entry.get("status", "")),
        "touchpoints": tuple(_merge_unique([], entry.get("touchpoints", []), limit=3)),
        "open_risks": tuple(_merge_unique([], [safe_text(str(item), limit=140) for item in entry.get("open_risks", [])], limit=3)),
    }


def _compact_experiment_entry(entry: dict[str, Any]) -> dict[str, Any]:
    objective = safe_text(str(entry.get("objective", "")), limit=180)
    summary = safe_text(str(entry.get("summary", "")), limit=200)
    if not objective and not summary and not entry.get("parsed_metrics"):
        return {}
    return {
        "run_id": str(entry.get("run_id", "")),
        "hypothesis_id": str(entry.get("hypothesis_id", "")),
        "status": str(entry.get("status", "")),
        "objective": objective,
        "summary": summary,
        "parsed_metrics": tuple(sorted((dict(entry.get("parsed_metrics", {})) if isinstance(entry.get("parsed_metrics", {}), dict) else {}).items())),
        "next_action": safe_text(str(entry.get("next_action", "")), limit=160),
    }


def _compact_reflection_entry(entry: dict[str, Any]) -> dict[str, Any]:
    selected_direction = safe_text(str(entry.get("selected_direction", "")), limit=160)
    critic_claim = safe_text(str(entry.get("critic_revised_claim", "")), limit=180)
    readiness_summary = safe_text(str(entry.get("readiness_summary", "")), limit=180)
    blocking_issues = tuple(_merge_unique([], [safe_text(str(item), limit=140) for item in entry.get("blocking_issues", [])], limit=4))
    selected_thoughts = tuple(
        (
            str(item.get("agent_name", "")),
            safe_text(str(item.get("selected_thought", "")), limit=140),
            safe_text(str(item.get("reflection", "")), limit=140),
        )
        for item in entry.get("selected_thoughts", [])
        if isinstance(item, dict) and (item.get("selected_thought") or item.get("reflection"))
    )[:2]
    if not any([selected_direction, critic_claim, readiness_summary, blocking_issues, selected_thoughts]):
        return {}
    return {
        "run_id": str(entry.get("run_id", "")),
        "selected_direction": selected_direction,
        "critic_revised_claim": critic_claim,
        "readiness_summary": readiness_summary,
        "blocking_issues": blocking_issues,
        "selected_thoughts": selected_thoughts,
    }


def _compact_heuristic_entry(entry: dict[str, Any]) -> dict[str, Any]:
    pattern = safe_text(str(entry.get("pattern", "")), limit=160)
    action = safe_text(str(entry.get("recommended_action", "")), limit=180)
    weaknesses = tuple(_merge_unique([], [safe_text(str(item), limit=140) for item in entry.get("major_weaknesses", [])], limit=3))
    if not pattern and not action and not weaknesses:
        return {}
    return {
        "run_id": str(entry.get("run_id", "")),
        "pattern": pattern,
        "recommended_action": action,
        "major_weaknesses": weaknesses,
        "must_fix_before_experiment": tuple(_merge_unique([], [safe_text(str(item), limit=140) for item in entry.get("must_fix_before_experiment", [])], limit=3)),
        "confidence": entry.get("confidence", 0.0),
    }


def _compact_run_history(entries: list[Any]) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        run_id = str(entry.get("run_id", "")).strip()
        repo_id = str(entry.get("repo_id", "")).strip()
        if not run_id or not repo_id:
            continue
        _upsert_run_history(
            compacted,
            repo_id=repo_id,
            run_id=run_id,
            question=str(entry.get("question", "")),
            status=str(entry.get("status", "")),
            timestamp=str(entry.get("timestamp", "")) or datetime.now().isoformat(timespec="seconds"),
            status_history=entry.get("status_history", []),
            first_timestamp=str(entry.get("first_timestamp", "")),
            last_timestamp=str(entry.get("last_timestamp", "")),
        )
    return compacted


def _compact_mechanism_memory(entries: list[Any]) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        _upsert_mechanism_entry(compacted, entry)
    return compacted


def _compact_experiment_memory(entries: list[Any]) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        _upsert_experiment_entry(compacted, entry)
    return compacted


def _compact_reflection_memory(entries: list[Any]) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        _upsert_reflection_entry(compacted, entry)
    return compacted


def _compact_heuristic_memory(entries: list[Any]) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        _upsert_heuristic_entry(compacted, entry)
    return compacted


def _upsert_run_history(
    entries: list[dict[str, Any]],
    *,
    repo_id: str,
    run_id: str,
    question: str,
    status: str,
    timestamp: str,
    status_history: list[Any] | None = None,
    first_timestamp: str = "",
    last_timestamp: str = "",
) -> None:
    incoming_statuses = [str(item).strip() for item in (status_history or []) if str(item).strip()]
    if status.strip():
        incoming_statuses.append(status.strip())
    merged_statuses = _merge_unique([], incoming_statuses, limit=16)
    incoming = {
        "run_id": run_id,
        "repo_id": repo_id,
        "question": question,
        "status": merged_statuses[-1] if merged_statuses else status,
        "status_history": merged_statuses,
        "first_timestamp": first_timestamp or timestamp,
        "last_timestamp": last_timestamp or timestamp,
        "timestamp": last_timestamp or timestamp,
    }
    for index, existing in enumerate(entries):
        if existing.get("run_id") == run_id and existing.get("repo_id") == repo_id:
            statuses = _merge_unique(existing.get("status_history", []), merged_statuses, limit=16)
            entries[index] = {
                "run_id": run_id,
                "repo_id": repo_id,
                "question": question or str(existing.get("question", "")),
                "status": statuses[-1] if statuses else str(existing.get("status", "")),
                "status_history": statuses,
                "first_timestamp": str(existing.get("first_timestamp", "")) or incoming["first_timestamp"],
                "last_timestamp": incoming["last_timestamp"],
                "timestamp": incoming["last_timestamp"],
            }
            return
    entries.append(incoming)


def _upsert_mechanism_entry(entries: list[dict[str, Any]], incoming: dict[str, Any]) -> None:
    run_id = str(incoming.get("run_id", "")).strip()
    repo_id = str(incoming.get("repo_id", "")).strip()
    idea_id = str(incoming.get("idea_id", "")).strip()
    if not run_id or not repo_id:
        return
    for index, existing in enumerate(entries):
        if existing.get("run_id") == run_id and existing.get("repo_id") == repo_id and existing.get("idea_id", "") == idea_id:
            entries[index] = {
                "run_id": run_id,
                "repo_id": repo_id,
                "timestamp": str(incoming.get("timestamp", "")) or str(existing.get("timestamp", "")),
                "idea_id": idea_id,
                "idea_type": str(incoming.get("idea_type", "")) or str(existing.get("idea_type", "")),
                "title": str(incoming.get("title", "")) or str(existing.get("title", "")),
                "mechanism": str(incoming.get("mechanism", "")) or str(existing.get("mechanism", "")),
                "supporting_paper_ids": _merge_unique(existing.get("supporting_paper_ids", []), incoming.get("supporting_paper_ids", []), limit=8),
                "touchpoints": _merge_unique(existing.get("touchpoints", []), incoming.get("touchpoints", []), limit=8),
                "open_risks": _merge_unique(existing.get("open_risks", []), incoming.get("open_risks", []), limit=8),
                "status": str(incoming.get("status", "")) or str(existing.get("status", "")),
            }
            return
    entries.append(
        {
            "run_id": run_id,
            "repo_id": repo_id,
            "timestamp": str(incoming.get("timestamp", "")),
            "idea_id": idea_id,
            "idea_type": str(incoming.get("idea_type", "")),
            "title": str(incoming.get("title", "")),
            "mechanism": str(incoming.get("mechanism", "")),
            "supporting_paper_ids": _merge_unique([], incoming.get("supporting_paper_ids", []), limit=8),
            "touchpoints": _merge_unique([], incoming.get("touchpoints", []), limit=8),
            "open_risks": _merge_unique([], incoming.get("open_risks", []), limit=8),
            "status": str(incoming.get("status", "")),
        }
    )


def _upsert_experiment_entry(entries: list[dict[str, Any]], incoming: dict[str, Any]) -> None:
    run_id = str(incoming.get("run_id", "")).strip()
    repo_id = str(incoming.get("repo_id", "")).strip()
    hypothesis_id = str(incoming.get("hypothesis_id", "")).strip()
    if not run_id or not repo_id:
        return
    for index, existing in enumerate(entries):
        existing_hypothesis = str(existing.get("hypothesis_id", "")).strip()
        if existing.get("run_id") == run_id and existing.get("repo_id") == repo_id and existing_hypothesis == hypothesis_id:
            parsed_metrics = dict(existing.get("parsed_metrics", {})) if isinstance(existing.get("parsed_metrics", {}), dict) else {}
            if isinstance(incoming.get("parsed_metrics", {}), dict):
                parsed_metrics.update(incoming.get("parsed_metrics", {}))
            entries[index] = {
                "run_id": run_id,
                "repo_id": repo_id,
                "timestamp": str(incoming.get("timestamp", "")) or str(existing.get("timestamp", "")),
                "hypothesis_id": hypothesis_id,
                "objective": str(incoming.get("objective", "")) or str(existing.get("objective", "")),
                "status": str(incoming.get("status", "")) or str(existing.get("status", "")),
                "summary": str(incoming.get("summary", "")) or str(existing.get("summary", "")),
                "parsed_metrics": parsed_metrics,
                "next_action": str(incoming.get("next_action", "")) or str(existing.get("next_action", "")),
                "metric_sources": _merge_unique(existing.get("metric_sources", []), incoming.get("metric_sources", []), limit=8),
            }
            return
    entries.append(
        {
            "run_id": run_id,
            "repo_id": repo_id,
            "timestamp": str(incoming.get("timestamp", "")),
            "hypothesis_id": hypothesis_id,
            "objective": str(incoming.get("objective", "")),
            "status": str(incoming.get("status", "")),
            "summary": str(incoming.get("summary", "")),
            "parsed_metrics": dict(incoming.get("parsed_metrics", {})) if isinstance(incoming.get("parsed_metrics", {}), dict) else {},
            "next_action": str(incoming.get("next_action", "")),
            "metric_sources": _merge_unique([], incoming.get("metric_sources", []), limit=8),
        }
    )


def _upsert_reflection_entry(entries: list[dict[str, Any]], incoming: dict[str, Any]) -> None:
    run_id = str(incoming.get("run_id", "")).strip()
    repo_id = str(incoming.get("repo_id", "")).strip()
    if not run_id or not repo_id:
        return
    for index, existing in enumerate(entries):
        if existing.get("run_id") == run_id and existing.get("repo_id") == repo_id:
            entries[index] = {
                "run_id": run_id,
                "repo_id": repo_id,
                "timestamp": str(incoming.get("timestamp", "")) or str(existing.get("timestamp", "")),
                "selected_direction": str(incoming.get("selected_direction", "")) or str(existing.get("selected_direction", "")),
                "selected_thoughts": _merge_selected_thoughts(existing.get("selected_thoughts", []), incoming.get("selected_thoughts", [])),
                "critic_revised_claim": str(incoming.get("critic_revised_claim", "")) or str(existing.get("critic_revised_claim", "")),
                "critic_revised_minimal_experiment": str(incoming.get("critic_revised_minimal_experiment", "")) or str(existing.get("critic_revised_minimal_experiment", "")),
                "readiness_summary": str(incoming.get("readiness_summary", "")) or str(existing.get("readiness_summary", "")),
                "blocking_issues": _merge_unique(existing.get("blocking_issues", []), incoming.get("blocking_issues", []), limit=8),
            }
            return
    entries.append(
        {
            "run_id": run_id,
            "repo_id": repo_id,
            "timestamp": str(incoming.get("timestamp", "")),
            "selected_direction": str(incoming.get("selected_direction", "")),
            "selected_thoughts": _merge_selected_thoughts([], incoming.get("selected_thoughts", [])),
            "critic_revised_claim": str(incoming.get("critic_revised_claim", "")),
            "critic_revised_minimal_experiment": str(incoming.get("critic_revised_minimal_experiment", "")),
            "readiness_summary": str(incoming.get("readiness_summary", "")),
            "blocking_issues": _merge_unique([], incoming.get("blocking_issues", []), limit=8),
        }
    )


def _upsert_heuristic_entry(entries: list[dict[str, Any]], incoming: dict[str, Any]) -> None:
    run_id = str(incoming.get("run_id", "")).strip()
    repo_id = str(incoming.get("repo_id", "")).strip()
    pattern = str(incoming.get("pattern", "")).strip()
    if not run_id or not repo_id:
        return
    for index, existing in enumerate(entries):
        if existing.get("run_id") == run_id and existing.get("repo_id") == repo_id and str(existing.get("pattern", "")).strip() == pattern:
            entries[index] = {
                "run_id": run_id,
                "repo_id": repo_id,
                "timestamp": str(incoming.get("timestamp", "")) or str(existing.get("timestamp", "")),
                "pattern": pattern,
                "recommended_action": str(incoming.get("recommended_action", "")) or str(existing.get("recommended_action", "")),
                "major_weaknesses": _merge_unique(existing.get("major_weaknesses", []), incoming.get("major_weaknesses", []), limit=8),
                "must_fix_before_experiment": _merge_unique(existing.get("must_fix_before_experiment", []), incoming.get("must_fix_before_experiment", []), limit=8),
                "confidence": incoming.get("confidence", existing.get("confidence", 0.0)),
            }
            return
    entries.append(
        {
            "run_id": run_id,
            "repo_id": repo_id,
            "timestamp": str(incoming.get("timestamp", "")),
            "pattern": pattern,
            "recommended_action": str(incoming.get("recommended_action", "")),
            "major_weaknesses": _merge_unique([], incoming.get("major_weaknesses", []), limit=8),
            "must_fix_before_experiment": _merge_unique([], incoming.get("must_fix_before_experiment", []), limit=8),
            "confidence": incoming.get("confidence", 0.0),
        }
    )


def _merge_selected_thoughts(existing: list[Any], incoming: list[Any]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for item in list(existing) + list(incoming):
        if not isinstance(item, dict):
            continue
        agent_name = str(item.get("agent_name", "")).strip()
        if not agent_name:
            continue
        previous = merged.get(agent_name, {})
        merged[agent_name] = {
            "agent_name": agent_name,
            "selected_thought": str(item.get("selected_thought", "")) or str(previous.get("selected_thought", "")),
            "reflection": str(item.get("reflection", "")) or str(previous.get("reflection", "")),
        }
    return list(merged.values())[:4]


def _find_first(entries: list[dict[str, Any]], predicate: Any) -> dict[str, Any] | None:
    for entry in reversed(entries):
        if predicate(entry):
            return entry
    return None


def _merge_unique(existing: list[Any], incoming: list[Any], *, limit: int) -> list[str]:
    merged_reversed: list[str] = []
    seen: set[str] = set()
    for item in reversed(list(existing) + list(incoming)):
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        merged_reversed.append(text)
        if len(merged_reversed) >= limit:
            break
    return list(reversed(merged_reversed))


def _truncate_store(store: dict[str, Any]) -> None:
    store["mechanism_memory"] = store["mechanism_memory"][-80:]
    store["experiment_memory"] = store["experiment_memory"][-80:]
    store["reflection_memory"] = store["reflection_memory"][-80:]
    store["heuristic_memory"] = store["heuristic_memory"][-80:]
    store["run_history"] = store["run_history"][-120:]


def _maybe_float(value: Any) -> float | None:
    try:
        if value in {None, ""}:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _rolling_average(current: Any, new_value: float, count: int) -> float:
    if count <= 1 or current in {None, ""}:
        return new_value
    current_value = _maybe_float(current)
    if current_value is None:
        return new_value
    previous_count = max(1, count - 1)
    return ((current_value * previous_count) + new_value) / count
