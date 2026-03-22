from __future__ import annotations

import re
from pathlib import Path

from research_scout.models import CodeLocation, CandidateIdea, IdeaRepoFit, RepoContext, RepoContextRequest
from research_scout.utils import safe_text

TEXT_EXTENSIONS = {
    ".py", ".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".sh", ".bat"
}
SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules", "runs", "lab", ".idea", ".pytest_cache"}
ENTRY_HINTS = ("infer", "sample", "generate", "pipeline", "scheduler", "flux", "dit", "video")
CACHE_HINTS = ("cache", "reuse", "timestep", "denois", "attention", "forward", "token", "feature")
METRIC_HINTS = ("fid", "vbench", "imagereward", "clipscore", "psnr", "ssim")
CALL_HINTS = ("run", "forward", "infer", "sample", "evaluate", "generate")


def build_repo_context(request: RepoContextRequest | None, ideas: list[CandidateIdea]) -> RepoContext:
    if request is None or not request.repo_root.strip():
        return RepoContext(
            repo_root="",
            status="skipped",
            repo_summary="No repo_root provided. Skip code-context scan for this run.",
            notes=["Provide --repo-root or repo_context_request.json to enable code-aware idea filtering."],
        )

    root = Path(request.repo_root)
    if not root.exists():
        return RepoContext(
            repo_root=str(root),
            status="missing",
            repo_summary="Configured repo_root does not exist.",
            notes=["Check the repo path and resume again after fixing it."],
        )

    files = _collect_candidate_files(root)
    entrypoints = _find_entrypoints(root, files, request.known_entrypoints)
    patch_sites = _find_patch_sites(root, files)
    cache_related = _find_cache_related(root, files)
    metrics = _find_metrics(files)
    baseline_commands = _infer_baseline_commands(root, entrypoints)
    code_reading_summary = _build_code_reading_summary(entrypoints, patch_sites, cache_related)
    call_chain_summaries = _build_call_chain_summaries(entrypoints, patch_sites)
    baseline_path_summary = _build_baseline_path_summary(entrypoints, baseline_commands)

    focus_ids = set(request.focus_idea_ids or [idea.idea_id for idea in ideas])
    focus_ideas = [idea for idea in ideas if idea.idea_id in focus_ids] or ideas
    idea_repo_fit = [_score_idea_fit(idea, patch_sites, entrypoints, metrics) for idea in focus_ideas]
    idea_repo_fit.sort(key=lambda item: item.fit_score, reverse=True)

    recommended = idea_repo_fit[0] if idea_repo_fit else None
    repo_summary = (
        f"Scanned {len(files)} candidate files under {root.name}; found {len(entrypoints)} likely entrypoints, "
        f"{len(patch_sites)} candidate patch sites, and {len(metrics)} metric signals."
    )
    return RepoContext(
        repo_root=str(root),
        status="ready",
        repo_summary=repo_summary,
        entrypoints=entrypoints[:12],
        candidate_patch_sites=patch_sites[:16],
        existing_cache_related_code=cache_related[:16],
        available_metrics=metrics,
        baseline_commands=baseline_commands,
        code_reading_summary=code_reading_summary[:8],
        call_chain_summaries=call_chain_summaries[:6],
        baseline_path_summary=baseline_path_summary[:4],
        idea_repo_fit=idea_repo_fit,
        recommended_idea_id=recommended.idea_id if recommended else "",
        recommended_minimal_experiment=recommended.fast_signal_path if recommended else "",
        overall_risk=_overall_risk(recommended),
        notes=[
            "Repo scout now includes code snippets, symbol hints, and lightweight call-chain summaries.",
            "Use these code evidence packets to ground idea generation before planning.",
        ],
    )


def _collect_candidate_files(root: Path) -> list[Path]:
    results: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        results.append(path)
        if len(results) >= 500:
            break
    return results


def _find_entrypoints(root: Path, files: list[Path], known_entrypoints: list[str]) -> list[CodeLocation]:
    items: list[CodeLocation] = []
    known = {item.lower() for item in known_entrypoints}
    for path in files:
        lowered = path.name.lower()
        rel = str(path.relative_to(root)).replace("\\", "/")
        if lowered == "readme.md" and len(items) < 2:
            items.append(
                CodeLocation(
                    path=rel,
                    kind="project_overview",
                    evidence="Top-level documentation may describe runnable pipelines.",
                    context_snippet=_excerpt(path, MATCH_ANY),
                    relevance_score=0.42,
                )
            )
            continue
        if any(hint in lowered for hint in ENTRY_HINTS) or rel.lower() in known:
            symbol, line_hint = _first_symbol(path)
            items.append(
                CodeLocation(
                    path=rel,
                    kind="entrypoint",
                    symbol=symbol,
                    evidence=_first_matching_line(path, ENTRY_HINTS),
                    line_hint=line_hint,
                    context_snippet=_excerpt(path, ENTRY_HINTS),
                    relevance_score=0.78,
                )
            )
    return _dedupe_locations(items)


def _find_patch_sites(root: Path, files: list[Path]) -> list[CodeLocation]:
    items: list[CodeLocation] = []
    for path in files:
        evidence = _first_matching_line(path, CACHE_HINTS)
        if not evidence:
            continue
        rel = str(path.relative_to(root)).replace("\\", "/")
        symbol, line_hint = _first_symbol(path)
        items.append(
            CodeLocation(
                path=rel,
                kind="candidate_patch_site",
                symbol=symbol,
                evidence=evidence,
                line_hint=line_hint,
                context_snippet=_excerpt(path, CACHE_HINTS),
                relevance_score=_path_relevance(rel),
            )
        )
    items.sort(key=lambda item: item.relevance_score, reverse=True)
    return _dedupe_locations(items)


def _find_cache_related(root: Path, files: list[Path]) -> list[CodeLocation]:
    items: list[CodeLocation] = []
    for path in files:
        rel = str(path.relative_to(root)).replace("\\", "/")
        lowered = rel.lower()
        if any(hint in lowered for hint in CACHE_HINTS):
            symbol, line_hint = _first_symbol(path)
            items.append(
                CodeLocation(
                    path=rel,
                    kind="cache_related",
                    symbol=symbol,
                    evidence="path/name suggests cache, timestep, attention, or inference logic",
                    line_hint=line_hint,
                    context_snippet=_excerpt(path, CACHE_HINTS),
                    relevance_score=_path_relevance(rel),
                )
            )
    items.sort(key=lambda item: item.relevance_score, reverse=True)
    return _dedupe_locations(items)


def _find_metrics(files: list[Path]) -> list[str]:
    hits: list[str] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        for metric in METRIC_HINTS:
            if metric in text:
                hits.append(metric)
    ordered: list[str] = []
    for item in hits:
        if item not in ordered:
            ordered.append(item)
    return ordered[:8]


def _infer_baseline_commands(root: Path, entrypoints: list[CodeLocation]) -> list[str]:
    commands: list[str] = []
    for item in entrypoints[:4]:
        if item.path.endswith(".py"):
            commands.append(f"python {item.path}")
    if not commands:
        readme = root / "README.md"
        if readme.exists():
            commands.append("Read README.md for baseline invocation details")
    return commands[:4]


def _build_code_reading_summary(entrypoints: list[CodeLocation], patch_sites: list[CodeLocation], cache_related: list[CodeLocation]) -> list[str]:
    summary: list[str] = []
    for item in entrypoints[:3]:
        summary.append(f"Entrypoint {item.path} {item.line_hint or ''} {item.symbol or ''}: {item.evidence or item.context_snippet}".strip())
    for item in patch_sites[:3]:
        summary.append(f"Patch site {item.path} {item.line_hint or ''} {item.symbol or ''}: {item.context_snippet or item.evidence}".strip())
    for item in cache_related[:2]:
        summary.append(f"Cache-related module {item.path}: {item.context_snippet or item.evidence}".strip())
    return summary


def _build_call_chain_summaries(entrypoints: list[CodeLocation], patch_sites: list[CodeLocation]) -> list[str]:
    chains: list[str] = []
    for entry in entrypoints[:3]:
        for patch in patch_sites[:3]:
            if entry.path == patch.path:
                chains.append(
                    f"Call-chain hint: start from {entry.path} {entry.line_hint or ''}, then trace {entry.symbol or 'entry logic'} toward {patch.path} {patch.line_hint or ''} where {patch.evidence.lower() if patch.evidence else 'cache-related logic appears'}."
                )
            elif _shared_dir_prefix(entry.path, patch.path):
                chains.append(
                    f"Call-chain hint: start from {entry.path} and follow imports/calls into sibling module {patch.path}; likely handoff occurs around {patch.symbol or patch.line_hint or 'cache-related functions'}."
                )
    ordered: list[str] = []
    for item in chains:
        if item not in ordered:
            ordered.append(item)
    return ordered[:6]


def _build_baseline_path_summary(entrypoints: list[CodeLocation], baseline_commands: list[str]) -> list[str]:
    summary: list[str] = []
    for command in baseline_commands[:3]:
        if entrypoints:
            summary.append(f"Baseline path: `{command}` likely enters {entrypoints[0].path} {entrypoints[0].line_hint or ''} and then reaches {entrypoints[0].symbol or 'top-level runtime logic'}.")
        else:
            summary.append(f"Baseline path: `{command}` but no clear entrypoint symbol was auto-detected.")
    return summary


def _score_idea_fit(idea: CandidateIdea, patch_sites: list[CodeLocation], entrypoints: list[CodeLocation], metrics: list[str]) -> IdeaRepoFit:
    text = " ".join([
        idea.idea_type,
        idea.title,
        idea.core_claim,
        idea.mechanism,
        idea.minimal_test,
        idea.target_setting,
    ]).lower()
    matched_paths = [item.path for item in patch_sites if _location_matches_idea(item, text)][:5]
    entry_match = any(_location_matches_idea(item, text) for item in entrypoints)
    inference_friendly = any(term in text for term in ["inference", "cache", "reuse", "timestep", "feature", "token"])
    video_or_flux = any(term in text for term in ["video", "flux", "dit", "stable diffusion"])

    score = 0.35
    if matched_paths:
        score += 0.22
    if entry_match:
        score += 0.14
    if inference_friendly:
        score += 0.14
    if video_or_flux:
        score += 0.08
    if metrics:
        score += 0.05
    score = max(0.0, min(1.0, score))

    if matched_paths and inference_friendly:
        leverage = "high"
    elif matched_paths or entry_match:
        leverage = "medium"
    else:
        leverage = "low"

    blocking: list[str] = []
    if not matched_paths:
        blocking.append("No obvious cache/timestep patch site matched this idea.")
    if not entrypoints:
        blocking.append("No clear inference entrypoint found automatically.")

    fast_signal = ""
    if matched_paths:
        fast_signal = f"Patch {matched_paths[0]} and compare the idea against the current inference path."
    elif entrypoints:
        fast_signal = f"Start from {entrypoints[0].path} and trace the denoising loop before patching."

    return IdeaRepoFit(
        idea_id=idea.idea_id,
        title=idea.title,
        fit_score=round(score, 2),
        implementation_leverage=leverage,
        fast_signal_path=fast_signal,
        blocking_issues=blocking,
        candidate_paths=matched_paths,
    )


def _location_matches_idea(item: CodeLocation, idea_text: str) -> bool:
    hay = f"{item.path} {item.symbol} {item.evidence} {item.context_snippet}".lower()
    keywords = [token for token in re.split(r"[^a-z0-9]+", idea_text) if len(token) >= 4]
    return any(token in hay for token in keywords[:10]) or any(term in hay for term in ["cache", "timestep", "feature", "attention", "sample"])


def _first_symbol(path: Path) -> tuple[str, str]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "", ""
    for index, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("def ") or stripped.startswith("class "):
            return safe_text(stripped, limit=80), f"L{index}"
    return "", ""


def _first_matching_line(path: Path, hints: tuple[str, ...]) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ""
    for line in lines[:400]:
        lowered = line.lower()
        if any(hint in lowered for hint in hints):
            return safe_text(line.strip(), limit=120)
    return ""


def _excerpt(path: Path, hints: tuple[str, ...]) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ""
    for index, line in enumerate(lines[:500]):
        lowered = line.lower()
        if any(hint in lowered for hint in hints):
            start = max(0, index - 1)
            end = min(len(lines), index + 3)
            chunk = " ".join(item.strip() for item in lines[start:end] if item.strip())
            return safe_text(chunk, limit=220)
    return safe_text(" ".join(line.strip() for line in lines[:4] if line.strip()), limit=220)


def _path_relevance(rel: str) -> float:
    lowered = rel.lower()
    score = 0.45
    if any(term in lowered for term in ["cache", "reuse"]):
        score += 0.2
    if any(term in lowered for term in ["infer", "sample", "pipeline"]):
        score += 0.15
    if any(term in lowered for term in ["attention", "dit", "flux", "video", "scheduler"]):
        score += 0.1
    return round(min(score, 0.98), 2)


def _shared_dir_prefix(left: str, right: str) -> bool:
    left_parts = left.split("/")[:-1]
    right_parts = right.split("/")[:-1]
    if not left_parts or not right_parts:
        return False
    return left_parts[0] == right_parts[0]


def _dedupe_locations(items: list[CodeLocation]) -> list[CodeLocation]:
    seen: set[str] = set()
    result: list[CodeLocation] = []
    for item in items:
        if item.path in seen:
            continue
        seen.add(item.path)
        result.append(item)
    return result


def _overall_risk(best: IdeaRepoFit | None) -> str:
    if best is None:
        return "high"
    if best.fit_score >= 0.8:
        return "low"
    if best.fit_score >= 0.6:
        return "medium"
    return "high"


MATCH_ANY = ("def ", "class ", "import ", "from ")
