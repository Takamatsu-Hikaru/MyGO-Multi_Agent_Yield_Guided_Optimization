from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from research_scout.models import RawPaper
from research_scout.utils import safe_text, slugify


PROMPT_PREFIXES = (
    "Manual paper title (blank to cancel):",
    "Paper id (blank for auto):",
    "URL:",
    "Year:",
    "Abstract:",
    "Role [domain_core/inspiration]:",
)

ROLE_BY_BUCKET = {
    "domain_core": "domain_core",
    "inspiration": "inspiration",
    "rejected": "excluded",
}

BUILTIN_MANUAL_PAPER_PROFILES: dict[str, list[dict[str, Any]]] = {
    "diffusion_cache_taylorseer": [
        {
            "paper_id": "taylorseer",
            "title": "From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers",
            "year": 2025,
            "url": "https://arxiv.org/abs/2503.06923",
            "venue": "arXiv cs.CV (ICCV 2025 accepted)",
            "role_hint": "domain_core",
            "priority": "high",
            "domain_hint": "diffusion cache acceleration",
            "tags": ["diffusion", "cache", "forecasting", "taylorseer", "flux"],
            "abstract": (
                "TaylorSeer proposes forecasting future-step features with a Taylor expansion instead of only reusing cached "
                "features from previous steps. It targets diffusion acceleration with stronger quality retention under high acceleration ratios."
            ),
        },
        {
            "paper_id": "dicache",
            "title": "DiCache: Let Diffusion Model Determine Its Own Cache",
            "year": 2025,
            "url": "https://arxiv.org/abs/2508.17356",
            "venue": "arXiv cs.CV",
            "role_hint": "domain_core",
            "priority": "high",
            "domain_hint": "diffusion cache acceleration",
            "tags": ["diffusion", "cache", "adaptive", "runtime", "flux"],
            "abstract": (
                "DiCache introduces a training-free adaptive cache strategy that jointly decides when to cache and how to compose multi-step caches. "
                "It uses shallow-layer probes and trajectory alignment to improve speed-quality tradeoffs."
            ),
        },
        {
            "paper_id": "teacache",
            "title": "Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model",
            "year": 2024,
            "url": "https://arxiv.org/abs/2411.19108",
            "venue": "arXiv cs.CV (CVPR 2025 accepted)",
            "role_hint": "domain_core",
            "priority": "high",
            "domain_hint": "video diffusion cache acceleration",
            "tags": ["diffusion", "cache", "teacache", "video", "timestep"],
            "abstract": (
                "TeaCache uses timestep-embedding-aware input variation as a low-cost proxy to decide cache reuse opportunities in video diffusion. "
                "It is a training-free method focused on efficient inference with limited quality degradation."
            ),
        },
        {
            "paper_id": "deepcache",
            "title": "DeepCache: Accelerating Diffusion Models for Free",
            "year": 2023,
            "url": "https://arxiv.org/abs/2312.00858",
            "venue": "arXiv cs.CV",
            "role_hint": "domain_core",
            "priority": "medium",
            "domain_hint": "diffusion cache acceleration",
            "tags": ["diffusion", "cache", "deepcache", "unet", "feature reuse"],
            "abstract": (
                "DeepCache accelerates diffusion sampling by reusing high-level U-Net features across neighboring denoising steps while "
                "updating low-level features cheaply. It is training-free and serves as a practical baseline for cache-based acceleration."
            ),
        },
    ],
}


@dataclass
class ManualPaperIngestionResult:
    papers: list[dict[str, Any]]
    diagnostics: dict[str, Any]


def load_manual_papers(root: Path) -> ManualPaperIngestionResult:
    if not root.exists():
        return ManualPaperIngestionResult(
            papers=[],
            diagnostics={
                "manual_paper_root": str(root),
                "exists": False,
                "discovered_files": 0,
                "loaded_papers": 0,
                "by_bucket": {},
                "errors": [],
            },
        )

    discovered_files = [path for path in sorted(root.rglob("*.md")) if _should_ingest_manual_file(root, path)]
    papers: list[dict[str, Any]] = []
    by_bucket: dict[str, int] = {}
    errors: list[dict[str, str]] = []

    for path in discovered_files:
        bucket = _bucket_from_path(root, path)
        try:
            payload = _parse_manual_paper_file(path, bucket=bucket)
        except ValueError as exc:
            errors.append({"path": str(path), "error": str(exc)})
            continue
        papers.append(payload)
        by_bucket[bucket] = by_bucket.get(bucket, 0) + 1

    return ManualPaperIngestionResult(
        papers=papers,
        diagnostics={
            "manual_paper_root": str(root),
            "exists": True,
            "discovered_files": len(discovered_files),
            "loaded_papers": len(papers),
            "by_bucket": by_bucket,
            "errors": errors,
        },
    )


def sanitize_manual_paper_payload(payload: dict[str, Any], *, default_role: str = "domain_core") -> dict[str, Any]:
    cleaned = dict(payload)
    for field in ("title", "paper_id", "url", "abstract", "venue", "retrieval_query", "retrieval_reason"):
        cleaned[field] = _clean_prompt_text(cleaned.get(field, ""))

    role = _clean_prompt_text(cleaned.get("paper_role", default_role)).lower() or default_role
    cleaned["paper_role"] = "inspiration" if role == "inspiration" else "domain_core"

    year_value = cleaned.get("year")
    if isinstance(year_value, str):
        digits = "".join(ch for ch in year_value if ch.isdigit())
        cleaned["year"] = int(digits) if len(digits) == 4 else None
    elif isinstance(year_value, (int, float)):
        cleaned["year"] = int(year_value)
    else:
        cleaned["year"] = None

    if not cleaned.get("title"):
        cleaned["title"] = "untitled-manual-paper"
    if not cleaned.get("paper_id"):
        cleaned["paper_id"] = slugify(str(cleaned["title"]))

    cleaned["manual_source"] = str(cleaned.get("manual_source", "interactive"))
    cleaned["ingestion_path"] = str(cleaned.get("ingestion_path", ""))
    cleaned["manual_bucket"] = str(cleaned.get("manual_bucket", cleaned["paper_role"]))
    return cleaned


def manual_payload_to_raw_paper(payload: dict[str, Any], *, index: int) -> RawPaper:
    cleaned = sanitize_manual_paper_payload(payload)
    candidate_benchmarks = [str(item).strip() for item in cleaned.get("candidate_benchmarks", []) if str(item).strip()] if isinstance(cleaned.get("candidate_benchmarks", []), list) else []
    candidate_baselines = [str(item).strip() for item in cleaned.get("candidate_baselines", []) if str(item).strip()] if isinstance(cleaned.get("candidate_baselines", []), list) else []
    relevance_value = cleaned.get("relevance_score", 1.0)
    relevance = float(relevance_value) if isinstance(relevance_value, (int, float)) else 1.0
    return RawPaper(
        paper_id=str(cleaned.get("paper_id", "")).strip() or f"manual-{index}",
        title=str(cleaned.get("title", "")).strip() or f"manual-paper-{index}",
        abstract=str(cleaned.get("abstract", "")).strip(),
        year=cleaned.get("year"),
        venue=str(cleaned.get("venue", "manual")).strip() or "manual",
        url=str(cleaned.get("url", "")).strip(),
        citation_count=None,
        candidate_benchmarks=candidate_benchmarks,
        candidate_baselines=candidate_baselines,
        source=f"manual:{cleaned.get('manual_source', 'interactive')}",
        retrieval_query=str(cleaned.get("retrieval_query", "manual")),
        retrieval_reason=str(cleaned.get("retrieval_reason", "user supplied paper")),
        relevance_score=relevance,
        paper_role=str(cleaned.get("paper_role", "domain_core")),
    )


def summarize_manual_papers(papers: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for payload in papers:
        cleaned = sanitize_manual_paper_payload(payload)
        source = cleaned.get("manual_source", "interactive")
        bucket = cleaned.get("manual_bucket", cleaned.get("paper_role", "domain_core"))
        lines.append(
            f"{cleaned['paper_id']} | {cleaned['paper_role']} | {source} | {bucket} | {safe_text(cleaned['title'])}"
        )
    return lines

def bootstrap_manual_papers(root: Path, *, profile: str = "diffusion_cache_taylorseer", overwrite: bool = False) -> dict[str, Any]:
    profile_key = profile.strip().lower()
    profile_entries = BUILTIN_MANUAL_PAPER_PROFILES.get(profile_key, [])
    if not profile_entries:
        return {
            "profile": profile_key,
            "manual_paper_root": str(root),
            "status": "unknown_profile",
            "written": 0,
            "skipped": 0,
            "files": [],
        }

    written = 0
    skipped = 0
    files: list[str] = []
    root.mkdir(parents=True, exist_ok=True)
    for entry in profile_entries:
        role_hint = str(entry.get("role_hint", "domain_core")).strip().lower()
        bucket = "inspiration" if role_hint == "inspiration" else "domain_core"
        bucket_dir = root / bucket
        bucket_dir.mkdir(parents=True, exist_ok=True)
        paper_id = slugify(str(entry.get("paper_id", ""))) or slugify(str(entry.get("title", ""))) or "manual-paper"
        target = bucket_dir / f"{paper_id}.md"
        if target.exists() and not overwrite:
            skipped += 1
            files.append(str(target))
            continue
        target.write_text(_render_manual_paper_markdown(entry), encoding="utf-8")
        written += 1
        files.append(str(target))
    return {
        "profile": profile_key,
        "manual_paper_root": str(root),
        "status": "ok",
        "written": written,
        "skipped": skipped,
        "files": files,
    }


def _render_manual_paper_markdown(entry: dict[str, Any]) -> str:
    tags = entry.get("tags", [])
    tags_list = [str(item).strip() for item in tags] if isinstance(tags, list) else []
    lines = [
        "---",
        f"title: {str(entry.get('title', '')).strip()}",
        f"paper_id: {str(entry.get('paper_id', '')).strip()}",
        f"year: {str(entry.get('year', '')).strip()}",
        f"url: {str(entry.get('url', '')).strip()}",
        f"venue: {str(entry.get('venue', 'manual')).strip()}",
        f"role_hint: {str(entry.get('role_hint', 'domain_core')).strip()}",
        f"priority: {str(entry.get('priority', 'medium')).strip()}",
        f"domain_hint: {str(entry.get('domain_hint', '')).strip()}",
        "tags:",
    ]
    for tag in tags_list:
        lines.append(f"  - {tag}")
    lines.extend(
        [
            "---",
            "",
            str(entry.get("abstract", "")).strip(),
            "",
        ]
    )
    return "\n".join(lines)


def _parse_manual_paper_file(path: Path, *, bucket: str) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8").strip()
    metadata, body = _split_frontmatter(text)
    title = _clean_prompt_text(metadata.get("title", "")) or _clean_prompt_text(path.stem.replace("-", " "))
    paper_id = _clean_prompt_text(metadata.get("paper_id", "")) or slugify(title)
    role_hint = _clean_prompt_text(metadata.get("role_hint", "")) or ROLE_BY_BUCKET.get(bucket, "domain_core")
    if role_hint not in {"domain_core", "inspiration"}:
        role_hint = "domain_core"
    abstract = _clean_prompt_text(body.strip())
    if not title:
        raise ValueError("manual paper is missing a title")
    return sanitize_manual_paper_payload(
        {
            "title": title,
            "paper_id": paper_id,
            "url": metadata.get("url", ""),
            "year": metadata.get("year"),
            "abstract": abstract,
            "paper_role": role_hint,
            "venue": metadata.get("venue", "manual"),
            "retrieval_query": "manual_papers",
            "retrieval_reason": f"user supplied paper from manual_papers/{bucket}",
            "manual_source": "folder",
            "manual_bucket": bucket,
            "ingestion_path": str(path),
            "manual_priority": _clean_prompt_text(metadata.get("priority", "medium")).lower() or "medium",
            "domain_hint": _clean_prompt_text(metadata.get("domain_hint", "")),
            "tags": metadata.get("tags", []),
        },
        default_role=ROLE_BY_BUCKET.get(bucket, "domain_core"),
    )


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            metadata = _parse_frontmatter_lines(lines[1:index])
            body = "\n".join(lines[index + 1 :]).strip()
            return metadata, body
    return {}, text


def _parse_frontmatter_lines(lines: list[str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("- ") and current_list_key:
            metadata.setdefault(current_list_key, []).append(stripped[2:].strip())
            continue
        current_list_key = None
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value == "":
            metadata[key] = []
            current_list_key = key
            continue
        metadata[key] = value
    return metadata


def _bucket_from_path(root: Path, path: Path) -> str:
    relative = path.relative_to(root)
    if not relative.parts:
        return "domain_core"
    bucket = relative.parts[0].lower()
    return bucket if bucket in ROLE_BY_BUCKET else "domain_core"


def _should_ingest_manual_file(root: Path, path: Path) -> bool:
    relative = path.relative_to(root)
    if len(relative.parts) < 2:
        return False
    return relative.parts[0].lower() in ROLE_BY_BUCKET


def _clean_prompt_text(value: object) -> str:
    text = str(value or "").strip()
    for prefix in PROMPT_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    return text
