from __future__ import annotations

from dataclasses import replace

from research_scout.models import PaperRecord, RawPaper

ALLOWED_DOMAIN_TERMS = (
    "diffusion",
    "stable diffusion",
    "video diffusion",
    "text-to-image",
    "text-to-video",
    "image editing",
    "video generation",
    "dit",
    "flux",
)

CACHE_TERMS = (
    "cache",
    "caching",
    "cached",
    "feature reuse",
    "activation reuse",
    "reuse",
    "reusing",
    "timestep reuse",
    "token reuse",
    "kv-like reuse",
)

HARD_NEGATIVE_TERMS = {
    "diffusion_llm": (
        "diffusion language model",
        "diffusion large language model",
        "dllm",
        "llm inference",
        "kv cache in diffusion llms",
        "diffusion llm",
        "llada",
        "dream 7b",
        "text diffusion language",
    ),
    "network_caching": (
        "mec",
        "mobile edge",
        "proactive caching",
        "360",
        "vr video streaming",
        "network caching",
        "nginx",
        "cache eviction",
        "cdn",
        "proxy cache",
    ),
    "social_diffusion": (
        "social diffusion",
        "youtube popularity",
        "popularity prediction",
        "information diffusion",
        "virus propagation",
        "latent social",
    ),
}

VALID_STATES = {
    "retrieved",
    "screened",
    "accepted_core",
    "inspiration_only",
    "excluded",
    "insufficient_evidence",
    "failed_enrichment",
}


def screen_raw_paper(paper: RawPaper) -> RawPaper:
    text = _paper_text(paper)
    flags: list[str] = []
    negative_label = _hard_negative_label(text)
    has_diffusion = any(term in text for term in ALLOWED_DOMAIN_TERMS)
    has_cache = any(term in text for term in CACHE_TERMS)
    has_acceleration = any(term in text for term in ("acceleration", "accelerating", "inference", "editing", "generation", "sparse", "reuse", "routing"))

    completeness = compute_raw_field_completeness(paper)
    evidence_tier = classify_raw_evidence_tier(paper)

    if negative_label:
        flags.append(f"hard_negative:{negative_label}")
        if negative_label == "diffusion_llm":
            state = "inspiration_only"
            reason = "Outside target core domain: diffusion LLM caching belongs to inspiration only."
            label = "inspiration_only"
        else:
            state = "excluded"
            reason = f"Outside target core domain due to hard negative match: {negative_label}."
            label = "excluded"
    elif has_diffusion and has_cache and has_acceleration:
        state = "accepted_core"
        reason = "Matches diffusion inference acceleration and cache/reuse constraints."
        label = "domain_core"
    elif has_diffusion and has_cache:
        state = "accepted_core"
        reason = "Matches diffusion and cache/reuse semantics; accepted as core candidate."
        label = "domain_core"
    elif has_diffusion and has_acceleration:
        state = "inspiration_only"
        reason = "Diffusion acceleration paper without explicit cache/reuse focus; kept as inspiration only."
        label = "inspiration_only"
        flags.append("missing_cache_focus")
    else:
        state = "excluded"
        reason = "Does not match the target domain of diffusion inference caching."
        label = "excluded"

    if evidence_tier == "L0_TITLE_ONLY":
        if state == "accepted_core":
            state = "insufficient_evidence"
            reason = "Title-only evidence cannot support domain-core admission."
            flags.append("title_only_core_blocked")
        else:
            state = "insufficient_evidence"
            reason = "Title-only evidence needs manual review before downstream use."
    elif evidence_tier == "L1_ABSTRACT_ONLY" and state == "accepted_core" and completeness < 0.45:
        flags.append("thin_abstract_evidence")

    return replace(
        paper,
        evidence_tier=evidence_tier,
        paper_state=state,
        state_reason=reason,
        domain_relevance_label=label,
        constraint_flags=flags,
        field_completeness_score=round(completeness, 3),
    )


def enrich_record_with_policy(record: PaperRecord, source_paper: RawPaper) -> PaperRecord:
    completeness = compute_record_field_completeness(record, source_paper)
    tier = classify_record_evidence_tier(record, source_paper)
    return replace(
        record,
        evidence_tier=tier,
        paper_state=source_paper.paper_state,
        state_reason=source_paper.state_reason,
        domain_relevance_label=source_paper.domain_relevance_label,
        constraint_flags=list(source_paper.constraint_flags),
        field_completeness_score=round(completeness, 3),
    )


def critique_phrase(strength: str, message: str) -> str:
    if strength == "strong":
        return message
    if strength == "medium":
        if message.startswith("论文") or message.startswith("在摘要"):
            return message.replace("论文", "存在迹象表明论文", 1)
        return f"存在迹象表明{message}"
    return f"潜在风险：{message}；仍需人工复核。"


def critique_strength_for_tier(evidence_tier: str) -> str:
    if evidence_tier == "L3_STRONG_EVIDENCE":
        return "strong"
    if evidence_tier == "L2_STRUCTURED_SUMMARY":
        return "medium"
    return "weak"


def classify_raw_evidence_tier(paper: RawPaper) -> str:
    abstract = paper.abstract.strip()
    if not abstract:
        return "L0_TITLE_ONLY"
    score = compute_raw_field_completeness(paper)
    if score >= 0.85:
        return "L3_STRONG_EVIDENCE"
    if score >= 0.45:
        return "L2_STRUCTURED_SUMMARY"
    return "L1_ABSTRACT_ONLY"


def classify_record_evidence_tier(record: PaperRecord, source_paper: RawPaper) -> str:
    if source_paper.evidence_tier == "L0_TITLE_ONLY":
        return "L0_TITLE_ONLY"
    score = compute_record_field_completeness(record, source_paper)
    if score >= 0.82 and record.confidence >= 0.7:
        return "L3_STRONG_EVIDENCE"
    if score >= 0.5:
        return "L2_STRUCTURED_SUMMARY"
    return "L1_ABSTRACT_ONLY"


def compute_raw_field_completeness(paper: RawPaper) -> float:
    checks = [
        bool(paper.title.strip()),
        bool(paper.abstract.strip()),
        paper.year is not None,
        bool(paper.venue.strip()),
        bool(paper.url.strip()),
        bool(paper.candidate_benchmarks),
        bool(paper.candidate_baselines),
    ]
    return sum(1.0 for item in checks if item) / len(checks)


def compute_record_field_completeness(record: PaperRecord, source_paper: RawPaper) -> float:
    checks = [
        bool(record.task.strip()),
        bool(record.claimed_gain.strip()),
        bool(record.method_design.strip()),
        bool(record.benchmark_dataset),
        bool(record.metric),
        bool(record.baseline),
        bool(record.limitation),
        bool(record.missing_evaluation),
        bool(record.evidence_spans),
        source_paper.abstract.strip() != "",
    ]
    return sum(1.0 for item in checks if item) / len(checks)


def is_synthesis_eligible(record: PaperRecord) -> bool:
    return record.evidence_tier != "L0_TITLE_ONLY" and record.paper_state not in {"excluded", "failed_enrichment"}


def _paper_text(paper: RawPaper) -> str:
    return f"{paper.title} {paper.abstract}".lower()


def _hard_negative_label(text: str) -> str:
    for label, terms in HARD_NEGATIVE_TERMS.items():
        if any(term in text for term in terms):
            return label
    return ""
