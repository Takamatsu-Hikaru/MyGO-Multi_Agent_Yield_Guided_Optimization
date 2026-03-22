from __future__ import annotations

from dataclasses import dataclass, field

from research_scout.models import PaperRecord, RawPaper
from research_scout.paper_policy import is_synthesis_eligible

ERROR_ABORT = "abort"
WARNING_REVIEW = "request_review"
WARNING_CONTINUE = "continue"
REVIEW_CONFIDENCE_THRESHOLD = 0.7


@dataclass
class ValidatorIssue:
    severity: str
    code: str
    message: str
    paper_id: str = ""


@dataclass
class ValidatorResult:
    valid: bool
    confidence: float
    issues: list[ValidatorIssue] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)


@dataclass
class ValidatorGateDecision:
    action: str
    status: str
    reason: str
    confidence: float
    error_count: int
    warning_count: int
    requires_human_review: bool = False


def validate_literature_state(
    core_papers: list[RawPaper],
    inspiration_papers: list[RawPaper],
    records: list[PaperRecord],
    *,
    diagnostics: dict[str, object] | None = None,
    expected_domain_core_count: int | None = None,
    expected_inspiration_count: int | None = None,
) -> ValidatorResult:
    issues: list[ValidatorIssue] = []
    diagnostics = diagnostics or {}

    if expected_domain_core_count is not None and expected_domain_core_count != len(core_papers):
        issues.append(ValidatorIssue("error", "bucket_count_mismatch", "domain_core_count does not match actual core paper count."))
    if expected_inspiration_count is not None and expected_inspiration_count != len(inspiration_papers):
        issues.append(ValidatorIssue("error", "bucket_count_mismatch", "inspiration_count does not match actual inspiration paper count."))

    for paper in core_papers:
        if paper.domain_relevance_label != "domain_core":
            issues.append(ValidatorIssue("error", "domain_violation", f"Non-target-domain paper entered domain_core: {paper.title}", paper.paper_id))
        if paper.evidence_tier == "L0_TITLE_ONLY":
            issues.append(ValidatorIssue("error", "l0_core_violation", "Title-only paper cannot remain in domain_core.", paper.paper_id))
        if paper.paper_state in {"excluded", "insufficient_evidence", "failed_enrichment"}:
            issues.append(ValidatorIssue("error", "invalid_core_state", f"Core paper has invalid lifecycle state {paper.paper_state}.", paper.paper_id))

    for record in records:
        if not is_synthesis_eligible(record):
            issues.append(ValidatorIssue("error", "synthesis_violation", "Ineligible record entered synthesis set.", record.paper_id))

    missing_field_ratios = [1.0 - paper.field_completeness_score for paper in [*core_papers, *inspiration_papers]]
    avg_missing_ratio = sum(missing_field_ratios) / len(missing_field_ratios) if missing_field_ratios else 0.0
    if avg_missing_ratio > 0.55:
        issues.append(ValidatorIssue("warning", "field_completeness_low", "Average paper field completeness is below the configured threshold."))

    source_errors = diagnostics.get("source_errors", {}) if isinstance(diagnostics, dict) else {}
    confidence = 0.9
    if source_errors:
        confidence -= min(0.25, 0.08 * len(source_errors))
        issues.append(ValidatorIssue("warning", "source_health_degraded", "One or more retrieval sources failed; final confidence was downgraded."))
    if any(issue.severity == "error" for issue in issues):
        confidence -= 0.25

    valid = not any(issue.severity == "error" for issue in issues)
    return ValidatorResult(
        valid=valid,
        confidence=max(0.0, round(confidence, 3)),
        issues=issues,
        stats={
            "core_count": len(core_papers),
            "inspiration_count": len(inspiration_papers),
            "record_count": len(records),
            "avg_missing_field_ratio": round(avg_missing_ratio, 3),
            "source_error_count": len(source_errors),
        },
    )


def decide_validator_gate(result: ValidatorResult) -> ValidatorGateDecision:
    error_count = sum(1 for issue in result.issues if issue.severity == "error")
    warning_count = sum(1 for issue in result.issues if issue.severity == "warning")

    if error_count:
        return ValidatorGateDecision(
            action=ERROR_ABORT,
            status="aborted_pre_output_validator",
            reason="Validator found one or more hard errors; fail-closed abort is required.",
            confidence=result.confidence,
            error_count=error_count,
            warning_count=warning_count,
            requires_human_review=False,
        )

    if warning_count and result.confidence < REVIEW_CONFIDENCE_THRESHOLD:
        return ValidatorGateDecision(
            action=WARNING_REVIEW,
            status="waiting_validator_checkpoint",
            reason="Validator warnings degraded confidence below the review threshold; human review is required before continuing.",
            confidence=result.confidence,
            error_count=error_count,
            warning_count=warning_count,
            requires_human_review=True,
        )

    return ValidatorGateDecision(
        action=WARNING_CONTINUE,
        status="ok",
        reason="Validator found no hard errors; pipeline may continue.",
        confidence=result.confidence,
        error_count=error_count,
        warning_count=warning_count,
        requires_human_review=False,
    )
