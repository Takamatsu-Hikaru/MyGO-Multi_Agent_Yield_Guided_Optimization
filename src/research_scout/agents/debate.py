from __future__ import annotations

from dataclasses import dataclass

from research_scout.models import Assessment, CandidateIdea
from research_scout.trace import TraceRecorder


DEBATE_SUFFIX = " (optimizer refined)"
KNOWN_REFINEMENT_SUFFIXES = (
    DEBATE_SUFFIX,
    " (debate refined)",
)


@dataclass
class DebateResult:
    chosen_idea_id: str
    chosen_direction: str
    rejected_idea_id: str
    rejected_direction: str
    reason: str
    evidence: list[str]
    reflection: str
    revised_idea_title: str = ""
    revised_core_claim: str = ""
    revised_minimal_test: str = ""
    merge_suggestions: list[str] | None = None


class DebateAgent:
    def __init__(self, trace: TraceRecorder) -> None:
        self.trace = trace

    def run(self, ideas: list[CandidateIdea], assessments: list[Assessment]) -> DebateResult:
        self.trace.heading("debate agent")
        scores: dict[str, float] = {}
        evidence: dict[str, list[str]] = {}
        for idea in ideas:
            idea_reviews = [item for item in assessments if item.idea_id == idea.idea_id]
            scores[idea.idea_id] = _score_reviews(idea_reviews)
            evidence[idea.idea_id] = [item for review in idea_reviews for item in review.evidence][:3]

        ranked = sorted(ideas, key=lambda idea: scores.get(idea.idea_id, 0.0), reverse=True)
        chosen = ranked[0]
        rejected = ranked[-1]
        merge_suggestions = [idea.title for idea in ranked[1:3]]

        result = DebateResult(
            chosen_idea_id=chosen.idea_id,
            chosen_direction=chosen.title,
            rejected_idea_id=rejected.idea_id,
            rejected_direction=rejected.title,
            reason="Prefer the direction with higher implementation leverage, cleaner short-run signal, and lower derivative risk.",
            evidence=evidence.get(chosen.idea_id, []),
            reflection="Debate now acts as a patch prioritizer: it narrows the next implementation target instead of simulating a paper review panel.",
            revised_idea_title=_normalize_title(chosen.title),
            revised_core_claim=f"Keep only the smallest mechanism claim behind {chosen.title}.",
            revised_minimal_test=_tighten_test(chosen),
            merge_suggestions=merge_suggestions,
        )
        self.trace.json_block("Debate result", result)
        return result


def _score_reviews(reviews: list[Assessment]) -> float:
    if not reviews:
        return 0.0
    mechanism_delta = _avg_any(reviews, ["mechanism_delta", "implementation_leverage"], fallback=0.55)
    implementation_leverage = _avg_any(reviews, ["implementation_leverage", "patch_binding"], fallback=0.55)
    short_run = _avg_any(reviews, ["short_run_decisiveness", "first_signal_speed"], fallback=0.5)
    execution = _avg_any(reviews, ["execution_feasibility", "minimal_patch_clarity"], fallback=0.5)
    derivative_risk = _avg_any(reviews, ["derivative_risk", "fake_gain_risk"], fallback=0.4)
    control = _avg_any(reviews, ["control_setup_clarity", "control_path_clarity"], fallback=0.45)
    metric = _avg_any(reviews, ["efficiency_metric_clarity", "metric_path_clarity"], fallback=0.45)
    value = (
        0.24 * mechanism_delta
        + 0.24 * implementation_leverage
        + 0.18 * short_run
        + 0.16 * execution
        + 0.1 * control
        + 0.08 * metric
        - 0.2 * derivative_risk
    )
    return max(0.0, min(1.0, value))


def _avg_any(reviews: list[Assessment], keys: list[str], *, fallback: float) -> float:
    values: list[float] = []
    for review in reviews:
        for key in keys:
            if key in review.scores:
                values.append(float(review.scores[key]))
                break
    if not values:
        return fallback
    return sum(values) / len(values)


def _normalize_title(title: str) -> str:
    title = title.strip()
    for suffix in KNOWN_REFINEMENT_SUFFIXES:
        if title.endswith(suffix):
            return title
    return f"{title}{DEBATE_SUFFIX}"


def _tighten_test(idea: CandidateIdea) -> str:
    base = idea.minimal_test.strip() or "Define one minimal patch and one short control experiment."
    if "short" in base.lower() or "最小" in base:
        return base
    return f"{base} Keep the package short enough to decide whether the patch survives."
