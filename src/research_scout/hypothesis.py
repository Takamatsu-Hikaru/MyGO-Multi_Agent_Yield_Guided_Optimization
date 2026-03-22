from __future__ import annotations

from research_scout.agents.debate import DebateResult
from research_scout.models import Assessment, CandidateHypothesis, CandidateIdea
from research_scout.trace import TraceRecorder
from research_scout.utils import slugify


def build_hypotheses(
    question: str,
    ideas: list[CandidateIdea],
    assessments: list[Assessment],
    debate: DebateResult,
    trace: TraceRecorder,
    *,
    max_hypotheses: int = 3,
) -> list[CandidateHypothesis]:
    trace.heading("hypothesis builder")
    results: list[CandidateHypothesis] = []
    ranked = sorted(ideas, key=lambda idea: _score(idea.idea_id, assessments), reverse=True)
    for index, idea in enumerate(ranked[:max_hypotheses], start=1):
        idea_reviews = [item for item in assessments if item.idea_id == idea.idea_id]
        hypothesis = CandidateHypothesis(
            hypothesis_id=f"hyp-{index}-{slugify(idea.idea_type)}",
            source_idea_id=idea.idea_id,
            observed_pattern=idea.title,
            core_claim=idea.core_claim,
            why_it_matters=idea.expected_value or "This idea looks like a patch-sized mechanism claim worth testing.",
            supporting_evidence=[item for review in idea_reviews for item in review.evidence][:4],
            novelty_risk=_mechanism_risk(idea_reviews),
            exploit_risk=_execution_risk(idea_reviews),
            scientific_taste_score=round(_score(idea.idea_id, assessments), 3),
            feasibility=_feasibility_text(idea_reviews, idea),
            minimal_experiment=idea.minimal_test,
            reusable_design_idea=[item for review in idea_reviews for item in review.reusable_design_idea][:4] or [idea.mechanism],
        )
        results.append(hypothesis)
        trace.json_block(f"Hypothesis {index}", hypothesis)
    trace.text("Question reference", question)
    trace.text("Debate guidance", debate.reason)
    return results


def _score(idea_id: str, assessments: list[Assessment]) -> float:
    reviews = [item for item in assessments if item.idea_id == idea_id]
    if not reviews:
        return 0.4
    mechanism_delta = _avg_any(reviews, ["mechanism_delta", "implementation_leverage"], fallback=0.55)
    implementation_leverage = _avg_any(reviews, ["implementation_leverage", "patch_binding"], fallback=0.55)
    short_run = _avg_any(reviews, ["short_run_decisiveness", "first_signal_speed"], fallback=0.5)
    execution = _avg_any(reviews, ["execution_feasibility", "minimal_patch_clarity"], fallback=0.5)
    derivative_risk = _avg_any(reviews, ["derivative_risk", "fake_gain_risk"], fallback=0.4)
    control = _avg_any(reviews, ["control_setup_clarity", "control_path_clarity"], fallback=0.45)
    value = 0.18 + 0.24 * mechanism_delta + 0.22 * implementation_leverage + 0.16 * short_run + 0.12 * execution + 0.08 * control - 0.18 * derivative_risk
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


def _mechanism_risk(reviews: list[Assessment]) -> str:
    derivative_risk = _avg_any(reviews, ["derivative_risk", "fake_gain_risk"], fallback=0.4)
    if derivative_risk >= 0.72:
        return "high: still looks too close to a local repackage"
    if derivative_risk >= 0.5:
        return "medium: mechanism delta exists but claim should stay narrow"
    return "low: mechanism claim looks sufficiently distinct for implementation work"


def _execution_risk(reviews: list[Assessment]) -> str:
    short_run = _avg_any(reviews, ["short_run_decisiveness", "first_signal_speed"], fallback=0.5)
    execution = _avg_any(reviews, ["execution_feasibility", "minimal_patch_clarity"], fallback=0.5)
    if short_run < 0.45 or execution < 0.45:
        return "high"
    if short_run < 0.6 or execution < 0.6:
        return "medium"
    return "low"


def _feasibility_text(reviews: list[Assessment], idea: CandidateIdea) -> str:
    execution = _avg_any(reviews, ["execution_feasibility", "minimal_patch_clarity"], fallback=0.5)
    short_run = _avg_any(reviews, ["short_run_decisiveness", "first_signal_speed"], fallback=0.5)
    if execution >= 0.62 and short_run >= 0.58 and idea.minimal_test.strip():
        return "high: patch shape and short-run path are already concrete"
    if execution >= 0.5:
        return "medium: direction is patchable but needs tighter control or metric setup"
    return "low: still too loose for efficient implementation"
