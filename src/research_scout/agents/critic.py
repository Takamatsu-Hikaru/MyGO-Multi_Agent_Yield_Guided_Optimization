from __future__ import annotations

from research_scout.models import Assessment, CandidateIdea, Critique
from research_scout.trace import TraceRecorder


class CriticAgent:
    def __init__(self, trace: TraceRecorder) -> None:
        self.trace = trace

    def run(self, idea: CandidateIdea, reviews: list[Assessment]) -> Critique:
        self.trace.heading("critic agent")

        mechanism_delta = _avg_any(reviews, ["mechanism_delta", "implementation_leverage"], fallback=0.58)
        implementation_leverage = _avg_any(reviews, ["implementation_leverage", "patch_binding"], fallback=0.58)
        derivative_risk = _avg_any(reviews, ["derivative_risk", "fake_gain_risk"], fallback=0.4)
        control_clarity = _avg_any(reviews, ["control_setup_clarity", "control_path_clarity"], fallback=0.45)
        metric_clarity = _avg_any(reviews, ["efficiency_metric_clarity", "metric_path_clarity"], fallback=0.45)
        short_run_decisiveness = _avg_any(reviews, ["short_run_decisiveness", "first_signal_speed"], fallback=0.5)
        execution_feasibility = _avg_any(reviews, ["execution_feasibility", "minimal_patch_clarity"], fallback=0.5)
        evidence_count = sum(len(review.evidence) for review in reviews)
        evidence_lines = [item.strip() for review in reviews for item in review.evidence if item.strip()]

        evidence_score = min(1.0, evidence_count / 4)
        contribution_score = min(1.0, (mechanism_delta + implementation_leverage + (1.0 - derivative_risk)) / 3)
        execution_score = min(1.0, (control_clarity + metric_clarity + short_run_decisiveness + execution_feasibility) / 4)
        verdict_confidence = round(min(1.0, (contribution_score + execution_score + evidence_score) / 3), 2)

        can_enter_planning = (
            implementation_leverage >= 0.58
            and short_run_decisiveness >= 0.56
            and execution_feasibility >= 0.56
            and derivative_risk < 0.68
            and control_clarity >= 0.45
            and metric_clarity >= 0.45
        )

        major_weaknesses = _major_weaknesses(
            implementation_leverage,
            derivative_risk,
            control_clarity,
            metric_clarity,
            short_run_decisiveness,
            execution_feasibility,
            evidence_count,
        )
        must_fix = _must_fix_before_experiment(
            idea,
            implementation_leverage,
            derivative_risk,
            control_clarity,
            metric_clarity,
            short_run_decisiveness,
            execution_feasibility,
            evidence_count,
        )
        revision_plan = _revision_plan(
            implementation_leverage,
            derivative_risk,
            control_clarity,
            metric_clarity,
            short_run_decisiveness,
            execution_feasibility,
        )

        revised_core_claim = (
            f"在更清晰的最小控制组下，验证 {idea.title} 是否作为一个 repo-bound patch 仍提供独立增益。"
            if derivative_risk >= 0.5
            else f"把 {idea.title} 收紧为一个可由短实验裁决的机制增量主张。"
        )
        revised_minimal_experiment = (
            idea.minimal_test.strip()
            or "Define one minimal patch, one control run, one primary metric, and one short evaluation pass."
        )

        critique = Critique(
            overall_recommendation="approve_for_planning" if can_enter_planning else "needs_revision",
            novelty_assessment=(
                "Strong enough for implementation work."
                if mechanism_delta >= 0.68
                else ("Moderate: keep the claim narrow." if mechanism_delta >= 0.52 else "Weak: patch rationale still too soft.")
            ),
            derivative_risk=(
                "High: this still looks too close to a local repackage."
                if derivative_risk >= 0.7
                else ("Medium: the mechanism delta exists but needs a tighter boundary." if derivative_risk >= 0.5 else "Low.")
            ),
            evidence_sufficiency=(
                "Good: enough evidence exists to justify a short experiment."
                if evidence_count >= 4
                else "Medium: enough to continue, but more code-grounded evidence would help."
            ),
            evidence_grounding=(
                f"Collected {evidence_count} evidence lines. Representative evidence: {'; '.join(evidence_lines[:2])}"
                if evidence_lines
                else "No explicit evidence lines were attached."
            ),
            novelty_risk="medium" if derivative_risk >= 0.5 else "low",
            specificity="The idea is patch-shaped, but should still be compressed to one mechanism claim and one short control setup.",
            research_value=(
                "High: the direction is implementable and can generate a fast signal."
                if can_enter_planning
                else "Medium: worth continuing, but the execution package is still loose."
            ),
            benchmark_exploit_risk="medium" if derivative_risk >= 0.5 else "low",
            execution_feasibility=(
                "Good: enough structure exists for planning."
                if execution_feasibility >= 0.58
                else "Insufficient: the patch and experiment package still need tightening."
            ),
            recommendation=(
                "Enter experiment planning."
                if can_enter_planning
                else "Tighten patch scope, control setup, and metric path before planning."
            ),
            novelty_score=round(mechanism_delta, 2),
            derivative_score=round(derivative_risk, 2),
            evidence_score=round(evidence_score, 2),
            exploit_score=round(1.0 - control_clarity, 2),
            execution_score=round(execution_score, 2),
            verdict_confidence=verdict_confidence,
            major_weaknesses=major_weaknesses,
            must_fix_before_experiment=must_fix,
            revision_plan=revision_plan,
            revised_core_claim=revised_core_claim,
            revised_minimal_experiment=revised_minimal_experiment,
            can_enter_planning=can_enter_planning,
            reflection="Critic is now acting as an optimizer gate: it compresses an idea into a runnable patch package instead of acting like a paper reviewer.",
        )
        self.trace.json_block("Critique", critique)
        return critique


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


def _major_weaknesses(
    implementation_leverage: float,
    derivative_risk: float,
    control_clarity: float,
    metric_clarity: float,
    short_run_decisiveness: float,
    execution_feasibility: float,
    evidence_count: int,
) -> list[str]:
    weaknesses: list[str] = []
    if implementation_leverage < 0.58:
        weaknesses.append("Implementation leverage is still too weak.")
    if derivative_risk >= 0.6:
        weaknesses.append("Derivative risk is still visible.")
    if control_clarity < 0.45:
        weaknesses.append("Control setup is still too vague.")
    if metric_clarity < 0.45:
        weaknesses.append("Metric path is still too vague.")
    if short_run_decisiveness < 0.55:
        weaknesses.append("The short-run experiment is not decisive enough.")
    if execution_feasibility < 0.56:
        weaknesses.append("Patch package is not concrete enough.")
    if evidence_count < 2:
        weaknesses.append("Evidence is too thin.")
    return weaknesses or ["No major blocking weakness detected."]


def _must_fix_before_experiment(
    idea: CandidateIdea,
    implementation_leverage: float,
    derivative_risk: float,
    control_clarity: float,
    metric_clarity: float,
    short_run_decisiveness: float,
    execution_feasibility: float,
    evidence_count: int,
) -> list[str]:
    items: list[str] = []
    if not idea.minimal_test.strip():
        items.append("Define one minimal experiment.")
    if implementation_leverage < 0.58:
        items.append("Make patch sites more explicit.")
    if control_clarity < 0.45:
        items.append("Define one concrete control run.")
    if metric_clarity < 0.45:
        items.append("Define one primary metric and one secondary metric.")
    if short_run_decisiveness < 0.55:
        items.append("Shrink the experiment until one short run can decide whether the patch is promising.")
    if derivative_risk >= 0.65:
        items.append("Reduce the claim boundary to one mechanism delta.")
    if execution_feasibility < 0.56:
        items.append("Turn the idea into a smaller patch package.")
    if evidence_count < 2:
        items.append("Add at least two traceable evidence lines.")
    return items


def _revision_plan(
    implementation_leverage: float,
    derivative_risk: float,
    control_clarity: float,
    metric_clarity: float,
    short_run_decisiveness: float,
    execution_feasibility: float,
) -> list[str]:
    plan: list[str] = []
    if derivative_risk >= 0.5:
        plan.append("Shrink the contribution claim to one mechanism delta.")
    if implementation_leverage < 0.58:
        plan.append("Prioritize repo-local patchability over broader method ambition.")
    if control_clarity < 0.45 or metric_clarity < 0.45:
        plan.append("Write down one explicit control setup and metric path.")
    if short_run_decisiveness < 0.55 or execution_feasibility < 0.56:
        plan.append("Reduce the patch package until one short run can produce a clean first signal.")
    return plan or ["Proceed with a small patch-first experiment package."]
