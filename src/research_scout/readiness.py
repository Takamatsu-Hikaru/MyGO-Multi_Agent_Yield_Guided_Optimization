from __future__ import annotations

from research_scout.models import Assessment, CandidateIdea, ReadinessDecision, RepoMatch


def evaluate_readiness(idea: CandidateIdea, reviews: list[Assessment], repo_match: RepoMatch) -> ReadinessDecision:
    benchmark_defined = bool(idea.target_setting.strip()) and "question" not in idea.target_setting.lower()
    baseline_defined = _avg_any(reviews, ["control_setup_clarity", "control_path_clarity"], fallback=0.0) >= 0.45
    metric_defined = _avg_any(reviews, ["efficiency_metric_clarity", "metric_path_clarity"], fallback=0.0) >= 0.45
    minimal_test_defined = bool(idea.minimal_test.strip())
    supporting_evidence_sufficient = len(idea.supporting_paper_ids) >= 1 and any(review.evidence for review in reviews)
    repo_binding_possible = repo_match.repo_url != "TBD"

    implementation_leverage = _avg_any(reviews, ["implementation_leverage", "patch_binding"], fallback=0.5)
    mechanism_delta = _avg_any(reviews, ["mechanism_delta", "implementation_leverage"], fallback=0.55)
    derivative_risk = _avg_any(reviews, ["derivative_risk", "fake_gain_risk"], fallback=0.4)
    control_clarity = _avg_any(reviews, ["control_setup_clarity", "control_path_clarity"], fallback=0.45)
    metric_clarity = _avg_any(reviews, ["efficiency_metric_clarity", "metric_path_clarity"], fallback=0.45)
    short_run_decisiveness = _avg_any(reviews, ["short_run_decisiveness", "first_signal_speed"], fallback=0.5)
    execution_feasibility = _avg_any(reviews, ["execution_feasibility", "minimal_patch_clarity"], fallback=0.5)

    protocol_readiness = _bounded((control_clarity + metric_clarity + short_run_decisiveness + execution_feasibility) / 4)
    scientific_readiness = _bounded((mechanism_delta + implementation_leverage + (1.0 - derivative_risk)) / 3)
    execution_readiness = _bounded((implementation_leverage + short_run_decisiveness + execution_feasibility + (1.0 if repo_binding_possible else 0.0)) / 4)

    blocking: list[str] = []
    if not benchmark_defined:
        blocking.append("benchmark / target setting is not concrete enough")
    if not baseline_defined:
        blocking.append("control setup is not concrete enough")
    if not metric_defined:
        blocking.append("metric path is not concrete enough")
    if not minimal_test_defined:
        blocking.append("minimal test is missing")
    if not supporting_evidence_sufficient:
        blocking.append("supporting evidence is too thin")
    if not repo_binding_possible:
        blocking.append("repo binding is still TBD")
    if implementation_leverage < 0.58:
        blocking.append("implementation leverage is too weak")
    if derivative_risk >= 0.68:
        blocking.append("derivative risk is still too high")
    if short_run_decisiveness < 0.56:
        blocking.append("first-signal path is not decisive enough")
    if execution_feasibility < 0.56:
        blocking.append("patch package is not concrete enough")

    ready = not blocking
    if ready:
        next_action = "plan"
        summary = "The idea is now concrete enough to enter experiment planning."
    elif not repo_binding_possible or implementation_leverage < 0.58:
        next_action = "bind_repo"
        summary = "The idea still needs stronger repo-local binding and patchability."
    else:
        next_action = "refine"
        summary = "The idea should be compressed further before experiment planning."

    return ReadinessDecision(
        idea_id=idea.idea_id,
        ready_for_planning=ready,
        benchmark_defined=benchmark_defined,
        baseline_defined=baseline_defined,
        metric_defined=metric_defined,
        minimal_test_defined=minimal_test_defined,
        supporting_evidence_sufficient=supporting_evidence_sufficient,
        repo_binding_possible=repo_binding_possible,
        protocol_readiness_score=round(protocol_readiness, 2),
        next_action=next_action,
        summary=summary,
        blocking_issues=blocking,
        scientific_readiness_score=round(scientific_readiness, 2),
        execution_readiness_score=round(execution_readiness, 2),
    )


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


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
