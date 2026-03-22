from __future__ import annotations

from collections import defaultdict

from research_scout.agents.critic import CriticAgent
from research_scout.agents.debate import DebateAgent
from research_scout.models import Assessment, CandidateIdea, IdeaLoopEntry
from research_scout.trace import TraceRecorder


def run_idea_loop(
    ideas: list[CandidateIdea],
    assessments: list[Assessment],
    *,
    round_index: int,
    trace: TraceRecorder,
    max_spawn: int = 2,
) -> tuple[list[CandidateIdea], list[IdeaLoopEntry]]:
    by_idea: dict[str, list[Assessment]] = defaultdict(list)
    for assessment in assessments:
        by_idea[assessment.idea_id].append(assessment)

    next_ideas: list[CandidateIdea] = []
    history: list[IdeaLoopEntry] = []
    spawn_count = 0

    for idea in ideas:
        reviews = by_idea.get(idea.idea_id, [])
        decision, reason = _decide(idea, reviews)
        spawned_ids: list[str] = []

        if decision == "spawn_sibling" and spawn_count < max_spawn:
            sibling = _spawn_sibling(idea, round_index)
            next_ideas.append(sibling)
            spawned_ids.append(sibling.idea_id)
            spawn_count += 1
            revised = _revise_idea(idea, reviews, trace)
            revised.status = "refine"
            next_ideas.append(revised)
        elif decision == "drop":
            idea.status = "drop"
        elif decision == "refine":
            revised = _revise_idea(idea, reviews, trace)
            revised.status = "refine"
            next_ideas.append(revised)
        else:
            revised = _revise_idea(idea, reviews, trace)
            revised.status = "ready_for_debate"
            next_ideas.append(revised)

        history.append(IdeaLoopEntry(idea_id=idea.idea_id, round_index=round_index, decision=decision, reason=reason, spawned_ideas=spawned_ids))

    return next_ideas, history


def _revise_idea(idea: CandidateIdea, reviews: list[Assessment], trace: TraceRecorder) -> CandidateIdea:
    if not reviews:
        return idea
    debate = DebateAgent(trace).run([idea], reviews)
    critique = CriticAgent(trace).run(idea, reviews)
    revised_scores = dict(idea.scores)
    revised_scores.update({
        "novelty_delta": round(_score(reviews, "novelty_delta", fallback=0.55), 2),
        "derivative_risk": round(_score(reviews, "derivative_risk", fallback=0.45), 2),
        "contribution_clarity": round(_score(reviews, "contribution_clarity", fallback=0.55), 2),
        "benchmark_exploit_risk": round(_score(reviews, "benchmark_exploit_risk", fallback=0.45), 2),
        "baseline_unfairness_risk": round(_score(reviews, "baseline_unfairness_risk", fallback=0.45), 2),
        "metric_narrowness": round(_score(reviews, "metric_narrowness", fallback=0.5), 2),
        "minimal_experiment_readiness": round(_score(reviews, "minimal_experiment_readiness", fallback=0.5), 2),
        "repo_leverage": round(_score(reviews, "repo_leverage", fallback=0.5), 2),
        "first_signal_speed": round(_score(reviews, "first_signal_speed", fallback=0.5), 2),
        "manual_repro_feasibility": round(_score(reviews, "manual_repro_feasibility", fallback=0.5), 2),
    })
    revised_risks = list(dict.fromkeys(list(idea.open_risks) + critique.major_weaknesses + critique.must_fix_before_experiment))[:6]
    revised_summary = dict(idea.natural_language_summary)
    revised_summary.update({
        "debate_reason": debate.reason,
        "critique_recommendation": critique.recommendation,
        "revised_claim": critique.revised_core_claim or debate.revised_core_claim,
    })
    return CandidateIdea(
        idea_id=idea.idea_id,
        parent_idea_id=idea.parent_idea_id,
        idea_type=idea.idea_type,
        title=debate.revised_idea_title or idea.title,
        core_claim=critique.revised_core_claim or debate.revised_core_claim or idea.core_claim,
        mechanism=idea.mechanism,
        target_setting=idea.target_setting,
        supporting_paper_ids=list(idea.supporting_paper_ids),
        counterevidence_paper_ids=list(idea.counterevidence_paper_ids),
        why_novel=idea.why_novel,
        why_now=idea.why_now,
        expected_value=idea.expected_value,
        minimal_test=critique.revised_minimal_experiment or debate.revised_minimal_test or idea.minimal_test,
        open_risks=revised_risks,
        status=idea.status,
        scores=revised_scores,
        natural_language_summary=revised_summary,
        evidence_links=list(dict.fromkeys(list(idea.evidence_links) + list(idea.supporting_paper_ids))),
    )


def _spawn_sibling(idea: CandidateIdea, round_index: int) -> CandidateIdea:
    return CandidateIdea(
        idea_id=f"{idea.idea_id}-sib-{round_index}",
        parent_idea_id=idea.idea_id,
        idea_type="structural_gap",
        title=f"从 {idea.title} 派生的协议/评测问题线",
        core_claim="把当前 idea 暴露出的协议、评测或 baseline 风险单独做成研究问题。",
        mechanism=idea.mechanism,
        target_setting=idea.target_setting,
        supporting_paper_ids=list(idea.supporting_paper_ids),
        counterevidence_paper_ids=list(idea.counterevidence_paper_ids),
        why_novel="新意来自把原本会污染结论的问题正式化，而不是让它继续藏在方法里。",
        why_now="reviewer 表明当前方向里存在值得独立研究的结构性风险。",
        expected_value="即使主方案不成立，sibling problem line 也可能产出高价值负结果或协议修正结论。",
        minimal_test="补做最可能改写结论的协议/评测轴，并比较结论或排序是否变化。",
        open_risks=["可能只构成常规补测", "可能不足以形成独立贡献"],
        status="ready_for_debate",
        scores={"diversity_value": 0.74, "evolve_readiness": 0.7},
        natural_language_summary={"one_line_summary": "把主 idea 暴露出的协议问题单独拉成 sibling。"},
        evidence_links=list(idea.supporting_paper_ids),
    )


def _decide(idea: CandidateIdea, reviews: list[Assessment]) -> tuple[str, str]:
    if not reviews:
        return "drop", "没有 specialist review 支撑，先丢弃。"

    novelty = _score(reviews, "novelty_delta", fallback=0.55)
    derivative_risk = _score(reviews, "derivative_risk", fallback=0.45)
    contribution_clarity = _score(reviews, "contribution_clarity", fallback=0.55)
    benchmark_risk = _score(reviews, "benchmark_exploit_risk", fallback=0.45)
    baseline_risk = _score(reviews, "baseline_unfairness_risk", fallback=0.45)
    protocol = _score(reviews, "manual_repro_feasibility", fallback=0.45)
    first_signal_speed = _score(reviews, "first_signal_speed", fallback=0.5)

    if protocol < 0.42 or first_signal_speed < 0.42:
        return "refine", "协议落点或第一信号路径偏弱，先把实验包压小并明确代码落点。"
    if derivative_risk >= 0.72 and novelty < 0.5:
        return "drop", "贡献真假判断偏弱，且 derivative 风险过高，不值得继续投入。"
    if benchmark_risk >= 0.72 or baseline_risk >= 0.72:
        return "spawn_sibling", "结果真假风险过高，更适合派生协议/评测问题线，同时收紧当前方案。"
    if contribution_clarity < 0.5 or novelty < 0.52:
        return "refine", "贡献表述还不够硬，先收紧 claim 再继续比较。"
    return "ready_for_debate", "当前 idea 已具备可辩论、可压缩、可进一步收敛的基本条件。"


def _score(reviews: list[Assessment], key: str, *, fallback: float) -> float:
    values = [review.scores.get(key) for review in reviews if key in review.scores]
    if not values:
        return fallback
    return sum(float(item) for item in values) / len(values)
