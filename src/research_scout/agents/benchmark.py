from __future__ import annotations

from research_scout.agents.base import AgentContext, BaseReasoningAgent
from research_scout.models import Assessment


class BenchmarkAgent(BaseReasoningAgent):
    name = "benchmark"
    role_prompt = """
你是 BenchmarkAgent。

你的职责不是做 meta-review，而是判断一个优化方案是否有清晰、可执行、能说明问题的控制组和效率-质量权衡。

你优先关注：
1. 这个 idea 的主指标和副指标是否足够说明问题
2. 最小对照组是否清晰，而不是学术上最完美
3. 提速与质量损失是否能通过一轮短实验被看清
4. 是否存在明显的伪增益风险，例如只优化了不重要指标或只在单一配置下成立

不要把输出重心放在 benchmark repair、社区规范或 reviewer 式批评上。
""".strip()

    def _heuristic_assessment(self, context: AgentContext) -> Assessment:
        idea = context.active_idea
        records = [record for record in context.records if not idea or record.paper_id in idea.supporting_paper_ids]

        metric_hits = sum(1 for record in records if record.metric and record.metric[0] != "unspecified")
        baseline_hits = sum(1 for record in records if record.baseline and record.baseline[0] != "unspecified baseline")
        benchmark_hits = sum(1 for record in records if record.benchmark_dataset and record.benchmark_dataset[0] != "unspecified")

        efficiency_metric_clarity = min(1.0, 0.35 + 0.2 * metric_hits)
        control_setup_clarity = min(1.0, 0.3 + 0.2 * baseline_hits)
        short_run_decisiveness = 0.8 if idea and idea.minimal_test.strip() else 0.45
        quality_tradeoff_visibility = min(1.0, 0.3 + 0.18 * benchmark_hits + 0.12 * metric_hits)
        fake_gain_risk = 0.35

        trick_count = sum(len(record.trick_signals) for record in records[:3])
        if trick_count:
            fake_gain_risk = min(0.72, fake_gain_risk + 0.05 * trick_count)
        if not baseline_hits:
            fake_gain_risk = min(0.8, fake_gain_risk + 0.12)

        summary = "当前 idea 的关键不是 benchmark 是否完美，而是能否用一个短实验看清速度收益和质量代价。"
        evidence: list[str] = []
        for record in records[:3]:
            if record.metric:
                evidence.append(f"{record.paper_id}: metric={record.metric}")
            if record.baseline:
                evidence.append(f"{record.paper_id}: baseline={record.baseline}")
            if record.trick_signals:
                evidence.append(f"{record.paper_id}: trick_signals={record.trick_signals[:2]}")

        return Assessment(
            agent_name=self.name,
            idea_id=idea.idea_id if idea else "",
            summary=summary,
            evidence=evidence[:4],
            confidence=0.78,
            scores={
                "efficiency_metric_clarity": round(efficiency_metric_clarity, 2),
                "control_setup_clarity": round(control_setup_clarity, 2),
                "quality_tradeoff_visibility": round(quality_tradeoff_visibility, 2),
                "short_run_decisiveness": round(short_run_decisiveness, 2),
                "fake_gain_risk": round(fake_gain_risk, 2),
            },
            reusable_design_idea=[
                "对优化型 idea，先固定最小控制组，再比较主质量指标、主速度指标和一次短实验信号。"
            ],
            transferable_setting=[
                "任何需要在 wall-clock、吞吐、质量之间做短周期权衡判断的模型优化任务。"
            ],
            followup_opportunity=[
                "把最小控制组写死到实验计划里，避免每轮 patch 都改对照方式。",
                "显式记录一个主速度指标和一个主质量指标，避免只报单边收益。",
            ],
            thought_candidates=[
                "先看控制组是否清楚。",
                "先看短实验能否看清速度-质量权衡。",
                "先排除明显的伪增益风险。",
            ],
            selected_thought="先判断这个优化方案能否被一个短实验清楚裁决，而不是先做大规模评测批评。",
            reflection="这里的主要不确定性在于输入记录未必完整，控制组和指标细节可能还散落在原论文或 repo 中。",
        )
