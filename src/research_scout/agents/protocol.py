from __future__ import annotations

from research_scout.agents.base import AgentContext, BaseReasoningAgent
from research_scout.models import Assessment


class ProtocolAgent(BaseReasoningAgent):
    name = "protocol"
    role_prompt = """
你是 ProtocolAgent。

你的职责是判断一个方向能不能被压成真实可执行的 patch 和短实验。

你优先检查：
1. 有没有清晰的代码落点
2. 有没有可跑的最小实验
3. 是否能在有限预算下拿到 first signal
4. 主指标、控制组、运行入口是否足够明确

不要把重点放在宏观研究审稿或 benchmark repair 上。
""".strip()

    def _heuristic_assessment(self, context: AgentContext) -> Assessment:
        idea = context.active_idea
        records = [record for record in context.records if not idea or record.paper_id in idea.supporting_paper_ids]

        benchmark_hits = sum(1 for record in records if record.benchmark_dataset and record.benchmark_dataset[0] != "unspecified")
        metric_hits = sum(1 for record in records if record.metric and record.metric[0] != "unspecified")
        baseline_hits = sum(1 for record in records if record.baseline and record.baseline[0] != "unspecified baseline")

        patch_binding = 0.78 if idea and any("/" in item or "\\" in item for item in idea.evidence_links) else 0.45
        minimal_patch_clarity = 0.82 if idea and idea.minimal_test.strip() else 0.38
        metric_path_clarity = min(1.0, 0.3 + 0.22 * metric_hits)
        control_path_clarity = min(1.0, 0.28 + 0.22 * baseline_hits)
        first_signal_speed = round((minimal_patch_clarity + patch_binding) / 2, 2)
        execution_feasibility = round((patch_binding + minimal_patch_clarity + metric_path_clarity + control_path_clarity) / 4, 2)

        if benchmark_hits == 0:
            execution_feasibility = max(0.25, round(execution_feasibility - 0.06, 2))

        evidence: list[str] = []
        for record in records[:3]:
            if record.benchmark_dataset:
                evidence.append(f"{record.paper_id}: benchmark={record.benchmark_dataset}")
            if record.metric:
                evidence.append(f"{record.paper_id}: metric={record.metric}")
            if record.baseline:
                evidence.append(f"{record.paper_id}: baseline={record.baseline}")

        summary = "当前方向是否值得继续，主要取决于它能否被压成一个有代码落点、能快速出信号的最小 patch 实验。"
        return Assessment(
            agent_name=self.name,
            idea_id=idea.idea_id if idea else "",
            summary=summary,
            evidence=evidence[:4],
            confidence=0.8,
            scores={
                "patch_binding": round(patch_binding, 2),
                "minimal_patch_clarity": round(minimal_patch_clarity, 2),
                "metric_path_clarity": round(metric_path_clarity, 2),
                "control_path_clarity": round(control_path_clarity, 2),
                "first_signal_speed": round(first_signal_speed, 2),
                "execution_feasibility": round(execution_feasibility, 2),
            },
            reusable_design_idea=[
                "先把方向压成一个最小 patch、一个最小控制组和一个最小运行入口，再决定是否继续扩展。"
            ],
            transferable_setting=[
                "任何以代码仓库为目标的模型优化任务，都适合先做 first-signal patch 评估。"
            ],
            followup_opportunity=[
                "把最小 patch 和最小控制组写进 experiment planning checklist。",
                "优先选可以直接挂到现有采样循环或 block forward 的改动。",
            ],
            thought_candidates=[
                "先看能改哪里。",
                "先看最小实验能否跑起来。",
                "先看 first signal 成本够不够低。",
            ],
            selected_thought="协议层最重要的是把方向压成一个真实可跑的 patch，而不是继续扩写研究叙事。",
            reflection="主要不确定性在于 repo 绑定信息可能还不完整，真实 patch 成本需要在 repo_context 阶段再次确认。",
        )
