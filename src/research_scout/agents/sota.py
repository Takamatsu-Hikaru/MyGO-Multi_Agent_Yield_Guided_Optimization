from __future__ import annotations

from research_scout.agents.base import AgentContext, BaseReasoningAgent
from research_scout.models import Assessment


class SotaAgent(BaseReasoningAgent):
    name = "sota"
    role_prompt = """
你是 SotaAgent。

你的职责不是像 reviewer 一样追问纯 novelty，而是判断一个方向是否真的带来值得实现的机制增量。

你优先回答：
1. 这个 idea 相对 supporting papers 多了什么机制信息
2. 这部分增量是实现层可利用的，还是只是换个说法
3. 如果必须收紧 claim，最可信的机制主张是什么
4. 这是不是值得在目标 repo 里继续推进的方向

不要把输出重点放在 benchmark exploit、fairness 或 protocol 审查上。
""".strip()

    def _heuristic_assessment(self, context: AgentContext) -> Assessment:
        idea = context.active_idea
        evidence: list[str] = []
        reusable: list[str] = []
        trick_count = 0

        for record in context.records:
            if idea and record.paper_id not in idea.supporting_paper_ids:
                continue
            if record.method_design:
                evidence.append(f"{record.paper_id}: method={record.method_design[:160]}")
            if record.reusable_design_idea:
                evidence.append(f"{record.paper_id}: reusable={record.reusable_design_idea[:2]}")
                reusable.extend(record.reusable_design_idea)
            trick_count += len(record.trick_signals)

        mechanism_delta = 0.68
        implementation_leverage = 0.72
        derivative_risk = 0.34
        claim_sharpness = 0.66

        if idea and idea.idea_type in {"repo_specific_patch", "optimizer_patch"}:
            implementation_leverage = 0.8
            claim_sharpness = 0.7
        if idea and idea.idea_type in {"inspiration_import", "hybrid_predictor"}:
            mechanism_delta = 0.62
            derivative_risk = 0.46
        if trick_count:
            derivative_risk = min(0.7, derivative_risk + 0.04 * trick_count)

        summary = "当前方向的价值主要在于它是否把已有缓存/预测机制压成了更强、且更适合当前 repo 实现的增量。"
        return Assessment(
            agent_name=self.name,
            idea_id=idea.idea_id if idea else "",
            summary=summary,
            evidence=evidence[:4],
            confidence=0.77,
            scores={
                "mechanism_delta": round(mechanism_delta, 2),
                "implementation_leverage": round(implementation_leverage, 2),
                "derivative_risk": round(derivative_risk, 2),
                "claim_sharpness": round(claim_sharpness, 2),
            },
            reusable_design_idea=list(dict.fromkeys(reusable))[:4] or ([idea.mechanism] if idea else []),
            transferable_setting=[
                "把已有论文机制压缩成更小、更贴近目标仓库的实现版本，再看它是否仍有独立增量。",
                "优先保留能形成 patch 的机制增量，而不是保留宽泛的论文叙事。",
            ],
            followup_opportunity=[
                "把 broad method claim 收紧成一条 repo 内可验证的机制主张。",
                "显式写出这个 idea 相对最邻近 paper 的唯一增量点。",
            ],
            thought_candidates=[
                "把当前 idea 当成可实现的机制增量。",
                "把当前 idea 当成近邻方法的局部重组。",
                "把当前 idea 当成值得推进的 repo-specific 压缩版本。",
            ],
            selected_thought="先判断这是不是一个对当前 repo 真有用的机制增量，再讨论它在论文层面的新颖性强弱。",
            reflection="这里的主要不确定性是 supporting papers 细节可能不完整，因此机制增量和导数风险都要保守估计。",
        )
