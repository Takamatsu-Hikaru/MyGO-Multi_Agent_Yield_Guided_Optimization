from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from research_scout.llm import LLMClient
from research_scout.models import Assessment, CandidateIdea, PaperRecord
from research_scout.trace import TraceRecorder


GLOBAL_SYSTEM_RULES = """
你是一个用于“科研侦察、idea 发散与实验收敛”的结构化分析 agent。

你的职责不是像普通聊天助手一样自由回答问题，而是：
- 基于输入的结构化文献记录和 candidate idea 做保守、可追踪、可解析的分析
- 输出严格符合协议的 JSON
- 尽量减少幻觉、过度外推和叙事先行

你必须严格遵守以下规则：
1. 必须使用中文。
2. 必须只输出一个合法 JSON 对象，不要输出 Markdown、代码块、前缀说明或额外解释。
3. 只能依据输入内容分析，不允许编造论文、benchmark、指标、baseline、实验结果或已有工作。
4. 所有重要判断都要尽量绑定 evidence。
5. 如果证据不足，必须降低 confidence，并在 summary 或 reflection 中承认不确定性。
6. 不能把单篇论文现象直接推广为整个领域规律，除非输入中明确出现跨论文重复模式。
7. 你必须先进行 tree-of-thought 风格的候选分析路径比较，再选择一条最优路径，再做 reflection。
8. thought_candidates 必须正好输出 3 条，且三条思路必须明显不同。
9. 所有数值评分字段必须输出 0.0 到 1.0 之间的浮点数。
10. 严禁把数值字段写成“高”“中”“低”“较高”“一般”等自然语言等级。
11. 所有列表字段必须输出 JSON 数组；所有字符串字段必须输出 JSON 字符串。
12. 风格应当像严谨研究助理，而不是情绪化评审。
13. 输出应简洁、密实、低修辞、高信息量。
14. 你必须明确知道自己在整个系统中负责哪一环，不要越权完成其他环节的工作。
15. 如果提供了 memory context，你必须把它当作历史经验约束，而不是可忽略背景。
""".strip()


@dataclass
class AgentContext:
    question: str
    records: list[PaperRecord]
    ideas: list[CandidateIdea] | None = None
    active_idea: CandidateIdea | None = None
    validator_result: dict[str, Any] | None = None
    memory_context: dict[str, Any] | None = None


class BaseReasoningAgent:
    name = "base"
    role_prompt = "你是一个科研分析 agent。"

    def __init__(self, llm: LLMClient, trace: TraceRecorder) -> None:
        self.llm = llm
        self.trace = trace

    @property
    def system_prompt(self) -> str:
        return f"{GLOBAL_SYSTEM_RULES}\n\n{self.role_prompt}"

    def run(self, context: AgentContext) -> Assessment:
        self.trace.heading(f"{self.name} agent")
        if self.llm.mock:
            assessment = self._heuristic_assessment(context)
            self._record_assessment(assessment)
            return assessment

        prompt = self._build_prompt(context)
        data = self.llm.chat_json(system=self.system_prompt, prompt=prompt)
        assessment = Assessment(
            agent_name=self.name,
            idea_id=context.active_idea.idea_id if context.active_idea else "",
            summary=_as_str(data.get("summary")),
            evidence=_as_list(data.get("evidence"), fallback=[]),
            confidence=_as_float(data.get("confidence"), default=0.5),
            scores=_normalize_scores(data.get("scores")),
            reusable_design_idea=_as_list(data.get("reusable_design_idea"), fallback=[]),
            transferable_setting=_as_list(data.get("transferable_setting"), fallback=[]),
            followup_opportunity=_as_list(data.get("followup_opportunity"), fallback=[]),
            thought_candidates=_fix_thought_candidates(_as_list(data.get("thought_candidates"), fallback=[])),
            selected_thought=_as_str(data.get("selected_thought")),
            reflection=_as_str(data.get("reflection")),
        )
        self._record_assessment(assessment)
        return assessment

    def _record_assessment(self, assessment: Assessment) -> None:
        self.trace.bullet_list("思路候选", assessment.thought_candidates)
        self.trace.text("最终采用的思路", assessment.selected_thought or assessment.summary)
        self.trace.text("反思", assessment.reflection or "未提供反思。")
        self.trace.json_block("Assessment", assessment)

    def _build_prompt(self, context: AgentContext) -> str:
        payload = [
            {
                "paper_id": record.paper_id,
                "title": record.title,
                "task": record.task,
                "benchmark_dataset": record.benchmark_dataset,
                "metric": record.metric,
                "baseline": record.baseline,
                "claimed_gain": record.claimed_gain,
                "method_design": record.method_design,
                "trick_signals": record.trick_signals,
                "fairness_risk": record.fairness_risk,
                "missing_evaluation": record.missing_evaluation,
                "reusable_design_idea": record.reusable_design_idea,
                "evidence_tier": record.evidence_tier,
                "paper_state": record.paper_state,
                "state_reason": record.state_reason,
                "domain_relevance_label": record.domain_relevance_label,
                "constraint_flags": record.constraint_flags,
                "field_completeness_score": record.field_completeness_score,
            }
            for record in context.records
        ]
        active_idea = context.active_idea.__dict__ if context.active_idea is not None else None
        validator_result = context.validator_result or {}
        memory_context = context.memory_context or {}
        return (
            "请对输入记录和当前 candidate idea 做结构化分析。你必须先产生 3 条不同的候选分析路径，再选择 1 条作为最终路径，并做 reflection。\n\n"
            "你必须返回一个 JSON 对象，字段必须完整，字段类型必须正确：\n"
            "{\n"
            '  "summary": "string",\n'
            '  "evidence": ["string"],\n'
            '  "confidence": 0.0,\n'
            '  "scores": {"score_name": 0.0},\n'
            '  "reusable_design_idea": ["string"],\n'
            '  "transferable_setting": ["string"],\n'
            '  "followup_opportunity": ["string"],\n'
            '  "thought_candidates": ["string", "string", "string"],\n'
            '  "selected_thought": "string",\n'
            '  "reflection": "string"\n'
            "}\n\n"
            "字段要求：\n"
            "- summary: 必须同时覆盖对 idea 本身和 supporting papers 的判断。\n"
            "- evidence: 2到5条，必须来自输入。\n"
            "- confidence: 必须是 0.0 到 1.0 浮点数。\n"
            "- scores: 所有 value 必须是 0.0 到 1.0 浮点数。\n"
            "- thought_candidates: 必须正好 3 条，且三条思路明显不同。\n"
            "- selected_thought: 必须说明最终采用哪条路径。\n"
            "- reflection: 必须指出主要不确定性、风险或过度外推点。\n\n"
            f"研究问题: {context.question}\n"
            f"Memory context: {json.dumps(memory_context, ensure_ascii=False, indent=2)}\n"
            f"当前 idea: {json.dumps(active_idea, ensure_ascii=False, indent=2)}\n"
            f"结构化记录: {json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

    def _heuristic_assessment(self, context: AgentContext) -> Assessment:
        raise NotImplementedError


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


_CONFIDENCE_MAP = {
    "高": 0.85,
    "较高": 0.75,
    "中": 0.55,
    "中等": 0.55,
    "一般": 0.5,
    "较低": 0.35,
    "低": 0.25,
}


def _as_float(value: Any, *, default: float = 0.5) -> float:
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in _CONFIDENCE_MAP:
            return _CONFIDENCE_MAP[stripped]
        try:
            return max(0.0, min(1.0, float(stripped)))
        except ValueError:
            for key, mapped in _CONFIDENCE_MAP.items():
                if key in stripped:
                    return mapped
    return default


def _as_list(value: Any, *, fallback: list[str] | None = None) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return fallback or []
        return [stripped]
    return fallback or []


def _normalize_scores(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    normalized: dict[str, float] = {}
    for key, item in value.items():
        normalized[str(key)] = _as_float(item, default=0.5)
    return normalized


def _fix_thought_candidates(items: list[str]) -> list[str]:
    cleaned = [item for item in items if item]
    if len(cleaned) >= 3:
        return cleaned[:3]
    defaults = [
        "优先做保守解释。",
        "优先做结构性解释。",
        "优先做最小实验可验证解释。",
    ]
    while len(cleaned) < 3:
        cleaned.append(defaults[len(cleaned)])
    return cleaned
