from __future__ import annotations

import json

from research_scout.llm import LLMClient
from research_scout.models import CandidateIdea, PaperRecord, RepoContext
from research_scout.trace import TraceRecorder
from research_scout.utils import slugify


MISSING_SPOT_SYSTEM_PROMPT = """
你是 MissingSpotAgent。

你的职责不是提出完整新方法，也不是做纯评测批评。
你要识别的是：当前机制设计里最可能长成更强 patch 方向的盲点。

优先寻找：
- 尚未被利用的机制维度
- 过于刚性的假设
- 本来可以做成自适应控制器、但当前工作还停留在固定规则的部分
- 当前 repo 中最值得插入轻量逻辑的空位

不要把主要输出变成：
- benchmark repair
- fairness 审查
- 纯 missing evaluation

每个 missing spot 必须说明：
1. 被忽视的机制盲点是什么
2. 为什么它可能长成更强的实现方向
3. 如果补上，最可能改变什么
4. 最小验证方式是什么
5. 与 repo 代码落点的关系是什么

你必须只输出一个 JSON 对象。
""".strip()


class MissingSpotAgent:
    def __init__(self, llm: LLMClient, trace: TraceRecorder) -> None:
        self.llm = llm
        self.trace = trace

    def discover(
        self,
        *,
        question: str,
        records: list[PaperRecord],
        repo_context: RepoContext | None = None,
        max_ideas: int = 2,
    ) -> list[CandidateIdea]:
        self.trace.heading("missing-spot discoverer")
        if self.llm.mock:
            ideas = self._heuristic_missing_spots(question, records, repo_context=repo_context, max_ideas=max_ideas)
        else:
            ideas = self._llm_missing_spots(question, records, repo_context=repo_context, max_ideas=max_ideas)
        self.trace.json_block("Missing-spot candidates", ideas)
        return ideas

    def _llm_missing_spots(
        self,
        question: str,
        records: list[PaperRecord],
        *,
        repo_context: RepoContext | None,
        max_ideas: int,
    ) -> list[CandidateIdea]:
        prompt = self._build_prompt(question, records, repo_context=repo_context, max_ideas=max_ideas)
        data = self.llm.chat_json(system=MISSING_SPOT_SYSTEM_PROMPT, prompt=prompt)
        payload = data.get("ideas", []) if isinstance(data, dict) else []
        ideas: list[CandidateIdea] = []
        for index, item in enumerate(payload, start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            if not title:
                continue
            support = _string_list(item.get("supporting_paper_ids"))
            touchpoints = _string_list(item.get("code_touchpoints"))
            ideas.append(
                CandidateIdea(
                    idea_id=f"idea-gap-{index}-{slugify(title)[:18]}",
                    parent_idea_id=None,
                    idea_type=str(item.get("idea_type", "")).strip() or "structural_gap",
                    title=title,
                    core_claim=str(item.get("core_claim", "")).strip(),
                    mechanism=str(item.get("mechanism", "")).strip() or title,
                    target_setting=str(item.get("target_setting", "")).strip() or question,
                    supporting_paper_ids=support,
                    counterevidence_paper_ids=[],
                    why_novel=str(item.get("why_novel", "")).strip(),
                    why_now=str(item.get("why_now", "")).strip(),
                    expected_value=str(item.get("expected_value", "")).strip(),
                    minimal_test=str(item.get("minimal_test", "")).strip(),
                    open_risks=_string_list(item.get("open_risks"))[:5],
                    status="new",
                    scores={
                        "diversity_value": _bounded_float(item.get("diversity_value"), 0.75),
                        "evolve_readiness": _bounded_float(item.get("evolve_readiness"), 0.74),
                    },
                    natural_language_summary={
                        "one_line_summary": str(item.get("one_line_summary", "")).strip() or title,
                        "why_it_matters": str(item.get("why_it_matters", "")).strip()
                        or str(item.get("expected_value", "")).strip(),
                        "source_agent": "missing_spot_agent",
                        "code_touchpoints": ", ".join(touchpoints),
                    },
                    evidence_links=list(dict.fromkeys([*support, *touchpoints])),
                )
            )
            if len(ideas) >= max_ideas:
                break
        return ideas or self._heuristic_missing_spots(question, records, repo_context=repo_context, max_ideas=max_ideas)

    def _heuristic_missing_spots(
        self,
        question: str,
        records: list[PaperRecord],
        *,
        repo_context: RepoContext | None,
        max_ideas: int,
    ) -> list[CandidateIdea]:
        if not records:
            return []

        ideas: list[CandidateIdea] = []
        for index, record in enumerate(records[:max_ideas], start=1):
            touchpoint = _best_code_touchpoint(repo_context)
            missing = _pick_gap(record)
            ideas.append(
                CandidateIdea(
                    idea_id=f"idea-gap-{index}-{slugify(record.title)[:14]}",
                    parent_idea_id=None,
                    idea_type="structural_gap",
                    title=f"把 {missing} 升成可实现控制器方向",
                    core_claim=f"当前方向里被忽视的不是评测细节，而是 {missing} 这个机制维度本身还没有被做成可控 patch。",
                    mechanism=missing,
                    target_setting=record.benchmark_dataset[0] if record.benchmark_dataset else question,
                    supporting_paper_ids=[record.paper_id],
                    counterevidence_paper_ids=[],
                    why_novel="不是新发明全套方法，而是把现有工作里的刚性假设改成更强的控制器或选择器。",
                    why_now="这类盲点往往最适合做低侵入 patch，并快速验证是否有额外增益。",
                    expected_value="如果成立，通常能把固定规则升级成更稳的 adaptive logic。",
                    minimal_test=f"围绕 {missing} 只增加一个控制变量，看它是否比固定规则更稳。",
                    open_risks=_take_risks(record, "盲点可能并不构成真实增益，只是增加了复杂度。"),
                    status="new",
                    scores={"diversity_value": 0.78, "evolve_readiness": 0.75},
                    natural_language_summary={
                        "one_line_summary": "从当前方法的刚性假设里挖一个更强的控制器方向。",
                        "why_it_matters": "这类缺口常常比继续堆大机制更适合做成真实 patch。",
                        "source_agent": "missing_spot_agent",
                        "code_touchpoints": touchpoint,
                    },
                    evidence_links=list(dict.fromkeys([record.paper_id, touchpoint] if touchpoint else [record.paper_id])),
                )
            )
        return ideas

    def _build_prompt(
        self,
        question: str,
        records: list[PaperRecord],
        *,
        repo_context: RepoContext | None,
        max_ideas: int,
    ) -> str:
        payload = [_record_payload(item) for item in records[:10]]
        repo_payload = _repo_payload(repo_context)
        return (
            "请识别当前问题和文献集合中最值得发展成更强 patch 的 mechanism gaps。\n"
            "返回一个 JSON 对象，格式如下：\n"
            "{\n"
            '  "ideas": [\n'
            "    {\n"
            '      "title": "string",\n'
            '      "idea_type": "string",\n'
            '      "core_claim": "string",\n'
            '      "mechanism": "string",\n'
            '      "target_setting": "string",\n'
            '      "supporting_paper_ids": ["string"],\n'
            '      "code_touchpoints": ["string"],\n'
            '      "why_novel": "string",\n'
            '      "why_now": "string",\n'
            '      "expected_value": "string",\n'
            '      "minimal_test": "string",\n'
            '      "open_risks": ["string"],\n'
            '      "one_line_summary": "string",\n'
            '      "why_it_matters": "string",\n'
            '      "diversity_value": 0.0,\n'
            '      "evolve_readiness": 0.0\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"最多输出 {max_ideas} 个 mechanism gaps。\n"
            "约束：\n"
            "- 不要把纯评测缺失当主角。\n"
            "- 优先找能长成 patch 的机制盲点。\n"
            "- 要尽量绑定 repo 落点。\n\n"
            f"研究问题:\n{question}\n\n"
            f"结构化论文记录:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
            f"Repo context:\n{json.dumps(repo_payload, ensure_ascii=False, indent=2)}"
        )


def _record_payload(record: PaperRecord) -> dict[str, object]:
    return {
        "paper_id": record.paper_id,
        "title": record.title,
        "task": record.task,
        "benchmark_dataset": record.benchmark_dataset,
        "metric": record.metric,
        "baseline": record.baseline,
        "method_design": record.method_design,
        "trick_signals": record.trick_signals,
        "missing_evaluation": record.missing_evaluation,
        "reusable_design_idea": record.reusable_design_idea,
        "confidence": record.confidence,
    }


def _repo_payload(repo_context: RepoContext | None) -> dict[str, object]:
    if repo_context is None:
        return {"status": "missing", "notes": ["repo context unavailable before ideation"]}
    return {
        "status": repo_context.status,
        "repo_summary": repo_context.repo_summary,
        "candidate_patch_sites": [
            {
                "path": item.path,
                "symbol": item.symbol,
                "line_hint": item.line_hint,
                "evidence": item.evidence,
            }
            for item in repo_context.candidate_patch_sites[:8]
        ],
        "code_reading_summary": repo_context.code_reading_summary[:6],
    }


def _best_code_touchpoint(repo_context: RepoContext | None) -> str:
    if repo_context is None:
        return ""
    if repo_context.candidate_patch_sites:
        return repo_context.candidate_patch_sites[0].path
    if repo_context.entrypoints:
        return repo_context.entrypoints[0].path
    return ""


def _pick_gap(record: PaperRecord) -> str:
    title = record.title.lower()
    if "cache" in title or "reuse" in title:
        return "固定缓存策略缺少 freshness / confidence 控制"
    if "forecast" in title or "taylor" in title:
        return "固定预测阶数缺少自适应 predictor 选择"
    if "sparse" in title or "pruning" in title:
        return "固定稀疏规则缺少 sample-aware gating"
    return "固定规则缺少轻量自适应控制"


def _take_risks(record: PaperRecord, *extra: str) -> list[str]:
    return [item for item in list(dict.fromkeys([*record.trick_signals, *record.missing_evaluation, *extra])) if item][:5]


def _string_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _bounded_float(value: object, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(1.0, number))
