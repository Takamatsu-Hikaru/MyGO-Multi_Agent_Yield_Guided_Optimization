from __future__ import annotations

from typing import Any

from research_scout.llm import LLMClient
from research_scout.models import EvidenceSpan, PaperRecord, RawPaper
from research_scout.paper_policy import critique_phrase, critique_strength_for_tier, enrich_record_with_policy


EXTRACTOR_SYSTEM_PROMPT = """
你是论文结构化抽取器。你的任务是把输入论文元数据抽取成标准 PaperRecord。

你只能依据输入中的：标题、摘要、年份、venue、已给出的 benchmark 或 baseline 线索进行抽取。
你的目标不是做综述，而是提取后续 agent 可直接使用的结构化字段。

规则：
1. 必须使用中文。
2. 必须只输出一个合法 JSON 对象。
3. 不能编造 benchmark、方法模块名、实验结果或已有工作。
4. 如果输入中没有明确信息，请保守输出空列表、空字符串或低 confidence。
5. confidence 必须是 0.0 到 1.0 浮点数，严禁输出高/中/低。
""".strip()


EXTRACTOR_USER_TEMPLATE = """
请根据输入论文元数据抽取一个 PaperRecord。

必须返回 JSON：
{{
  "task": "string",
  "benchmark_dataset": ["string"],
  "metric": ["string"],
  "baseline": ["string"],
  "claimed_gain": "string",
  "method_design": "string",
  "trick_signals": ["string"],
  "fairness_risk": "string",
  "limitation": ["string"],
  "missing_evaluation": ["string"],
  "novelty_related_work": ["string"],
  "reusable_design_idea": ["string"],
  "confidence": 0.0
}}

字段要求：
- task: 尽量短，例如 diffusion acceleration、cache-based decoding。
- benchmark_dataset: 只写输入中明确或高可信可推断的数据集。
- metric: 只写输入中明确出现或高度常见的评价指标；不确定时宁缺毋滥。
- baseline: 写明对比对象，若不明确则保守表述。
- claimed_gain: 用一句话概括主增益。
- method_design: 概括方法设计，不要写空话。
- trick_signals: 只写有证据支持的风险点，不多于 5 条。
- fairness_risk: 这是字符串字段，可以写低/中等/偏高。
- limitation: 尽量具体，不要只写“有局限”。
- missing_evaluation: 只写具体缺失维度，例如“缺少跨数据集迁移验证”。
- novelty_related_work: 只写已有工作线索，不要编造完整论文。
- reusable_design_idea: 只写真正可能迁移的设计机制。
- confidence: 必须是 0.0 到 1.0 浮点数。

禁止事项：
- 不要编造输入中不存在的信息
- 不要把 limitation 和 missing_evaluation 混为一谈
- 不要输出 JSON 之外的内容

输入如下：
Title: {title}
Abstract: {abstract}
Venue: {venue}
Year: {year}
Candidate benchmarks: {benchmarks}
Candidate baselines: {baselines}
""".strip()


def extract_records(papers: list[RawPaper], llm: LLMClient) -> list[PaperRecord]:
    if llm.mock:
        return [enrich_record_with_policy(_heuristic_extract(paper), paper) for paper in papers]
    return [enrich_record_with_policy(_llm_extract(paper, llm), paper) for paper in papers]


def _heuristic_extract(paper: RawPaper) -> PaperRecord:
    abstract = paper.abstract.lower()
    trick_signals: list[str] = []
    missing: list[str] = []
    reusable: list[str] = []

    if "heavy tuning" in abstract or "post-processing" in abstract or "prompt ensembling" in abstract:
        trick_signals.append("性能依赖重调参或后处理")
    if "single benchmark" in abstract:
        trick_signals.append("验证集中在单一 benchmark")
    if "limited baseline" in abstract:
        trick_signals.append("baseline 可能未被等强度调优")
    if "robustness" in abstract and "do not" in abstract:
        missing.append("缺少 robustness 验证")
    if "transfer" in abstract and "do not" in abstract:
        missing.append("缺少跨数据集迁移验证")
    if "fairness" in abstract or "calibration" in abstract:
        missing.append("缺少 fairness 或 calibration 检查")
    if "routing" in abstract:
        reusable.append("routing 机制可能迁移到 benchmark 之外的设定")
    if "compression" in abstract:
        reusable.append("效率导向设计可迁移到低资源设定")

    return PaperRecord(
        paper_id=paper.paper_id,
        title=paper.title,
        task="computer vision",
        benchmark_dataset=paper.candidate_benchmarks or ["unspecified"],
        metric=["top-1", "mAP"] if paper.candidate_benchmarks else ["unspecified"],
        baseline=paper.candidate_baselines or ["unspecified baseline"],
        claimed_gain="在选定 benchmark 上报告了榜单增益",
        method_design="; ".join(reusable) if reusable else "任务定向调优与优化策略",
        trick_signals=trick_signals or ["需要进一步验证是否存在 trick 成分"],
        fairness_risk="中等" if trick_signals else "低",
        limitation=missing or ["验证范围有限"],
        missing_evaluation=missing or ["缺少更广泛验证"],
        novelty_related_work=["需要进一步检索已有近似批评或对照工作"],
        reusable_design_idea=reusable or ["其中的适配策略可能具有迁移价值"],
        evidence_spans=[EvidenceSpan(source_paper_id=paper.paper_id, field_name="abstract", snippet=paper.abstract[:240])],
        confidence=0.62,
    )


def _llm_extract(paper: RawPaper, llm: LLMClient) -> PaperRecord:
    prompt = EXTRACTOR_USER_TEMPLATE.format(
        title=paper.title,
        abstract=paper.abstract,
        venue=paper.venue,
        year=paper.year,
        benchmarks=paper.candidate_benchmarks,
        baselines=paper.candidate_baselines,
    )
    data = llm.chat_json(system=EXTRACTOR_SYSTEM_PROMPT, prompt=prompt)
    strength = critique_strength_for_tier(paper.evidence_tier)
    trick_signals = [critique_phrase(strength, item) for item in _as_list(data.get("trick_signals"))] if strength != "weak" else [critique_phrase(strength, item) for item in _as_list(data.get("trick_signals"))[:1]]
    limitations = [critique_phrase(strength, item) for item in _as_list(data.get("limitation"))]
    missing_eval = [critique_phrase(strength, item) for item in _as_list(data.get("missing_evaluation"))]
    return PaperRecord(
        paper_id=paper.paper_id,
        title=paper.title,
        task=_as_str(data.get("task"), default="unspecified"),
        benchmark_dataset=_as_list(data.get("benchmark_dataset")),
        metric=_as_list(data.get("metric")),
        baseline=_as_list(data.get("baseline")),
        claimed_gain=_as_str(data.get("claimed_gain")),
        method_design=_as_str(data.get("method_design")),
        trick_signals=trick_signals,
        fairness_risk=_as_str(data.get("fairness_risk"), default="unknown"),
        limitation=limitations,
        missing_evaluation=missing_eval,
        novelty_related_work=_as_list(data.get("novelty_related_work")),
        reusable_design_idea=_as_list(data.get("reusable_design_idea")),
        evidence_spans=[EvidenceSpan(source_paper_id=paper.paper_id, field_name="abstract", snippet=paper.abstract[:240])],
        confidence=_as_float(data.get("confidence"), default=0.5),
    )


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    return []


def _as_str(value: Any, *, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text or default


def _as_float(value: Any, *, default: float = 0.5) -> float:
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    if isinstance(value, str):
        stripped = value.strip()
        mapping = {"高": 0.85, "较高": 0.75, "中": 0.55, "中等": 0.55, "一般": 0.5, "较低": 0.35, "低": 0.25}
        if stripped in mapping:
            return mapping[stripped]
        try:
            return max(0.0, min(1.0, float(stripped)))
        except ValueError:
            for key, mapped in mapping.items():
                if key in stripped:
                    return mapped
    return default
