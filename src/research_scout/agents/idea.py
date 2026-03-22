from __future__ import annotations

import json

from research_scout.llm import LLMClient
from research_scout.models import CandidateIdea, PaperRecord, RepoContext
from research_scout.trace import TraceRecorder
from research_scout.utils import slugify


IDEA_DISCOVERER_SYSTEM_PROMPT = """
你是 IdeaAgent。

你的职责是基于研究问题、结构化论文记录和 repo context，提出可实现、可打补丁、可快速验证的优化方向。

输出重点必须是：
- 算法机制
- 架构修改
- 缓存 / 复用 / 预测 / 选择性重算策略
- 面向目标仓库的最小实现方案

不要把以下内容作为主要输出：
- benchmark repair
- fairness audit
- 纯评测缺口
- 纯 rebuttal
- 只有批评、没有实现路径的 reviewer 式建议

每个 candidate idea 必须回答：
1. 具体改什么机制
2. 相对 supporting papers 的新增信息是什么
3. 依赖什么关键假设
4. repo 里最可能改哪些位置
5. 最小实验怎么跑
6. 最大失败风险是什么

如果证据不足，就把想法收紧成更小、更保守、更容易验证的版本。

你必须只输出一个 JSON 对象。
""".strip()


class IdeaAgent:
    def __init__(self, llm: LLMClient, trace: TraceRecorder) -> None:
        self.llm = llm
        self.trace = trace

    def run(
        self,
        *,
        question: str,
        records: list[PaperRecord],
        inspiration_records: list[PaperRecord] | None = None,
        repo_context: RepoContext | None = None,
        max_ideas: int = 8,
    ) -> list[CandidateIdea]:
        self.trace.heading("idea discoverer")
        if self.llm.mock:
            ideas = self._heuristic_ideas(
                question,
                records,
                inspiration_records or [],
                repo_context=repo_context,
                max_ideas=max_ideas,
            )
        else:
            ideas = self._llm_ideas(
                question,
                records,
                inspiration_records or [],
                repo_context=repo_context,
                max_ideas=max_ideas,
            )
        self.trace.json_block("Idea agent candidates", ideas)
        return ideas

    def _llm_ideas(
        self,
        question: str,
        records: list[PaperRecord],
        inspiration_records: list[PaperRecord],
        *,
        repo_context: RepoContext | None,
        max_ideas: int,
    ) -> list[CandidateIdea]:
        prompt = self._build_prompt(
            question,
            records,
            inspiration_records,
            repo_context=repo_context,
            max_ideas=max_ideas,
        )
        data = self.llm.chat_json(system=IDEA_DISCOVERER_SYSTEM_PROMPT, prompt=prompt)
        ideas_payload = data.get("ideas", []) if isinstance(data, dict) else []
        ideas: list[CandidateIdea] = []

        for index, item in enumerate(ideas_payload, start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            if not title:
                continue
            support = _string_list(item.get("supporting_paper_ids"))
            touchpoints = _string_list(item.get("code_touchpoints"))
            idea_type = str(item.get("idea_type", "")).strip() or "optimizer_patch"
            ideas.append(
                CandidateIdea(
                    idea_id=f"idea-opt-{index}-{slugify(title)[:18]}",
                    parent_idea_id=None,
                    idea_type=idea_type,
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
                        "diversity_value": _bounded_float(item.get("diversity_value"), 0.72),
                        "evolve_readiness": _bounded_float(item.get("evolve_readiness"), 0.78),
                    },
                    natural_language_summary={
                        "one_line_summary": str(item.get("one_line_summary", "")).strip() or title,
                        "why_it_matters": str(item.get("why_it_matters", "")).strip()
                        or str(item.get("expected_value", "")).strip(),
                        "source_agent": "idea_agent",
                        "code_touchpoints": ", ".join(touchpoints),
                    },
                    evidence_links=list(dict.fromkeys([*support, *touchpoints])),
                )
            )
            if len(ideas) >= max_ideas:
                break

        return ideas or self._heuristic_ideas(
            question,
            records,
            inspiration_records,
            repo_context=repo_context,
            max_ideas=max_ideas,
        )

    def _heuristic_ideas(
        self,
        question: str,
        records: list[PaperRecord],
        inspiration_records: list[PaperRecord],
        *,
        repo_context: RepoContext | None,
        max_ideas: int,
    ) -> list[CandidateIdea]:
        if not records:
            return []

        ideas: list[CandidateIdea] = []
        primary = records[0]
        secondary = records[1] if len(records) > 1 else records[0]

        templates = [
            self._adaptive_routing_idea(question, primary, repo_context=repo_context),
            self._hybrid_predictor_idea(question, primary, secondary, repo_context=repo_context),
            self._staleness_refresh_idea(question, primary, repo_context=repo_context),
            self._repo_specific_patch_idea(question, primary, suffix=4, repo_context=repo_context),
        ]

        for offset, record in enumerate(records[1:], start=5):
            templates.append(self._repo_specific_patch_idea(question, record, suffix=offset, repo_context=repo_context))
        for offset, record in enumerate(inspiration_records[:2], start=len(templates) + 1):
            templates.append(self._inspiration_patch_idea(question, record, suffix=offset, repo_context=repo_context))

        seen_titles: set[str] = set()
        for idea in templates:
            if idea.title in seen_titles:
                continue
            seen_titles.add(idea.title)
            ideas.append(idea)
            if len(ideas) >= max_ideas:
                break
        return ideas

    def _adaptive_routing_idea(
        self,
        question: str,
        record: PaperRecord,
        *,
        repo_context: RepoContext | None,
    ) -> CandidateIdea:
        mechanism = _best_mechanism(record)
        touchpoint = _best_code_touchpoint(repo_context)
        target = record.benchmark_dataset[0] if record.benchmark_dataset else question
        return CandidateIdea(
            idea_id="idea-opt-1-adaptive-routing",
            parent_idea_id=None,
            idea_type="adaptive_routing",
            title="加入自适应 reuse / recompute / forecast 路由",
            core_claim="不要固定使用单一缓存或预测策略，而是根据轻量信号在 reuse、forecast 和 recompute 之间动态切换。",
            mechanism=f"以 {mechanism} 为信号源，加入 lightweight router 决定当前 block 或 timestep 该复用、预测还是重算。",
            target_setting=target,
            supporting_paper_ids=[record.paper_id],
            counterevidence_paper_ids=[],
            why_novel="不是简单复刻单篇论文，而是把已有缓存或预测机制升成一个 repo 内可落地的选择器。",
            why_now="TaylorSeer 一类代码库天然有 forecast hook，最适合插入低侵入路由逻辑。",
            expected_value="比固定策略更稳，能在简单样本上多复用，在困难样本上少犯质量错误。",
            minimal_test="固定 backbone 与采样器，只增加一个 lightweight route score，对比固定 forecast 和固定 recompute 两个控制组。",
            open_risks=_take_risks(record, "路由信号可能不稳定，导致调度抖动。"),
            status="new",
            scores={"diversity_value": 0.82, "evolve_readiness": 0.84},
            natural_language_summary={
                "one_line_summary": "用一个轻量路由器决定何时复用、何时预测、何时重算。",
                "why_it_matters": "这是最符合 TaylorSeer 代码结构的增量式升级路径。",
                "source_agent": "idea_agent",
                "code_touchpoints": touchpoint,
            },
            evidence_links=list(dict.fromkeys([record.paper_id, touchpoint] if touchpoint else [record.paper_id])),
        )

    def _hybrid_predictor_idea(
        self,
        question: str,
        primary: PaperRecord,
        secondary: PaperRecord,
        *,
        repo_context: RepoContext | None,
    ) -> CandidateIdea:
        mech_a = _best_mechanism(primary)
        mech_b = _best_mechanism(secondary)
        touchpoint = _best_code_touchpoint(repo_context)
        target = primary.benchmark_dataset[0] if primary.benchmark_dataset else question
        return CandidateIdea(
            idea_id="idea-opt-2-hybrid-predictor",
            parent_idea_id=None,
            idea_type="hybrid_predictor",
            title="把缓存复用和多阶预测压成分级 predictor 池",
            core_claim="不要把 forecast 看成固定单招，而是做成 predictor pool，让系统在 reuse、低阶预测和高阶预测之间逐级升级。",
            mechanism=f"组合 {mech_a} 和 {mech_b}，构造分级 predictor pool，并用 cheap score 选择当前级别。",
            target_setting=target,
            supporting_paper_ids=list(dict.fromkeys([primary.paper_id, secondary.paper_id])),
            counterevidence_paper_ids=[],
            why_novel="核心不是拼论文，而是把多个近邻机制变成可选 predictor 池，直接服务于 TaylorSeer 的预测主线。",
            why_now="当前 literature 已经分别验证了 reuse 和 forecasting 的价值，缺的是在单仓库里做统一调度。",
            expected_value="可能在同样质量约束下进一步减少重算次数。",
            minimal_test="先只实现 3 级策略：direct reuse、first-order forecast、full recompute；再测单策略和分级策略的差异。",
            open_risks=_take_risks(primary, *secondary.trick_signals, "predictor 池过复杂会吃掉速度收益。"),
            status="new",
            scores={"diversity_value": 0.79, "evolve_readiness": 0.8},
            natural_language_summary={
                "one_line_summary": "把 reuse 和 forecast 统一成一个可选 predictor 池。",
                "why_it_matters": "这比单一开关更像真正的加速架构升级。",
                "source_agent": "idea_agent",
                "code_touchpoints": touchpoint,
            },
            evidence_links=list(dict.fromkeys([primary.paper_id, secondary.paper_id, touchpoint] if touchpoint else [primary.paper_id, secondary.paper_id])),
        )

    def _staleness_refresh_idea(
        self,
        question: str,
        record: PaperRecord,
        *,
        repo_context: RepoContext | None,
    ) -> CandidateIdea:
        touchpoint = _best_code_touchpoint(repo_context)
        target = record.benchmark_dataset[0] if record.benchmark_dataset else question
        return CandidateIdea(
            idea_id="idea-opt-3-staleness-refresh",
            parent_idea_id=None,
            idea_type="staleness_refresh",
            title="加入 feature staleness 估计与选择性刷新",
            core_claim="缓存失效不是二元事件，应显式估计 stale 程度，并只刷新最容易过期的部分。",
            mechanism="在现有 cache / forecast 逻辑前插入 staleness score，对高 stale block 或 token 做 selective refresh。",
            target_setting=target,
            supporting_paper_ids=[record.paper_id],
            counterevidence_paper_ids=[],
            why_novel="比固定周期刷新或整块重算更细粒度，且比全局 adaptive policy 更容易在仓库里先做出来。",
            why_now="TaylorSeer 的 forecast 质量本质受 stale accumulation 影响，先控 stale 最务实。",
            expected_value="有机会在基本不伤质量的前提下，把 refresh 成本压缩到局部。",
            minimal_test="先在 block 级别实现 stale score 和 selective refresh，不做更细粒度 token 版本；比较 wall-clock 和主质量指标。",
            open_risks=_take_risks(record, "staleness score 如果不准，会变成额外开销。"),
            status="new",
            scores={"diversity_value": 0.77, "evolve_readiness": 0.83},
            natural_language_summary={
                "one_line_summary": "先估计 stale，再只刷新最该刷的部分。",
                "why_it_matters": "这是一个很像工程真解法的机制，不需要大改 backbone。",
                "source_agent": "idea_agent",
                "code_touchpoints": touchpoint,
            },
            evidence_links=list(dict.fromkeys([record.paper_id, touchpoint] if touchpoint else [record.paper_id])),
        )

    def _repo_specific_patch_idea(
        self,
        question: str,
        record: PaperRecord,
        *,
        suffix: int,
        repo_context: RepoContext | None,
    ) -> CandidateIdea:
        mechanism = _best_mechanism(record)
        touchpoint = _best_code_touchpoint(repo_context)
        repo_summary = _repo_summary(repo_context)
        target = record.benchmark_dataset[0] if record.benchmark_dataset else question
        return CandidateIdea(
            idea_id=f"idea-opt-{suffix}-{slugify(record.title)[:16]}",
            parent_idea_id=None,
            idea_type="repo_specific_patch",
            title=f"把 {record.title} 压成仓库内最小 patch 版本",
            core_claim=f"不要完整复刻 {record.title}，只保留最容易 graft 到当前 repo 的那一段 {mechanism} 逻辑。",
            mechanism=mechanism,
            target_setting=target,
            supporting_paper_ids=[record.paper_id],
            counterevidence_paper_ids=[],
            why_novel="新意不在 paper-level 新机制，而在于做出更轻、更贴近目标仓库的 patch 版本。",
            why_now=f"当前 repo 已经暴露出可改入口：{repo_summary}",
            expected_value="适合快速做 first signal，筛掉那些只能停留在论文摘要层的方向。",
            minimal_test="只改一个 patch site，只保留一个机制变量，跑最短路径的 baseline 对照。",
            open_risks=_take_risks(record, "可能只是 paper recipe 的局部片段，独立增益不够。"),
            status="new",
            scores={"diversity_value": 0.74, "evolve_readiness": 0.79},
            natural_language_summary={
                "one_line_summary": "把文献机制压成当前 repo 里的最小 patch。",
                "why_it_matters": "这比继续做抽象讨论更接近真正可用的优化循环。",
                "source_agent": "idea_agent",
                "code_touchpoints": touchpoint,
            },
            evidence_links=list(dict.fromkeys([record.paper_id, touchpoint] if touchpoint else [record.paper_id])),
        )

    def _inspiration_patch_idea(
        self,
        question: str,
        record: PaperRecord,
        *,
        suffix: int,
        repo_context: RepoContext | None,
    ) -> CandidateIdea:
        touchpoint = _best_code_touchpoint(repo_context)
        mechanism = _best_mechanism(record)
        return CandidateIdea(
            idea_id=f"idea-opt-{suffix}-{slugify(record.title)[:16]}",
            parent_idea_id=None,
            idea_type="inspiration_import",
            title=f"把灵感机制 {record.title} 限缩成可移植 patch",
            core_claim="只迁移一条相邻机制，不迁移整套设定，目标是增强当前 repo 的选择性重算或缓存刷新逻辑。",
            mechanism=mechanism,
            target_setting=question,
            supporting_paper_ids=[record.paper_id],
            counterevidence_paper_ids=[],
            why_novel="它不是 diffusion 原生方法，但可作为轻量控制器或调度器的结构灵感。",
            why_now="灵感机制最适合做成 repo 内的小控制器，而不是大规模重构。",
            expected_value="若有效，说明可以把相邻领域的调度思想引入 TaylorSeer 风格代码库。",
            minimal_test="只 graft 一个控制信号或选择规则，不动 backbone，不改训练协议。",
            open_risks=_take_risks(record, "跨领域机制可能与 diffusion dynamics 不匹配。"),
            status="new",
            scores={"diversity_value": 0.7, "evolve_readiness": 0.73},
            natural_language_summary={
                "one_line_summary": "把相邻领域机制收缩成一个小控制器 patch。",
                "why_it_matters": "这是引入新想法但保持低侵入的办法。",
                "source_agent": "idea_agent",
                "code_touchpoints": touchpoint,
            },
            evidence_links=list(dict.fromkeys([record.paper_id, touchpoint] if touchpoint else [record.paper_id])),
        )

    def _build_prompt(
        self,
        question: str,
        records: list[PaperRecord],
        inspiration_records: list[PaperRecord],
        *,
        repo_context: RepoContext | None,
        max_ideas: int,
    ) -> str:
        payload = [_record_payload(item) for item in records[:10]]
        inspiration_payload = [_record_payload(item) for item in inspiration_records[:4]]
        repo_payload = _repo_payload(repo_context)
        return (
            "请基于研究问题、结构化论文记录和 repo context 生成 implementation-oriented candidate ideas。\n"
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
            f"最多输出 {max_ideas} 个 idea。\n"
            "硬约束：\n"
            "- 大多数候选必须是算法 / 机制 / patch 方向。\n"
            "- 不要让 benchmark repair、纯评测问题、review 式批评主导输出。\n"
            "- 每个 idea 都应尽量绑定代码落点和最小实验。\n"
            "- 如果 repo context 不够强，要如实承认，不要编造调用链。\n\n"
            f"研究问题:\n{question}\n\n"
            f"领域论文记录:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
            f"灵感记录:\n{json.dumps(inspiration_payload, ensure_ascii=False, indent=2)}\n\n"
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
        "claimed_gain": record.claimed_gain,
        "method_design": record.method_design,
        "trick_signals": record.trick_signals,
        "missing_evaluation": record.missing_evaluation,
        "reusable_design_idea": record.reusable_design_idea,
        "confidence": record.confidence,
        "evidence_tier": record.evidence_tier,
    }


def _repo_payload(repo_context: RepoContext | None) -> dict[str, object]:
    if repo_context is None:
        return {"status": "missing", "notes": ["repo context unavailable before ideation"]}
    return {
        "status": repo_context.status,
        "repo_summary": repo_context.repo_summary,
        "entrypoints": [
            {
                "path": item.path,
                "symbol": item.symbol,
                "line_hint": item.line_hint,
                "evidence": item.evidence,
            }
            for item in repo_context.entrypoints[:6]
        ],
        "candidate_patch_sites": [
            {
                "path": item.path,
                "symbol": item.symbol,
                "line_hint": item.line_hint,
                "evidence": item.evidence,
            }
            for item in repo_context.candidate_patch_sites[:8]
        ],
        "available_metrics": repo_context.available_metrics[:6],
        "baseline_commands": repo_context.baseline_commands[:4],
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


def _repo_summary(repo_context: RepoContext | None) -> str:
    if repo_context is None:
        return "repo context unavailable"
    if repo_context.candidate_patch_sites:
        first = repo_context.candidate_patch_sites[0]
        return first.path if first.path else (first.symbol or "candidate patch site")
    if repo_context.entrypoints:
        first = repo_context.entrypoints[0]
        return first.path if first.path else (first.symbol or "entrypoint")
    return repo_context.status


def _best_mechanism(record: PaperRecord) -> str:
    if record.reusable_design_idea:
        return record.reusable_design_idea[0]
    if record.method_design:
        return record.method_design
    return record.title


def _take_risks(record: PaperRecord, *extra: str) -> list[str]:
    risks = list(dict.fromkeys([*record.trick_signals, *record.missing_evaluation, *extra]))
    return [item for item in risks if item][:5]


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
