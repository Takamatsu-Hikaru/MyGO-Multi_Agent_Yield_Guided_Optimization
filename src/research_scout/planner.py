from __future__ import annotations

import json
from research_scout.llm import LLMClient
from research_scout.models import QueryPlan


def build_query_plan(question: str, *, mode: str = "mixed") -> QueryPlan:
    lowered = question.lower()
    focus = "mixed"
    if "benchmark" in lowered or "dataset" in lowered:
        focus = "benchmark"
    elif "missing" in lowered or "limitation" in lowered:
        focus = "missing_spot"
    elif "sota" in lowered or "baseline" in lowered or "trick" in lowered:
        focus = "sota"

    keywords = [token.strip(",.?()[]{}") for token in question.replace("\n", " ").split() if len(token.strip(",.?()[]{}")) > 2]
    return QueryPlan(
        question=question,
        focus=focus,
        keywords=keywords[:12],
        time_range="last 5 years",
        mode=mode,
        retrieval_constraints={"max_year_gap": 5, "prefer_benchmark_mentions": True},
    )


QUERY_REWRITE_SYSTEM = """
你是 QueryRewriteAgent。你的任务是把用户的研究问题改写成适合学术数据库检索的英文 query 集合。

规则：
1. 只输出 JSON。
2. 必须使用英文 query，不要输出中文 query。
3. query 要短、学术化、适合 arXiv / Semantic Scholar / OpenAlex。
4. 不要把问题泛化成更宽的邻近领域；如果用户给了明确领域词，必须保留。
5. 如果用户问题里同时包含两个核心领域词，例如 diffusion 和 cache，则前 4 条 query 中至少 3 条必须同时包含这两个词。
6. 第一条 query 必须是最核心、最短的主 query。
7. 不要输出 stopwords 主导的句子。
8. 不要编造不存在的新术语。
9. 不要把具体问题改写成 learned caching、caching policies、online caching 这类更泛的词，除非原问题就是这个主题。
10. 可以加入 1 到 2 条 cross-domain inspiration query，但必须单独放在 inspiration_queries 中，不能混进主 queries。

输出格式：
{
  "queries": ["string", "string", "string", "string"],
  "inspiration_queries": ["string"],
  "rationale": "string"
}

要求：
- queries 至少 4 条，最多 6 条
- inspiration_queries 最多 2 条
- 如果用户问题中出现 diffusion cache / diffusion caching / cache for diffusion 之类表达，queries 必须优先围绕：
  - diffusion cache
  - diffusion inference cache
  - video diffusion cache
  - approximate cache for diffusion
  - diffusion acceleration cache
- rationale 必须简短说明为什么这样写，但不要长篇解释
""".strip()


def generate_search_queries(question: str, llm: LLMClient) -> tuple[list[str], list[str], str]:
    if llm.mock:
        queries = _heuristic_queries(question)
        return queries, _heuristic_inspiration_queries(question), "mock heuristic queries"

    prompt = (
        f"用户问题：{question}\n\n"
        "请将其改写为适合学术文献检索的英文 query 集合。"
        "主 queries 必须尽量贴住用户原始领域，不要擅自泛化到更宽的问题。"
    )
    data = llm.chat_json(system=QUERY_REWRITE_SYSTEM, prompt=prompt)
    queries = _clean_queries(data.get("queries", []))
    inspiration_queries = _clean_queries(data.get("inspiration_queries", []))
    if not queries:
        queries = _heuristic_queries(question)
    if not inspiration_queries:
        inspiration_queries = _heuristic_inspiration_queries(question)

    queries = _enforce_domain_constraints(question, queries)
    inspiration_queries = [item for item in inspiration_queries if item not in queries][:2]
    return queries[:6], inspiration_queries[:2], str(data.get("rationale", ""))


def _clean_queries(values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    cleaned: list[str] = []
    for item in values:
        text = str(item).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def _enforce_domain_constraints(question: str, queries: list[str]) -> list[str]:
    lowered = question.lower()
    if "diffusion" in lowered and "cache" in lowered:
        must_have = [
            "diffusion cache",
            "diffusion inference cache",
            "video diffusion cache",
            "approximate cache for diffusion models",
            "diffusion acceleration cache",
        ]
        fixed: list[str] = []
        for item in queries:
            text = item.strip()
            if text and text not in fixed:
                fixed.append(text)
        both_terms = [item for item in fixed if "diffusion" in item.lower() and "cache" in item.lower()]
        for item in must_have:
            if len(both_terms) >= 4:
                break
            if item not in fixed:
                fixed.append(item)
                both_terms.append(item)
        fixed = [item for item in fixed if not _looks_too_generic_for_diffusion_cache(item)]
        return fixed[:6]
    return queries[:6]


def _looks_too_generic_for_diffusion_cache(query: str) -> bool:
    lowered = query.lower()
    generic_only = ["learned caching", "caching policies", "online caching", "cache replacement"]
    return any(term in lowered for term in generic_only) and not ("diffusion" in lowered and "cache" in lowered)


def _heuristic_queries(question: str) -> list[str]:
    lowered = question.lower()
    queries: list[str] = []
    if "diffusion" in lowered and "cache" in lowered:
        queries.extend([
            "diffusion cache",
            "diffusion inference cache",
            "video diffusion cache",
            "approximate cache for diffusion models",
            "diffusion acceleration cache",
            "diffusion cache benchmark baseline",
        ])
    else:
        tokens = [token.strip(",.?()[]{}") for token in lowered.split() if len(token.strip(",.?()[]{}")) > 3]
        base = " ".join(tokens[:4]).strip()
        if base:
            queries.append(base)
            queries.append(base + " benchmark")
            queries.append(base + " baseline evaluation")
    return list(dict.fromkeys(queries))[:6]


def _heuristic_inspiration_queries(question: str) -> list[str]:
    lowered = question.lower()
    if "diffusion" in lowered and "cache" in lowered:
        return [
            "content-aware caching for generative models",
            "learning-augmented caching systems",
        ]
    return []
