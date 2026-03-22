from __future__ import annotations

import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

import certifi

from research_scout.llm import LLMClient
from research_scout.models import QueryPlan, RawPaper
from research_scout.paper_policy import screen_raw_paper
from research_scout.utils import safe_text

USER_AGENT = "research-scout-mvp/0.1"
ARXIV_ATOM_NS = "http://www.w3.org/2005/Atom"
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

ROLE_HINTS: dict[str, list[str]] = {
    "core_method": ["method", "framework", "cache", "caching", "diffusion", "acceleration", "inference", "decoding"],
    "benchmark_artifact": ["benchmark", "leaderboard", "post-processing", "prompt ensembling", "heavy tuning", "test-time", "single benchmark"],
    "evaluation_gap": ["lack", "missing", "without", "not evaluate", "robustness", "fairness", "transfer", "calibration", "ablation"],
    "transferable_mechanism": ["routing", "compression", "reuse", "reuse", "skip", "distill", "adapter", "memory"],
    "baseline_anchor": ["baseline", "compared with", "comparison", "reference", "benchmarking"],
    "negative_evidence": ["fails", "failure", "limitation", "negative", "collapse", "degenerate", "instability"],
}


@dataclass
class RetrievalDiagnostics:
    queries: list[str] = field(default_factory=list)
    inspiration_queries: list[str] = field(default_factory=list)
    source_hits: dict[str, int] = field(default_factory=dict)
    source_errors: dict[str, str] = field(default_factory=dict)
    candidates_before_filter: int = 0
    candidates_after_filter: int = 0
    domain_core_count: int = 0
    inspiration_count: int = 0
    rejected_titles: list[str] = field(default_factory=list)
    domain_core_titles: list[str] = field(default_factory=list)
    inspiration_titles: list[str] = field(default_factory=list)
    filter_reason: str = ""


RELEVANCE_SYSTEM = """
你是 RelevanceJudge。你的任务是判断一篇候选论文是否与用户研究问题真实相关。

规则：
1. 只输出 JSON。
2. 必须保守，不要因为少量关键词重合就判高相关。
3. 如果论文主题与目标领域明显不同，必须判低相关。
4. relevance_score 必须是 0.0 到 1.0 浮点数。
5. 如果用户问题明确要求 diffusion cache 之类具体领域，而论文只是一般 caching / online caching / buffer caching，请降分。

输出格式：
{
  "relevance_score": 0.0,
  "reason": "string"
}
""".strip()


def _http_get_text(url: str, *, timeout: int = 30, context: ssl.SSLContext | None = None) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json, application/xml, text/xml, */*"})
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        return response.read().decode("utf-8")


def _fetch_json(url: str) -> dict:
    return json.loads(_http_get_text(url, timeout=30, context=SSL_CONTEXT))


def search_semantic_scholar_query(query: str, *, limit: int = 6) -> list[RawPaper]:
    encoded = urllib.parse.quote(query)
    fields = urllib.parse.quote("title,abstract,year,venue,url,citationCount")
    url = (
        "https://api.semanticscholar.org/graph/v1/paper/search"
        f"?query={encoded}&limit={limit}&fields={fields}"
    )
    data = _fetch_json(url)
    results: list[RawPaper] = []
    for item in data.get("data", []):
        abstract = item.get("abstract") or ""
        results.append(
            RawPaper(
                paper_id=str(item.get("paperId", item.get("url", item.get("title", "")))),
                title=item.get("title", "Untitled"),
                abstract=abstract,
                year=item.get("year"),
                venue=item.get("venue", ""),
                url=item.get("url", ""),
                citation_count=item.get("citationCount"),
                candidate_benchmarks=_guess_benchmarks(abstract),
                candidate_baselines=_guess_baselines(abstract),
                source="semantic_scholar",
            )
        )
    return results


def search_openalex_query(query: str, *, limit: int = 4) -> list[RawPaper]:
    encoded = urllib.parse.quote(query)
    url = f"https://api.openalex.org/works?search={encoded}&per-page={limit}"
    data = _fetch_json(url)
    results: list[RawPaper] = []
    for item in data.get("results", []):
        abstract = _invert_openalex_abstract(item.get("abstract_inverted_index") or {})
        venue = _extract_openalex_venue(item)
        results.append(
            RawPaper(
                paper_id=str(item.get("id", "")),
                title=item.get("title", "Untitled"),
                abstract=abstract,
                year=item.get("publication_year"),
                venue=venue,
                url=item.get("id", ""),
                citation_count=item.get("cited_by_count"),
                candidate_benchmarks=_guess_benchmarks(abstract),
                candidate_baselines=_guess_baselines(abstract),
                source="openalex",
            )
        )
    return results


def search_arxiv_query(query: str, *, limit: int = 4) -> list[RawPaper]:
    encoded = urllib.parse.quote("all:" + query)
    url = f"http://export.arxiv.org/api/query?search_query={encoded}&start=0&max_results={limit}&sortBy=relevance&sortOrder=descending"
    root = _fetch_arxiv_atom(url)
    results: list[RawPaper] = []
    for entry in root.findall(f"{{{ARXIV_ATOM_NS}}}entry"):
        title = (entry.findtext(f"{{{ARXIV_ATOM_NS}}}title", default="") or "").strip().replace("\n", " ")
        abstract = (entry.findtext(f"{{{ARXIV_ATOM_NS}}}summary", default="") or "").strip().replace("\n", " ")
        paper_id = (entry.findtext(f"{{{ARXIV_ATOM_NS}}}id", default="") or "").strip()
        year = None
        published = entry.findtext(f"{{{ARXIV_ATOM_NS}}}published", default="") or ""
        if len(published) >= 4 and published[:4].isdigit():
            year = int(published[:4])
        results.append(
            RawPaper(
                paper_id=paper_id,
                title=title,
                abstract=abstract,
                year=year,
                venue="arXiv",
                url=paper_id,
                candidate_benchmarks=_guess_benchmarks(abstract),
                candidate_baselines=_guess_baselines(abstract),
                source="arxiv",
            )
        )
    return results


def _fetch_arxiv_atom(url: str) -> ET.Element:
    last_error: Exception | None = None
    for attempt in (1, 2):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/atom+xml"})
            with urllib.request.urlopen(request, timeout=30, context=SSL_CONTEXT) as response:
                return ET.fromstring(response.read())
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 429 and attempt == 1:
                time.sleep(5)
                continue
            raise
        except (urllib.error.URLError, OSError, ET.ParseError) as exc:
            last_error = exc
            if attempt == 1:
                time.sleep(2)
                continue
            raise
    raise RuntimeError(f"arXiv fetch failed: {last_error}")


def retrieve_papers(
    plan: QueryPlan,
    *,
    queries: list[str] | None = None,
    inspiration_queries: list[str] | None = None,
    llm: LLMClient | None = None,
    max_papers: int = 10,
    mock: bool = False,
) -> tuple[list[RawPaper], list[RawPaper], RetrievalDiagnostics]:
    if mock:
        mock_candidates = _mock_papers(plan)
        mock_core, mock_inspiration = _bucket_papers(mock_candidates, plan.question)
        diagnostics = RetrievalDiagnostics(
            queries=queries or [plan.question],
            inspiration_queries=inspiration_queries or [],
            source_hits={"mock": len(mock_candidates)},
            candidates_before_filter=len(mock_candidates),
            candidates_after_filter=len(mock_core) + len(mock_inspiration),
            domain_core_count=len(mock_core),
            inspiration_count=len(mock_inspiration),
            domain_core_titles=[paper.title for paper in mock_core],
            inspiration_titles=[paper.title for paper in mock_inspiration],
        )
        return mock_core, mock_inspiration, diagnostics

    search_queries = [item.strip() for item in (queries or [" ".join(plan.keywords[:6]).strip()]) if item.strip()]
    idea_queries = [item.strip() for item in (inspiration_queries or []) if item.strip()]
    diagnostics = RetrievalDiagnostics(queries=search_queries, inspiration_queries=idea_queries)
    collected: list[RawPaper] = []

    for query, mode in [(item, "core") for item in search_queries[:5]] + [(item, "inspiration") for item in idea_queries[:3]]:
        for source_name, fn, limit in [
            ("semantic_scholar", search_semantic_scholar_query, 6 if mode == "core" else 4),
            ("arxiv", search_arxiv_query, 4),
            ("openalex", search_openalex_query, 4),
        ]:
            try:
                results = fn(query, limit=limit)
                annotated = [_annotate_retrieval_hit(item, query=query, question=plan.question, mode=mode) for item in results]
                diagnostics.source_hits[source_name] = diagnostics.source_hits.get(source_name, 0) + len(annotated)
                collected.extend(annotated)
            except Exception as exc:
                diagnostics.source_errors[source_name] = safe_text(str(exc), limit=120)

    dedup = _deduplicate(collected)
    diagnostics.candidates_before_filter = len(dedup)
    relevant = _filter_relevant_papers(dedup, search_queries + idea_queries, question=plan.question, llm=llm)
    core_papers, inspiration_papers = _bucket_papers(relevant, plan.question)
    diagnostics.candidates_after_filter = len(relevant)
    diagnostics.domain_core_count = len(core_papers)
    diagnostics.inspiration_count = len(inspiration_papers)
    diagnostics.domain_core_titles = [paper.title for paper in core_papers[:20]]
    diagnostics.inspiration_titles = [paper.title for paper in inspiration_papers[:20]]
    diagnostics.rejected_titles = [paper.title for paper in dedup if paper.title not in {item.title for item in relevant}][:20]
    diagnostics.filter_reason = "query rewrite + relevance scoring + paper role tagging + domain/inspiration bucketing"
    return core_papers[:max_papers], inspiration_papers[:max_papers], diagnostics


def _bucket_papers(papers: list[RawPaper], question: str) -> tuple[list[RawPaper], list[RawPaper]]:
    if not papers:
        return [], []
    core: list[RawPaper] = []
    inspiration: list[RawPaper] = []
    for paper in papers:
        screened = screen_raw_paper(paper)
        if screened.paper_state == "accepted_core":
            core.append(screened)
        elif screened.paper_state == "inspiration_only":
            inspiration.append(screened)
    return core, inspiration


def _annotate_retrieval_hit(paper: RawPaper, *, query: str, question: str, mode: str) -> RawPaper:
    role = _infer_paper_role(paper, question)
    paper.retrieval_query = query
    paper.paper_role = role
    paper.retrieval_reason = _paper_role_reason(paper, role=role, mode=mode)
    return paper


def _infer_paper_role(paper: RawPaper, question: str) -> str:
    text = f"{paper.title} {paper.abstract}".lower()
    scores: dict[str, int] = {key: 0 for key in ROLE_HINTS}
    for role, hints in ROLE_HINTS.items():
        scores[role] = sum(1 for hint in hints if hint in text)

    if "diffusion" in question.lower() and "cache" in question.lower():
        if "diffusion" in text and any(term in text for term in ["cache", "caching", "cached", "reuse"]):
            scores["core_method"] += 3
        elif any(term in text for term in ["reuse", "acceleration", "skip", "memory"]):
            scores["transferable_mechanism"] += 2

    if any(term in text for term in ["robustness", "fairness", "calibration", "transfer"]) and any(term in text for term in ["missing", "lack", "without", "not evaluate"]):
        scores["evaluation_gap"] += 2
    if any(term in text for term in ["heavy tuning", "post-processing", "prompt ensembling", "single benchmark"]):
        scores["benchmark_artifact"] += 2

    best_role = max(scores.items(), key=lambda item: item[1])[0]
    return best_role if scores[best_role] > 0 else "core_method"


def _paper_role_reason(paper: RawPaper, *, role: str, mode: str) -> str:
    title = paper.title.lower()
    abstract = paper.abstract.lower()
    reasons: list[str] = []
    if role == "core_method":
        reasons.append("标题或摘要直接包含方法主轴")
    elif role == "benchmark_artifact":
        reasons.append("摘要里有 benchmark / tuning / post-processing 风险信号")
    elif role == "evaluation_gap":
        reasons.append("摘要暴露出 missing evaluation 或 fairness/robustness 缺口")
    elif role == "transferable_mechanism":
        reasons.append("存在可迁移机制，如 reuse / routing / compression / skip")
    elif role == "baseline_anchor":
        reasons.append("适合作为 baseline 或 reference anchor")
    elif role == "negative_evidence":
        reasons.append("包含 failure / limitation / instability 类信号")
    if "diffusion" in title or "diffusion" in abstract:
        reasons.append("与 diffusion 语义接近")
    if any(term in abstract for term in ["cache", "caching", "cached", "reuse"]):
        reasons.append("与 cache/reuse 机制接近")
    if mode == "inspiration":
        reasons.append("来自 inspiration query，用于补充机制或评测视角")
    return "；".join(dict.fromkeys(reasons))[:180] or "检索命中且与问题存在语义关联"


def _filter_relevant_papers(papers: list[RawPaper], queries: list[str], *, question: str, llm: LLMClient | None = None) -> list[RawPaper]:
    if not papers:
        return []
    scored: list[tuple[float, RawPaper]] = []
    for paper in papers:
        score = _heuristic_relevance_score(paper, queries, question=question)
        if llm is not None and not llm.mock and 0.15 <= score <= 0.7:
            try:
                score = max(score, _llm_relevance_score(paper, queries, llm))
            except Exception:
                pass
        paper.relevance_score = round(score, 3)
        if score >= 0.35:
            if not paper.retrieval_reason:
                paper.retrieval_reason = "通过 relevance filter"
            scored.append((score, paper))
    scored.sort(key=lambda item: (item[0], item[1].citation_count or 0, item[1].year or 0), reverse=True)
    return [paper for _, paper in scored]


def _heuristic_relevance_score(paper: RawPaper, queries: list[str], *, question: str) -> float:
    text = f"{paper.title} {paper.abstract}".lower()
    positive_terms = _extract_positive_terms(queries + [question])
    negative_terms = [
        "tax",
        "encryption",
        "cryptographic",
        "wealth",
        "materials",
        "mof",
        "soil",
        "intrusion",
        "v2x",
        "opencl",
        "aes",
    ]
    pos_hits = sum(1 for term in positive_terms if term in text)
    neg_hits = sum(1 for term in negative_terms if term in text)
    score = 0.16 * pos_hits - 0.22 * neg_hits
    if "diffusion" in text:
        score += 0.35
    if "cache" in text or "caching" in text or "cached" in text or "reuse" in text:
        score += 0.2
    if "video" in text and "diffusion" in text:
        score += 0.12
    if "inference" in text or "acceleration" in text or "generation" in text:
        score += 0.08
    if paper.paper_role == "core_method":
        score += 0.08
    elif paper.paper_role in {"evaluation_gap", "benchmark_artifact", "transferable_mechanism"}:
        score += 0.04
    if "online caching" in text or "buffer caching" in text or "l2 cache" in text or "spec2000" in text:
        score -= 0.18
    if "diffusion" in question.lower() and "cache" in question.lower() and "diffusion" not in text:
        score -= 0.12
    return max(0.0, min(1.0, score))


def _llm_relevance_score(paper: RawPaper, queries: list[str], llm: LLMClient) -> float:
    prompt = (
        f"用户检索 query: {queries}\n"
        f"候选论文标题: {paper.title}\n"
        f"候选论文摘要: {paper.abstract[:1200]}\n\n"
        "请判断该论文是否真的与目标研究问题相关。"
    )
    data = llm.chat_json(system=RELEVANCE_SYSTEM, prompt=prompt)
    try:
        value = float(data.get("relevance_score", 0.0))
    except Exception:
        value = 0.0
    return max(0.0, min(1.0, value))


def _extract_positive_terms(queries: list[str]) -> list[str]:
    tokens: list[str] = []
    for query in queries:
        for token in re.split(r"[^a-zA-Z0-9\-]+", query.lower()):
            if len(token) >= 4 and token not in {"which", "research", "benchmark", "benchmarks", "trick", "sota", "gains", "tested", "ideas", "what", "could", "analysis", "future", "directions"}:
                tokens.append(token)
    return list(dict.fromkeys(tokens))


def _deduplicate(papers: list[RawPaper]) -> list[RawPaper]:
    seen: dict[str, RawPaper] = {}
    for paper in papers:
        key = paper.title.strip().lower()
        if not key:
            continue
        current = seen.get(key)
        if current is None or (paper.citation_count or 0) > (current.citation_count or 0):
            seen[key] = paper
    return list(seen.values())


def _extract_openalex_venue(item: dict[str, Any]) -> str:
    primary = item.get("primary_location") or {}
    source = primary.get("source") or {}
    venue = str(source.get("display_name") or "").strip()
    if venue:
        return venue
    return safe_text(json.dumps(primary, ensure_ascii=False), limit=80)


def _invert_openalex_abstract(index: dict) -> str:
    if not index:
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in index.items():
        for position in positions:
            positioned.append((position, word))
    return " ".join(word for _, word in sorted(positioned))


def _guess_benchmarks(text: str) -> list[str]:
    candidates = ["ImageNet", "COCO", "CIFAR", "GLUE", "MSRVTT", "Kinetics", "LaSOT", "MMLU"]
    return [item for item in candidates if item.lower() in text.lower()]


def _guess_baselines(text: str) -> list[str]:
    hits: list[str] = []
    for marker in ["baseline", "comparison", "compared with", "strong baseline", "previous method"]:
        if marker in text.lower():
            hits.append(marker)
    return hits


def _mock_papers(plan: QueryPlan) -> list[RawPaper]:
    base = plan.question
    return [
        RawPaper(
            paper_id="mock-1",
            title="TeaCache-Style Timestep-Aware Caching for Video Diffusion Inference",
            abstract=(
                "We accelerate video diffusion inference with timestep-aware feature caching and selective reuse. "
                "Results focus on one primary benchmark and one model family. "
                "Cross-model validation and robustness checks are missing."
            ),
            year=2025,
            venue="CVPR",
            url="https://example.org/mock-1",
            citation_count=42,
            candidate_benchmarks=["VBench"],
            candidate_baselines=["Open-Sora-Plan"],
            source="mock",
            retrieval_query=base,
            retrieval_reason="mock diffusion cache core paper",
            relevance_score=0.76,
            paper_role="core_method",
        ),
        RawPaper(
            paper_id="mock-2",
            title="Token Pruning with Cache Reuse for Stable Diffusion Acceleration",
            abstract=(
                "We combine token pruning and cache reuse to speed up Stable Diffusion inference. "
                "The method reports strong speedups on one benchmark metric but omits fairness, calibration, and cross-setting validation."
            ),
            year=2024,
            venue="ICCV",
            url="https://example.org/mock-2",
            citation_count=17,
            candidate_benchmarks=["ImageReward"],
            candidate_baselines=["diffusers baseline"],
            source="mock",
            retrieval_query=base,
            retrieval_reason="mock diffusion cache paper with evaluation gaps",
            relevance_score=0.72,
            paper_role="core_method",
        ),
        RawPaper(
            paper_id="mock-3",
            title=f"Survey Signals for Diffusion Cache Acceleration under {base}",
            abstract=(
                "A review of diffusion cache acceleration methods highlights benchmark concentration, under-reported ablations, "
                "missing cross-model validation, and limited fairness checks across settings."
            ),
            year=2026,
            venue="arXiv",
            url="https://example.org/mock-3",
            citation_count=3,
            candidate_benchmarks=["VBench", "ImageReward"],
            candidate_baselines=["baseline"],
            source="mock",
            retrieval_query=base,
            retrieval_reason="mock survey / baseline anchor paper in target domain",
            relevance_score=0.66,
            paper_role="baseline_anchor",
        ),
    ]
