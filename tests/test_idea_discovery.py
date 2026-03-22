from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from research_scout.agents.idea import IdeaAgent
from research_scout.agents.missing_spot import MissingSpotAgent
from research_scout.config import LLMConfig
from research_scout.llm import LLMClient
from research_scout.models import CodeLocation, EvidenceSpan, PaperRecord, RepoContext
from research_scout.repo_context import build_repo_context
from research_scout.trace import TraceRecorder


class IdeaDiscoveryTests(unittest.TestCase):
    def test_idea_agent_heuristics_stay_solution_oriented(self) -> None:
        idea_agent, _, record, repo_context = _build_agents_and_fixtures()
        ideas = idea_agent.run(
            question="How can we improve cache-based diffusion inference?",
            records=[record],
            inspiration_records=[],
            repo_context=repo_context,
            max_ideas=4,
        )
        self.assertTrue(ideas)
        self.assertTrue(all(item.natural_language_summary.get("source_agent") == "idea_agent" for item in ideas))
        self.assertTrue(all(item.idea_type not in {"evaluation_gap", "benchmark_repair", "rebuttal_probe", "minimal_test"} for item in ideas))
        self.assertTrue(any("src/pipeline.py" in item.evidence_links for item in ideas))

    def test_missing_spot_agent_produces_gap_candidates(self) -> None:
        _, missing_agent, record, repo_context = _build_agents_and_fixtures()
        ideas = missing_agent.discover(
            question="How can we improve cache-based diffusion inference?",
            records=[record],
            repo_context=repo_context,
            max_ideas=2,
        )
        self.assertTrue(ideas)
        self.assertTrue(all(item.natural_language_summary.get("source_agent") == "missing_spot_agent" for item in ideas))
        self.assertTrue(all(item.idea_type == "structural_gap" for item in ideas))
        self.assertTrue(all(item.supporting_paper_ids for item in ideas))

    def test_repo_context_includes_code_dossier_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "src").mkdir()
            (root / "src" / "pipeline.py").write_text(
                "class Pipeline:\\n"
                "    def run(self):\\n"
                "        cache_state = {}\\n"
                "        return self.forward(cache_state)\\n"
                "    def forward(self, cache_state):\\n"
                "        return cache_state\\n",
                encoding="utf-8",
            )
            context = build_repo_context(type("Req", (), {"repo_root": str(root), "focus_idea_ids": [], "user_hints": [], "known_entrypoints": []})(), [])
            self.assertEqual(context.status, "ready")
            self.assertTrue(context.code_reading_summary)
            self.assertTrue(context.call_chain_summaries)
            self.assertTrue(any(item.context_snippet for item in context.candidate_patch_sites + context.entrypoints))


def _build_agents_and_fixtures() -> tuple[IdeaAgent, MissingSpotAgent, PaperRecord, RepoContext]:
    llm = LLMClient(LLMConfig(mock=True))
    trace = TraceRecorder(Path(tempfile.mkdtemp()))
    idea_agent = IdeaAgent(llm, trace)
    missing_agent = MissingSpotAgent(llm, trace)
    record = PaperRecord(
        paper_id="paper-1",
        title="TeaCache",
        task="diffusion acceleration",
        benchmark_dataset=["VBench"],
        metric=["VBench score"],
        baseline=["Open-Sora-Plan"],
        claimed_gain="4.4x speedup",
        method_design="timestep-aware feature reuse",
        trick_signals=["peak speedup only"],
        fairness_risk="medium",
        limitation=["single model only"],
        missing_evaluation=["missing cross-model validation"],
        novelty_related_work=["feature caching"],
        reusable_design_idea=["adaptive timestep-aware cache reuse"],
        evidence_spans=[EvidenceSpan(source_paper_id="paper-1", field_name="abstract", snippet="cache reuse improves inference throughput")],
        confidence=0.82,
    )
    repo_context = RepoContext(
        repo_root="repo",
        status="ready",
        repo_summary="Found inference entrypoints and cache-related patch sites.",
        entrypoints=[CodeLocation(path="src/main.py", kind="entrypoint", symbol="def main()", line_hint="L1", context_snippet="def main(): run_pipeline()")],
        candidate_patch_sites=[CodeLocation(path="src/pipeline.py", kind="candidate_patch_site", symbol="class Pipeline", line_hint="L10", context_snippet="cache_state = maybe_reuse(prev_state)")],
        available_metrics=["vbench"],
        baseline_commands=["python src/main.py"],
        code_reading_summary=["Entrypoint src/main.py L1 def main(): run_pipeline()"],
        call_chain_summaries=["Call-chain hint: start from src/main.py and trace into src/pipeline.py where cache_state is reused."],
        baseline_path_summary=["Baseline path: `python src/main.py` likely enters src/main.py L1 and then reaches def main()."],
    )
    return idea_agent, missing_agent, record, repo_context


if __name__ == "__main__":
    unittest.main()
