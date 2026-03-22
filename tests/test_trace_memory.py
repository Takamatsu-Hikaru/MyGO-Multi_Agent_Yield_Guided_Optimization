from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from research_scout.memory import build_memory_context, build_memory_writeback_report, update_memory_store
from research_scout.models import Assessment, CandidateHypothesis, CandidateIdea, Critique, ReadinessDecision, ResultIngestion
from research_scout.trace import TraceRecorder
from research_scout.utils import read_json, read_text


class TraceAndMemoryTests(unittest.TestCase):
    def test_trace_recorder_emits_digest_and_preserves_resume_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            trace = TraceRecorder(run_dir)
            trace.heading("Stage One")
            trace.text("Question", "How to improve diffusion inference?")

            resumed = TraceRecorder(run_dir)
            resumed.heading("Stage Two")

            content = read_text(run_dir / "trace.md")
            self.assertIn("Stage One", content)
            self.assertIn("Stage Two", content)

            events = read_json(run_dir / "trace_events.json")
            digest = read_json(run_dir / "trace_digest.json")
            self.assertEqual(len(events), 3)
            self.assertEqual(digest["total_events"], 3)
            self.assertEqual(digest["recent_headings"], ["Stage One", "Stage Two"])

    def test_memory_writeback_dedupes_same_run(self) -> None:
        idea = CandidateIdea(
            idea_id="idea-1",
            parent_idea_id=None,
            idea_type="repo_specific_patch",
            title="Cache reuse patch",
            core_claim="A small cache reuse patch should improve throughput.",
            mechanism="cache reuse",
            target_setting="VBench",
            supporting_paper_ids=["paper-1"],
            minimal_test="Patch one cache path and compare with baseline.",
            evidence_links=["src/pipeline.py"],
            open_risks=["Needs sanity check"],
        )
        hypothesis = CandidateHypothesis(
            hypothesis_id="hyp-1",
            source_idea_id="idea-1",
            observed_pattern="Cache reuse lowers repeated compute.",
            core_claim="Cache reuse can improve throughput with minimal quality loss.",
            why_it_matters="Reduces repeated work in diffusion inference.",
            supporting_evidence=["paper-1"],
            novelty_risk="medium",
            exploit_risk="low",
            scientific_taste_score=0.71,
            feasibility="high",
            minimal_experiment="Patch one branch and run the short eval.",
        )
        critique = Critique(
            overall_recommendation="proceed",
            novelty_assessment="reasonable",
            derivative_risk="medium",
            evidence_sufficiency="enough for a small test",
            evidence_grounding="grounded",
            novelty_risk="medium",
            specificity="high",
            research_value="useful",
            benchmark_exploit_risk="low",
            execution_feasibility="high",
            recommendation="Run a short sanity-check eval before scaling.",
            verdict_confidence=0.74,
            major_weaknesses=["Could overfit to one benchmark"],
            must_fix_before_experiment=["Keep a quality regression check"],
            revised_core_claim="Cache reuse helps when cache hits stay semantically aligned.",
            revised_minimal_experiment="Patch one branch and keep one sanity check.",
        )
        readiness = ReadinessDecision(
            idea_id="idea-1",
            ready_for_planning=True,
            benchmark_defined=True,
            baseline_defined=True,
            metric_defined=True,
            minimal_test_defined=True,
            supporting_evidence_sufficient=True,
            repo_binding_possible=True,
            protocol_readiness_score=0.78,
            next_action="Plan the patch and short eval.",
            summary="Ready for a constrained experiment.",
            blocking_issues=["Need to confirm no quality regression"],
        )
        result = ResultIngestion(
            experiment_id="exp-1",
            status="complete",
            metric_sources=["reports/eval.json"],
            parsed_metrics={"speedup": "1.8", "quality_drop": "0.02"},
            summary="Short eval suggests positive speedup with minor quality loss.",
            next_action="Consider a broader validation run.",
        )
        review = Assessment(agent_name="protocol", idea_id="idea-1", selected_thought="Keep the first eval tiny.", reflection="Fast signal first.")

        store: dict[str, object] = {}
        store = update_memory_store(
            store,
            repo_id="repo-a",
            run_id="run-1",
            question="How can we speed up inference?",
            status="post_hypothesis_selection",
            selected_idea=idea,
            selected_hypothesis=hypothesis,
            selected_reviews=[review],
            critique=critique,
            readiness=readiness,
        )
        store = update_memory_store(
            store,
            repo_id="repo-a",
            run_id="run-1",
            question="How can we speed up inference?",
            status="complete",
            selected_idea=idea,
            selected_hypothesis=hypothesis,
            selected_reviews=[review],
            critique=critique,
            readiness=readiness,
            result_ingestion=result,
        )

        context = build_memory_context(store, repo_id="repo-a", question="How can we speed up inference?")
        report = build_memory_writeback_report(store, repo_id="repo-a", run_id="run-1")

        self.assertEqual(len(store["run_history"]), 1)
        self.assertEqual(store["run_history"][0]["status_history"], ["post_hypothesis_selection", "complete"])
        self.assertEqual(len(store["mechanism_memory"]), 1)
        self.assertEqual(store["mechanism_memory"][0]["status"], "complete")
        self.assertEqual(len(store["experiment_memory"]), 1)
        self.assertEqual(len(store["reflection_memory"]), 1)
        self.assertEqual(len(store["heuristic_memory"]), 1)
        self.assertEqual(len(context["recent_mechanisms"]), 1)
        self.assertEqual(context["memory_health"]["tracked_runs"], 1)
        self.assertEqual(report["memory_health"]["tracked_mechanisms"], 1)
        self.assertEqual(report["current_run"]["experiment"]["parsed_metrics"]["speedup"], "1.8")


if __name__ == "__main__":
    unittest.main()
