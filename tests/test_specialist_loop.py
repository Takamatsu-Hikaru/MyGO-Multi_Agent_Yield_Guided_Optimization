from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from research_scout.agents.critic import CriticAgent
from research_scout.agents.debate import DebateAgent
from research_scout.idea_loop import run_idea_loop
from research_scout.models import Assessment, CandidateIdea
from research_scout.trace import TraceRecorder


class SpecialistLoopTests(unittest.TestCase):
    def test_high_benchmark_risk_spawns_structural_sibling(self) -> None:
        idea = CandidateIdea(
            idea_id="idea-1",
            parent_idea_id=None,
            idea_type="mechanism_transfer",
            title="Cache reuse mechanism",
            core_claim="A small cache reuse mechanism should improve inference.",
            mechanism="cache reuse",
            target_setting="VBench",
            supporting_paper_ids=["paper-1"],
            minimal_test="Patch one cache branch and compare against baseline.",
            evidence_links=["src/pipeline.py"],
        )
        assessments = [
            Assessment(agent_name="sota", idea_id="idea-1", scores={"novelty_delta": 0.62, "derivative_risk": 0.34, "contribution_clarity": 0.61}),
            Assessment(agent_name="benchmark", idea_id="idea-1", scores={"benchmark_exploit_risk": 0.8, "baseline_unfairness_risk": 0.76}),
            Assessment(agent_name="protocol", idea_id="idea-1", scores={"manual_repro_feasibility": 0.72, "first_signal_speed": 0.68}),
        ]
        trace = TraceRecorder(Path(tempfile.mkdtemp()))
        next_ideas, history = run_idea_loop([idea], assessments, round_index=1, trace=trace)
        self.assertEqual(history[0].decision, "spawn_sibling")
        self.assertTrue(any(item.idea_type == "structural_gap" for item in next_ideas))

    def test_debate_title_suffix_is_not_duplicated(self) -> None:
        idea = CandidateIdea(
            idea_id="idea-1",
            parent_idea_id=None,
            idea_type="mechanism_transfer",
            title="Cache reuse mechanism (debate refined)",
            core_claim="A small cache reuse mechanism should improve inference.",
            mechanism="cache reuse",
            target_setting="VBench",
            supporting_paper_ids=["paper-1"],
            minimal_test="Patch one cache branch and compare against baseline. Keep one sanity check as the result-validity guardrail.",
            evidence_links=["src/pipeline.py"],
        )
        assessments = [
            Assessment(agent_name="sota", idea_id="idea-1", scores={"novelty_delta": 0.72, "derivative_risk": 0.2, "contribution_clarity": 0.7}),
            Assessment(agent_name="benchmark", idea_id="idea-1", scores={"benchmark_exploit_risk": 0.3, "baseline_unfairness_risk": 0.2}),
            Assessment(agent_name="protocol", idea_id="idea-1", scores={"manual_repro_feasibility": 0.75, "first_signal_speed": 0.74, "repo_leverage": 0.7}),
        ]
        trace = TraceRecorder(Path(tempfile.mkdtemp()))
        result = DebateAgent(trace).run([idea], assessments)
        self.assertEqual(result.revised_idea_title, "Cache reuse mechanism (debate refined)")
        self.assertEqual(result.revised_minimal_test.count("result-validity guardrail"), 1)

    def test_critic_minimal_test_guardrail_is_not_duplicated(self) -> None:
        idea = CandidateIdea(
            idea_id="idea-1",
            parent_idea_id=None,
            idea_type="mechanism_transfer",
            title="Cache reuse mechanism",
            core_claim="A small cache reuse mechanism should improve inference.",
            mechanism="cache reuse",
            target_setting="VBench",
            supporting_paper_ids=["paper-1"],
            minimal_test="Patch one cache branch and compare against baseline. Keep one sanity check as the result-validity guardrail.",
            evidence_links=["src/pipeline.py"],
        )
        reviews = [
            Assessment(
                agent_name="sota",
                idea_id="idea-1",
                scores={"novelty_delta": 0.7, "derivative_risk": 0.2, "contribution_clarity": 0.68},
                evidence=["paper evidence"],
            ),
            Assessment(
                agent_name="protocol",
                idea_id="idea-1",
                scores={"manual_repro_feasibility": 0.8, "repo_leverage": 0.74, "first_signal_speed": 0.76},
                evidence=["code evidence"],
            ),
            Assessment(
                agent_name="benchmark",
                idea_id="idea-1",
                scores={"benchmark_exploit_risk": 0.3, "baseline_unfairness_risk": 0.25},
                evidence=["benchmark evidence"],
            ),
        ]
        trace = TraceRecorder(Path(tempfile.mkdtemp()))
        critique = CriticAgent(trace).run(idea, reviews)
        self.assertEqual(critique.revised_minimal_experiment.count("result-validity guardrail"), 1)


if __name__ == "__main__":
    unittest.main()
