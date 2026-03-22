from __future__ import annotations

import unittest

from research_scout.models import EvidenceSpan, PaperRecord, RawPaper
from research_scout.paper_policy import (
    classify_raw_evidence_tier,
    classify_record_evidence_tier,
    critique_phrase,
    critique_strength_for_tier,
    screen_raw_paper,
)
from research_scout.validator import REVIEW_CONFIDENCE_THRESHOLD, decide_validator_gate, validate_literature_state


class PolicyAndValidatorTests(unittest.TestCase):
    def test_domain_gate_excludes_non_target_domains(self) -> None:
        excluded_cases = [
            ("dLLM-Cache: Accelerating Diffusion Large Language Models with Adaptive Caching", "Diffusion LLM caching for LLaDA and Dream 7B.", "inspiration_only"),
            ("Design and Analysis of MEC- and Proactive Caching-Based 360 Mobile VR Video Streaming", "MEC caching and VR video streaming.", "excluded"),
            ("A latent social approach to youtube popularity prediction", "Information diffusion and popularity prediction.", "excluded"),
        ]
        for idx, (title, abstract, expected_state) in enumerate(excluded_cases, start=1):
            paper = RawPaper(str(idx), title, abstract, 2025, "arXiv", "", source="test")
            screened = screen_raw_paper(paper)
            self.assertEqual(screened.paper_state, expected_state)

    def test_domain_gate_accepts_diffusion_cache_candidates(self) -> None:
        paper = RawPaper(
            "core-1",
            "Model Reveals What to Cache: Profiling-Based Feature Reuse for Video Diffusion Models",
            "Feature reuse and caching for video diffusion inference acceleration.",
            2025,
            "arXiv",
            "https://example.com",
            source="test",
        )
        screened = screen_raw_paper(paper)
        self.assertEqual(screened.paper_state, "accepted_core")
        self.assertEqual(screened.domain_relevance_label, "domain_core")

    def test_evidence_tier_rules(self) -> None:
        l0 = RawPaper("l0", "Title only", "", None, "", "", source="test")
        self.assertEqual(classify_raw_evidence_tier(l0), "L0_TITLE_ONLY")

        l1 = RawPaper("l1", "Abstract only", "Short abstract", None, "", "", source="test")
        self.assertEqual(classify_raw_evidence_tier(l1), "L1_ABSTRACT_ONLY")

        l2 = RawPaper("l2", "Structured", "Has abstract", 2024, "CVPR", "https://example.com", source="test")
        self.assertEqual(classify_raw_evidence_tier(l2), "L2_STRUCTURED_SUMMARY")

        l3 = RawPaper(
            "l3",
            "Strong",
            "Has abstract",
            2024,
            "CVPR",
            "https://example.com",
            candidate_benchmarks=["VBench"],
            candidate_baselines=["Baseline"],
            source="test",
        )
        self.assertEqual(classify_raw_evidence_tier(l3), "L3_STRONG_EVIDENCE")

    def test_record_tier_and_critique_strength(self) -> None:
        source = screen_raw_paper(
            RawPaper(
                "p1",
                "TeaCache",
                "Video diffusion caching with Open-Sora-Plan and VBench baselines.",
                2024,
                "CVPR",
                "https://example.com",
                candidate_benchmarks=["VBench"],
                candidate_baselines=["Open-Sora-Plan"],
                source="test",
            )
        )
        record = PaperRecord(
            paper_id="p1",
            title="TeaCache",
            task="video diffusion acceleration",
            benchmark_dataset=["VBench"],
            metric=["VBench score"],
            baseline=["Open-Sora-Plan"],
            claimed_gain="4.4x speedup",
            method_design="Timestep-aware caching",
            trick_signals=["peak speedup only"],
            fairness_risk="medium",
            limitation=["single model only"],
            missing_evaluation=["missing cross-model evaluation"],
            novelty_related_work=["feature caching"],
            reusable_design_idea=["timestep-aware reuse"],
            evidence_spans=[EvidenceSpan(source_paper_id="p1", field_name="abstract", snippet="snippet")],
            confidence=0.8,
        )
        self.assertEqual(classify_record_evidence_tier(record, source), "L3_STRONG_EVIDENCE")
        self.assertEqual(critique_strength_for_tier("L3_STRONG_EVIDENCE"), "strong")
        self.assertEqual(critique_phrase("strong", "论文未报告跨模型评估"), "论文未报告跨模型评估")
        self.assertIn("存在迹象", critique_phrase("medium", "论文未报告跨模型评估"))
        self.assertIn("潜在风险", critique_phrase("weak", "论文未报告跨模型评估"))

    def test_validator_catches_domain_and_l0_violations_and_degrades_confidence(self) -> None:
        bad_core = [
            RawPaper(
                paper_id="bad-1",
                title="KV Cache in Diffusion LLMs",
                abstract="",
                year=2025,
                venue="arXiv",
                url="",
                source="test",
                evidence_tier="L0_TITLE_ONLY",
                paper_state="accepted_core",
                domain_relevance_label="inspiration_only",
            )
        ]
        result = validate_literature_state(
            bad_core,
            [],
            [],
            diagnostics={"source_errors": {"semantic_scholar": "429"}},
            expected_domain_core_count=2,
            expected_inspiration_count=0,
        )
        self.assertFalse(result.valid)
        codes = {issue.code for issue in result.issues}
        self.assertIn("bucket_count_mismatch", codes)
        self.assertIn("domain_violation", codes)
        self.assertIn("l0_core_violation", codes)
        self.assertLess(result.confidence, 0.9)

    def test_validator_gate_policy_semantics(self) -> None:
        error_result = validate_literature_state(
            [RawPaper(
                paper_id="bad",
                title="KV Cache in Diffusion LLMs",
                abstract="",
                year=2025,
                venue="arXiv",
                url="",
                source="test",
                evidence_tier="L0_TITLE_ONLY",
                paper_state="accepted_core",
                domain_relevance_label="inspiration_only",
            )],
            [],
            [],
            expected_domain_core_count=1,
            expected_inspiration_count=0,
        )
        abort_decision = decide_validator_gate(error_result)
        self.assertEqual(abort_decision.action, "abort")

        warning_result = validate_literature_state([], [], [], diagnostics={"source_errors": {"semantic_scholar": "429", "openalex": "500", "arxiv": "timeout"}})
        review_decision = decide_validator_gate(warning_result)
        self.assertEqual(review_decision.action, "request_review")
        self.assertLess(review_decision.confidence, REVIEW_CONFIDENCE_THRESHOLD)

        ok_result = validate_literature_state([], [], [], diagnostics={})
        continue_decision = decide_validator_gate(ok_result)
        self.assertEqual(continue_decision.action, "continue")


if __name__ == "__main__":
    unittest.main()
