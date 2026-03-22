from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from research_scout.manual_papers import bootstrap_manual_papers, load_manual_papers, sanitize_manual_paper_payload
from research_scout.models import LiteratureCheckpoint, RawPaper
from research_scout.pipeline import _apply_literature_checkpoint, _load_or_create_literature_checkpoint


class ManualPaperTests(unittest.TestCase):
    def test_bootstrap_manual_papers_writes_builtin_diffusion_cache_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "manual_papers"
            report = bootstrap_manual_papers(root, profile="diffusion_cache_taylorseer", overwrite=False)
            self.assertEqual(report["status"], "ok")
            self.assertGreaterEqual(report["written"], 4)
            ingestion = load_manual_papers(root)
            loaded_ids = sorted(p["paper_id"] for p in ingestion.papers)
            self.assertIn("taylorseer", loaded_ids)
            self.assertIn("dicache", loaded_ids)
            self.assertIn("teacache", loaded_ids)
            self.assertIn("deepcache", loaded_ids)

    def test_sanitize_manual_payload_strips_prompt_prefixes(self) -> None:
        payload = sanitize_manual_paper_payload(
            {
                "title": "Manual paper title (blank to cancel): DiCache: Let Diffusion Model Determine Its Own Cache",
                "paper_id": "Paper id (blank for auto): dicache",
                "url": "URL: https://example.com/paper",
                "year": "Year: 2025",
                "abstract": "Abstract: Adaptive caching for diffusion inference.",
                "paper_role": "Role [domain_core/inspiration]: inspiration",
            }
        )
        self.assertEqual(payload["title"], "DiCache: Let Diffusion Model Determine Its Own Cache")
        self.assertEqual(payload["paper_id"], "dicache")
        self.assertEqual(payload["url"], "https://example.com/paper")
        self.assertEqual(payload["year"], 2025)
        self.assertEqual(payload["abstract"], "Adaptive caching for diffusion inference.")
        self.assertEqual(payload["paper_role"], "inspiration")

    def test_load_manual_papers_parses_frontmatter_and_bucket(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core_dir = root / "domain_core"
            core_dir.mkdir(parents=True)
            (core_dir / "taylorseer.md").write_text(
                """---
 title: From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers
 paper_id: taylorseer
 year: 2025
 url: https://arxiv.org/abs/2503.06923
 role_hint: domain_core
 priority: high
 ---

 Forecasting-based acceleration for diffusion models.
 """,
                encoding="utf-8",
            )
            result = load_manual_papers(root)
            self.assertEqual(result.diagnostics["loaded_papers"], 1)
            self.assertEqual(result.diagnostics["by_bucket"], {"domain_core": 1})
            paper = result.papers[0]
            self.assertEqual(paper["paper_id"], "taylorseer")
            self.assertEqual(paper["paper_role"], "domain_core")
            self.assertEqual(paper["manual_bucket"], "domain_core")
            self.assertEqual(paper["manual_source"], "folder")
            self.assertIn("Forecasting-based acceleration", paper["abstract"])

    def test_literature_checkpoint_includes_folder_papers_and_apply_dedupes(self) -> None:
        core = [
            RawPaper(
                paper_id="teacache",
                title="Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model",
                abstract="Video diffusion caching.",
                year=2024,
                venue="CVPR",
                url="https://example.com/teacache",
                source="retrieval",
                retrieval_query="video diffusion cache",
                retrieval_reason="retrieved",
                relevance_score=1.0,
                paper_role="domain_core",
            )
        ]
        inspiration = []
        manual_folder_papers = [
            {
                "title": "Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model",
                "paper_id": "teacache",
                "abstract": "Duplicate manual version.",
                "paper_role": "domain_core",
                "manual_source": "folder",
                "manual_bucket": "domain_core",
                "ingestion_path": "manual_papers/domain_core/teacache.md",
            },
            {
                "title": "From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers",
                "paper_id": "taylorseer",
                "abstract": "Forecasting-based acceleration.",
                "paper_role": "domain_core",
                "manual_source": "folder",
                "manual_bucket": "domain_core",
                "ingestion_path": "manual_papers/domain_core/taylorseer.md",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = _load_or_create_literature_checkpoint(Path(tmp), core, inspiration, manual_folder_papers=manual_folder_papers)
        self.assertEqual(len(checkpoint.manual_papers), 2)
        curated_core, curated_inspiration = _apply_literature_checkpoint(core, inspiration, checkpoint)
        self.assertEqual(len(curated_inspiration), 0)
        self.assertEqual(sorted(p.paper_id for p in curated_core), ["taylorseer", "teacache"])


if __name__ == "__main__":
    unittest.main()
