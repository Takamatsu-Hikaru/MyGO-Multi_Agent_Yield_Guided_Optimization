# manual_papers

Place user-curated paper notes here. Each paper should be a single `.md` file under one of these buckets:

- `domain_core/`
- `inspiration/`
- `rejected/`

Recommended format:

```md
---
title: From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers
paper_id: taylorseer
year: 2025
url: https://arxiv.org/abs/2503.06923
role_hint: domain_core
domain_hint: image_video_diffusion_cache
priority: high
---

A forecasting-based acceleration method for diffusion models that goes beyond simple cache reuse and aims to improve the efficiency-quality tradeoff.
```

Notes:

- Files in `domain_core/` default to `paper_role=domain_core`.
- Files in `inspiration/` default to `paper_role=inspiration`.
- Files in `rejected/` are ingested for traceability but default to the `excluded` bucket hint.
- Interactive `add` and folder ingestion share the same sanitization rules, so prompt labels accidentally pasted into fields are stripped before use.
