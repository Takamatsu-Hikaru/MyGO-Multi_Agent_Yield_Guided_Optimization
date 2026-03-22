from __future__ import annotations

from pathlib import Path

from research_scout.models import CandidateHypothesis, CandidateIdea, RepoMatch


RULES: list[dict[str, str]] = [
    {
        "match": "cifar",
        "repo_url": "https://github.com/kuangliu/pytorch-cifar",
        "repo_name": "pytorch-cifar",
        "train_entry": "main.py",
        "eval_entry": "main.py --eval",
        "config_style": "argparse",
        "notes": "Good lightweight image classification baseline repo for CIFAR-style ideas.",
    },
    {
        "match": "imagenet",
        "repo_url": "https://github.com/pytorch/examples/tree/main/imagenet",
        "repo_name": "pytorch-examples-imagenet",
        "train_entry": "main.py",
        "eval_entry": "main.py --evaluate",
        "config_style": "argparse",
        "notes": "Reference baseline for ImageNet-style classification experiments.",
    },
    {
        "match": "coco",
        "repo_url": "https://github.com/facebookresearch/detectron2",
        "repo_name": "detectron2",
        "train_entry": "tools/train_net.py",
        "eval_entry": "tools/train_net.py --eval-only",
        "config_style": "yaml",
        "notes": "General-purpose COCO detection/segmentation baseline with config-driven experiments.",
    },
    {
        "match": "diffusion",
        "repo_url": "https://github.com/huggingface/diffusers",
        "repo_name": "diffusers",
        "train_entry": "python -m diffusers",
        "eval_entry": "python scripts/evaluate.py",
        "config_style": "python + yaml",
        "notes": "General diffusion baseline repo with broad pipeline coverage and low friction inference entrypoints.",
    },
    {
        "match": "stable diffusion",
        "repo_url": "https://github.com/huggingface/diffusers",
        "repo_name": "diffusers",
        "train_entry": "python -m diffusers",
        "eval_entry": "python scripts/evaluate.py",
        "config_style": "python + yaml",
        "notes": "Stable Diffusion style inference and ablation friendly baseline binding.",
    },
    {
        "match": "video diffusion",
        "repo_url": "https://github.com/huggingface/diffusers",
        "repo_name": "diffusers",
        "train_entry": "python -m diffusers",
        "eval_entry": "python scripts/evaluate_video.py",
        "config_style": "python + yaml",
        "notes": "Video diffusion binding for inference-side ablations and caching experiments.",
    },
]


def bind_repo(
    *,
    question: str,
    idea: CandidateIdea,
    hypothesis: CandidateHypothesis | None = None,
    repo_root: Path | None = None,
) -> RepoMatch:
    haystacks = [
        question.lower(),
        idea.target_setting.lower(),
        idea.title.lower(),
        idea.core_claim.lower(),
        idea.mechanism.lower(),
        idea.minimal_test.lower(),
        (hypothesis.core_claim.lower() if hypothesis is not None else ""),
    ]

    local_binding = _bind_local_repo(repo_root=repo_root, haystacks=haystacks, idea=idea, question=question)
    if local_binding is not None:
        return local_binding

    if repo_root is None and any("taylorseer" in hay for hay in haystacks):
        leverage = _implementation_leverage(idea, question)
        friction = _execution_friction(idea)
        return RepoMatch(
            repo_url="TBD",
            repo_name="TBD",
            supported_task=idea.target_setting or question,
            supported_benchmark=_infer_benchmark(idea, question),
            baseline_available="needs explicit local TaylorSeer repo binding before planning",
            train_entry="TBD",
            eval_entry="TBD",
            config_style="local repo required",
            modification_risk=friction,
            notes=(
                "TaylorSeer-family task detected, but no local repo_root was provided. "
                f"execution_leverage={leverage}; bind the real TaylorSeer repo before planning or experiment execution."
            ),
            execution_profile="unbound_taylorseer",
        )

    matched_rule = None
    for rule in RULES:
        if any(rule["match"] in hay for hay in haystacks):
            matched_rule = rule
            break

    leverage = _implementation_leverage(idea, question)
    friction = _execution_friction(idea)
    if matched_rule is None:
        return RepoMatch(
            repo_url="TBD",
            repo_name="TBD",
            supported_task=idea.target_setting or question,
            supported_benchmark=idea.target_setting or "TBD",
            baseline_available="needs manual repo scouting confirmation",
            train_entry="train.py or equivalent",
            eval_entry="eval.py or equivalent",
            config_style="yaml or argparse",
            modification_risk=friction,
            notes=(
                f"No repo binding rule matched. execution_leverage={leverage}; "
                "bind a real repo before planning, especially if the idea needs training-time changes."
            ),
            execution_profile="generic",
        )

    return RepoMatch(
        repo_url=matched_rule["repo_url"],
        repo_name=matched_rule["repo_name"],
        supported_task=idea.target_setting or question,
        supported_benchmark=_infer_benchmark(idea, question),
        baseline_available=_baseline_availability(idea, leverage),
        train_entry=matched_rule["train_entry"],
        eval_entry=matched_rule["eval_entry"],
        config_style=matched_rule["config_style"],
        modification_risk=friction,
        notes=_compose_notes(idea, matched_rule["notes"], leverage=leverage, friction=friction),
        execution_profile="generic",
    )


def _bind_local_repo(
    *,
    repo_root: Path | None,
    haystacks: list[str],
    idea: CandidateIdea,
    question: str,
) -> RepoMatch | None:
    if repo_root is None:
        return None
    if "taylorseer" not in repo_root.name.lower():
        return None

    repo_root = repo_root.resolve()
    text = " ".join(haystacks)
    leverage = _implementation_leverage(idea, question)
    friction = _execution_friction(idea)

    flux_script = repo_root / "TaylorSeers-xDiT" / "taylorseer_flux" / "run_flux.sh"
    hunyuan_sample = repo_root / "TaylorSeer-HunyuanVideo" / "scripts" / "run_sample_video.sh"
    hunyuan_eval = repo_root / "TaylorSeer-HunyuanVideo" / "eval" / "vbench" / "launch.sh"

    if "flux" in text and flux_script.exists():
        return RepoMatch(
            repo_url=f"local://{repo_root.name}",
            repo_name="TaylorSeer-FLUX",
            supported_task=idea.target_setting or question,
            supported_benchmark=_infer_benchmark(idea, question),
            baseline_available="local AutoDL runner exists and can be reused as the control path",
            train_entry="TaylorSeers-xDiT/taylorseer_flux/run_flux.sh",
            eval_entry="TaylorSeers-xDiT/taylorseer_flux/run_flux.sh",
            config_style="bash + torchrun",
            modification_risk=friction,
            notes=_compose_notes(
                idea,
                "Bound to local TaylorSeer FLUX path. Reuse the existing AutoDL shell runner before inventing a new launcher.",
                leverage=leverage,
                friction=friction,
            ),
            local_repo_path=str(repo_root),
            script_hints=["TaylorSeers-xDiT/taylorseer_flux/run_flux.sh"],
            execution_profile="taylorseer-local",
        )

    if any(token in text for token in ["video", "hunyuan", "vbench"]) and hunyuan_sample.exists():
        script_hints = ["TaylorSeer-HunyuanVideo/scripts/run_sample_video.sh"]
        if hunyuan_eval.exists():
            script_hints.append("TaylorSeer-HunyuanVideo/eval/vbench/launch.sh")
        return RepoMatch(
            repo_url=f"local://{repo_root.name}",
            repo_name="TaylorSeer-HunyuanVideo",
            supported_task=idea.target_setting or question,
            supported_benchmark=_infer_benchmark(idea, question),
            baseline_available="local sample and VBench scripts already exist in the repo",
            train_entry="TaylorSeer-HunyuanVideo/scripts/run_sample_video.sh",
            eval_entry="TaylorSeer-HunyuanVideo/eval/vbench/launch.sh" if hunyuan_eval.exists() else "TaylorSeer-HunyuanVideo/scripts/run_sample_video.sh",
            config_style="bash",
            modification_risk=friction,
            notes=_compose_notes(
                idea,
                "Bound to local TaylorSeer HunyuanVideo path. Reuse sample/eval shell scripts as the first execution path.",
                leverage=leverage,
                friction=friction,
            ),
            local_repo_path=str(repo_root),
            script_hints=script_hints,
            execution_profile="taylorseer-local",
        )

    generic_hints: list[str] = []
    if flux_script.exists():
        generic_hints.append("TaylorSeers-xDiT/taylorseer_flux/run_flux.sh")
    if hunyuan_sample.exists():
        generic_hints.append("TaylorSeer-HunyuanVideo/scripts/run_sample_video.sh")
    if hunyuan_eval.exists():
        generic_hints.append("TaylorSeer-HunyuanVideo/eval/vbench/launch.sh")

    return RepoMatch(
        repo_url=f"local://{repo_root.name}",
        repo_name=repo_root.name,
        supported_task=idea.target_setting or question,
        supported_benchmark=_infer_benchmark(idea, question),
        baseline_available="local TaylorSeer scripts are available; choose the closest runner for first signal",
        train_entry=generic_hints[0] if generic_hints else "TBD",
        eval_entry=generic_hints[1] if len(generic_hints) > 1 else (generic_hints[0] if generic_hints else "TBD"),
        config_style="bash + local repo",
        modification_risk=friction,
        notes=_compose_notes(
            idea,
            "Bound to local TaylorSeer repo. Prefer the existing shell runners over synthetic placeholders.",
            leverage=leverage,
            friction=friction,
        ),
        local_repo_path=str(repo_root),
        script_hints=generic_hints,
        execution_profile="taylorseer-local",
    )


def _infer_benchmark(idea: CandidateIdea, question: str) -> str:
    text = " ".join([idea.target_setting, idea.title, idea.core_claim, question]).lower()
    for candidate in ["cifar", "imagenet", "coco", "msrvtt", "kinetics", "mmlu", "vbench"]:
        if candidate in text:
            return candidate
    if "diffusion" in text:
        return "diffusion inference benchmark or curated prompt suite"
    return idea.target_setting or "TBD"


def _implementation_leverage(idea: CandidateIdea, question: str) -> str:
    text = " ".join([question, idea.idea_type, idea.mechanism, idea.minimal_test, idea.core_claim]).lower()
    if any(term in text for term in ["inference", "cache", "caching", "decode", "sampling", "test-time"]):
        return "high"
    if any(term in text for term in ["adapter", "head", "routing", "calibration", "post-process"]):
        return "medium"
    return "low"


def _execution_friction(idea: CandidateIdea) -> str:
    text = " ".join([idea.mechanism, idea.minimal_test, idea.core_claim]).lower()
    if any(term in text for term in ["pretrain", "full training", "retrain from scratch", "new dataset"]):
        return "high"
    if any(term in text for term in ["finetune", "distill", "multi-stage", "curriculum"]):
        return "medium"
    return "low"


def _baseline_availability(idea: CandidateIdea, leverage: str) -> str:
    if leverage == "high":
        return "existing baseline likely reusable with inference-side patching"
    if leverage == "medium":
        return "baseline reusable but requires moderate modification"
    return "baseline exists conceptually but may need non-trivial adaptation"


def _compose_notes(idea: CandidateIdea, base_notes: str, *, leverage: str, friction: str) -> str:
    notes: list[str] = [base_notes, f"execution_leverage={leverage}", f"modification_friction={friction}"]
    if leverage == "high":
        notes.append("This idea looks friendly to fast-signal experiments because the minimal test appears inference-side.")
    elif leverage == "medium":
        notes.append("This idea should be testable, but expect some code surgery before first signal.")
    else:
        notes.append("This idea is scientifically interesting but not yet a low-friction experiment candidate.")
    if idea.idea_type in {"benchmark_repair", "rebuttal_probe", "minimal_test"}:
        notes.append("Current idea type is suitable for decisive rebuttal-style experiments.")
    return " ".join(notes)
