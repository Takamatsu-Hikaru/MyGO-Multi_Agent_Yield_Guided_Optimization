from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from research_scout.models import ExperimentPlan, ExperimentWorkspace


@dataclass
class SemanticPatchTemplate:
    name: str
    target_relative_path: str
    description: str
    env_vars: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def select_semantic_patch_template(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
) -> SemanticPatchTemplate | None:
    if plan.repo_match.execution_profile != "taylorseer-local":
        return None
    descriptors = " ".join(
        [
            plan.spec.target_claim,
            plan.spec.candidate_method_change,
            plan.edit_plan.intended_change,
            plan.spec.research_question,
        ]
    ).lower()
    repo_root = _local_repo_root(plan, workspace)
    if "TaylorSeer-HunyuanVideo".lower() not in str(repo_root).lower():
        # repo_root is the monorepo root; the template paths below are relative to it.
        pass
    if any(token in descriptors for token in ["fresh", "teacache", "timestep", "ratio"]):
        return SemanticPatchTemplate(
            name="fresh_ratio_multiplier_env",
            target_relative_path="TaylorSeer-HunyuanVideo/hyvideo/modules/cache_functions/fresh_ratio_scheduler.py",
            description="Add an env-controlled multiplier around fresh_ratio scheduling for low-risk cache aggressiveness sweeps.",
            env_vars={"MYGOV5_FRESH_RATIO_MULTIPLIER": "0.85", "MYGOV5_SEMANTIC_TEMPLATE": "fresh_ratio_multiplier_env"},
            notes=["Targets scheduler-level cache aggressiveness without rewriting the main attention path."],
        )
    return SemanticPatchTemplate(
        name="cache_type_override_env",
        target_relative_path="TaylorSeer-HunyuanVideo/hyvideo/modules/cache_functions/score_evaluate.py",
        description="Add an env-controlled cache_type override to switch scoring behavior without changing call sites.",
        env_vars={"MYGOV5_CACHE_TYPE_OVERRIDE": "attention", "MYGOV5_SEMANTIC_TEMPLATE": "cache_type_override_env"},
        notes=["Targets score routing logic and lets modified runs switch cache scoring mode by env var."],
    )


def apply_semantic_patch(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    template: SemanticPatchTemplate,
) -> tuple[Path, str, list[str]]:
    target_path = (_local_repo_root(plan, workspace) / template.target_relative_path).resolve()
    original = target_path.read_text(encoding="utf-8")
    if template.name == "fresh_ratio_multiplier_env":
        patched = _patch_fresh_ratio_scheduler(original)
    elif template.name == "cache_type_override_env":
        patched = _patch_score_evaluate(original)
    else:
        raise ValueError(f"unsupported semantic patch template: {template.name}")
    return target_path, patched, list(template.notes)


def write_semantic_patch_env_files(
    workspace: ExperimentWorkspace,
    template: SemanticPatchTemplate,
) -> list[str]:
    scripts_dir = Path(workspace.scripts_dir)
    touched: list[str] = []
    modified_sh = scripts_dir / "semantic_patch_env_modified.sh"
    modified_ps1 = scripts_dir / "semantic_patch_env_modified.ps1"
    baseline_sh = scripts_dir / "semantic_patch_env_baseline.sh"
    baseline_ps1 = scripts_dir / "semantic_patch_env_baseline.ps1"

    modified_sh.write_text(_render_env_sh(template.env_vars), encoding="utf-8")
    modified_ps1.write_text(_render_env_ps1(template.env_vars), encoding="utf-8")
    baseline_sh.write_text(_render_unset_env_sh(template.env_vars), encoding="utf-8")
    baseline_ps1.write_text(_render_unset_env_ps1(template.env_vars), encoding="utf-8")
    touched.extend([str(modified_sh), str(modified_ps1), str(baseline_sh), str(baseline_ps1)])
    return touched


def _local_repo_root(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> Path:
    source_repo = Path(plan.repo_match.local_repo_path) if plan.repo_match.local_repo_path else None
    if source_repo is not None and source_repo.name:
        return Path(workspace.worktree_dir) / source_repo.name
    return Path(workspace.worktree_dir) / plan.repo_match.repo_name


def _patch_fresh_ratio_scheduler(original: str) -> str:
    patched = original
    if "import os" not in patched:
        patched = "import os\n" + patched
    helper = (
        "\n\ndef _mygov5_apply_ratio(value):\n"
        "    try:\n"
        "        multiplier = float(os.environ.get('MYGOV5_FRESH_RATIO_MULTIPLIER', '1.0'))\n"
        "    except ValueError:\n"
        "        multiplier = 1.0\n"
        "    return value * multiplier\n"
    )
    if "_mygov5_apply_ratio" not in patched:
        patched = patched.replace("import torch\n", "import torch\n" + helper, 1)
    lines = []
    for line in patched.splitlines():
        stripped = line.strip()
        if stripped.startswith("return fresh_ratio") and "_mygov5_apply_ratio" not in stripped:
            indent = line[: len(line) - len(line.lstrip())]
            expr = stripped[len("return ") :]
            expr, comment = _split_expr_and_comment(expr)
            suffix = f" {comment}" if comment else ""
            line = f"{indent}return _mygov5_apply_ratio({expr}){suffix}"
        lines.append(line)
    return "\n".join(lines) + ("\n" if not patched.endswith("\n") else "")


def _patch_score_evaluate(original: str) -> str:
    patched = original
    if "import os" not in patched:
        patched = "import os\n" + patched
    marker = "    # Just see more explanation in the version of DiT-ToCa if needed.\n"
    inject = (
        "    cache_type = os.environ.get('MYGOV5_CACHE_TYPE_OVERRIDE', cache_dic['cache_type'])\n"
        "    cache_type = cache_type.strip() if isinstance(cache_type, str) else cache_dic['cache_type']\n\n"
    )
    if "MYGOV5_CACHE_TYPE_OVERRIDE" not in patched and marker in patched:
        patched = patched.replace(marker, marker + "\n" + inject, 1)
    patched = re.sub(r"cache_dic\['cache_type'\]", "cache_type", patched)
    return patched if patched.endswith("\n") else patched + "\n"


def _render_env_sh(env_vars: dict[str, str]) -> str:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for key, value in env_vars.items():
        lines.append(f'export {key}="{value}"')
    return "\n".join(lines) + "\n"


def _render_env_ps1(env_vars: dict[str, str]) -> str:
    lines = ["Set-StrictMode -Version Latest", "$ErrorActionPreference = 'Stop'"]
    for key, value in env_vars.items():
        lines.append(f"$env:{key}='{value}'")
    return "\n".join(lines) + "\n"


def _render_unset_env_sh(env_vars: dict[str, str]) -> str:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for key in env_vars:
        lines.append(f"unset {key} || true")
    return "\n".join(lines) + "\n"


def _render_unset_env_ps1(env_vars: dict[str, str]) -> str:
    lines = ["Set-StrictMode -Version Latest", "$ErrorActionPreference = 'Stop'"]
    for key in env_vars:
        lines.append(f"Remove-Item Env:{key} -ErrorAction SilentlyContinue")
    return "\n".join(lines) + "\n"


def _split_expr_and_comment(expr: str) -> tuple[str, str]:
    if "#" not in expr:
        return expr.strip(), ""
    code, comment = expr.split("#", 1)
    return code.rstrip(), "#" + comment
