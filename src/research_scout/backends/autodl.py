from __future__ import annotations

from pathlib import Path

from research_scout.config import AutoDLConfig
from research_scout.models import ExperimentBackendRequest, ExperimentPlan, ExperimentWorkspace


def build_autodl_backend_request(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    autodl: AutoDLConfig,
) -> ExperimentBackendRequest:
    scripts_dir = Path(workspace.scripts_dir)
    return ExperimentBackendRequest(
        backend="autodl",
        submit_mode=autodl.submit_mode,
        workspace_dir=autodl.workspace_mount or workspace.worktree_dir,
        prepare_script=str(scripts_dir / "prepare_env.sh"),
        baseline_script=str(scripts_dir / "run_baseline.sh"),
        modified_script=str(scripts_dir / "run_modified.sh"),
        eval_script=str(scripts_dir / "run_eval.sh"),
        resources={
            "max_gpus": plan.run_plan.max_gpus,
            "max_hours": plan.run_plan.max_hours,
            "default_image": autodl.default_image,
            "default_instance_type": autodl.default_instance_type,
        },
        env={
            "PYTHONUNBUFFERED": "1",
            "RESEARCH_SCOUT_EXPERIMENT_ID": workspace.experiment_id,
            "RESEARCH_SCOUT_HYPOTHESIS_ID": plan.spec.hypothesis_id,
            "AUTODL_USERNAME_ENV": autodl.username_env,
            "AUTODL_PASSWORD_ENV": autodl.password_env,
            "AUTODL_API_KEY_ENV": autodl.api_key_env,
        },
        notes=[
            "This is a backend request manifest only. Actual AutoDL API submission is not implemented yet.",
            "Clone/sync the target repo into the isolated worktree before executing these scripts remotely.",
            "Username/password environment variable names are recorded so later backend integration can reuse local secrets without hardcoding them into source files.",
        ],
    )
