
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from difflib import unified_diff
from datetime import datetime
from pathlib import Path

from research_scout.backends import build_autodl_backend_request, build_ssh_remote_request
from research_scout.config import AutoDLConfig, SSHRemoteConfig
from research_scout.models import (
    Assessment,
    CandidateHypothesis,
    CandidateIdea,
    EditPlan,
    ExperimentBackendRequest,
    ExperimentPlan,
    ExperimentReport,
    ExperimentSpec,
    ExperimentValidation,
    ExperimentWorkspace,
    EvalSurvivorSelection,
    FluxExperimentRequest,
    PatchExecution,
    RepoMatch,
    ResultIngestion,
    RunPlan,
    SSHRemoteRequest,
    ShortEvalResult,
)
from research_scout.patch_templates import apply_semantic_patch, select_semantic_patch_template, write_semantic_patch_env_files
from research_scout.trace import TraceRecorder
from research_scout.repo_binding import bind_repo
from research_scout.utils import ensure_dir, read_json, read_text, slugify, write_json

AUTODL_H800_PROFILE = {
    "gpu": "NVIDIA H800 PCIe",
    "gpu_count": 1,
    "cpu_cores": 20,
    "memory_gb": 120,
    "recommended_workdir": "/root/autodl-tmp/mygo",
}


def plan_experiment(
    question: str,
    hypothesis: CandidateHypothesis,
    protocol: Assessment,
    trace: TraceRecorder,
    *,
    selected_idea: CandidateIdea | None = None,
    repo_match: RepoMatch | None = None,
    flux_request: FluxExperimentRequest | None = None,
) -> ExperimentPlan:
    trace.heading("experiment planner")

    task = _infer_task(question, protocol)
    benchmark = _pick_benchmark(question, protocol)
    metric = _pick_metric(question, protocol)
    single_change = _pick_single_change(hypothesis)
    fairness_protocol = _fairness_protocol(question, metric)
    benchmark_hint = _pick_first(protocol.evidence, default="benchmark and metric details require manual confirmation from retrieved papers")

    spec = ExperimentSpec(
        hypothesis_id=hypothesis.hypothesis_id,
        research_question=question,
        target_claim=hypothesis.core_claim,
        task=task,
        benchmark=benchmark,
        metric=metric,
        baseline_method="strong public baseline with matched retuning and matching eval protocol",
        candidate_method_change=single_change,
        reusable_design_idea=hypothesis.reusable_design_idea,
        minimal_validation=_minimal_validation(hypothesis, benchmark, metric),
        success_criterion=_success_criterion(metric),
        compute_budget="1x H800 PCIe, 20 CPU cores, 120 GB RAM, AutoDL Jupyter/manual execution",
        risk_level="medium",
        fairness_protocol=fairness_protocol,
    )
    repo = repo_match or bind_repo(
        question=question,
        idea=selected_idea or CandidateIdea(
            idea_id=hypothesis.source_idea_id,
            parent_idea_id=None,
            idea_type="derived_hypothesis",
            title=hypothesis.observed_pattern,
            core_claim=hypothesis.core_claim,
            mechanism=(hypothesis.reusable_design_idea[0] if hypothesis.reusable_design_idea else hypothesis.core_claim),
            target_setting=spec.benchmark,
            supporting_paper_ids=[],
            minimal_test=hypothesis.minimal_experiment,
            status="ready_for_debate",
        ),
        hypothesis=hypothesis,
    )
    if flux_request is not None and flux_request.enabled:
        repo = RepoMatch(
            repo_url=repo.repo_url,
            repo_name=flux_request.target_repo_dirname,
            supported_task=repo.supported_task,
            supported_benchmark=repo.supported_benchmark,
            baseline_available=repo.baseline_available,
            train_entry=flux_request.modified_entry,
            eval_entry=flux_request.eval_entry,
            config_style=repo.config_style,
            modification_risk=repo.modification_risk,
            notes=f"{repo.notes} Flux package aligned to copied repo {flux_request.target_repo_dirname}.",
            local_repo_path=flux_request.source_repo_path,
            script_hints=[flux_request.modified_entry],
            execution_profile=repo.execution_profile,
        )
    if repo.repo_url == "TBD":
        repo.notes = (
            "Repo binding is mandatory before real training. Choose one repo that already supports the target task and benchmark, then replace the placeholder fields. "
            f"Protocol hint: {benchmark_hint}"
        )
    edit_plan = EditPlan(
        target_files=_default_target_files(repo, flux_request=flux_request),
        intended_change=(
            f"Test one isolated change only: {single_change}. Do not mix multiple tricks in the same run."
        ),
        change_type="config-plus-small-module",
        risk_level="medium",
        rollback_hint="Keep a clean baseline copy in the worktree and record any manual code edits before trying the modified run.",
    )
    run_plan = RunPlan(
        baseline_run=f"reproduce one baseline on {benchmark} with the same train/eval protocol and the same compute budget",
        modified_run=f"run one modified variant on {benchmark} that changes only this variable: {single_change}",
        optional_ablation="disable the added mechanism while keeping backbone, epochs, augmentation, optimizer family, and eval fixed",
        dataset_split="official split if available; otherwise stop and record the manual split choice explicitly before training",
        metric_to_watch=metric,
        expected_signal=spec.success_criterion,
        max_hours=8,
        max_gpus=1,
        stop_conditions=[
            "repo is still TBD",
            "baseline reproduction fails twice",
            "dataset preparation remains unresolved after manual inspection",
            "training diverges due to code change",
            "no measurable signal after minimal validation",
        ],
    )
    plan = ExperimentPlan(spec=spec, repo_match=repo, edit_plan=edit_plan, run_plan=run_plan)
    trace.json_block("Experiment plan", plan)
    return plan


def setup_experiment_workspace(
    plan: ExperimentPlan,
    *,
    scouting_run_dir: Path,
    lab_root: Path,
    trace: TraceRecorder,
    flux_request: FluxExperimentRequest | None = None,
) -> ExperimentWorkspace:
    experiment_id = _make_experiment_id(plan.spec.hypothesis_id)

    lab_root = ensure_dir(lab_root)
    repos_root = ensure_dir(lab_root / "repos")
    worktrees_root = ensure_dir(lab_root / "worktrees")
    plans_root = ensure_dir(lab_root / "plans")
    patches_root = ensure_dir(lab_root / "patches")
    runs_root = ensure_dir(lab_root / "runs")
    reports_root = ensure_dir(lab_root / "reports")
    ensure_dir(lab_root / "envs")

    worktree_dir = ensure_dir(worktrees_root / experiment_id)
    run_dir = ensure_dir(runs_root / experiment_id)
    experiment_patches_dir = ensure_dir(patches_root / experiment_id)
    experiment_reports_dir = ensure_dir(reports_root / experiment_id)
    scripts_dir = ensure_dir(worktree_dir / "scripts")
    manifest_path = worktree_dir / "workspace_manifest.json"
    repo_manifest_path = worktree_dir / "repo_manifest.json"
    backend_request_path = worktree_dir / "backend_request.json"
    plan_path = plans_root / f"{experiment_id}.json"

    workspace = ExperimentWorkspace(
        experiment_id=experiment_id,
        scouting_run_dir=str(scouting_run_dir),
        hypothesis_id=plan.spec.hypothesis_id,
        root_dir=str(lab_root.resolve()),
        repo_cache_dir=str(repos_root.resolve()),
        worktree_dir=str(worktree_dir.resolve()),
        patches_dir=str(experiment_patches_dir.resolve()),
        run_dir=str(run_dir.resolve()),
        reports_dir=str(experiment_reports_dir.resolve()),
        scripts_dir=str(scripts_dir.resolve()),
        plan_path=str(plan_path.resolve()),
        manifest_path=str(manifest_path.resolve()),
        repo_manifest_path=str(repo_manifest_path.resolve()),
        backend_request_path=str(backend_request_path.resolve()),
    )

    write_json(plan_path, {
        "experiment_id": experiment_id,
        "scouting_run_dir": str(scouting_run_dir),
        "hardware_profile": AUTODL_H800_PROFILE,
        "plan": plan,
        "flux_experiment_request": flux_request,
    })
    write_json(manifest_path, {
        "experiment_id": experiment_id,
        "hypothesis_id": plan.spec.hypothesis_id,
        "scouting_run_dir": str(scouting_run_dir),
        "status": "planned",
        "hardware_profile": AUTODL_H800_PROFILE,
        "directories": {
            "repo_cache_dir": str(repos_root),
            "worktree_dir": str(worktree_dir),
            "patches_dir": str(experiment_patches_dir),
            "run_dir": str(run_dir),
            "reports_dir": str(experiment_reports_dir),
            "scripts_dir": str(scripts_dir),
        },
        "flux_enabled": bool(flux_request and flux_request.enabled),
    })

    repo_manifest = {
        "repo_url": plan.repo_match.repo_url,
        "repo_name": plan.repo_match.repo_name,
        "supported_task": plan.repo_match.supported_task,
        "train_entry": plan.repo_match.train_entry,
        "eval_entry": plan.repo_match.eval_entry,
        "status": "repo_not_selected" if plan.repo_match.repo_url == "TBD" else ("pending_local_copy" if plan.repo_match.local_repo_path else "pending_clone"),
        "notes": plan.repo_match.notes,
        "local_repo_path": plan.repo_match.local_repo_path,
        "script_hints": plan.repo_match.script_hints,
        "execution_profile": plan.repo_match.execution_profile,
    }
    if flux_request is not None and flux_request.enabled:
        repo_manifest.update({
            "status": "local_flux_repo_copied",
            "repo_name": flux_request.target_repo_dirname,
            "source_repo_path": flux_request.source_repo_path,
            "baseline_entry": flux_request.baseline_entry,
            "modified_entry": flux_request.modified_entry,
            "eval_entry": flux_request.eval_entry,
            "model_name": flux_request.model_name,
        })
    write_json(repo_manifest_path, repo_manifest)

    if flux_request is not None and flux_request.enabled:
        _write_flux_package(plan, workspace, flux_request)
    elif plan.repo_match.local_repo_path and plan.repo_match.execution_profile == "taylorseer-local":
        _write_local_repo_package(plan, workspace)

    _write_experiment_scripts(plan, workspace, flux_request)
    _write_manual_execution_guide(plan, workspace, flux_request)

    trace.heading("experiment workspace")
    trace.json_block("Experiment workspace", workspace)
    return workspace

def initialize_backend_request(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    autodl: AutoDLConfig,
    trace: TraceRecorder,
) -> ExperimentBackendRequest:
    request = build_autodl_backend_request(plan, workspace, autodl)
    write_json(Path(workspace.backend_request_path), request)
    trace.heading("experiment backend")
    trace.json_block("Backend request", request)
    return request


def initialize_ssh_remote_request(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    ssh_remote: SSHRemoteConfig,
    trace: TraceRecorder,
) -> SSHRemoteRequest | None:
    if not ssh_remote.enabled or not ssh_remote.host:
        return None
    request = build_ssh_remote_request(plan, workspace, ssh_remote)
    write_json(Path(workspace.worktree_dir) / "ssh_remote_request.json", request)
    _write_ssh_helper_scripts(workspace, request)
    trace.heading("ssh remote")
    trace.json_block("SSH remote request", request)
    return request


def initialize_experiment_report(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    trace: TraceRecorder,
) -> ExperimentReport:
    report = ExperimentReport(
        experiment_id=workspace.experiment_id,
        hypothesis_id=plan.spec.hypothesis_id,
        status="planned",
        baseline_result="pending",
        modified_result="pending",
        delta="pending",
        supports_hypothesis="unknown",
        failure_type="none",
        evidence_strength="not available yet",
        next_action="bind one repo, confirm dataset path, reproduce one baseline, then run one single-variable modified experiment",
        notes=[
            "Workspace initialized before any repo clone or code edit.",
            "All experiment changes should happen under lab/worktrees, not in the main project tree.",
            "Backend request and shell scripts were generated, but no remote submission has happened yet.",
            "Target execution environment is 1x H800 AutoDL instance under /root/autodl-tmp.",
            "Current plan assumes a single-variable experiment under an explicit fairness protocol.",
        ],
    )
    report_path = Path(workspace.reports_dir) / "experiment_report.json"
    write_json(report_path, report)
    trace.heading("experiment report")
    trace.json_block("Experiment report", report)
    return report



def validate_experiment_workspace(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    trace: TraceRecorder,
    *,
    flux_request: FluxExperimentRequest | None = None,
) -> ExperimentValidation:
    checked_files = [
        workspace.plan_path,
        workspace.manifest_path,
        workspace.repo_manifest_path,
        workspace.backend_request_path,
        str(Path(workspace.scripts_dir) / "prepare_env.ps1"),
        str(Path(workspace.scripts_dir) / "run_baseline.ps1"),
        str(Path(workspace.scripts_dir) / "run_modified.ps1"),
        str(Path(workspace.scripts_dir) / "run_eval.ps1"),
    ]
    errors: list[str] = []
    warnings: list[str] = []

    for file_path in checked_files:
        if not Path(file_path).exists():
            errors.append(f"missing required artifact: {file_path}")

    if plan.repo_match.repo_url == "TBD":
        warnings.append("repo binding is still TBD; real execution should not start before selecting one repo.")
    if plan.repo_match.train_entry == "TBD" or plan.repo_match.eval_entry == "TBD":
        warnings.append("train/eval entry is still TBD; generated scripts remain placeholders.")
    eval_script_path = Path(workspace.scripts_dir) / "run_eval.ps1"
    if (
        eval_script_path.exists()
        and "TODO" in read_text(eval_script_path)
        and plan.repo_match.execution_profile != "taylorseer-local"
    ):
        warnings.append("evaluation script is still a stub and requires manual metric parsing or a custom parser.")
    if flux_request is not None and flux_request.enabled:
        repo_dir = Path(workspace.worktree_dir) / flux_request.target_repo_dirname
        if not repo_dir.exists():
            errors.append(f"flux repo copy missing: {repo_dir}")
    elif plan.repo_match.local_repo_path and plan.repo_match.execution_profile == "taylorseer-local":
        repo_dir = _local_repo_dir(plan, workspace)
        if not repo_dir.exists():
            errors.append(f"local repo copy missing: {repo_dir}")

    validation = ExperimentValidation(
        experiment_id=workspace.experiment_id,
        valid=not errors,
        errors=errors,
        warnings=warnings,
        checked_files=checked_files,
    )
    write_json(Path(workspace.reports_dir) / "experiment_validation.json", validation)
    trace.heading("experiment validation")
    trace.json_block("Experiment validation", validation)
    return validation


def execute_patch_plan(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    trace: TraceRecorder,
) -> PatchExecution:
    candidate_paths = _resolve_patch_targets(plan, workspace)
    applied_files: list[str] = []
    backup_files: list[str] = []
    notes: list[str] = []
    diff_path = str(Path(workspace.patches_dir) / "proposed_patch.diff")
    diff_chunks: list[str] = []

    template = select_semantic_patch_template(plan, workspace)
    if template is not None:
        try:
            target_path, patched, template_notes = apply_semantic_patch(plan, workspace, template)
            original = target_path.read_text(encoding="utf-8")
            backup_path = Path(workspace.patches_dir) / f"{target_path.name}.bak"
            backup_path.write_text(original, encoding="utf-8")
            backup_files.append(str(backup_path))
            target_path.write_text(patched, encoding="utf-8")
            applied_files.append(str(target_path))
            candidate_paths = [str(target_path)]
            diff_chunks.extend(
                unified_diff(
                    original.splitlines(keepends=True),
                    patched.splitlines(keepends=True),
                    fromfile=str(target_path),
                    tofile=str(target_path),
                )
            )
            notes.extend(template_notes)
            notes.append(f"semantic template applied: {template.name}")
            env_files = write_semantic_patch_env_files(workspace, template)
            notes.append(f"semantic env files: {env_files}")
            write_json(
                Path(workspace.reports_dir) / "semantic_patch_config.json",
                {
                    "template_name": template.name,
                    "description": template.description,
                    "target_relative_path": template.target_relative_path,
                    "env_vars": template.env_vars,
                    "notes": template.notes,
                },
            )
        except Exception as exc:
            notes.append(f"semantic template fallback triggered: {template.name} :: {exc}")

    for file_path in ([] if applied_files else candidate_paths[:1]):
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            notes.append(f"skip missing target: {path}")
            continue
        try:
            original = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            notes.append(f"skip non-text target: {path}")
            continue

        backup_path = Path(workspace.patches_dir) / f"{path.name}.bak"
        backup_path.write_text(original, encoding="utf-8")
        backup_files.append(str(backup_path))

        patched = _inject_patch_marker(path, original, plan)
        path.write_text(patched, encoding="utf-8")
        applied_files.append(str(path))

        diff_chunks.extend(
            unified_diff(
                original.splitlines(keepends=True),
                patched.splitlines(keepends=True),
                fromfile=str(path),
                tofile=str(path),
            )
        )

    Path(diff_path).write_text("".join(diff_chunks), encoding="utf-8")
    status = "applied" if applied_files else "no_patch_applied"
    summary = (
        f"patched {len(applied_files)} file(s) in worktree copy"
        if applied_files
        else "no patch was applied; no suitable text target was found"
    )
    execution = PatchExecution(
        experiment_id=workspace.experiment_id,
        status=status,
        target_files=candidate_paths,
        applied_files=applied_files,
        backup_files=backup_files,
        diff_path=diff_path,
        summary=summary,
        notes=notes,
    )
    write_json(Path(workspace.reports_dir) / "patch_execution.json", execution)
    trace.heading("patch execution")
    trace.json_block("Patch execution", execution)
    return execution


def run_short_eval(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    patch_execution: PatchExecution,
    trace: TraceRecorder,
) -> ShortEvalResult:
    checks_run: list[str] = []
    passed: list[str] = []
    failed: list[str] = []

    for file_path in patch_execution.applied_files:
        path = Path(file_path)
        if path.suffix.lower() == ".py":
            check_name = f"py_compile:{path.name}"
            checks_run.append(check_name)
            result = subprocess.run([sys.executable, "-m", "py_compile", str(path)], capture_output=True, text=True)
            if result.returncode == 0:
                passed.append(check_name)
            else:
                failed.append(f"{check_name}: {result.stderr.strip() or result.stdout.strip()}")
        elif path.suffix.lower() in {".sh", ".bash"}:
            check_name = f"shell_check:{path.name}"
            checks_run.append(check_name)
            ok, detail = _shell_syntax_check(path)
            if ok:
                passed.append(check_name)
            else:
                failed.append(f"{check_name}: {detail}")
        else:
            check_name = f"exists:{path.name}"
            checks_run.append(check_name)
            if path.exists():
                passed.append(check_name)
            else:
                failed.append(f"{check_name}: file missing")

    for script_name in ["run_baseline.sh", "run_modified.sh", "run_eval.sh"]:
        script_path = Path(workspace.scripts_dir) / script_name
        check_name = f"shell_check:{script_name}"
        checks_run.append(check_name)
        ok, detail = _shell_syntax_check(script_path)
        if ok:
            passed.append(check_name)
        else:
            failed.append(f"{check_name}: {detail}")

    status = "pass" if not failed and passed else ("fail" if failed else "no_checks")
    summary = f"{len(passed)} checks passed; {len(failed)} checks failed" if checks_run else "no short-eval checks were run"
    next_action = (
        "advance to real baseline and modified execution on the copied repo"
        if status == "pass"
        else "fix patch target selection or script generation before running heavy experiments"
    )
    result_obj = ShortEvalResult(
        experiment_id=workspace.experiment_id,
        status=status,
        checks_run=checks_run,
        passed_checks=passed,
        failed_checks=failed,
        summary=summary,
        next_action=next_action,
    )
    write_json(Path(workspace.reports_dir) / "short_eval_results.json", result_obj)
    trace.heading("short eval")
    trace.json_block("Short eval", result_obj)
    return result_obj


def select_survivor_after_short_eval(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    patch_execution: PatchExecution,
    short_eval: ShortEvalResult,
    trace: TraceRecorder,
) -> EvalSurvivorSelection:
    positive_signals: list[str] = []
    blocking_issues: list[str] = []

    if patch_execution.applied_files:
        positive_signals.append(f"patch applied to {len(patch_execution.applied_files)} file(s)")
    else:
        blocking_issues.append("no patch was applied to the worktree copy")

    if short_eval.status == "pass":
        positive_signals.append("all short-eval structural checks passed")
        verdict = "survive"
        reason = "patched worktree remains structurally runnable at the script and syntax level"
        next_step = "run baseline and modified commands for first real signal"
    else:
        if short_eval.failed_checks:
            blocking_issues.extend(short_eval.failed_checks)
        verdict = "reject"
        reason = "short-eval checks failed before real execution"
        next_step = "fix the generated patch or wrappers before spending GPU budget"

    selection = EvalSurvivorSelection(
        experiment_id=workspace.experiment_id,
        verdict=verdict,
        reason=reason,
        positive_signals=positive_signals,
        blocking_issues=blocking_issues,
        recommended_next_step=next_step,
    )
    write_json(Path(workspace.reports_dir) / "survivors_after_short_eval.json", selection)
    trace.heading("survivor after short eval")
    trace.json_block("Survivor selection", selection)
    return selection


def ingest_experiment_results(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    trace: TraceRecorder,
) -> ResultIngestion:
    report_path = Path(workspace.reports_dir) / "experiment_report.json"
    run_dir = Path(workspace.run_dir)
    reports_dir = Path(workspace.reports_dir)
    report_payload = read_json(report_path) if report_path.exists() else {}
    metric_sources = _collect_metric_sources(run_dir, reports_dir)
    parsed_metrics = _collect_metrics(metric_sources)
    report_payload = _autofill_experiment_report(report_payload, parsed_metrics, plan)
    if report_payload:
        write_json(report_path, report_payload)

    baseline_result = str(report_payload.get("baseline_result", "pending"))
    modified_result = str(report_payload.get("modified_result", "pending"))
    delta = str(report_payload.get("delta", "pending"))
    has_completed_results = all(value != "pending" for value in [baseline_result, modified_result, delta])

    if has_completed_results:
        status = "results_ingested"
        summary = f"baseline={baseline_result}; modified={modified_result}; delta={delta}"
        next_action = "review whether the observed delta really supports the hypothesis and update failure analysis if needed"
    elif metric_sources or parsed_metrics:
        status = "partial_logs_detected"
        summary = "发现了运行日志或指标文件，但 experiment_report 仍未完成完整回填。"
        next_action = "inspect auto-parsed metrics and confirm whether experiment_report.json needs manual correction"
    else:
        status = "pending"
        summary = "尚未发现可回填的实验结果。"
        next_action = "run baseline / modified / eval scripts first, then fill experiment_report.json"

    ingestion = ResultIngestion(
        experiment_id=workspace.experiment_id,
        status=status,
        metric_sources=metric_sources[:20],
        parsed_metrics=parsed_metrics,
        summary=summary,
        next_action=next_action,
    )
    write_json(Path(workspace.reports_dir) / "result_ingestion.json", ingestion)
    trace.heading("result ingestion")
    trace.json_block("Result ingestion", ingestion)
    return ingestion


def _collect_metric_sources(run_dir: Path, reports_dir: Path) -> list[str]:
    allowed_suffixes = {".json", ".txt", ".log", ".md"}
    seen: set[str] = set()
    metric_sources: list[str] = []
    for root in [run_dir, reports_dir]:
        if not root.exists():
            continue
        for path in sorted(root.glob("**/*")):
            if not path.is_file() or path.suffix.lower() not in allowed_suffixes:
                continue
            normalized = str(path.resolve())
            if normalized in seen:
                continue
            seen.add(normalized)
            metric_sources.append(str(path))
    return metric_sources


def _write_flux_package(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    flux_request: FluxExperimentRequest,
) -> None:
    worktree_dir = Path(workspace.worktree_dir)
    scripts_dir = Path(workspace.scripts_dir)
    repo_dir = worktree_dir / flux_request.target_repo_dirname
    inputs_dir = ensure_dir(worktree_dir / "inputs")
    outputs_dir = ensure_dir(worktree_dir / "outputs")
    ensure_dir(outputs_dir / "baseline")
    ensure_dir(outputs_dir / "modified")
    ensure_dir(outputs_dir / "eval")
    ensure_dir(outputs_dir / "geneval")

    _copy_local_repo(Path(flux_request.source_repo_path), repo_dir)

    prompts_path = inputs_dir / "prompts.txt"
    metadata_path = inputs_dir / "geneval_metadata.jsonl"
    write_json(worktree_dir / "flux_experiment_request.json", flux_request)
    write_json(repo_dir / "flux_experiment_request.json", flux_request)

    prompts_text = "\n".join(prompt.strip() for prompt in flux_request.prompt_items if prompt.strip())
    prompts_path.write_text(prompts_text + "\n", encoding="utf-8")
    metadata_lines = [json.dumps({"prompt": prompt}, ensure_ascii=False) for prompt in flux_request.prompt_items if prompt.strip()]
    metadata_path.write_text("\n".join(metadata_lines) + ("\n" if metadata_lines else ""), encoding="utf-8")

    _write_text(scripts_dir / "taylorseer_flux_config.sh", _taylorseer_flux_config_sh(flux_request, workspace))
    _write_text(scripts_dir / "collect_flux_metrics.py", _collect_flux_metrics_py())
    _write_text(scripts_dir / "flux_env.sh", _flux_env_sh(flux_request, workspace))
    _write_text(scripts_dir / "download_flux_weights.sh", _download_flux_weights_sh(flux_request, workspace))
    _write_text(scripts_dir / "prepare_flux_env.sh", _prepare_flux_env_sh(flux_request, workspace))
    _write_text(scripts_dir / "run_flux_baseline.sh", _run_flux_baseline_sh(flux_request, workspace))
    _write_text(scripts_dir / "run_flux_modified.sh", _run_flux_modified_sh(flux_request, workspace))
    _write_text(scripts_dir / "run_flux_eval.sh", _run_flux_eval_sh(flux_request, workspace))
    _write_text(scripts_dir / "run_flux_suite.sh", _run_flux_suite_sh())


def _write_local_repo_package(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> None:
    source_repo = Path(plan.repo_match.local_repo_path)
    target_repo = Path(workspace.worktree_dir) / source_repo.name
    outputs_dir = ensure_dir(Path(workspace.worktree_dir) / "outputs")
    ensure_dir(outputs_dir / "baseline")
    ensure_dir(outputs_dir / "modified")
    ensure_dir(outputs_dir / "eval")
    if source_repo.exists():
        _copy_local_repo(source_repo, target_repo)
    package_payload = {
        "source_repo_path": str(source_repo),
        "copied_repo_path": str(target_repo),
        "script_hints": plan.repo_match.script_hints,
        "train_entry": plan.repo_match.train_entry,
        "eval_entry": plan.repo_match.eval_entry,
        "execution_profile": plan.repo_match.execution_profile,
    }
    write_json(Path(workspace.worktree_dir) / "local_repo_package.json", package_payload)
    _write_text(Path(workspace.scripts_dir) / "evaluate_metrics.py", _evaluate_metrics_py())


def _write_experiment_scripts(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    flux_request: FluxExperimentRequest | None = None,
) -> None:
    scripts_dir = Path(workspace.scripts_dir)
    if flux_request is not None and flux_request.enabled:
        _write_text(scripts_dir / "prepare_env.sh", _delegate_sh("prepare_flux_env.sh"))
        _write_text(scripts_dir / "run_baseline.sh", _delegate_sh("run_flux_baseline.sh"))
        _write_text(scripts_dir / "run_modified.sh", _delegate_sh("run_flux_modified.sh"))
        _write_text(scripts_dir / "run_eval.sh", _delegate_sh("run_flux_eval.sh"))
        _write_text(scripts_dir / "prepare_env.ps1", _delegate_ps1("prepare_flux_env.sh"))
        _write_text(scripts_dir / "run_baseline.ps1", _delegate_ps1("run_flux_baseline.sh"))
        _write_text(scripts_dir / "run_modified.ps1", _delegate_ps1("run_flux_modified.sh"))
        _write_text(scripts_dir / "run_eval.ps1", _delegate_ps1("run_flux_eval.sh"))
        return
    if plan.repo_match.local_repo_path and plan.repo_match.execution_profile == "taylorseer-local":
        _write_text(scripts_dir / "prepare_env.sh", _prepare_local_repo_env_sh(plan, workspace))
        _write_text(scripts_dir / "run_baseline.sh", _run_local_repo_baseline_sh(plan, workspace))
        _write_text(scripts_dir / "run_modified.sh", _run_local_repo_modified_sh(plan, workspace))
        _write_text(scripts_dir / "run_eval.sh", _run_local_repo_eval_sh(plan, workspace))
        _write_text(scripts_dir / "prepare_env.ps1", _prepare_local_repo_env_ps1(plan, workspace))
        _write_text(scripts_dir / "run_baseline.ps1", _run_local_repo_baseline_ps1(plan, workspace))
        _write_text(scripts_dir / "run_modified.ps1", _run_local_repo_modified_ps1(plan, workspace))
        _write_text(scripts_dir / "run_eval.ps1", _run_local_repo_eval_ps1(plan, workspace))
        return

    _write_text(scripts_dir / "prepare_env.sh", _prepare_env_sh(plan, workspace))
    _write_text(scripts_dir / "run_baseline.sh", _run_baseline_sh(plan, workspace))
    _write_text(scripts_dir / "run_modified.sh", _run_modified_sh(plan, workspace))
    _write_text(scripts_dir / "run_eval.sh", _run_eval_sh(plan, workspace))
    _write_text(scripts_dir / "prepare_env.ps1", _prepare_env_ps1(plan, workspace))
    _write_text(scripts_dir / "run_baseline.ps1", _run_baseline_ps1(plan, workspace))
    _write_text(scripts_dir / "run_modified.ps1", _run_modified_ps1(plan, workspace))
    _write_text(scripts_dir / "run_eval.ps1", _run_eval_ps1(plan, workspace))


def _write_manual_execution_guide(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    flux_request: FluxExperimentRequest | None = None,
) -> None:
    manual_path = Path(workspace.worktree_dir) / "manual_execution.md"
    fairness = "\n".join(f"- {item}" for item in plan.spec.fairness_protocol)
    flux_section = ""
    local_repo_section = ""
    if flux_request is not None and flux_request.enabled:
        flux_section = f"""
## FLUX Package

- Local source repo: `{flux_request.source_repo_path}`
- Copied repo directory: `{workspace.worktree_dir}/{flux_request.target_repo_dirname}`
- Model: `{flux_request.model_name}`
- Prompt file: `{workspace.worktree_dir}/inputs/prompts.txt`
- Geneval metadata: `{workspace.worktree_dir}/inputs/geneval_metadata.jsonl`
- Baseline entry: `{flux_request.baseline_entry}`
- Modified entry: `{flux_request.modified_entry}`
- Eval entry: `{flux_request.eval_entry}`
- Quality scoring status: {flux_request.quality_scoring_status}
- Efficiency metric: {flux_request.efficiency_metric}

Recommended execution order:
1. `bash scripts/prepare_flux_env.sh`
2. `bash scripts/download_flux_weights.sh`
3. `bash scripts/run_flux_baseline.sh`
 4. `bash scripts/run_flux_modified.sh`
 5. `bash scripts/run_flux_eval.sh`
"""
    elif plan.repo_match.local_repo_path and plan.repo_match.execution_profile == "taylorseer-local":
        script_items = "\n".join(f"- `{item}`" for item in plan.repo_match.script_hints) or "- none"
        local_repo_section = f"""
## Local TaylorSeer Package

- Local source repo: `{plan.repo_match.local_repo_path}`
- Copied repo directory: `{workspace.worktree_dir}/{plan.repo_match.repo_name}`
- Train entry: `{plan.repo_match.train_entry}`
- Eval entry: `{plan.repo_match.eval_entry}`
- Script hints:
{script_items}

Recommended execution order:
1. `bash scripts/prepare_env.sh`
2. `bash scripts/run_baseline.sh`
3. apply one isolated patch inside the copied repo
4. `bash scripts/run_modified.sh`
5. `bash scripts/run_eval.sh`
"""
    content = f"""
# Manual Execution Guide

## Target Environment

- GPU: {AUTODL_H800_PROFILE['gpu']} x{AUTODL_H800_PROFILE['gpu_count']}
- CPU: {AUTODL_H800_PROFILE['cpu_cores']} cores
- RAM: {AUTODL_H800_PROFILE['memory_gb']} GB
- Recommended workdir: {AUTODL_H800_PROFILE['recommended_workdir']}

## Goal

- Hypothesis ID: {plan.spec.hypothesis_id}
- Research question: {plan.spec.research_question}
- Task: {plan.spec.task}
- Benchmark: {plan.spec.benchmark}
- Metric: {plan.spec.metric}
- Single-variable change: {plan.spec.candidate_method_change}

## Fairness Protocol

{fairness}
{flux_section}
{local_repo_section}
## Manual Steps

1. Open AutoDL Jupyter or terminal.
2. Create a working directory under `{AUTODL_H800_PROFILE['recommended_workdir']}`.
3. If a FLUX package exists, use the generated FLUX scripts instead of the generic placeholders.
4. Confirm dataset path, prompt set, and official split if applicable.
5. Run baseline first under the exact fairness protocol above.
6. Record baseline metrics under `{workspace.reports_dir}`.
7. Apply only one isolated change: `{plan.spec.candidate_method_change}`.
8. Run the modified experiment.
9. Run evaluation and compare metrics.
10. Fill the result back into `experiment_report.json`.

## Files to Use

- Plan: `{workspace.plan_path}`
- Repo manifest: `{workspace.repo_manifest_path}`
- Backend request: `{workspace.backend_request_path}`
- Scripts: `{workspace.scripts_dir}`
- Report: `{_shell_path(workspace.reports_dir)}/experiment_report.json`
- Optional SSH request: `{workspace.worktree_dir}/ssh_remote_request.json`

## Safety Rules

- Do not edit the main `mygo` project tree for experiment code.
- Keep baseline and modified code paths clearly separated.
- If dataset preparation or metric computation is unclear, stop and document it before training.
- Use `screen` or Jupyter background execution for long runs.
- Do not continue if the repo is still `TBD`, unless a local FLUX package has already been copied into the worktree.
"""
    _write_text(manual_path, content)


def _write_ssh_helper_scripts(workspace: ExperimentWorkspace, request: SSHRemoteRequest) -> None:
    scripts_dir = Path(workspace.scripts_dir)
    helpers = {
        "ssh_sync.sh": request.sync_command_with_password or request.sync_command,
        "ssh_prepare.sh": request.prepare_command_with_password or request.prepare_command,
        "ssh_baseline.sh": request.baseline_command_with_password or request.baseline_command,
        "ssh_modified.sh": request.modified_command_with_password or request.modified_command,
        "ssh_eval.sh": request.eval_command_with_password or request.eval_command,
        "ssh_status.sh": request.status_command_with_password or request.status_command,
        "ssh_fetch.sh": request.fetch_command_with_password or request.fetch_command,
    }
    for name, command in helpers.items():
        if not command:
            continue
        _write_text(scripts_dir / name, _shell_helper_script(command, request.password_env))
    ps_helpers = {
        "ssh_sync.ps1": request.sync_command,
        "ssh_prepare.ps1": request.prepare_command,
        "ssh_baseline.ps1": request.baseline_command,
        "ssh_modified.ps1": request.modified_command,
        "ssh_eval.ps1": request.eval_command,
        "ssh_status.ps1": request.status_command,
        "ssh_fetch.ps1": request.fetch_command,
    }
    for name, command in ps_helpers.items():
        if not command:
            continue
        _write_text(scripts_dir / name, _powershell_helper_script(command, request.password_env))


def _write_text(path: Path, content: str) -> None:
    path.write_text(content.strip() + "\n", encoding="utf-8")


def _shell_helper_script(command: str, password_env: str) -> str:
    return f"""
#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${{{password_env}:-}}" ]]; then
  echo "[ssh-helper] using password env {password_env} if sshpass is installed"
else
  echo "[ssh-helper] {password_env} is empty; falling back to plain ssh/scp semantics"
fi

{command}
"""


def _powershell_helper_script(command: str, password_env: str) -> str:
    return f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Write-Host '[ssh-helper] password env placeholder={password_env}'
Write-Host '[ssh-helper] if password auth is required on Windows, prefer a saved SSH profile or key. Bash helpers include sshpass variants.'
{command}
"""


def _shell_path(value: str | Path) -> str:
    return str(value).replace("\\", "/")

def _safe_shell_text(value: str) -> str:
    return str(value).replace("\\", "/").replace('"', "'").replace("\r", " ").replace("\n", " ")


def _prepare_env_sh(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    fairness = _safe_shell_text(json.dumps(plan.spec.fairness_protocol, ensure_ascii=False))
    return f"""
#!/usr/bin/env bash
set -euo pipefail

mkdir -p {AUTODL_H800_PROFILE['recommended_workdir']}
cd \"{_shell_path(workspace.worktree_dir)}\"
echo \"[prepare] experiment_id={_safe_shell_text(workspace.experiment_id)}\"
echo \"[prepare] hypothesis_id={_safe_shell_text(plan.spec.hypothesis_id)}\"
echo \"[prepare] task={_safe_shell_text(plan.spec.task)}\"
echo \"[prepare] benchmark={_safe_shell_text(plan.spec.benchmark)}\"
echo \"[prepare] repo_url={_safe_shell_text(plan.repo_match.repo_url)}\"
echo \"[prepare] fairness_protocol={fairness}\"
echo \"[prepare] TODO: bind one repo and confirm dataset before training.\"
"""


def _run_baseline_sh(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    fairness = _safe_shell_text(json.dumps(plan.spec.fairness_protocol, ensure_ascii=False))
    return f"""
#!/usr/bin/env bash
set -euo pipefail

cd \"{_shell_path(workspace.worktree_dir)}\"
echo \"[baseline] {_safe_shell_text(plan.run_plan.baseline_run)}\"
echo \"[baseline] task={_safe_shell_text(plan.spec.task)}\"
echo \"[baseline] benchmark={_safe_shell_text(plan.spec.benchmark)}\"
echo \"[baseline] metric={_safe_shell_text(plan.run_plan.metric_to_watch)}\"
echo \"[baseline] train_entry={_safe_shell_text(plan.repo_match.train_entry)}\"
echo \"[baseline] eval_entry={_safe_shell_text(plan.repo_match.eval_entry)}\"
echo \"[baseline] fairness_protocol={fairness}\"
echo \"[baseline] TODO: replace this stub with the real baseline command after repo binding.\"
"""


def _run_modified_sh(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    fairness = _safe_shell_text(json.dumps(plan.spec.fairness_protocol, ensure_ascii=False))
    targets = _safe_shell_text(json.dumps(plan.edit_plan.target_files, ensure_ascii=False))
    return f"""
#!/usr/bin/env bash
set -euo pipefail

cd \"{_shell_path(workspace.worktree_dir)}\"
echo \"[modified] {_safe_shell_text(plan.run_plan.modified_run)}\"
echo \"[modified] intended_change={_safe_shell_text(plan.edit_plan.intended_change)}\"
echo \"[modified] single_change={_safe_shell_text(plan.spec.candidate_method_change)}\"
echo \"[modified] target_files={targets}\"
echo \"[modified] fairness_protocol={fairness}\"
echo \"[modified] TODO: apply one isolated patch only, then run the modified command.\"
"""


def _run_eval_sh(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    stops = _safe_shell_text(json.dumps(plan.run_plan.stop_conditions, ensure_ascii=False))
    return f"""
#!/usr/bin/env bash
set -euo pipefail

cd \"{_shell_path(workspace.worktree_dir)}\"
echo \"[eval] expected_signal={_safe_shell_text(plan.run_plan.expected_signal)}\"
echo \"[eval] metric={_safe_shell_text(plan.run_plan.metric_to_watch)}\"
echo \"[eval] stop_conditions={stops}\"
echo \"[eval] TODO: parse logs/metrics into {_shell_path(workspace.reports_dir)}/experiment_report.json\"
"""
def _prepare_env_ps1(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    fairness = json.dumps(plan.spec.fairness_protocol, ensure_ascii=False)
    return f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Set-Location '{workspace.worktree_dir}'
Write-Host '[prepare] experiment_id={workspace.experiment_id}'
Write-Host '[prepare] hypothesis_id={plan.spec.hypothesis_id}'
Write-Host '[prepare] task={plan.spec.task}'
Write-Host '[prepare] benchmark={plan.spec.benchmark}'
Write-Host '[prepare] repo_url={plan.repo_match.repo_url}'
Write-Host '[prepare] fairness_protocol={fairness}'
Write-Host '[prepare] TODO: bind one repo and confirm dataset before training.'
"""


def _run_baseline_ps1(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    fairness = json.dumps(plan.spec.fairness_protocol, ensure_ascii=False)
    return f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Set-Location '{workspace.worktree_dir}'
Write-Host '[baseline] {plan.run_plan.baseline_run}'
Write-Host '[baseline] task={plan.spec.task}'
Write-Host '[baseline] benchmark={plan.spec.benchmark}'
Write-Host '[baseline] metric={plan.run_plan.metric_to_watch}'
Write-Host '[baseline] train_entry={plan.repo_match.train_entry}'
Write-Host '[baseline] eval_entry={plan.repo_match.eval_entry}'
Write-Host '[baseline] fairness_protocol={fairness}'
Write-Host '[baseline] TODO: replace this stub with the real baseline command after repo binding.'
"""


def _run_modified_ps1(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    targets = json.dumps(plan.edit_plan.target_files, ensure_ascii=False)
    fairness = json.dumps(plan.spec.fairness_protocol, ensure_ascii=False)
    return f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Set-Location '{workspace.worktree_dir}'
Write-Host '[modified] {plan.run_plan.modified_run}'
Write-Host '[modified] intended_change={plan.edit_plan.intended_change}'
Write-Host '[modified] single_change={plan.spec.candidate_method_change}'
Write-Host '[modified] target_files={targets}'
Write-Host '[modified] fairness_protocol={fairness}'
Write-Host '[modified] TODO: apply one isolated patch only, then run the modified command.'
"""


def _run_eval_ps1(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    stops = json.dumps(plan.run_plan.stop_conditions, ensure_ascii=False)
    return f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Set-Location '{workspace.worktree_dir}'
Write-Host '[eval] expected_signal={plan.run_plan.expected_signal}'
Write-Host '[eval] metric={plan.run_plan.metric_to_watch}'
Write-Host '[eval] stop_conditions={stops}'
Write-Host '[eval] TODO: parse logs/metrics into {_shell_path(workspace.reports_dir)}/experiment_report.json'
"""


def _taylorseer_flux_config_sh(flux_request: FluxExperimentRequest, workspace: ExperimentWorkspace) -> str:
    root = Path(workspace.worktree_dir)
    repo_dir = root / flux_request.target_repo_dirname
    reports_dir = Path(workspace.reports_dir)
    first_prompt = flux_request.prompt_items[0] if flux_request.prompt_items else "A detailed studio portrait with cinematic lighting."
    return f"""
#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=\"{_shell_path(root)}\"
REPO_DIR=\"{_shell_path(repo_dir)}\"
REPORTS_DIR=\"{_shell_path(reports_dir)}\"
PROMPT_FILE=\"{_shell_path(root / 'inputs' / 'prompts.txt')}\"
GENEVAL_METADATA=\"{_shell_path(root / 'inputs' / 'geneval_metadata.jsonl')}\"
BASELINE_OUTPUT_DIR=\"{_shell_path(root / 'outputs' / 'baseline')}\"
MODIFIED_OUTPUT_DIR=\"{_shell_path(root / 'outputs' / 'modified')}\"
EVAL_OUTPUT_DIR=\"{_shell_path(root / 'outputs' / 'eval')}\"
GENEVAL_OUTPUT_DIR=\"{_shell_path(root / 'outputs' / 'geneval')}\"
MODEL_NAME=\"{flux_request.model_name}\"
WIDTH={flux_request.width}
HEIGHT={flux_request.height}
NUM_STEPS={flux_request.num_steps}
GUIDANCE={flux_request.guidance}
BATCH_SIZE={flux_request.batch_size}
NUM_IMAGES_PER_PROMPT={flux_request.num_images_per_prompt}
SEED={flux_request.seed}
FIRST_PROMPT=\"{_safe_shell_text(first_prompt)}\"
QUALITY_SCORING_STATUS=\"{_safe_shell_text(flux_request.quality_scoring_status)}\"
EFFICIENCY_METRIC=\"{_safe_shell_text(flux_request.efficiency_metric)}\"
HF_TOKEN_ENV=\"{flux_request.hf_token_env}\"
REMOTE_WEIGHTS_ROOT=\"{_shell_path(flux_request.remote_weights_root)}\"

export HF_TOKEN=${{{flux_request.hf_token_env}:-}}
export FLUX_DEV=\"{_shell_path(Path(flux_request.remote_weights_root) / 'black-forest-labs/FLUX.1-dev/flux1-dev.safetensors')}\"
export FLUX_SCHNELL=\"{_shell_path(Path(flux_request.remote_weights_root) / 'black-forest-labs/FLUX.1-schnell/flux1-schnell.safetensors')}\"
export AE=\"{_shell_path(Path(flux_request.remote_weights_root) / 'black-forest-labs/FLUX.1-dev/ae.safetensors')}\"
export HF_HUB_ENABLE_HF_TRANSFER=1
"""


def _collect_flux_metrics_py() -> str:
    return """
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Collect standardized TaylorSeer-FLUX metrics.')
    parser.add_argument('--stage', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--report-dir', required=True)
    parser.add_argument('--elapsed-sec', required=True, type=float)
    parser.add_argument('--log-path', default='')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    image_count = len([p for p in output_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]) if output_dir.exists() else 0
    payload = {
        'stage': args.stage,
        'status': 'ok',
        'output_dir': str(output_dir).replace('\\', '/'),
        'elapsed_sec': round(float(args.elapsed_sec), 4),
        'image_count': image_count,
    }
    if args.log_path:
        log_path = Path(args.log_path)
        if log_path.exists():
            text = read_text(log_path, errors='ignore')
            match = re.search(r'Total\s+([0-9]+(?:\.[0-9]+)?)\s+TFLOPs', text)
            if match:
                payload['flops_tflops'] = float(match.group(1))
    stage_path = report_dir / f'{args.stage}_metrics.json'
    stage_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')

    summary_path = report_dir / 'flux_metrics.json'
    summary = {}
    if summary_path.exists():
        try:
            summary = read_json(summary_path)
        except Exception:
            summary = {}
    summary[f'{args.stage}_elapsed_sec'] = payload['elapsed_sec']
    summary[f'{args.stage}_image_count'] = payload['image_count']
    if 'flops_tflops' in payload:
        summary[f'{args.stage}_flops_tflops'] = payload['flops_tflops']
        summary['flops_tflops'] = payload['flops_tflops']
    summary['latest_stage'] = args.stage
    summary['latency'] = payload['elapsed_sec']
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
"""


def _flux_env_sh(flux_request: FluxExperimentRequest, workspace: ExperimentWorkspace) -> str:
    root = Path(workspace.worktree_dir)
    repo_dir = root / flux_request.target_repo_dirname
    return f"""
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"
source \"$SCRIPT_DIR/taylorseer_flux_config.sh\"

if [[ ! -d \"$REPO_DIR\" ]]; then
  echo \"[flux_env] missing repo directory: $REPO_DIR\" >&2
  exit 1
fi

mkdir -p \"$REPORTS_DIR\" \"$BASELINE_OUTPUT_DIR\" \"$MODIFIED_OUTPUT_DIR\" \"$EVAL_OUTPUT_DIR\" \"$GENEVAL_OUTPUT_DIR\"

if [[ -z \"${{HF_TOKEN:-}}\" ]]; then
  echo \"[flux_env] warning: env {flux_request.hf_token_env} is empty. weight download may fail.\"
fi

echo \"[flux_env] repo_dir=$REPO_DIR\"
echo \"[flux_env] reports_dir=$REPORTS_DIR\"
echo \"[flux_env] prompt_file=$PROMPT_FILE\"
"""


def _download_flux_weights_sh(flux_request: FluxExperimentRequest, workspace: ExperimentWorkspace) -> str:
    return f"""
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"
source \"$SCRIPT_DIR/flux_env.sh\"

if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo \"[download] installing huggingface_hub CLI\"
  python -m pip install -U huggingface_hub[cli]
fi

mkdir -p \"{_shell_path(Path(flux_request.remote_weights_root) / 'black-forest-labs/FLUX.1-dev')}\"
mkdir -p \"{_shell_path(Path(flux_request.remote_weights_root) / 'black-forest-labs/FLUX.1-schnell')}\"
mkdir -p \"{_shell_path(Path(flux_request.remote_weights_root) / 'google/t5-v1_1-xxl')}\"
mkdir -p \"{_shell_path(Path(flux_request.remote_weights_root) / 'openai/clip-vit-large-patch14')}\"

huggingface-cli download --token \"$HF_TOKEN\" --resume-download black-forest-labs/FLUX.1-dev --local-dir \"{_shell_path(Path(flux_request.remote_weights_root) / 'black-forest-labs/FLUX.1-dev')}\"
huggingface-cli download --token \"$HF_TOKEN\" --resume-download black-forest-labs/FLUX.1-schnell --local-dir \"{_shell_path(Path(flux_request.remote_weights_root) / 'black-forest-labs/FLUX.1-schnell')}\"
huggingface-cli download --token \"$HF_TOKEN\" --resume-download google/t5-v1_1-xxl --local-dir \"{_shell_path(Path(flux_request.remote_weights_root) / 'google/t5-v1_1-xxl')}\"
huggingface-cli download --token \"$HF_TOKEN\" --resume-download openai/clip-vit-large-patch14 --local-dir \"{_shell_path(Path(flux_request.remote_weights_root) / 'openai/clip-vit-large-patch14')}\"
"""


def _prepare_flux_env_sh(flux_request: FluxExperimentRequest, workspace: ExperimentWorkspace) -> str:
    root = Path(workspace.worktree_dir)
    repo_dir = root / flux_request.target_repo_dirname
    return f"""
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"
source \"$SCRIPT_DIR/flux_env.sh\"
cd \"$REPO_DIR\"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e \".[all]\"
python -m pip install -U huggingface_hub[cli]

echo \"[prepare_flux] repo ready at { _shell_path(repo_dir) }\"
echo \"[prepare_flux] prompt file: { _shell_path(root / 'inputs' / 'prompts.txt') }\"
echo \"[prepare_flux] run next: bash $SCRIPT_DIR/download_flux_weights.sh\"
"""


def _run_flux_baseline_sh(flux_request: FluxExperimentRequest, workspace: ExperimentWorkspace) -> str:
    return """
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/flux_env.sh"
cd "$REPO_DIR"
source .venv/bin/activate

START_TS=$(python - <<'PY'
import time
print(time.perf_counter())
PY
)
python -m flux --name "$MODEL_NAME" --height "$HEIGHT" --width "$WIDTH" --num_steps "$NUM_STEPS" --guidance "$GUIDANCE" --seed "$SEED" --prompt "$FIRST_PROMPT" --output_dir "$BASELINE_OUTPUT_DIR"
END_TS=$(python - <<'PY'
import time
print(time.perf_counter())
PY
)
ELAPSED=$(python - <<PY
start = float("$START_TS")
end = float("$END_TS")
print(max(0.0, end - start))
PY
)
python "$SCRIPT_DIR/collect_flux_metrics.py" --stage baseline --output-dir "$BASELINE_OUTPUT_DIR" --report-dir "$REPORTS_DIR" --elapsed-sec "$ELAPSED"
"""


def _run_flux_modified_sh(flux_request: FluxExperimentRequest, workspace: ExperimentWorkspace) -> str:
    return """
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/flux_env.sh"
cd "$REPO_DIR"
source .venv/bin/activate

START_TS=$(python - <<'PY'
import time
print(time.perf_counter())
PY
)
python src/sample.py --prompt_file "$PROMPT_FILE" --width "$WIDTH" --height "$HEIGHT" --model_name "$MODEL_NAME" --guidance "$GUIDANCE" --seed "$SEED" --num_images_per_prompt "$NUM_IMAGES_PER_PROMPT" --batch_size "$BATCH_SIZE" --output_dir "$MODIFIED_OUTPUT_DIR" --num_steps "$NUM_STEPS" --add_sampling_metadata
END_TS=$(python - <<'PY'
import time
print(time.perf_counter())
PY
)
ELAPSED=$(python - <<PY
start = float("$START_TS")
end = float("$END_TS")
print(max(0.0, end - start))
PY
)
python "$SCRIPT_DIR/collect_flux_metrics.py" --stage modified --output-dir "$MODIFIED_OUTPUT_DIR" --report-dir "$REPORTS_DIR" --elapsed-sec "$ELAPSED"
"""


def _run_flux_eval_sh(flux_request: FluxExperimentRequest, workspace: ExperimentWorkspace) -> str:
    return """
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/flux_env.sh"
cd "$REPO_DIR"
source .venv/bin/activate

FLOPS_LOG="$REPORTS_DIR/eval_flops.log"
START_TS=$(python - <<'PY'
import time
print(time.perf_counter())
PY
)
python src/sample.py --prompt_file "$PROMPT_FILE" --width "$WIDTH" --height "$HEIGHT" --model_name "$MODEL_NAME" --guidance "$GUIDANCE" --seed "$SEED" --num_images_per_prompt 1 --batch_size 1 --output_dir "$EVAL_OUTPUT_DIR" --num_steps "$NUM_STEPS" --test_FLOPs 2>&1 | tee "$FLOPS_LOG"
python src/geneval_flux.py "$GENEVAL_METADATA" --model_name "$MODEL_NAME" --width "$WIDTH" --height "$HEIGHT" --steps "$NUM_STEPS" --guidance "$GUIDANCE" --seed "$SEED" --batch_size 1 --n_samples 1 --output_dir "$GENEVAL_OUTPUT_DIR"
END_TS=$(python - <<'PY'
import time
print(time.perf_counter())
PY
)
ELAPSED=$(python - <<PY
start = float("$START_TS")
end = float("$END_TS")
print(max(0.0, end - start))
PY
)
python "$SCRIPT_DIR/collect_flux_metrics.py" --stage eval --output-dir "$GENEVAL_OUTPUT_DIR" --report-dir "$REPORTS_DIR" --elapsed-sec "$ELAPSED" --log-path "$FLOPS_LOG"
echo "[flux_eval] quality scoring status: $QUALITY_SCORING_STATUS"
echo "[flux_eval] efficiency metric: $EFFICIENCY_METRIC"
"""


def _run_flux_suite_sh() -> str:
    return """
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for stage in prepare_flux_env download_flux_weights run_flux_baseline run_flux_modified run_flux_eval; do
  echo "[run_flux_suite] stage=$stage"
  bash "$SCRIPT_DIR/${stage}.sh"
done
"""

def _delegate_sh(target_name: str) -> str:
    return f"""
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"
bash \"$SCRIPT_DIR/{target_name}\"
"""


def _delegate_ps1(target_name: str) -> str:
    return f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
bash "$scriptDir/{target_name}"
"""


def _copy_local_repo(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    shutil.copytree(
        source,
        destination,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns('.git', '__pycache__', '*.pyc', '.pytest_cache', '.mypy_cache', '.venv', 'outputs', 'results'),
    )


def _default_target_files(repo_match: RepoMatch, flux_request: FluxExperimentRequest | None) -> list[str]:
    if flux_request is not None and flux_request.enabled:
        target = _extract_flux_target_file(flux_request.modified_entry)
        return [target] if target else ["src/sample.py"]
    if repo_match.script_hints:
        return list(dict.fromkeys(repo_match.script_hints))
    if repo_match.local_repo_path:
        return [repo_match.train_entry, repo_match.eval_entry]
    return ["configs/*.yaml", "train.py", "eval.py"]


def _extract_flux_target_file(command_text: str) -> str:
    tokens = re.split(r"\s+", str(command_text).strip())
    for token in tokens:
        candidate = token.strip().strip("\"'")
        if candidate.endswith((".py", ".sh", ".bash")) and not candidate.startswith("-"):
            return candidate
    return ""


def _local_repo_dir(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> Path:
    source_repo = Path(plan.repo_match.local_repo_path) if plan.repo_match.local_repo_path else None
    if source_repo is not None and source_repo.name:
        return Path(workspace.worktree_dir) / source_repo.name
    return Path(workspace.worktree_dir) / plan.repo_match.repo_name


def _resolve_patch_targets(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> list[str]:
    repo_dir = _local_repo_dir(plan, workspace)
    resolved: list[str] = []
    for target in plan.edit_plan.target_files:
        if not target:
            continue
        candidate = repo_dir / target
        if candidate.exists():
            resolved.append(str(candidate))
    if resolved:
        return list(dict.fromkeys(resolved))

    fallback_candidates: list[Path] = []
    for relative in plan.repo_match.script_hints:
        candidate = repo_dir / relative
        if candidate.exists():
            fallback_candidates.append(candidate)
    return [str(path) for path in fallback_candidates[:2]]


def _inject_patch_marker(path: Path, original: str, plan: ExperimentPlan) -> str:
    marker = f"MYGOV5 PATCH NOTE: {plan.spec.hypothesis_id} :: {plan.spec.candidate_method_change}"
    if marker in original:
        return original
    if path.suffix.lower() in {".sh", ".bash"}:
        return f"# {marker}\n{original}"
    if path.suffix.lower() == ".py":
        return f"# {marker}\n{original}"
    return f"{marker}\n{original}"


def _shell_syntax_check(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "file missing"
    bash_path = shutil.which("bash")
    if bash_path:
        result = subprocess.run([bash_path, "-n", str(path)], capture_output=True, text=True)
        if result.returncode == 0:
            return True, "bash -n passed"
        return False, result.stderr.strip() or result.stdout.strip() or "bash syntax check failed"
    return True, "bash not available; downgraded to existence-only check"


def _resolve_repo_script(repo_dir: Path, relative_path: str) -> str:
    if not relative_path or relative_path == "TBD":
        return ""
    return _shell_path(repo_dir / relative_path)


def _prepare_local_repo_env_sh(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    repo_dir = _local_repo_dir(plan, workspace).resolve()
    hints = _safe_shell_text(json.dumps(plan.repo_match.script_hints, ensure_ascii=False))
    return f"""
#!/usr/bin/env bash
set -euo pipefail

cd "{_shell_path(workspace.worktree_dir)}"
echo "[prepare] local_repo={_safe_shell_text(plan.repo_match.local_repo_path)}"
echo "[prepare] copied_repo={_shell_path(repo_dir)}"
echo "[prepare] script_hints={hints}"
echo "[prepare] use the copied TaylorSeer repo and its existing AutoDL runners for first signal."
"""


def _run_local_repo_baseline_sh(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    repo_dir = _local_repo_dir(plan, workspace).resolve()
    train_script = _resolve_repo_script(repo_dir, plan.repo_match.train_entry)
    baseline_output_dir = _shell_path((Path(workspace.worktree_dir) / "outputs" / "baseline").resolve())
    baseline_env = _shell_path((Path(workspace.scripts_dir) / "semantic_patch_env_baseline.sh").resolve())
    return f"""
#!/usr/bin/env bash
set -euo pipefail

if [[ -f "{baseline_env}" ]]; then
  source "{baseline_env}"
fi
cd "{_shell_path(repo_dir)}"
echo "[baseline] repo={_shell_path(repo_dir)}"
echo "[baseline] train_entry={_safe_shell_text(plan.repo_match.train_entry)}"
rm -rf "{baseline_output_dir}"
mkdir -p "{baseline_output_dir}"
if [[ -n "{train_script}" && -f "{train_script}" ]]; then
  bash "{train_script}"
  if [[ -d "./results" ]]; then
    cp -r ./results/. "{baseline_output_dir}/"
  fi
else
  echo "[baseline] TODO: train_entry is missing. inspect script_hints in local_repo_package.json"
fi
"""


def _run_local_repo_modified_sh(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    repo_dir = _local_repo_dir(plan, workspace).resolve()
    train_script = _resolve_repo_script(repo_dir, plan.repo_match.train_entry)
    targets = _safe_shell_text(json.dumps(plan.edit_plan.target_files, ensure_ascii=False))
    modified_output_dir = _shell_path((Path(workspace.worktree_dir) / "outputs" / "modified").resolve())
    modified_env = _shell_path((Path(workspace.scripts_dir) / "semantic_patch_env_modified.sh").resolve())
    return f"""
#!/usr/bin/env bash
set -euo pipefail

if [[ -f "{modified_env}" ]]; then
  source "{modified_env}"
fi
cd "{_shell_path(repo_dir)}"
echo "[modified] intended_change={_safe_shell_text(plan.edit_plan.intended_change)}"
echo "[modified] target_files={targets}"
echo "[modified] apply one isolated patch inside the copied repo only."
rm -rf "{modified_output_dir}"
mkdir -p "{modified_output_dir}"
if [[ -n "{train_script}" && -f "{train_script}" ]]; then
  echo "[modified] rerunning train/baseline entry after patch: { _safe_shell_text(plan.repo_match.train_entry) }"
  bash "{train_script}"
  if [[ -d "./results" ]]; then
    cp -r ./results/. "{modified_output_dir}/"
  fi
else
  echo "[modified] TODO: train_entry is missing. inspect script_hints in local_repo_package.json"
fi
"""


def _run_local_repo_eval_sh(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    repo_dir = _local_repo_dir(plan, workspace).resolve()
    eval_script = _resolve_repo_script(repo_dir, plan.repo_match.eval_entry)
    reports_dir = _shell_path(Path(workspace.reports_dir).resolve())
    baseline_output_dir = _shell_path((Path(workspace.worktree_dir) / "outputs" / "baseline").resolve())
    modified_output_dir = _shell_path((Path(workspace.worktree_dir) / "outputs" / "modified").resolve())
    return f"""
#!/usr/bin/env bash
set -euo pipefail

cd "{_shell_path(repo_dir)}"
echo "[eval] eval_entry={_safe_shell_text(plan.repo_match.eval_entry)}"
if [[ -n "{eval_script}" && -f "{eval_script}" ]]; then
  bash "{eval_script}"
else
  echo "[eval] TODO: eval_entry is missing. inspect script_hints in local_repo_package.json"
fi
  python "{_shell_path((Path(workspace.scripts_dir) / 'evaluate_metrics.py').resolve())}" --test_folder "{modified_output_dir}" --reference_folder "{baseline_output_dir}" --report_dir "{reports_dir}"
"""


def _prepare_local_repo_env_ps1(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    repo_dir = _local_repo_dir(plan, workspace).resolve()
    hints = json.dumps(plan.repo_match.script_hints, ensure_ascii=False)
    return f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Set-Location '{workspace.worktree_dir}'
Write-Host '[prepare] local_repo={plan.repo_match.local_repo_path}'
Write-Host '[prepare] copied_repo={repo_dir}'
Write-Host '[prepare] script_hints={hints}'
"""


def _run_local_repo_baseline_ps1(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    repo_dir = _local_repo_dir(plan, workspace).resolve()
    train_script = str((repo_dir / plan.repo_match.train_entry).resolve()) if plan.repo_match.train_entry and plan.repo_match.train_entry != "TBD" else ""
    baseline_output_dir = str((Path(workspace.worktree_dir) / "outputs" / "baseline").resolve())
    baseline_env = str((Path(workspace.scripts_dir) / "semantic_patch_env_baseline.ps1").resolve())
    return f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (Test-Path '{baseline_env}') {{ . '{baseline_env}' }}
Set-Location '{repo_dir}'
Write-Host '[baseline] train_entry={plan.repo_match.train_entry}'
if (Test-Path '{baseline_output_dir}') {{ Remove-Item -Recurse -Force '{baseline_output_dir}' }}
New-Item -ItemType Directory -Force '{baseline_output_dir}' | Out-Null
if (Test-Path '{train_script}') {{
  bash '{train_script}'
  if (Test-Path '.\\results') {{ Copy-Item -Recurse -Force '.\\results\\*' '{baseline_output_dir}' }}
}} else {{
  Write-Host '[baseline] TODO: train_entry is missing. inspect script_hints in local_repo_package.json'
}}
"""


def _run_local_repo_modified_ps1(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    repo_dir = _local_repo_dir(plan, workspace).resolve()
    train_script = str((repo_dir / plan.repo_match.train_entry).resolve()) if plan.repo_match.train_entry and plan.repo_match.train_entry != "TBD" else ""
    targets = json.dumps(plan.edit_plan.target_files, ensure_ascii=False)
    modified_output_dir = str((Path(workspace.worktree_dir) / "outputs" / "modified").resolve())
    modified_env = str((Path(workspace.scripts_dir) / "semantic_patch_env_modified.ps1").resolve())
    return f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (Test-Path '{modified_env}') {{ . '{modified_env}' }}
Set-Location '{repo_dir}'
Write-Host '[modified] intended_change={plan.edit_plan.intended_change}'
Write-Host '[modified] target_files={targets}'
if (Test-Path '{modified_output_dir}') {{ Remove-Item -Recurse -Force '{modified_output_dir}' }}
New-Item -ItemType Directory -Force '{modified_output_dir}' | Out-Null
if (Test-Path '{train_script}') {{
  bash '{train_script}'
  if (Test-Path '.\\results') {{ Copy-Item -Recurse -Force '.\\results\\*' '{modified_output_dir}' }}
}} else {{
  Write-Host '[modified] TODO: train_entry is missing. inspect script_hints in local_repo_package.json'
}}
"""


def _run_local_repo_eval_ps1(plan: ExperimentPlan, workspace: ExperimentWorkspace) -> str:
    repo_dir = _local_repo_dir(plan, workspace).resolve()
    eval_script = str((repo_dir / plan.repo_match.eval_entry).resolve()) if plan.repo_match.eval_entry and plan.repo_match.eval_entry != "TBD" else ""
    reports_dir = str(Path(workspace.reports_dir).resolve())
    baseline_output_dir = str((Path(workspace.worktree_dir) / "outputs" / "baseline").resolve())
    modified_output_dir = str((Path(workspace.worktree_dir) / "outputs" / "modified").resolve())
    eval_script_py = str((Path(workspace.scripts_dir) / "evaluate_metrics.py").resolve())
    python_executable = str(Path(sys.executable).resolve())
    return f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Set-Location '{repo_dir}'
Write-Host '[eval] eval_entry={plan.repo_match.eval_entry}'
if (Test-Path '{eval_script}') {{
  bash '{eval_script}'
}} else {{
  Write-Host '[eval] TODO: eval_entry is missing. inspect script_hints in local_repo_package.json'
}}
& '{python_executable}' '{eval_script_py}' --test_folder '{modified_output_dir}' --reference_folder '{baseline_output_dir}' --report_dir '{reports_dir}'
"""


def _infer_task(question: str, protocol: Assessment) -> str:
    lowered = question.lower()
    if "cifar100" in lowered:
        return "cifar100 image classification"
    if "cifar-100" in lowered:
        return "cifar100 image classification"
    if "diffusion" in lowered and "cache" in lowered:
        return "diffusion cache / generative model acceleration"
    if "flux" in lowered:
        return "flux inference acceleration / image generation evaluation"
    for item in protocol.followup_opportunity:
        if any(token in item.lower() for token in ["cifar", "imagenet", "classification"]):
            return item.strip()
    return "task requires explicit repo binding before training"


def _pick_benchmark(question: str, protocol: Assessment) -> str:
    lowered = question.lower()
    if "cifar100" in lowered or "cifar-100" in lowered:
        return "CIFAR100"
    if "flux" in lowered:
        return "prompt-set image generation with latency / FLOPs and retained outputs"
    for item in protocol.followup_opportunity:
        if any(token in item.lower() for token in ["dataset", "benchmark", "cifar", "imagenet", "fvd"]):
            return item.strip()
    return "dataset / benchmark details require manual confirmation from the selected repo and paper"


def _pick_metric(question: str, protocol: Assessment) -> str:
    lowered = question.lower()
    if "cifar100" in lowered or "cifar-100" in lowered:
        return "top-1 accuracy plus mean/std over multiple seeds"
    if "flux" in lowered:
        return "latency and FLOPs plus retained generation outputs for manual or secondary quality review"
    for item in protocol.evidence:
        if any(token in item.lower() for token in ["fvd", "fid", "accuracy", "top-1", "metric"]):
            return item.strip()
    return "primary leaderboard metric plus at least one robustness / transfer / quality metric"


def _pick_single_change(hypothesis: CandidateHypothesis) -> str:
    if hypothesis.reusable_design_idea:
        return hypothesis.reusable_design_idea[0]
    text = hypothesis.core_claim.strip()
    return re.sub(r"\s+", " ", text)[:160]


def _minimal_validation(hypothesis: CandidateHypothesis, benchmark: str, metric: str) -> str:
    return (
        f"On {benchmark}, reproduce one baseline, then test exactly one isolated change under the same protocol. "
        f"Evaluate with {metric}. Minimal validation target: {hypothesis.minimal_experiment}"
    )


def _success_criterion(metric: str) -> str:
    return (
        f"Baseline reproduced, modified run completed, and the delta under {metric} is visible without violating the fairness protocol."
    )


def _fairness_protocol(question: str, metric: str) -> list[str]:
    protocol = [
        "same backbone / architecture family between baseline and modified run",
        "same train epochs and same optimizer family",
        "same augmentation pipeline unless augmentation itself is the variable under test",
        "same tuning budget and same compute budget",
        "no extra test-time ensemble unless baseline gets the same privilege",
        f"report {metric}",
    ]
    lowered = question.lower()
    if "cifar100" in lowered or "cifar-100" in lowered:
        protocol.append("report mean and std over at least 3 seeds if feasible")
    if "diffusion" in lowered or "flux" in lowered:
        protocol.append("report one quality metric or retained output set together with one efficiency metric")
    return protocol


def _pick_first(items: list[str], *, default: str) -> str:
    for item in items:
        if item.strip():
            return item.strip()
    return default



def _evaluate_metrics_py() -> str:
    return r"""
import os
import torch
import cv2
import numpy as np
import re
import argparse
import json
import lpips
from skimage.metrics import structural_similarity as ssim

os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def get_sorted_image_files(folder_path):
    image_files = []
    if not os.path.isdir(folder_path):
        return image_files
    for filename in os.listdir(folder_path):
        if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
            image_files.append(filename)
    def natural_sort_key(filename):
        match = re.search(r'img_(\d+)\.', filename)
        return int(match.group(1)) if match else 0
    return sorted(image_files, key=natural_sort_key)


def calculate_psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))


def calculate_ssim(img1, img2):
    if len(img1.shape) == 3 and img1.shape[2] == 3:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        return ssim(gray1, gray2, data_range=255)
    return ssim(img1, img2, data_range=255)


def preprocess_for_lpips(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return img * 2 - 1


def evaluate_all_metrics(test_folder, reference_folder=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = lpips.LPIPS(net='alex', verbose=False).to(device)
    image_files = get_sorted_image_files(test_folder)
    psnr_values = []
    ssim_values = []
    lpips_values = []
    for filename in image_files:
        try:
            img_path = os.path.join(test_folder, filename)
            if not reference_folder:
                continue
            ref_path = os.path.join(reference_folder, filename)
            if not os.path.exists(ref_path):
                continue
            img_cv = cv2.imread(img_path)
            ref_cv = cv2.imread(ref_path)
            if img_cv is None or ref_cv is None:
                continue
            if img_cv.shape != ref_cv.shape:
                ref_cv = cv2.resize(ref_cv, (img_cv.shape[1], img_cv.shape[0]))
            psnr_values.append(calculate_psnr(img_cv, ref_cv))
            ssim_values.append(calculate_ssim(img_cv, ref_cv))
            with torch.no_grad():
                img_lpips = preprocess_for_lpips(img_cv).to(device)
                ref_lpips = preprocess_for_lpips(ref_cv).to(device)
                lpips_values.append(lpips_model(img_lpips, ref_lpips).item())
        except Exception:
            continue
    results = {}
    if psnr_values:
        results['psnr'] = float(np.mean(psnr_values))
    if ssim_values:
        results['ssim'] = float(np.mean(ssim_values))
    if lpips_values:
        results['lpips'] = float(np.mean(lpips_values))
    return results


def main():
    parser = argparse.ArgumentParser(description='Unified metrics evaluation')
    parser.add_argument('--test_folder', type=str, required=True)
    parser.add_argument('--reference_folder', type=str, required=True)
    parser.add_argument('--report_dir', type=str, required=True)
    args = parser.parse_args()
    os.makedirs(args.report_dir, exist_ok=True)
    results = evaluate_all_metrics(test_folder=args.test_folder, reference_folder=args.reference_folder)
    print(f"{results.get('psnr', 0):.3f}")
    print(f"{results.get('ssim', 0):.4f}")
    print(f"{results.get('lpips', 0):.4f}")
    with open(os.path.join(args.report_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{results.get('psnr', 0):.3f}\n")
        f.write(f"{results.get('ssim', 0):.4f}\n")
        f.write(f"{results.get('lpips', 0):.4f}\n")
    with open(os.path.join(args.report_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
"""


def _collect_metrics(metric_sources: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    patterns = {
        "accuracy": re.compile(r"\b(?:acc|accuracy|top-1)\b[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
        "fid": re.compile(r"\bfid\b[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
        "fvd": re.compile(r"\bfvd\b[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
        "latency": re.compile(r"\blatency\b[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
        "flops": re.compile(r"\bflops?\b[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
        "psnr": re.compile(r"\bpsnr\b[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
        "ssim": re.compile(r"\bssim\b[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
        "lpips": re.compile(r"\blpips\b[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    }
    for source in metric_sources[:20]:
        path = Path(source)
        try:
            text = read_text(path, errors="ignore")
        except OSError:
            continue
        role = _detect_metric_role(path)
        for key, pattern in patterns.items():
            match = pattern.search(text)
            if not match:
                continue
            parsed.setdefault(key, match.group(1))
            if role != "unknown":
                parsed.setdefault(f"{role}_{key}", match.group(1))
        if path.name.lower() == "result.txt":
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if len(lines) >= 3:
                parsed.setdefault("psnr", lines[0])
                parsed.setdefault("ssim", lines[1])
                parsed.setdefault("lpips", lines[2])
                if role != "unknown":
                    parsed.setdefault(f"{role}_psnr", lines[0])
                    parsed.setdefault(f"{role}_ssim", lines[1])
                    parsed.setdefault(f"{role}_lpips", lines[2])
    return parsed


def _autofill_experiment_report(
    report_payload: dict[str, object],
    parsed_metrics: dict[str, str],
    plan: ExperimentPlan,
) -> dict[str, object]:
    if not report_payload:
        return report_payload

    preferred_metric = _preferred_metric_key(plan.spec.metric)
    baseline_value = _pick_metric_value(parsed_metrics, "baseline", preferred_metric)
    modified_value = _pick_metric_value(parsed_metrics, "modified", preferred_metric)

    if baseline_value is None and len(parsed_metrics) == 1:
        only_value = next(iter(parsed_metrics.values()))
        baseline_value = _to_float(only_value)
    if baseline_value is not None and str(report_payload.get("baseline_result", "pending")) == "pending":
        report_payload["baseline_result"] = f"{preferred_metric}={baseline_value:.4f}"
    if modified_value is not None and str(report_payload.get("modified_result", "pending")) == "pending":
        report_payload["modified_result"] = f"{preferred_metric}={modified_value:.4f}"

    if baseline_value is None or modified_value is None:
        quality_bundle = _extract_quality_bundle(parsed_metrics)
        if quality_bundle:
            if str(report_payload.get("baseline_result", "pending")) == "pending":
                report_payload["baseline_result"] = "reference_images=baseline_output"
            if str(report_payload.get("modified_result", "pending")) == "pending":
                report_payload["modified_result"] = (
                    f"psnr={quality_bundle['psnr']:.3f}; "
                    f"ssim={quality_bundle['ssim']:.4f}; "
                    f"lpips={quality_bundle['lpips']:.4f}"
                )
            report_payload["delta"] = (
                f"quality_bundle_ready: psnr={quality_bundle['psnr']:.3f}, "
                f"ssim={quality_bundle['ssim']:.4f}, "
                f"lpips={quality_bundle['lpips']:.4f}"
            )
            report_payload["supports_hypothesis"] = "unknown"
            report_payload["evidence_strength"] = "auto-parsed quality bundle"
            report_payload["status"] = "results_available"
            report_payload["next_action"] = (
                "combine the quality bundle with an efficiency metric before final acceptance"
            )
            notes = report_payload.get("notes", [])
            if isinstance(notes, list):
                note = (
                    "Auto-ingested diffusion quality bundle from evaluation script: "
                    f"psnr={quality_bundle['psnr']:.3f}, "
                    f"ssim={quality_bundle['ssim']:.4f}, "
                    f"lpips={quality_bundle['lpips']:.4f}."
                )
                if note not in notes:
                    notes.append(note)
                report_payload["notes"] = notes
            return report_payload
        if parsed_metrics and str(report_payload.get("evidence_strength", "not available yet")) == "not available yet":
            report_payload["evidence_strength"] = "weak auto-parsed evidence"
        return report_payload

    delta_value = modified_value - baseline_value
    report_payload["delta"] = _format_delta(preferred_metric, delta_value)
    report_payload["supports_hypothesis"] = _supports_hypothesis(preferred_metric, delta_value)
    report_payload["evidence_strength"] = "auto-parsed from run logs"
    report_payload["status"] = "results_available"
    report_payload["next_action"] = "verify the parsed metrics against the raw logs and finalize the experiment conclusion"
    notes = report_payload.get("notes", [])
    if isinstance(notes, list):
        note = f"Auto-ingested metric: baseline={baseline_value:.4f}, modified={modified_value:.4f}, delta={delta_value:+.4f} ({preferred_metric})."
        if note not in notes:
            notes.append(note)
        report_payload["notes"] = notes
    return report_payload


def _detect_metric_role(path: Path) -> str:
    lowered = str(path).lower()
    if "baseline" in lowered:
        return "baseline"
    if "modified" in lowered or "variant" in lowered:
        return "modified"
    if "eval" in lowered:
        return "eval"
    return "unknown"


def _preferred_metric_key(metric_text: str) -> str:
    lowered = metric_text.lower()
    for key in ["accuracy", "fid", "fvd", "latency", "flops", "psnr", "ssim", "lpips"]:
        if key in lowered:
            return key
    return "accuracy"


def _pick_metric_value(parsed_metrics: dict[str, str], role: str, metric_key: str) -> float | None:
    value = parsed_metrics.get(f"{role}_{metric_key}")
    if value is not None:
        return _to_float(value)
    return None


def _extract_quality_bundle(parsed_metrics: dict[str, str]) -> dict[str, float] | None:
    keys = ["psnr", "ssim", "lpips"]
    bundle: dict[str, float] = {}
    for key in keys:
        value = _to_float(parsed_metrics.get(key))
        if value is None:
            return None
        bundle[key] = value
    return bundle


def _to_float(value: str | float | int | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_delta(metric_key: str, delta_value: float) -> str:
    direction = "improved" if _is_improvement(metric_key, delta_value) else "degraded"
    return f"{metric_key} {direction} by {delta_value:+.4f}"


def _supports_hypothesis(metric_key: str, delta_value: float) -> str:
    return "yes" if _is_improvement(metric_key, delta_value) else "no"


def _is_improvement(metric_key: str, delta_value: float) -> bool:
    if metric_key in {"fid", "fvd", "latency", "flops", "lpips"}:
        return delta_value < 0
    return delta_value > 0


def _make_experiment_id(hypothesis_id: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{slugify(hypothesis_id)}-{timestamp}"



















