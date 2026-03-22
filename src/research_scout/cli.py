from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from research_scout.checkpoint import read_checkpoint, write_checkpoint
from research_scout.config import AppConfig
from research_scout.experiment import ingest_experiment_results
from research_scout.models import EditPlan, ExperimentPlan, ExperimentSpec, ExperimentWorkspace, RepoMatch, RunPlan
from research_scout.pipeline import run_pipeline
from research_scout.remote_flux_experiment import run_remote_flux_experiment
from research_scout.remote_flux import run_remote_flux
from research_scout.runner import execute_local_experiment, execute_ssh_experiment, load_ssh_request, load_workspace, run_local_stage, run_ssh_stage
from research_scout.manual_papers import bootstrap_manual_papers
from research_scout.trace import TraceRecorder
from research_scout.utils import read_json, write_json


GATE_FILES = {
    "literature": "literature_checkpoint.json",
    "idea": "idea_checkpoint.json",
    "human": "human_checkpoint.json",
}


GATE_STAGES = {
    "literature": "literature_checkpoint",
    "idea": "idea_checkpoint",
    "human": "human_checkpoint",
}


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(prog="mygo", description="MYGOV5 repo-bound optimizer pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the optimizer pipeline")
    run_parser.add_argument("--question", "-q", help="Optimization objective or repository-bound acceleration question")
    run_parser.add_argument(
        "--mode",
        default="mixed",
        choices=["mixed", "sota", "benchmark", "missing_spot", "manual_only"],
        help="manual_only disables retrieval and uses only manual_papers plus repo code context",
    )
    run_parser.add_argument("--mock", action="store_true", help="Run with mock retrieval and mock LLM")
    run_parser.add_argument("--output-root", default="runs", help="Output directory root")
    run_parser.add_argument("--resume", action="store_true", help="Resume from an existing run directory")
    run_parser.add_argument("--run-dir", help="Existing run directory to resume from")
    run_parser.add_argument("--repo-root", help="Optional local repository path used for code-aware idea filtering")
    run_parser.add_argument("--repo-hint", action="append", default=[], help="Optional repo hint; may be passed multiple times")
    run_parser.add_argument("--interactive-checkpoints", action="store_true", help="Prompt in the terminal when a supported checkpoint is reached")
    run_parser.add_argument(
        "--optimizer-fastpath",
        action="store_true",
        help="Bypass manual gates for local repo-bound optimizer testing and continue directly into repo analysis/planning",
    )

    checkpoint_parser = subparsers.add_parser("checkpoint", help="Show or update a workflow gate")
    checkpoint_parser.add_argument("--run-dir", required=True, help="Run directory containing checkpoint files")
    checkpoint_parser.add_argument("--kind", default="human", choices=sorted(GATE_FILES.keys()), help="Which workflow gate to inspect or update")
    checkpoint_parser.add_argument("action", choices=["show", "approve", "reject"], help="Checkpoint action")
    checkpoint_parser.add_argument("--note", default="", help="Optional note recorded into the checkpoint summary")

    ingest_parser = subparsers.add_parser("ingest-results", help="Refresh result ingestion without rerunning the whole pipeline")
    ingest_parser.add_argument("--run-dir", required=True, help="Run directory containing experiment artifacts")

    seed_parser = subparsers.add_parser("seed-manual-papers", help="Write built-in paper references into manual_papers/")
    seed_parser.add_argument("--profile", default="diffusion_cache_taylorseer", help="Built-in paper profile name")
    seed_parser.add_argument("--manual-root", default="manual_papers", help="Manual paper root directory")
    seed_parser.add_argument("--overwrite", action="store_true", help="Overwrite existing manual paper markdown files")

    ssh_parser = subparsers.add_parser("ssh-run", help="Run a generated SSH remote stage")
    ssh_parser.add_argument("--request", "-r", required=True, help="Path to ssh_remote_request.json")
    ssh_parser.add_argument(
        "--stage",
        required=True,
        choices=["sync", "prepare", "baseline", "modified", "eval", "status", "fetch", "all"],
        help="SSH remote stage to run",
    )
    ssh_parser.add_argument("--dry-run", action="store_true", help="Print command without executing it")
    ssh_parser.add_argument("--json", action="store_true", help="Print execution payload as JSON")

    local_parser = subparsers.add_parser("local-run", help="Run a generated local experiment stage")
    local_parser.add_argument("--run-dir", required=True, help="Run directory containing experiment_workspace.json")
    local_parser.add_argument(
        "--stage",
        required=True,
        choices=["prepare", "baseline", "modified", "eval", "all"],
        help="Local stage to run",
    )
    local_parser.add_argument("--dry-run", action="store_true", help="Print command without executing it")
    local_parser.add_argument("--json", action="store_true", help="Print execution payload as JSON")

    remote_flux_parser = subparsers.add_parser("remote-flux", help="Run one remote TaylorSeer-FLUX generation and fetch outputs locally")
    remote_flux_parser.add_argument("--host", required=True, help="Remote SSH host")
    remote_flux_parser.add_argument("--port", type=int, required=True, help="Remote SSH port")
    remote_flux_parser.add_argument("--user", default="root", help="Remote SSH username")
    remote_flux_parser.add_argument("--password", help="Remote SSH password")
    remote_flux_parser.add_argument("--password-env", default="", help="Environment variable holding the remote SSH password")
    remote_flux_parser.add_argument("--prompt", required=True, help="Prompt text to generate")
    remote_flux_parser.add_argument("--steps", type=int, default=12, help="Sampling steps")
    remote_flux_parser.add_argument("--width", type=int, default=512, help="Image width")
    remote_flux_parser.add_argument("--height", type=int, default=512, help="Image height")
    remote_flux_parser.add_argument("--guidance", type=float, default=3.5, help="Guidance scale")
    remote_flux_parser.add_argument("--seed", type=int, default=0, help="Random seed")
    remote_flux_parser.add_argument("--model-name", default="flux-dev", choices=["flux-dev", "flux-schnell"], help="Model variant")
    remote_flux_parser.add_argument("--conda-env", default="FLUX_BW", help="Remote conda env to activate")
    remote_flux_parser.add_argument("--remote-repo-root", default="/root/TaylorSeer-FLUX", help="Remote TaylorSeer-FLUX repo root")
    remote_flux_parser.add_argument("--remote-output-root", default="/root/TaylorSeer-FLUX/src/remote_runs", help="Remote output root")
    remote_flux_parser.add_argument("--local-output-root", default="lab/reports/remote_flux_outputs", help="Local directory root for fetched images")
    remote_flux_parser.add_argument("--reference-folder", default="", help="Optional remote reference folder for PSNR/SSIM/LPIPS evaluation")

    remote_flux_suite_parser = subparsers.add_parser(
        "remote-flux-suite",
        help="Sync a local TaylorSeer-FLUX repo to remote, run baseline/modified/eval, and fetch a local experiment report",
    )
    remote_flux_suite_parser.add_argument("--host", default="connect.westd.seetacloud.com", help="Remote SSH host")
    remote_flux_suite_parser.add_argument("--port", type=int, default=31050, help="Remote SSH port")
    remote_flux_suite_parser.add_argument("--user", default="root", help="Remote SSH username")
    remote_flux_suite_parser.add_argument("--password", help="Remote SSH password")
    remote_flux_suite_parser.add_argument(
        "--password-env",
        default="REMOTE_FLUX_PASSWORD",
        help="Environment variable holding the remote SSH password",
    )
    remote_flux_suite_parser.add_argument(
        "--baseline-remote-repo-root",
        default="/root/TaylorSeer-FLUX",
        help="Existing remote baseline TaylorSeer-FLUX repo root",
    )
    remote_flux_suite_parser.add_argument(
        "--modified-local-repo-root",
        default="D:/python/gpugpugpu/TaylorSeer/TaylorSeer-FLUX",
        help="Local TaylorSeer-FLUX repo to sync as the modified candidate",
    )
    remote_flux_suite_parser.add_argument(
        "--remote-work-root",
        default="/root/autodl-tmp/mygov5_remote_flux",
        help="Remote root directory used for synced modified repos and outputs",
    )
    remote_flux_suite_parser.add_argument(
        "--local-report-root",
        default="lab/reports/remote_flux_experiments",
        help="Local directory root for fetched suite reports",
    )
    remote_flux_suite_parser.add_argument("--prompt", required=True, help="Prompt text used for baseline/modified/eval")
    remote_flux_suite_parser.add_argument("--steps", type=int, default=12, help="Sampling steps")
    remote_flux_suite_parser.add_argument("--width", type=int, default=512, help="Image width")
    remote_flux_suite_parser.add_argument("--height", type=int, default=512, help="Image height")
    remote_flux_suite_parser.add_argument("--guidance", type=float, default=3.5, help="Guidance scale")
    remote_flux_suite_parser.add_argument("--seed", type=int, default=0, help="Random seed")
    remote_flux_suite_parser.add_argument(
        "--model-name",
        default="flux-dev",
        choices=["flux-dev", "flux-schnell"],
        help="Model variant",
    )
    remote_flux_suite_parser.add_argument("--conda-env", default="FLUX_BW", help="Remote conda env to activate")
    remote_flux_suite_parser.add_argument(
        "--adopt-run-dir",
        default="",
        help="Optional MYGOV5 run_dir that should absorb the fetched experiment artifacts",
    )
    remote_flux_suite_parser.add_argument(
        "--skip-flops-eval",
        action="store_true",
        help="Skip the extra FLOPs probe stage and only run baseline/modified plus quality evaluation",
    )

    args = parser.parse_args(argv)

    if args.command == "run":
        config = AppConfig.from_env(mock=args.mock, output_root=args.output_root)
        run_dir = Path(args.run_dir) if args.run_dir else None
        if not args.resume and not args.question:
            parser.error("--question is required unless --resume is used")
        run_dir = run_pipeline(
            args.question or "",
            config,
            mode=args.mode,
            resume=args.resume,
            run_dir=run_dir,
            repo_root=Path(args.repo_root) if args.repo_root else None,
            repo_hints=args.repo_hint,
            interactive_checkpoints=args.interactive_checkpoints,
            optimizer_fastpath=args.optimizer_fastpath,
        )
        print(f"Run complete: {Path(run_dir)}")
        return 0

    if args.command == "checkpoint":
        run_dir = Path(args.run_dir)
        checkpoint = _update_gate(run_dir, args.kind, args.action, note=args.note)
        _print_json(checkpoint)
        return 0

    if args.command == "ingest-results":
        run_dir = Path(args.run_dir)
        ingestion = _refresh_result_ingestion(run_dir)
        _print_json(ingestion)
        return 0

    if args.command == "seed-manual-papers":
        payload = bootstrap_manual_papers(Path(args.manual_root), profile=args.profile, overwrite=args.overwrite)
        _print_json(payload)
        return 0

    if args.command == "local-run":
        run_dir = Path(args.run_dir)
        workspace = load_workspace(run_dir / "experiment_workspace.json")
        if args.stage == "all" or not args.dry_run:
            execution = execute_local_experiment(workspace, stage=args.stage, dry_run=args.dry_run)
            if not args.dry_run:
                _refresh_local_execution_state(run_dir, args.stage)
            if args.json:
                _print_json(execution)
            else:
                if args.dry_run:
                    for item in execution.get("stages", []):
                        print(item.get("command", ""))
                else:
                    _print_json(execution)
            return 0
        command = run_local_stage(workspace, args.stage, dry_run=True)
        if not args.dry_run:
            _refresh_local_execution_state(run_dir, args.stage)
        print(command)
        return 0

    if args.command == "remote-flux":
        payload = run_remote_flux(
            host=args.host,
            port=args.port,
            user=args.user,
            password=args.password,
            password_env=args.password_env,
            prompt=args.prompt,
            steps=args.steps,
            width=args.width,
            height=args.height,
            guidance=args.guidance,
            seed=args.seed,
            model_name=args.model_name,
            conda_env=args.conda_env,
            remote_repo_root=Path(args.remote_repo_root),
            remote_output_root=Path(args.remote_output_root),
            local_output_root=Path(args.local_output_root),
            remote_reference_folder=Path(args.reference_folder) if args.reference_folder else None,
        )
        _print_json(payload)
        return 0

    if args.command == "remote-flux-suite":
        payload = run_remote_flux_experiment(
            host=args.host,
            port=args.port,
            user=args.user,
            password=args.password,
            password_env=args.password_env,
            baseline_remote_repo_root=Path(args.baseline_remote_repo_root),
            modified_local_repo_root=Path(args.modified_local_repo_root),
            remote_work_root=Path(args.remote_work_root),
            local_report_root=Path(args.local_report_root),
            prompt=args.prompt,
            steps=args.steps,
            width=args.width,
            height=args.height,
            guidance=args.guidance,
            seed=args.seed,
            model_name=args.model_name,
            conda_env=args.conda_env,
            run_flops_eval=not args.skip_flops_eval,
            adopt_run_dir=Path(args.adopt_run_dir) if args.adopt_run_dir else None,
        )
        _print_json(payload)
        return 0

    request = load_ssh_request(Path(args.request))
    if args.stage == "all" or not args.dry_run:
        execution = execute_ssh_experiment(request, stage=args.stage, dry_run=args.dry_run)
        if not args.dry_run:
            _refresh_remote_execution_state(request, args.stage)
        if args.json:
            _print_json(execution)
        else:
            if args.dry_run:
                for item in execution.get("stages", []):
                    print(item.get("command", ""))
            else:
                _print_json(execution)
        return 0
    command = run_ssh_stage(request, args.stage, dry_run=True)
    print(command)
    return 0


def _update_gate(run_dir: Path, kind: str, action: str, *, note: str) -> dict[str, object]:
    filename = GATE_FILES[kind]
    path = run_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")

    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"invalid checkpoint payload: {path}")

    if action == "show":
        return payload

    status = "approved" if action == "approve" else "rejected"
    payload["status"] = status
    payload["summary"] = _merge_note(str(payload.get("summary", "")), note, status=status)
    payload["recommended_action"] = _recommended_action(kind, status)
    write_json(path, payload)

    checkpoint = read_checkpoint(run_dir) or {}
    write_checkpoint(
        run_dir,
        GATE_STAGES[kind],
        question=str(checkpoint.get("question", "")),
        status="ok" if status == "approved" else "aborted",
        metadata={f"{kind}_checkpoint_status": status},
    )
    return payload


def _recommended_action(kind: str, status: str) -> str:
    if status == "approved":
        if kind == "literature":
            return "Resume the pipeline to continue extraction from the literature set you just curated."
        if kind == "idea":
            return "Resume the pipeline to keep refining the ideas you selected and compress them into hypotheses."
        return "Resume the pipeline to continue experiment planning from the approved package."
    if kind == "literature":
        return "Revise paper selections, pinned papers, or manual papers before retrying."
    if kind == "idea":
        return "Revise selected ideas, pinned ideas, dropped ideas, or user constraints before retrying."
    return "Revise the hypothesis package, critique notes, or final approval decision before attempting another run."


def _refresh_result_ingestion(run_dir: Path) -> dict[str, object]:
    plan = _load_experiment_plan(run_dir / "experiment_plan.json")
    workspace = ExperimentWorkspace(**_load_json(run_dir / "experiment_workspace.json"))
    trace = TraceRecorder(run_dir)
    ingestion = ingest_experiment_results(plan, workspace, trace)
    write_json(run_dir / "result_ingestion.json", ingestion)

    report_path = run_dir / "experiment_report.json"
    reports_report_path = Path(workspace.reports_dir) / "experiment_report.json"
    _sync_experiment_report(report_path, reports_report_path)
    _write_baseline_vs_modified(run_dir, workspace, report_path)
    return _load_json(run_dir / "result_ingestion.json")


def _refresh_local_execution_state(run_dir: Path, stage: str) -> None:
    normalized = stage.strip().lower()
    if normalized not in {"baseline", "modified", "eval", "all"}:
        return
    workspace = ExperimentWorkspace(**_load_json(run_dir / "experiment_workspace.json"))
    reports_dir = Path(workspace.reports_dir)
    for name in ["stage_runs.json", "execution_status.json"]:
        source = reports_dir / name
        if source.exists():
            write_json(run_dir / name, _load_json(source))
    _refresh_result_ingestion(run_dir)


def _refresh_remote_execution_state(request, stage: str) -> None:
    normalized = stage.strip().lower()
    run_dir = Path(request.local_run_dir) if request.local_run_dir else None
    reports_dir = Path(request.local_reports_dir) if request.local_reports_dir else None
    if run_dir is None or reports_dir is None or not run_dir.exists() or not reports_dir.exists():
        return
    for name in ["ssh_stage_runs.json", "ssh_execution_status.json"]:
        source = reports_dir / name
        if source.exists():
            write_json(run_dir / name, _load_json(source))
    if normalized in {"fetch", "all", "eval", "status"}:
        _refresh_result_ingestion(run_dir)


def _write_baseline_vs_modified(run_dir: Path, workspace: ExperimentWorkspace, report_path: Path) -> None:
    payload = _load_json(report_path) if report_path.exists() else {}
    stage_runs_payload = _load_json(run_dir / "stage_runs.json") if (run_dir / "stage_runs.json").exists() else {}
    timing = _extract_stage_timing(stage_runs_payload)
    artifact = {
        "experiment_id": workspace.experiment_id,
        "baseline_result": payload.get("baseline_result", "pending"),
        "modified_result": payload.get("modified_result", "pending"),
        "delta": payload.get("delta", "pending"),
        "supports_hypothesis": payload.get("supports_hypothesis", "unknown"),
        "result_status": payload.get("status", "planned"),
        "next_action": payload.get("next_action", "inspect experiment_report.json"),
        "timing": timing,
    }
    write_json(run_dir / "baseline_vs_modified.json", artifact)


def _extract_stage_timing(stage_runs_payload: dict[str, object]) -> dict[str, object]:
    stages = stage_runs_payload.get("stages", [])
    if not isinstance(stages, list):
        return {}
    timing: dict[str, object] = {}
    baseline_sec = None
    modified_sec = None
    for item in stages:
        if not isinstance(item, dict):
            continue
        name = str(item.get("stage", "")).strip().lower()
        duration = item.get("duration_sec")
        exit_code = item.get("exit_code")
        stage_info = {
            "duration_sec": duration,
            "exit_code": exit_code,
            "status": item.get("status", "unknown"),
        }
        if name:
            timing[name] = stage_info
        if name == "baseline" and isinstance(duration, (int, float)):
            baseline_sec = float(duration)
        if name == "modified" and isinstance(duration, (int, float)):
            modified_sec = float(duration)
    if baseline_sec and modified_sec and modified_sec > 0:
        timing["speedup_vs_baseline"] = round(baseline_sec / modified_sec, 4)
    return timing



def _sync_experiment_report(run_report_path: Path, reports_report_path: Path) -> None:
    candidates: list[dict[str, object]] = []
    for path in [run_report_path, reports_report_path]:
        if path.exists():
            payload = _load_json(path)
            if isinstance(payload, dict):
                candidates.append(payload)
    if not candidates:
        return
    best = max(candidates, key=_report_payload_score)
    write_json(run_report_path, best)
    write_json(reports_report_path, best)


def _report_payload_score(payload: dict[str, object]) -> int:
    score = 0
    for key in ["baseline_result", "modified_result", "delta"]:
        if str(payload.get(key, "pending")) != "pending":
            score += 1
    if str(payload.get("supports_hypothesis", "unknown")) != "unknown":
        score += 1
    if str(payload.get("status", "planned")) != "planned":
        score += 1
    return score


def _load_experiment_plan(path: Path) -> ExperimentPlan:
    payload = _load_json(path)
    return ExperimentPlan(
        spec=ExperimentSpec(**payload["spec"]),
        repo_match=RepoMatch(**payload["repo_match"]),
        edit_plan=EditPlan(**payload["edit_plan"]),
        run_plan=RunPlan(**payload["run_plan"]),
    )


def _load_json(path: Path) -> dict:
    return read_json(path)


def _merge_note(summary: str, note: str, *, status: str) -> str:
    summary = summary.strip() or f"Checkpoint {status}."
    note = note.strip()
    if not note:
        return summary
    return f"{summary} Note: {note}"


def _print_json(payload: dict[str, object]) -> None:
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    try:
        print(rendered)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(rendered.encode("utf-8", errors="replace"))
        sys.stdout.buffer.write(b"\n")


def _configure_stdio() -> None:
    for stream in [sys.stdout, sys.stderr]:
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except ValueError:
                # Some redirected streams do not allow reconfigure; fall back silently.
                pass


if __name__ == "__main__":
    raise SystemExit(main())



