from __future__ import annotations

import fnmatch
import json
import os
import posixpath
import re
import shlex
import shutil
import stat
import time
from datetime import datetime
from pathlib import Path, PurePosixPath

import paramiko

from research_scout.remote_flux import _password_from_env, _remote_eval_script
from research_scout.utils import ensure_dir, read_json, slugify, write_json


DEFAULT_REMOTE_FLUX_DEV = PurePosixPath("/root/autodl-tmp/FLUX.1-dev/flux1-dev.safetensors")
DEFAULT_REMOTE_AE = PurePosixPath("/root/autodl-tmp/FLUX.1-dev/ae.safetensors")
DEFAULT_REMOTE_FLUX_SCHNELL = PurePosixPath("/root/autodl-tmp/FLUX.1-schnell/flux1-schnell.safetensors")
DEFAULT_REMOTE_T5 = PurePosixPath("/root/autodl-tmp/t5")
DEFAULT_REMOTE_CLIP = PurePosixPath("/root/autodl-tmp/clip")
DEFAULT_IGNORE_PATTERNS = [
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".idea",
    "outputs",
    "results",
    "*.pyc",
]


def run_remote_flux_experiment(
    *,
    host: str,
    port: int,
    user: str,
    password: str | None,
    password_env: str,
    baseline_remote_repo_root: Path,
    modified_local_repo_root: Path,
    remote_work_root: Path,
    local_report_root: Path,
    prompt: str,
    steps: int,
    width: int,
    height: int,
    guidance: float,
    seed: int,
    model_name: str,
    conda_env: str,
    run_flops_eval: bool = True,
    adopt_run_dir: Path | None = None,
) -> dict[str, object]:
    resolved_password = password or _password_from_env(password_env)
    if not resolved_password:
        raise ValueError("remote SSH password is required via --password or --password-env")

    local_repo_root = modified_local_repo_root.resolve()
    if not local_repo_root.exists():
        raise FileNotFoundError(f"modified_local_repo_root not found: {local_repo_root}")

    baseline_remote_repo_root_posix = PurePosixPath(baseline_remote_repo_root.as_posix())
    remote_work_root_posix = PurePosixPath(remote_work_root.as_posix())
    run_id = _build_run_id(prompt)
    local_run_dir = ensure_dir(local_report_root.resolve() / run_id)
    local_stage_logs_dir = ensure_dir(local_run_dir / "stage_logs")
    local_images_dir = ensure_dir(local_run_dir / "images")
    local_baseline_dir = ensure_dir(local_images_dir / "baseline")
    local_modified_dir = ensure_dir(local_images_dir / "modified")
    remote_run_dir = remote_work_root_posix / run_id
    remote_prompt_path = remote_run_dir / "prompt.txt"
    remote_outputs_dir = remote_run_dir / "outputs"
    remote_baseline_dir = remote_outputs_dir / "baseline"
    remote_modified_dir = remote_outputs_dir / "modified"
    remote_eval_dir = remote_outputs_dir / "eval"
    remote_modified_repo_root = remote_run_dir / local_repo_root.name

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        host,
        port=port,
        username=user,
        password=resolved_password,
        timeout=40,
        banner_timeout=40,
        auth_timeout=40,
    )
    try:
        sftp = client.open_sftp()
        try:
            _ensure_remote_dir(sftp, remote_run_dir)
            _ensure_remote_dir(sftp, remote_outputs_dir)
            _ensure_remote_dir(sftp, remote_baseline_dir)
            _ensure_remote_dir(sftp, remote_modified_dir)
            _ensure_remote_dir(sftp, remote_eval_dir)
            _upload_text(sftp, remote_prompt_path, prompt.rstrip() + "\n")
            _upload_directory(
                sftp,
                local_repo_root,
                remote_modified_repo_root,
                ignore_patterns=DEFAULT_IGNORE_PATTERNS,
            )
            _patch_remote_modified_repo(sftp, remote_modified_repo_root)
        finally:
            sftp.close()

        baseline_exec = _run_generation_stage(
            client=client,
            repo_root=baseline_remote_repo_root_posix,
            prompt_path=remote_prompt_path,
            output_dir=remote_baseline_dir,
            steps=steps,
            width=width,
            height=height,
            guidance=guidance,
            seed=seed,
            model_name=model_name,
            conda_env=conda_env,
            local_stdout_path=local_stage_logs_dir / "baseline_stdout.log",
            local_stderr_path=local_stage_logs_dir / "baseline_stderr.log",
        )
        if int(baseline_exec["exit_status"]) != 0:
            raise RuntimeError(f"baseline generation failed: {baseline_exec['stderr']}")

        modified_exec = _run_generation_stage(
            client=client,
            repo_root=remote_modified_repo_root,
            prompt_path=remote_prompt_path,
            output_dir=remote_modified_dir,
            steps=steps,
            width=width,
            height=height,
            guidance=guidance,
            seed=seed,
            model_name=model_name,
            conda_env=conda_env,
            local_stdout_path=local_stage_logs_dir / "modified_stdout.log",
            local_stderr_path=local_stage_logs_dir / "modified_stderr.log",
        )
        if int(modified_exec["exit_status"]) != 0:
            raise RuntimeError(f"modified generation failed: {modified_exec['stderr']}")

        baseline_flops = None
        modified_flops = None
        if run_flops_eval:
            baseline_flops = _run_flops_stage(
                client=client,
                repo_root=baseline_remote_repo_root_posix,
                prompt_path=remote_prompt_path,
                output_dir=remote_eval_dir / "baseline_flops_probe",
                steps=steps,
                width=width,
                height=height,
                guidance=guidance,
                seed=seed,
                model_name=model_name,
                conda_env=conda_env,
                local_stdout_path=local_stage_logs_dir / "baseline_flops_stdout.log",
                local_stderr_path=local_stage_logs_dir / "baseline_flops_stderr.log",
            )
            modified_flops = _run_flops_stage(
                client=client,
                repo_root=remote_modified_repo_root,
                prompt_path=remote_prompt_path,
                output_dir=remote_eval_dir / "modified_flops_probe",
                steps=steps,
                width=width,
                height=height,
                guidance=guidance,
                seed=seed,
                model_name=model_name,
                conda_env=conda_env,
                local_stdout_path=local_stage_logs_dir / "modified_flops_stdout.log",
                local_stderr_path=local_stage_logs_dir / "modified_flops_stderr.log",
            )

        metrics = _run_quality_eval(
            client=client,
            conda_env=conda_env,
            remote_modified_dir=remote_modified_dir,
            remote_baseline_dir=remote_baseline_dir,
            local_stdout_path=local_stage_logs_dir / "eval_stdout.log",
            local_stderr_path=local_stage_logs_dir / "eval_stderr.log",
        )

        sftp = client.open_sftp()
        try:
            baseline_images = _download_remote_images(sftp, remote_baseline_dir, local_baseline_dir)
            modified_images = _download_remote_images(sftp, remote_modified_dir, local_modified_dir)
        finally:
            sftp.close()
    finally:
        client.close()

    baseline_elapsed = float(baseline_exec.get("elapsed_sec", 0.0))
    modified_elapsed = float(modified_exec.get("elapsed_sec", 0.0))
    speedup = round(baseline_elapsed / modified_elapsed, 4) if modified_elapsed > 0 else None
    baseline_flops_value = _extract_flops_value(baseline_flops)
    modified_flops_value = _extract_flops_value(modified_flops)

    experiment_report = _build_experiment_report(
        run_id=run_id,
        prompt=prompt,
        baseline_elapsed=baseline_elapsed,
        modified_elapsed=modified_elapsed,
        speedup=speedup,
        metrics=metrics,
        baseline_flops=baseline_flops_value,
        modified_flops=modified_flops_value,
    )
    baseline_vs_modified = _build_baseline_vs_modified_payload(
        baseline_elapsed=baseline_elapsed,
        modified_elapsed=modified_elapsed,
        speedup=speedup,
        metrics=metrics,
        baseline_flops=baseline_flops_value,
        modified_flops=modified_flops_value,
    )
    result_ingestion = _build_result_ingestion_payload(
        run_id=run_id,
        baseline_elapsed=baseline_elapsed,
        modified_elapsed=modified_elapsed,
        speedup=speedup,
        metrics=metrics,
        baseline_flops=baseline_flops_value,
        modified_flops=modified_flops_value,
    )

    payload = {
        "host": host,
        "port": port,
        "user": user,
        "run_id": run_id,
        "prompt": prompt,
        "steps": steps,
        "width": width,
        "height": height,
        "guidance": guidance,
        "seed": seed,
        "model_name": model_name,
        "conda_env": conda_env,
        "baseline_remote_repo_root": baseline_remote_repo_root_posix.as_posix(),
        "modified_local_repo_root": str(local_repo_root),
        "remote_modified_repo_root": remote_modified_repo_root.as_posix(),
        "remote_run_dir": remote_run_dir.as_posix(),
        "local_run_dir": str(local_run_dir),
        "baseline": {
            "execution": baseline_exec,
            "images": [str(path) for path in baseline_images],
            "flops_probe": baseline_flops,
        },
        "modified": {
            "execution": modified_exec,
            "images": [str(path) for path in modified_images],
            "flops_probe": modified_flops,
        },
        "eval": metrics,
        "experiment_report": experiment_report,
        "baseline_vs_modified": baseline_vs_modified,
        "result_ingestion": result_ingestion,
    }

    if adopt_run_dir is not None:
        adoption = _adopt_payload_into_run_dir(
            payload=payload,
            suite_local_run_dir=local_run_dir,
            adopt_run_dir=Path(adopt_run_dir),
        )
        payload["adoption"] = adoption

    write_json(local_run_dir / "remote_flux_experiment.json", payload)
    write_json(local_run_dir / "experiment_report.json", experiment_report)
    write_json(local_run_dir / "baseline_vs_modified.json", baseline_vs_modified)
    write_json(local_run_dir / "result_ingestion.json", result_ingestion)
    return payload


def _build_run_id(prompt: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{timestamp}-{slugify(prompt)[:48]}"


def _adopt_payload_into_run_dir(
    *,
    payload: dict[str, object],
    suite_local_run_dir: Path,
    adopt_run_dir: Path,
) -> dict[str, object]:
    target_run_dir = ensure_dir(adopt_run_dir.resolve())
    workspace_path = target_run_dir / "experiment_workspace.json"
    workspace_payload = _read_json_if_exists(workspace_path)

    reports_dir = None
    if isinstance(workspace_payload, dict):
        raw_reports_dir = str(workspace_payload.get("reports_dir", "")).strip()
        if raw_reports_dir:
            reports_dir = ensure_dir(Path(raw_reports_dir).resolve())

    run_report = _strip_experiment_report_for_run_dir(payload.get("experiment_report"))
    result_ingestion = _normalize_result_ingestion(payload.get("result_ingestion"), suite_local_run_dir=suite_local_run_dir)
    baseline_vs_modified = _normalize_baseline_vs_modified(
        payload.get("baseline_vs_modified"),
        payload=payload,
    )
    stage_runs = _build_stage_runs_payload(payload=payload, reports_dir=reports_dir or target_run_dir)

    write_json(target_run_dir / "experiment_report.json", run_report)
    write_json(target_run_dir / "baseline_vs_modified.json", baseline_vs_modified)
    write_json(target_run_dir / "result_ingestion.json", result_ingestion)
    write_json(target_run_dir / "remote_flux_experiment.json", payload)
    write_json(target_run_dir / "stage_runs.json", stage_runs)
    write_json(target_run_dir / "execution_status.json", stage_runs)

    bundle_paths = [target_run_dir / "remote_flux_suite"]
    if reports_dir is not None:
        write_json(reports_dir / "experiment_report.json", run_report)
        write_json(reports_dir / "baseline_vs_modified.json", baseline_vs_modified)
        write_json(reports_dir / "result_ingestion.json", result_ingestion)
        write_json(reports_dir / "remote_flux_experiment.json", payload)
        write_json(reports_dir / "stage_runs.json", stage_runs)
        write_json(reports_dir / "execution_status.json", stage_runs)
        bundle_paths.append(reports_dir / "remote_flux_suite")

    copied_bundle_dirs: list[str] = []
    for bundle_dir in bundle_paths:
        _copy_suite_bundle(suite_local_run_dir, bundle_dir)
        copied_bundle_dirs.append(str(bundle_dir))

    summary_path = target_run_dir / "summary.json"
    summary_payload = _read_json_if_exists(summary_path)
    if not isinstance(summary_payload, dict):
        summary_payload = {}
    summary_payload["run_dir"] = str(target_run_dir)
    summary_payload.setdefault("system_name", "MYGO")
    summary_payload["status"] = str(result_ingestion.get("status", "results_ingested"))
    summary_payload["experiment_report"] = dict(run_report)
    summary_payload["baseline_vs_modified"] = dict(baseline_vs_modified)
    summary_payload["result_ingestion"] = dict(result_ingestion)
    summary_payload["remote_flux_experiment"] = {
        "source_suite_run_dir": str(suite_local_run_dir),
        "prompt": payload.get("prompt", ""),
        "steps": payload.get("steps"),
        "model_name": payload.get("model_name", ""),
        "host": payload.get("host", ""),
        "port": payload.get("port"),
        "remote_run_dir": payload.get("remote_run_dir", ""),
        "bundle_dirs": copied_bundle_dirs,
    }
    if isinstance(workspace_payload, dict):
        summary_payload.setdefault("experiment_workspace", workspace_payload)
    write_json(summary_path, summary_payload)

    return {
        "adopted_run_dir": str(target_run_dir),
        "adopted_reports_dir": str(reports_dir) if reports_dir is not None else "",
        "bundle_dirs": copied_bundle_dirs,
        "summary_path": str(summary_path),
    }


def _strip_experiment_report_for_run_dir(report_payload: object) -> dict[str, object]:
    payload = dict(report_payload) if isinstance(report_payload, dict) else {}
    return {
        "experiment_id": str(payload.get("experiment_id", "")),
        "hypothesis_id": str(payload.get("hypothesis_id", "remote-flux-suite")),
        "status": str(payload.get("status", "results_available")),
        "baseline_result": str(payload.get("baseline_result", "pending")),
        "modified_result": str(payload.get("modified_result", "pending")),
        "delta": str(payload.get("delta", "pending")),
        "supports_hypothesis": str(payload.get("supports_hypothesis", "unknown")),
        "failure_type": str(payload.get("failure_type", "")),
        "evidence_strength": str(payload.get("evidence_strength", "remote FLUX smoke")),
        "next_action": str(payload.get("next_action", "inspect remote_flux_experiment.json")),
        "notes": list(payload.get("notes", [])) if isinstance(payload.get("notes"), list) else [],
    }


def _normalize_result_ingestion(report_payload: object, *, suite_local_run_dir: Path) -> dict[str, object]:
    payload = dict(report_payload) if isinstance(report_payload, dict) else {}
    metric_sources = payload.get("metric_sources")
    if not isinstance(metric_sources, list) or not metric_sources:
        metric_sources = [
            str(suite_local_run_dir / "remote_flux_experiment.json"),
            str(suite_local_run_dir / "experiment_report.json"),
            str(suite_local_run_dir / "baseline_vs_modified.json"),
        ]
    return {
        "experiment_id": str(payload.get("experiment_id", "")),
        "status": str(payload.get("status", "results_ingested")),
        "metric_sources": [str(item) for item in metric_sources if str(item).strip()],
        "parsed_metrics": dict(payload.get("parsed_metrics", {})) if isinstance(payload.get("parsed_metrics"), dict) else {},
        "summary": str(payload.get("summary", "")),
        "next_action": str(payload.get("next_action", "review fetched images and decide whether to iterate")),
    }


def _normalize_baseline_vs_modified(
    baseline_vs_modified_payload: object,
    *,
    payload: dict[str, object],
) -> dict[str, object]:
    artifact = dict(baseline_vs_modified_payload) if isinstance(baseline_vs_modified_payload, dict) else {}
    if artifact:
        return artifact
    report_payload = dict(payload.get("experiment_report", {})) if isinstance(payload.get("experiment_report"), dict) else {}
    result_ingestion = dict(payload.get("result_ingestion", {})) if isinstance(payload.get("result_ingestion"), dict) else {}
    return {
        "experiment_id": str(report_payload.get("experiment_id", "")),
        "baseline_result": str(report_payload.get("baseline_result", "pending")),
        "modified_result": str(report_payload.get("modified_result", "pending")),
        "delta": str(report_payload.get("delta", "pending")),
        "supports_hypothesis": str(report_payload.get("supports_hypothesis", "unknown")),
        "result_status": str(result_ingestion.get("status", "results_ingested")),
        "next_action": str(result_ingestion.get("next_action", "inspect experiment_report.json")),
    }


def _build_stage_runs_payload(*, payload: dict[str, object], reports_dir: Path) -> dict[str, object]:
    experiment_report = dict(payload.get("experiment_report", {})) if isinstance(payload.get("experiment_report"), dict) else {}
    run_id = str(payload.get("run_id", experiment_report.get("experiment_id", "")))
    stages = [
        _stage_run_from_execution("baseline", payload.get("baseline"), reports_dir),
        _stage_run_from_execution("modified", payload.get("modified"), reports_dir),
        _stage_run_from_execution("eval", payload.get("eval"), reports_dir),
    ]
    baseline_flops = _stage_run_from_execution("baseline_flops", dict(payload.get("baseline", {})).get("flops_probe"), reports_dir)
    modified_flops = _stage_run_from_execution("modified_flops", dict(payload.get("modified", {})).get("flops_probe"), reports_dir)
    if baseline_flops is not None:
        stages.append(baseline_flops)
    if modified_flops is not None:
        stages.append(modified_flops)

    normalized_stages = [item for item in stages if item is not None]
    status = "completed" if all(str(item.get("status", "")) == "passed" for item in normalized_stages) else "failed"
    payload_out = {
        "requested_stage": "remote-flux-suite",
        "status": status,
        "stop_reason": "",
        "stages": normalized_stages,
        "reports_dir": str(reports_dir),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "completed_stages": [str(item.get("stage", "")) for item in normalized_stages if str(item.get("status", "")) == "passed"],
        "failed_stage": next((str(item.get("stage", "")) for item in normalized_stages if str(item.get("status", "")) != "passed"), ""),
        "next_stage_hint": "",
        "experiment_id": run_id,
    }
    return payload_out


def _stage_run_from_execution(stage: str, raw_stage_payload: object, reports_dir: Path) -> dict[str, object] | None:
    if not isinstance(raw_stage_payload, dict):
        return None
    execution = raw_stage_payload.get("execution") if isinstance(raw_stage_payload.get("execution"), dict) else raw_stage_payload
    if not isinstance(execution, dict) or not execution:
        return None

    exit_status = execution.get("exit_status")
    elapsed_sec = execution.get("elapsed_sec")
    stdout_path = reports_dir / "stage_logs" / f"{stage}_stdout.log"
    stderr_path = reports_dir / "stage_logs" / f"{stage}_stderr.log"
    return {
        "stage": stage,
        "command": str(execution.get("command", "")),
        "status": "passed" if exit_status in {0, None} else "failed",
        "exit_code": exit_status,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "started_at": "",
        "finished_at": "",
        "duration_sec": elapsed_sec if isinstance(elapsed_sec, (int, float)) else 0.0,
        "summary": _stage_summary(stage, execution),
    }


def _stage_summary(stage: str, execution: dict[str, object]) -> str:
    if stage == "eval":
        image_count = execution.get("image_count")
        return f"remote eval completed; image_count={image_count}" if image_count is not None else "remote eval completed"
    elapsed_sec = execution.get("elapsed_sec")
    if isinstance(elapsed_sec, (int, float)):
        return f"remote {stage} completed in {float(elapsed_sec):.4f}s"
    return f"remote {stage} completed"


def _copy_suite_bundle(source_run_dir: Path, target_dir: Path) -> None:
    if target_dir.exists():
        shutil.rmtree(target_dir)
    ensure_dir(target_dir)
    for name in ["images", "stage_logs"]:
        source = source_run_dir / name
        if source.exists() and source.is_dir():
            shutil.copytree(source, target_dir / name)


def _read_json_if_exists(path: Path) -> dict[str, object] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        payload = read_json(path)
    except (json.JSONDecodeError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


def _run_generation_stage(
    *,
    client: paramiko.SSHClient,
    repo_root: PurePosixPath,
    prompt_path: PurePosixPath,
    output_dir: PurePosixPath,
    steps: int,
    width: int,
    height: int,
    guidance: float,
    seed: int,
    model_name: str,
    conda_env: str,
    local_stdout_path: Path,
    local_stderr_path: Path,
) -> dict[str, object]:
    command = _build_sample_command(
        repo_root=repo_root,
        prompt_path=prompt_path,
        output_dir=output_dir,
        steps=steps,
        width=width,
        height=height,
        guidance=guidance,
        seed=seed,
        model_name=model_name,
        conda_env=conda_env,
        test_flops=False,
    )
    return _exec_remote_command(
        client=client,
        command=command,
        timeout=7200,
        local_stdout_path=local_stdout_path,
        local_stderr_path=local_stderr_path,
    )


def _run_flops_stage(
    *,
    client: paramiko.SSHClient,
    repo_root: PurePosixPath,
    prompt_path: PurePosixPath,
    output_dir: PurePosixPath,
    steps: int,
    width: int,
    height: int,
    guidance: float,
    seed: int,
    model_name: str,
    conda_env: str,
    local_stdout_path: Path,
    local_stderr_path: Path,
) -> dict[str, object]:
    command = _build_sample_command(
        repo_root=repo_root,
        prompt_path=prompt_path,
        output_dir=output_dir,
        steps=steps,
        width=width,
        height=height,
        guidance=guidance,
        seed=seed,
        model_name=model_name,
        conda_env=conda_env,
        test_flops=True,
    )
    payload = _exec_remote_command(
        client=client,
        command=command,
        timeout=7200,
        local_stdout_path=local_stdout_path,
        local_stderr_path=local_stderr_path,
    )
    payload["flops_tflops"] = _parse_tflops(payload)
    return payload


def _run_quality_eval(
    *,
    client: paramiko.SSHClient,
    conda_env: str,
    remote_modified_dir: PurePosixPath,
    remote_baseline_dir: PurePosixPath,
    local_stdout_path: Path,
    local_stderr_path: Path,
) -> dict[str, object]:
    script_path = remote_modified_dir.parent.parent / "_evaluate_metrics.py"
    sftp = client.open_sftp()
    try:
        _upload_text(sftp, script_path, _remote_eval_script())
    finally:
        sftp.close()

    command = "bash -lc " + shlex.quote(
        " && ".join(
            [
                "source /root/miniconda3/etc/profile.d/conda.sh",
                f"conda activate {shlex.quote(conda_env)}",
                (
                    f"python {shlex.quote(script_path.as_posix())} "
                    f"--test_folder {shlex.quote(remote_modified_dir.as_posix())} "
                    f"--reference_folder {shlex.quote(remote_baseline_dir.as_posix())}"
                ),
            ]
        )
    )
    payload = _exec_remote_command(
        client=client,
        command=command,
        timeout=7200,
        local_stdout_path=local_stdout_path,
        local_stderr_path=local_stderr_path,
    )
    payload["metrics"] = _parse_eval_json(str(payload.get("stdout", "")))
    payload.update(payload.pop("metrics"))
    payload["reference_folder"] = remote_baseline_dir.as_posix()
    payload["test_folder"] = remote_modified_dir.as_posix()
    return payload


def _build_sample_command(
    *,
    repo_root: PurePosixPath,
    prompt_path: PurePosixPath,
    output_dir: PurePosixPath,
    steps: int,
    width: int,
    height: int,
    guidance: float,
    seed: int,
    model_name: str,
    conda_env: str,
    test_flops: bool,
) -> str:
    python_args = [
        "python",
        "src/sample.py",
        "--prompt_file",
        prompt_path.as_posix(),
        "--width",
        str(width),
        "--height",
        str(height),
        "--num_steps",
        str(steps),
        "--guidance",
        str(guidance),
        "--seed",
        str(seed),
        "--num_images_per_prompt",
        "1",
        "--batch_size",
        "1",
        "--model_name",
        model_name,
        "--output_dir",
        output_dir.as_posix(),
    ]
    if not test_flops:
        python_args.append("--add_sampling_metadata")
    else:
        python_args.append("--test_FLOPs")
    sample_command = " ".join(shlex.quote(item) for item in python_args)
    env_setup = [
        "source /root/miniconda3/etc/profile.d/conda.sh",
        f"conda activate {shlex.quote(conda_env)}",
        "export PYTHONUNBUFFERED=1",
        "export HF_ENDPOINT=https://hf-mirror.com",
        f"export FLUX_DEV={shlex.quote(DEFAULT_REMOTE_FLUX_DEV.as_posix())}",
        f"export AE={shlex.quote(DEFAULT_REMOTE_AE.as_posix())}",
        f"export FLUX_SCHNELL={shlex.quote(DEFAULT_REMOTE_FLUX_SCHNELL.as_posix())}",
        f"mkdir -p {shlex.quote(output_dir.as_posix())}",
        f"cd {shlex.quote(repo_root.as_posix())}",
        sample_command,
    ]
    return "bash -lc " + shlex.quote(" && ".join(env_setup))


def _exec_remote_command(
    *,
    client: paramiko.SSHClient,
    command: str,
    timeout: int,
    local_stdout_path: Path,
    local_stderr_path: Path,
) -> dict[str, object]:
    start = time.perf_counter()
    stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    stdout_text = stdout.read().decode("utf-8", errors="replace")
    stderr_text = stderr.read().decode("utf-8", errors="replace")
    exit_status = stdout.channel.recv_exit_status()
    elapsed_sec = round(time.perf_counter() - start, 3)
    local_stdout_path.write_text(stdout_text, encoding="utf-8")
    local_stderr_path.write_text(stderr_text, encoding="utf-8")
    return {
        "command": command,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "exit_status": exit_status,
        "elapsed_sec": elapsed_sec,
    }


def _ensure_remote_dir(sftp: paramiko.SFTPClient, path: PurePosixPath) -> None:
    current = PurePosixPath("/")
    for part in path.parts[1:]:
        current = current / part
        try:
            sftp.stat(current.as_posix())
        except FileNotFoundError:
            sftp.mkdir(current.as_posix())


def _upload_text(sftp: paramiko.SFTPClient, remote_path: PurePosixPath, content: str) -> None:
    _ensure_remote_dir(sftp, PurePosixPath(posixpath.dirname(remote_path.as_posix())))
    with sftp.open(remote_path.as_posix(), "w") as handle:
        handle.write(content)


def _upload_directory(
    sftp: paramiko.SFTPClient,
    local_root: Path,
    remote_root: PurePosixPath,
    *,
    ignore_patterns: list[str],
) -> None:
    _ensure_remote_dir(sftp, remote_root)
    for path in sorted(local_root.rglob("*")):
        relative = path.relative_to(local_root)
        if _should_ignore(relative, ignore_patterns):
            continue
        remote_path = remote_root.joinpath(*relative.parts)
        if path.is_dir():
            _ensure_remote_dir(sftp, remote_path)
            continue
        _ensure_remote_dir(sftp, PurePosixPath(posixpath.dirname(remote_path.as_posix())))
        sftp.put(str(path), remote_path.as_posix())


def _should_ignore(relative: Path, patterns: list[str]) -> bool:
    parts = relative.parts
    for part in parts:
        for pattern in patterns:
            if fnmatch.fnmatch(part, pattern):
                return True
    text = relative.as_posix()
    return any(fnmatch.fnmatch(text, pattern) for pattern in patterns)


def _patch_remote_modified_repo(sftp: paramiko.SFTPClient, remote_repo_root: PurePosixPath) -> None:
    sample_path = remote_repo_root / "src" / "sample.py"
    util_path = remote_repo_root / "src" / "flux" / "util.py"
    conditioner_path = remote_repo_root / "src" / "flux" / "modules" / "conditioner.py"
    sample_text = _read_remote_text(sftp, sample_path)
    util_text = _read_remote_text(sftp, util_path)
    conditioner_text = _read_remote_text(sftp, conditioner_path)

    if 'os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"' not in sample_text:
        sample_text = 'import os\nos.environ["HF_ENDPOINT"] = "https://hf-mirror.com"\n' + sample_text
        _upload_text(sftp, sample_path, sample_text)

    util_text = util_text.replace(
        'return HFEmbedder("google/t5-v1_1-xxl", max_length=max_length, torch_dtype=torch.bfloat16).to(device)',
        f'return HFEmbedder("{DEFAULT_REMOTE_T5.as_posix()}", max_length=max_length, torch_dtype=torch.bfloat16).to(device)',
    )
    util_text = util_text.replace(
        'return HFEmbedder("openai/clip-vit-large-patch14", max_length=77, torch_dtype=torch.bfloat16).to(device)',
        f'return HFEmbedder("{DEFAULT_REMOTE_CLIP.as_posix()}", max_length=77, torch_dtype=torch.bfloat16).to(device)',
    )
    _upload_text(sftp, util_path, util_text)

    conditioner_text = conditioner_text.replace('self.is_clip = "openai" in version', 'self.is_clip = "clip" in version')
    _upload_text(sftp, conditioner_path, conditioner_text)


def _read_remote_text(sftp: paramiko.SFTPClient, remote_path: PurePosixPath) -> str:
    with sftp.open(remote_path.as_posix(), "r") as handle:
        return handle.read().decode("utf-8", errors="replace")


def _download_remote_images(
    sftp: paramiko.SFTPClient,
    remote_dir: PurePosixPath,
    local_dir: Path,
) -> list[Path]:
    ensure_dir(local_dir)
    fetched: list[Path] = []
    try:
        entries = sftp.listdir_attr(remote_dir.as_posix())
    except FileNotFoundError:
        return fetched
    for item in sorted(entries, key=lambda value: value.filename):
        remote_path = remote_dir / item.filename
        mode = item.st_mode
        if stat.S_ISDIR(mode):
            continue
        if not item.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        local_path = local_dir / item.filename
        sftp.get(remote_path.as_posix(), str(local_path))
        fetched.append(local_path)
    return fetched


def _parse_eval_json(stdout_text: str) -> dict[str, object]:
    lines = [line.strip() for line in stdout_text.splitlines() if line.strip()]
    if not lines:
        return {
            "image_count": 0,
            "psnr": None,
            "ssim": None,
            "lpips": None,
            "error": "missing evaluation output",
        }
    last = lines[-1]
    try:
        payload = json.loads(last)
    except json.JSONDecodeError:
        payload = {
            "image_count": 0,
            "psnr": None,
            "ssim": None,
            "lpips": None,
            "error": "failed to parse evaluation json",
            "raw_stdout": stdout_text,
        }
    return payload


def _parse_tflops(payload: dict[str, object]) -> float | None:
    text = f"{payload.get('stdout', '')}\n{payload.get('stderr', '')}"
    match = re.search(r"Total\s+([0-9]+(?:\.[0-9]+)?)\s+TFLOPs", text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _extract_flops_value(payload: dict[str, object] | None) -> float | None:
    if not isinstance(payload, dict):
        return None
    value = payload.get("flops_tflops")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _build_experiment_report(
    *,
    run_id: str,
    prompt: str,
    baseline_elapsed: float,
    modified_elapsed: float,
    speedup: float | None,
    metrics: dict[str, object],
    baseline_flops: float | None,
    modified_flops: float | None,
) -> dict[str, object]:
    notes = [
        f"prompt={prompt}",
        f"baseline_elapsed_sec={baseline_elapsed:.4f}",
        f"modified_elapsed_sec={modified_elapsed:.4f}",
    ]
    if speedup is not None:
        notes.append(f"speedup_vs_baseline={speedup:.4f}x")
    if baseline_flops is not None:
        notes.append(f"baseline_flops_tflops={baseline_flops:.4f}")
    if modified_flops is not None:
        notes.append(f"modified_flops_tflops={modified_flops:.4f}")
    for key in ["psnr", "ssim", "lpips"]:
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            notes.append(f"{key}={float(value):.4f}")

    supports = "yes" if speedup is not None and speedup > 1.0 else "no"
    next_action = "inspect fetched baseline and modified images, then decide whether the speedup keeps acceptable quality"
    return {
        "experiment_id": run_id,
        "hypothesis_id": "remote-flux-suite",
        "status": "results_available",
        "baseline_result": f"latency={baseline_elapsed:.4f}s",
        "modified_result": f"latency={modified_elapsed:.4f}s",
        "delta": f"speedup={speedup:.4f}x" if speedup is not None else "speedup=n/a",
        "supports_hypothesis": supports,
        "failure_type": "",
        "evidence_strength": "remote FLUX baseline/modified/eval smoke",
        "next_action": next_action,
        "notes": notes,
        "parsed_metrics": {
            "baseline_latency": f"{baseline_elapsed:.4f}",
            "modified_latency": f"{modified_elapsed:.4f}",
            "speedup_vs_baseline": f"{speedup:.4f}" if speedup is not None else "",
            "psnr": _format_metric(metrics.get("psnr")),
            "ssim": _format_metric(metrics.get("ssim")),
            "lpips": _format_metric(metrics.get("lpips")),
            "baseline_flops_tflops": _format_metric(baseline_flops),
            "modified_flops_tflops": _format_metric(modified_flops),
        },
    }


def _build_baseline_vs_modified_payload(
    *,
    baseline_elapsed: float,
    modified_elapsed: float,
    speedup: float | None,
    metrics: dict[str, object],
    baseline_flops: float | None,
    modified_flops: float | None,
) -> dict[str, object]:
    return {
        "baseline_result": f"latency={baseline_elapsed:.4f}s",
        "modified_result": f"latency={modified_elapsed:.4f}s",
        "delta": f"speedup={speedup:.4f}x" if speedup is not None else "speedup=n/a",
        "supports_hypothesis": "yes" if speedup is not None and speedup > 1.0 else "no",
        "result_status": "results_available",
        "next_action": "inspect experiment_report.json",
        "timing": {
            "baseline": {"duration_sec": baseline_elapsed, "status": "passed"},
            "modified": {"duration_sec": modified_elapsed, "status": "passed"},
            "speedup_vs_baseline": speedup,
        },
        "quality": {
            "psnr": metrics.get("psnr"),
            "ssim": metrics.get("ssim"),
            "lpips": metrics.get("lpips"),
        },
        "flops": {
            "baseline_tflops": baseline_flops,
            "modified_tflops": modified_flops,
        },
    }


def _build_result_ingestion_payload(
    *,
    run_id: str,
    baseline_elapsed: float,
    modified_elapsed: float,
    speedup: float | None,
    metrics: dict[str, object],
    baseline_flops: float | None,
    modified_flops: float | None,
) -> dict[str, object]:
    parsed_metrics = {
        "baseline_latency": f"{baseline_elapsed:.4f}",
        "modified_latency": f"{modified_elapsed:.4f}",
        "speedup_vs_baseline": f"{speedup:.4f}" if speedup is not None else "",
        "psnr": _format_metric(metrics.get("psnr")),
        "ssim": _format_metric(metrics.get("ssim")),
        "lpips": _format_metric(metrics.get("lpips")),
        "baseline_flops_tflops": _format_metric(baseline_flops),
        "modified_flops_tflops": _format_metric(modified_flops),
    }
    return {
        "experiment_id": run_id,
        "status": "results_ingested",
        "metric_sources": [
            "baseline generation timing",
            "modified generation timing",
            "remote image-quality evaluation",
            "optional FLOPs probes",
        ],
        "parsed_metrics": parsed_metrics,
        "summary": (
            f"baseline={baseline_elapsed:.4f}s; modified={modified_elapsed:.4f}s; "
            f"speedup={speedup:.4f}x" if speedup is not None else "speedup unavailable"
        ),
        "next_action": "review the fetched images and confirm whether quality retention is acceptable",
    }


def _format_metric(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return ""
