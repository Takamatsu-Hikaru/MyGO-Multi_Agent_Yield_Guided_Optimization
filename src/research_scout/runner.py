from __future__ import annotations

import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from research_scout.models import ExperimentWorkspace, SSHRemoteRequest
from research_scout.utils import ensure_dir, read_json, read_text, write_json


LOCAL_STAGE_ORDER = ["prepare", "baseline", "modified", "eval"]
SSH_STAGE_ORDER = ["sync", "prepare", "baseline", "modified", "eval", "status", "fetch"]
REMOTE_STAGE_TIMEOUTS = {
    "prepare": 20 * 60,
    "baseline": 4 * 60 * 60,
    "modified": 4 * 60 * 60,
    "eval": 2 * 60 * 60,
}
REMOTE_POLL_INTERVAL_SEC = 10


def load_ssh_request(path: Path) -> SSHRemoteRequest:
    payload = read_json(path)
    return SSHRemoteRequest(**payload)


def load_workspace(path: Path) -> ExperimentWorkspace:
    payload = read_json(path)
    return ExperimentWorkspace(**payload)


def run_local_stage(workspace: ExperimentWorkspace, stage: str, *, dry_run: bool = False) -> str:
    command = _local_command_for_stage(workspace, stage)
    if dry_run:
        return command
    subprocess.run(command, check=True, shell=True, cwd=Path(workspace.worktree_dir))
    return command


def execute_local_experiment(
    workspace: ExperimentWorkspace,
    *,
    stage: str = "all",
    dry_run: bool = False,
) -> dict[str, object]:
    normalized = stage.strip().lower()
    stages = LOCAL_STAGE_ORDER if normalized == "all" else [normalized]
    reports_dir = ensure_dir(Path(workspace.reports_dir))
    stage_logs_dir = ensure_dir(reports_dir / "stage_logs")
    payload = _base_execution_payload(
        requested_stage=normalized,
        reports_dir=reports_dir,
        experiment_id=workspace.experiment_id,
    )

    _persist_execution_payload(reports_dir / "stage_runs.json", reports_dir / "execution_status.json", payload)
    for stage_name in stages:
        stage_payload = _run_local_stage_with_artifacts(
            workspace,
            stage_name,
            stage_logs_dir=stage_logs_dir,
            dry_run=dry_run,
        )
        payload["stages"].append(stage_payload)
        _refresh_execution_payload(payload, stages=stages, failed_stage=stage_name if stage_payload["status"] != "passed" and not dry_run else "")
        _persist_execution_payload(reports_dir / "stage_runs.json", reports_dir / "execution_status.json", payload)
        if dry_run:
            continue
        if stage_payload["status"] != "passed":
            payload["status"] = "failed_preflight" if stage_payload["status"] == "failed_preflight" else "failed"
            payload["stop_reason"] = stage_payload.get("summary", f"{stage_name} stage failed")
            payload["failed_stage"] = stage_name
            payload["next_stage_hint"] = stage_name
            _persist_execution_payload(reports_dir / "stage_runs.json", reports_dir / "execution_status.json", payload)
            return payload

    if dry_run:
        payload["status"] = "dry_run"
        payload["stop_reason"] = "commands printed only"
    else:
        payload["status"] = "completed"
        payload["stop_reason"] = ""
        payload["next_stage_hint"] = ""
    _refresh_execution_payload(payload, stages=stages, failed_stage="")
    _persist_execution_payload(reports_dir / "stage_runs.json", reports_dir / "execution_status.json", payload)
    return payload


def run_ssh_stage(request: SSHRemoteRequest, stage: str, *, dry_run: bool = False) -> str:
    command = _command_for_stage(request, stage)
    if dry_run:
        return command
    subprocess.run(command, check=True, shell=True)
    return command


def execute_ssh_experiment(
    request: SSHRemoteRequest,
    *,
    stage: str = "all",
    dry_run: bool = False,
) -> dict[str, object]:
    normalized = stage.strip().lower()
    stages = SSH_STAGE_ORDER if normalized == "all" else [normalized]
    reports_dir = ensure_dir(Path(request.local_reports_dir or Path.cwd()))
    stage_logs_dir = ensure_dir(reports_dir / "ssh_stage_logs")
    payload = _base_execution_payload(
        requested_stage=normalized,
        reports_dir=reports_dir,
        remote_workdir=request.remote_workdir,
    )

    _persist_execution_payload(reports_dir / "ssh_stage_runs.json", reports_dir / "ssh_execution_status.json", payload)
    for stage_name in stages:
        stage_payload = _run_ssh_stage_with_artifacts(
            request,
            stage_name,
            stage_logs_dir=stage_logs_dir,
            dry_run=dry_run,
        )
        payload["stages"].append(stage_payload)
        _refresh_execution_payload(payload, stages=stages, failed_stage=stage_name if stage_payload["status"] not in {"passed", "running_remote"} and not dry_run else "")
        _persist_execution_payload(reports_dir / "ssh_stage_runs.json", reports_dir / "ssh_execution_status.json", payload)
        if dry_run:
            continue
        if stage_payload["status"] == "running_remote":
            payload["status"] = "remote_running"
            payload["stop_reason"] = stage_payload.get("summary", f"{stage_name} is still running remotely")
            payload["failed_stage"] = ""
            payload["next_stage_hint"] = stage_name
            _persist_execution_payload(reports_dir / "ssh_stage_runs.json", reports_dir / "ssh_execution_status.json", payload)
            return payload
        if stage_payload["status"] != "passed":
            payload["status"] = "failed_preflight" if stage_payload["status"] == "failed_preflight" else "failed"
            payload["stop_reason"] = stage_payload.get("summary", f"{stage_name} stage failed")
            payload["failed_stage"] = stage_name
            payload["next_stage_hint"] = stage_name
            _persist_execution_payload(reports_dir / "ssh_stage_runs.json", reports_dir / "ssh_execution_status.json", payload)
            return payload

    if dry_run:
        payload["status"] = "dry_run"
        payload["stop_reason"] = "commands printed only"
    else:
        payload["status"] = "completed"
        payload["stop_reason"] = ""
        payload["next_stage_hint"] = ""
    _refresh_execution_payload(payload, stages=stages, failed_stage="")
    _persist_execution_payload(reports_dir / "ssh_stage_runs.json", reports_dir / "ssh_execution_status.json", payload)
    return payload


def _command_for_stage(request: SSHRemoteRequest, stage: str) -> str:
    normalized = stage.strip().lower()
    if normalized == "all":
        return " && ".join(_command_for_stage(request, item) for item in SSH_STAGE_ORDER)
    command, _ = _resolve_ssh_stage_command(request, normalized)
    if not command:
        raise ValueError(f"Unsupported stage: {stage}")
    return command


def _resolve_ssh_stage_command(request: SSHRemoteRequest, stage: str) -> tuple[str, str]:
    normalized = stage.strip().lower()
    regular = {
        "sync": request.sync_command,
        "prepare": request.prepare_command,
        "baseline": request.baseline_command,
        "modified": request.modified_command,
        "eval": request.eval_command,
        "status": request.status_command,
        "fetch": request.fetch_command,
    }
    with_password = {
        "sync": request.sync_command_with_password,
        "prepare": request.prepare_command_with_password,
        "baseline": request.baseline_command_with_password,
        "modified": request.modified_command_with_password,
        "eval": request.eval_command_with_password,
        "status": request.status_command_with_password,
        "fetch": request.fetch_command_with_password,
    }
    if normalized not in regular:
        return "", "unknown"
    if _use_password_auth(request) and with_password.get(normalized):
        return with_password[normalized], "password"
    return regular[normalized], "key_or_agent"


def _local_command_for_stage(workspace: ExperimentWorkspace, stage: str) -> str:
    normalized = stage.strip().lower()
    script_path = _local_stage_script_path(workspace, normalized)
    shell = "powershell" if os.name == "nt" else "bash"
    return _wrap_local_command(shell, script_path)


def _local_stage_script_path(workspace: ExperimentWorkspace, stage: str) -> Path:
    normalized = stage.strip().lower()
    scripts_dir = Path(workspace.scripts_dir).resolve()
    ext = "ps1" if os.name == "nt" else "sh"
    if normalized == "prepare":
        return scripts_dir / f"prepare_env.{ext}"
    if normalized == "baseline":
        return scripts_dir / f"run_baseline.{ext}"
    if normalized == "modified":
        return scripts_dir / f"run_modified.{ext}"
    if normalized == "eval":
        return scripts_dir / f"run_eval.{ext}"
    raise ValueError(f"Unsupported local stage: {stage}")


def _wrap_local_command(shell: str, path: Path) -> str:
    if shell == "powershell":
        return f'powershell -ExecutionPolicy Bypass -File "{path.resolve()}"'
    return f'bash "{path.resolve()}"'


def _run_local_stage_with_artifacts(
    workspace: ExperimentWorkspace,
    stage: str,
    *,
    stage_logs_dir: Path,
    dry_run: bool,
) -> dict[str, object]:
    command = _local_command_for_stage(workspace, stage)
    stdout_path = stage_logs_dir / f"{stage}_stdout.log"
    stderr_path = stage_logs_dir / f"{stage}_stderr.log"
    started_at = _now_iso()
    preflight = _local_preflight(workspace, stage)

    if dry_run:
        return _stage_payload(
            stage=stage,
            command=command,
            status="dry_run",
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            started_at=started_at,
            finished_at=started_at,
            duration_sec=0.0,
            preflight=preflight,
            summary="command rendered only",
        )

    if preflight["status"] != "ok":
        _write_stage_logs(stdout_path, "", stderr_path, "\n".join(preflight["issues"]))
        return _stage_payload(
            stage=stage,
            command=command,
            status="failed_preflight",
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            started_at=started_at,
            finished_at=started_at,
            duration_sec=0.0,
            preflight=preflight,
            summary="; ".join(preflight["issues"]) or "local preflight failed",
        )

    start_time = time.perf_counter()
    result = subprocess.run(
        command,
        shell=True,
        cwd=Path(workspace.worktree_dir),
        capture_output=True,
        text=True,
    )
    duration_sec = time.perf_counter() - start_time
    finished_at = _now_iso()
    _write_stage_logs(stdout_path, result.stdout or "", stderr_path, result.stderr or "")
    status = "passed" if result.returncode == 0 else "failed"
    summary = "local stage completed" if status == "passed" else (result.stderr.strip() or result.stdout.strip() or "local stage failed")
    return _stage_payload(
        stage=stage,
        command=command,
        status=status,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        started_at=started_at,
        finished_at=finished_at,
        duration_sec=round(duration_sec, 4),
        exit_code=result.returncode,
        preflight=preflight,
        summary=summary,
    )


def _run_ssh_stage_with_artifacts(
    request: SSHRemoteRequest,
    stage: str,
    *,
    stage_logs_dir: Path,
    dry_run: bool,
) -> dict[str, object]:
    command, auth_mode = _resolve_ssh_stage_command(request, stage)
    stdout_path = stage_logs_dir / f"{stage}_stdout.log"
    stderr_path = stage_logs_dir / f"{stage}_stderr.log"
    started_at = _now_iso()
    preflight = _ssh_preflight(request, stage, command=command, auth_mode=auth_mode)

    if dry_run:
        return _stage_payload(
            stage=stage,
            command=command,
            status="dry_run",
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            started_at=started_at,
            finished_at=started_at,
            duration_sec=0.0,
            preflight=preflight,
            summary="command rendered only",
            auth_mode=auth_mode,
        )

    if preflight["status"] != "ok":
        _write_stage_logs(stdout_path, "", stderr_path, "\n".join(preflight["issues"]))
        return _stage_payload(
            stage=stage,
            command=command,
            status="failed_preflight",
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            started_at=started_at,
            finished_at=started_at,
            duration_sec=0.0,
            preflight=preflight,
            summary="; ".join(preflight["issues"]) or "ssh preflight failed",
            auth_mode=auth_mode,
        )

    start_time = time.perf_counter()
    result = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
    )
    duration_sec = time.perf_counter() - start_time
    finished_at = _now_iso()
    stdout_text = result.stdout or ""
    stderr_text = result.stderr or ""
    status = "passed" if result.returncode == 0 else "failed"
    summary = "ssh stage completed" if status == "passed" else (stderr_text.strip() or stdout_text.strip() or "ssh stage failed")
    remote_monitor: dict[str, object] | None = None

    if status == "passed" and stage in {"prepare", "baseline", "modified", "eval"}:
        remote_monitor = _wait_for_remote_stage(request, stage)
        status = str(remote_monitor["status"])
        summary = str(remote_monitor.get("summary", summary))
        stderr_parts = [stderr_text.strip()] if stderr_text.strip() else []
        if remote_monitor.get("details"):
            stderr_parts.append(str(remote_monitor["details"]))
        stderr_text = "\n".join(item for item in stderr_parts if item)

    _write_stage_logs(stdout_path, stdout_text, stderr_path, stderr_text)
    return _stage_payload(
        stage=stage,
        command=command,
        status=status,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        started_at=started_at,
        finished_at=finished_at,
        duration_sec=round(duration_sec, 4),
        exit_code=result.returncode,
        preflight=preflight,
        summary=summary,
        auth_mode=auth_mode,
        remote_monitor=remote_monitor,
    )


def _local_preflight(workspace: ExperimentWorkspace, stage: str) -> dict[str, object]:
    issues: list[str] = []
    warnings: list[str] = []
    script_path = _local_stage_script_path(workspace, stage)
    worktree_dir = Path(workspace.worktree_dir)
    shell_name = "powershell" if os.name == "nt" else "bash"

    if not worktree_dir.exists():
        issues.append(f"worktree missing: {worktree_dir}")
    if not script_path.exists():
        issues.append(f"stage script missing: {script_path}")

    shell_candidates = ["powershell", "powershell.exe"] if shell_name == "powershell" else ["bash"]
    if not any(shutil.which(item) for item in shell_candidates):
        issues.append(f"{shell_name} executable is not available on PATH")

    if script_path.exists():
        script_text = read_text(script_path, errors="replace").lower()
        if "bash " in script_text and shutil.which("bash") is None:
            issues.append(f"stage script requires bash but bash is not available: {script_path.name}")
        if "python " in script_text and shutil.which("python") is None:
            warnings.append(f"stage script references python on PATH: {script_path.name}")

    return {
        "status": "ok" if not issues else "failed",
        "issues": issues,
        "warnings": warnings,
        "checked_at": _now_iso(),
    }


def _ssh_preflight(request: SSHRemoteRequest, stage: str, *, command: str, auth_mode: str) -> dict[str, object]:
    issues: list[str] = []
    warnings: list[str] = []
    if not request.host:
        issues.append("ssh host is missing")
    if not request.user:
        issues.append("ssh user is missing")
    if not request.remote_workdir:
        issues.append("remote_workdir is missing")
    if not command:
        issues.append(f"no command available for ssh stage: {stage}")

    if shutil.which("ssh") is None:
        issues.append("ssh executable is not available on PATH")
    if stage in {"sync", "fetch"}:
        transfer_tool = "rsync" if command.strip().startswith("rsync") else "scp"
        if shutil.which(transfer_tool) is None:
            issues.append(f"{transfer_tool} executable is not available on PATH")
    if auth_mode == "password":
        if shutil.which("sshpass") is None:
            issues.append("sshpass is required for password auth but is not available on PATH")
        if request.password_env and not os.environ.get(request.password_env, "").strip():
            issues.append(f"password environment variable is empty: {request.password_env}")
    elif request.password_env and os.environ.get(request.password_env, "").strip() and shutil.which("sshpass") is None:
        warnings.append(f"{request.password_env} is set but sshpass is unavailable; falling back to key/agent auth")

    return {
        "status": "ok" if not issues else "failed",
        "issues": issues,
        "warnings": warnings,
        "auth_mode": auth_mode,
        "checked_at": _now_iso(),
    }


def _wait_for_remote_stage(request: SSHRemoteRequest, stage: str) -> dict[str, object]:
    exit_code = _read_remote_stage_exit_code(request, stage)
    if exit_code is not None:
        return _remote_monitor_payload(stage, exit_code)

    if stage == "prepare":
        return {
            "status": "failed",
            "summary": "prepare finished locally but no remote exit marker was written",
            "details": f"expected remote marker: {request.remote_workdir}/reports/{stage}.exitcode",
        }

    timeout_sec = _remote_stage_timeout_sec(stage)
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        exit_code = _read_remote_stage_exit_code(request, stage)
        if exit_code is not None:
            return _remote_monitor_payload(stage, exit_code)
        if not _remote_stage_session_running(request, stage):
            time.sleep(2)
            exit_code = _read_remote_stage_exit_code(request, stage)
            if exit_code is not None:
                return _remote_monitor_payload(stage, exit_code)
            return {
                "status": "failed",
                "summary": f"{stage} screen session exited without writing an exit marker",
                "details": f"expected remote marker: {request.remote_workdir}/reports/{stage}.exitcode",
            }
        time.sleep(max(1, _remote_poll_interval_sec()))
    return {
        "status": "running_remote",
        "summary": f"{stage} is still running remotely",
        "details": f"poll timeout reached after {timeout_sec} seconds; inspect remote screen session or rerun status/fetch later",
    }


def _remote_monitor_payload(stage: str, exit_code: int) -> dict[str, object]:
    if exit_code == 0:
        return {
            "status": "passed",
            "summary": f"{stage} completed remotely",
            "details": f"remote exit code={exit_code}",
        }
    return {
        "status": "failed",
        "summary": f"{stage} failed remotely",
        "details": f"remote exit code={exit_code}",
    }


def _read_remote_stage_exit_code(request: SSHRemoteRequest, stage: str) -> int | None:
    exit_file = f"{request.remote_workdir}/reports/{stage}.exitcode"
    remote_command = f"if [ -f '{exit_file}' ]; then cat '{exit_file}'; fi"
    result = subprocess.run(
        _ssh_shell_command(request, remote_command),
        shell=True,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 and not (result.stdout or "").strip():
        return None
    output = (result.stdout or "").strip()
    if not output:
        return None
    try:
        return int(output.splitlines()[-1].strip())
    except ValueError:
        return None


def _remote_stage_session_running(request: SSHRemoteRequest, stage: str) -> bool:
    suffix = _remote_stage_suffix(stage)
    session_name = f"{request.session_name}_{suffix}"
    remote_command = f"screen -ls | grep '{session_name}' || true"
    result = subprocess.run(
        _ssh_shell_command(request, remote_command),
        shell=True,
        capture_output=True,
        text=True,
    )
    return session_name in (result.stdout or "")


def _ssh_shell_command(request: SSHRemoteRequest, remote_command: str) -> str:
    return f'{_ssh_prefix(request)} "{remote_command}"'


def _ssh_prefix(request: SSHRemoteRequest) -> str:
    if _use_password_auth(request):
        return f"SSHPASS=${{{request.password_env}:-}} sshpass -e ssh -p {request.port} {request.user}@{request.host}"
    return f"ssh -p {request.port} {request.user}@{request.host}"


def _use_password_auth(request: SSHRemoteRequest) -> bool:
    if not request.password_env:
        return False
    if shutil.which("sshpass") is None:
        return False
    return bool(os.environ.get(request.password_env, "").strip())


def _remote_stage_timeout_sec(stage: str) -> int:
    env_key = f"MYGO_SSH_{stage.upper()}_TIMEOUT_SEC"
    raw_value = os.environ.get(env_key) or os.environ.get("MYGO_SSH_STAGE_TIMEOUT_SEC")
    if raw_value:
        try:
            parsed = int(raw_value)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return REMOTE_STAGE_TIMEOUTS.get(stage, 30 * 60)


def _remote_poll_interval_sec() -> int:
    raw_value = os.environ.get("MYGO_SSH_POLL_INTERVAL_SEC", "")
    if raw_value:
        try:
            parsed = int(raw_value)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return REMOTE_POLL_INTERVAL_SEC


def _remote_stage_suffix(stage: str) -> str:
    if stage == "baseline":
        return "base"
    if stage == "modified":
        return "mod"
    return stage


def _write_stage_logs(stdout_path: Path, stdout_text: str, stderr_path: Path, stderr_text: str) -> None:
    stdout_path.write_text(stdout_text, encoding="utf-8")
    stderr_path.write_text(stderr_text, encoding="utf-8")


def _stage_payload(
    *,
    stage: str,
    command: str,
    status: str,
    stdout_path: Path,
    stderr_path: Path,
    started_at: str,
    finished_at: str,
    duration_sec: float,
    exit_code: int | None = None,
    preflight: dict[str, object] | None = None,
    summary: str = "",
    auth_mode: str = "",
    remote_monitor: dict[str, object] | None = None,
) -> dict[str, object]:
    payload = {
        "stage": stage,
        "command": command,
        "status": status,
        "exit_code": exit_code,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_sec": duration_sec,
        "summary": summary,
    }
    if preflight is not None:
        payload["preflight"] = preflight
    if auth_mode:
        payload["auth_mode"] = auth_mode
    if remote_monitor is not None:
        payload["remote_monitor"] = remote_monitor
    return payload


def _base_execution_payload(
    *,
    requested_stage: str,
    reports_dir: Path,
    experiment_id: str | None = None,
    remote_workdir: str | None = None,
) -> dict[str, object]:
    payload = {
        "requested_stage": requested_stage,
        "status": "running",
        "stop_reason": "",
        "stages": [],
        "reports_dir": str(reports_dir),
        "generated_at": _now_iso(),
        "updated_at": _now_iso(),
        "completed_stages": [],
        "failed_stage": "",
        "next_stage_hint": requested_stage if requested_stage != "all" else "",
    }
    if experiment_id is not None:
        payload["experiment_id"] = experiment_id
    if remote_workdir is not None:
        payload["remote_workdir"] = remote_workdir
    return payload


def _refresh_execution_payload(payload: dict[str, object], *, stages: list[str], failed_stage: str) -> None:
    stage_runs = payload.get("stages", [])
    if not isinstance(stage_runs, list):
        stage_runs = []
    completed = [item.get("stage", "") for item in stage_runs if isinstance(item, dict) and item.get("status") == "passed"]
    payload["completed_stages"] = [item for item in completed if item]
    payload["failed_stage"] = failed_stage
    payload["updated_at"] = _now_iso()
    payload["next_stage_hint"] = _next_stage_hint(stages, stage_runs, failed_stage)


def _next_stage_hint(stages: list[str], stage_runs: list[object], failed_stage: str) -> str:
    if failed_stage:
        return failed_stage
    completed = [item.get("stage", "") for item in stage_runs if isinstance(item, dict) and item.get("status") == "passed"]
    if len(completed) >= len(stages):
        return ""
    return stages[len(completed)]


def _persist_execution_payload(stage_runs_path: Path, execution_status_path: Path, payload: dict[str, object]) -> None:
    write_json(stage_runs_path, payload)
    write_json(execution_status_path, payload)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")
