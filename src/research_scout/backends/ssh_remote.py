from __future__ import annotations

import shutil
from pathlib import Path

from research_scout.config import SSHRemoteConfig
from research_scout.models import ExperimentPlan, ExperimentWorkspace, SSHRemoteRequest


def build_ssh_remote_request(
    plan: ExperimentPlan,
    workspace: ExperimentWorkspace,
    ssh_remote: SSHRemoteConfig,
) -> SSHRemoteRequest:
    remote_root = ssh_remote.remote_workdir.rstrip("/")
    remote_experiment_dir = f"{remote_root}/{workspace.experiment_id}"
    session_name = f"{ssh_remote.session_prefix}_{workspace.experiment_id}"[:80]
    ssh_prefix = f"ssh -p {ssh_remote.port} {ssh_remote.user}@{ssh_remote.host}"
    sshpass_prefix = f"SSHPASS=${{{ssh_remote.password_env}:-}} sshpass -e ssh -p {ssh_remote.port} {ssh_remote.user}@{ssh_remote.host}"
    sync_command = _build_sync_command(workspace, ssh_remote, remote_experiment_dir)
    sync_command_with_password = _build_sync_command(workspace, ssh_remote, remote_experiment_dir, use_sshpass=True)
    prepare_command = _build_prepare_command(remote_experiment_dir, ssh_prefix)
    baseline_command = _build_detached_stage_command(remote_experiment_dir, session_name, "baseline", ssh_prefix)
    modified_command = _build_detached_stage_command(remote_experiment_dir, session_name, "modified", ssh_prefix)
    eval_command = _build_detached_stage_command(remote_experiment_dir, session_name, "eval", ssh_prefix)
    status_command = f"{ssh_prefix} \"screen -ls | grep {session_name} || true\""
    fetch_command = _build_fetch_command(workspace, ssh_remote, remote_experiment_dir)
    return SSHRemoteRequest(
        host=ssh_remote.host,
        port=ssh_remote.port,
        user=ssh_remote.user,
        remote_workdir=remote_experiment_dir,
        local_run_dir=workspace.run_dir,
        local_reports_dir=workspace.reports_dir,
        session_name=session_name,
        password_env=ssh_remote.password_env,
        ssh_prefix=ssh_prefix,
        prepare_command=prepare_command,
        baseline_command=baseline_command,
        modified_command=modified_command,
        eval_command=eval_command,
        sync_command=sync_command,
        status_command=status_command,
        fetch_command=fetch_command,
        sync_command_with_password=sync_command_with_password,
        prepare_command_with_password=_build_prepare_command(remote_experiment_dir, sshpass_prefix),
        baseline_command_with_password=_build_detached_stage_command(remote_experiment_dir, session_name, "baseline", sshpass_prefix),
        modified_command_with_password=_build_detached_stage_command(remote_experiment_dir, session_name, "modified", sshpass_prefix),
        eval_command_with_password=_build_detached_stage_command(remote_experiment_dir, session_name, "eval", sshpass_prefix),
        status_command_with_password=f"{sshpass_prefix} \"screen -ls | grep {session_name} || true\"",
        fetch_command_with_password=_build_fetch_command(workspace, ssh_remote, remote_experiment_dir, use_sshpass=True),
        notes=[
            "This follows the ARIS-style SSH + rsync/scp + screen workflow.",
            "It assumes the target AutoDL instance is already reachable by SSH.",
            f"If the remote host requires password auth, export {ssh_remote.password_env} and use the *_with_password command variants or generated helper scripts.",
            "Detached remote stages write reports/<stage>.stdout.log, reports/<stage>.stderr.log, and reports/<stage>.exitcode for later polling and fetch.",
        ],
    )


def _build_prepare_command(remote_experiment_dir: str, ssh_prefix: str) -> str:
    remote_command = (
        f"mkdir -p {remote_experiment_dir}/reports && "
        f"bash {remote_experiment_dir}/scripts/prepare_env.sh "
        f"> {remote_experiment_dir}/reports/prepare.stdout.log "
        f"2> {remote_experiment_dir}/reports/prepare.stderr.log; "
        "code=$?; "
        f"printf '%s' \"$code\" > {remote_experiment_dir}/reports/prepare.exitcode; "
        "exit $code"
    )
    return f'{ssh_prefix} "{remote_command}"'


def _build_detached_stage_command(remote_experiment_dir: str, session_name: str, stage: str, ssh_prefix: str) -> str:
    suffix = _stage_suffix(stage)
    remote_command = (
        f"mkdir -p {remote_experiment_dir}/reports && "
        f"screen -dmS {session_name}_{suffix} bash -lc "
        f"'cd {remote_experiment_dir} && "
        f"mkdir -p reports && "
        f"rm -f reports/{stage}.exitcode && "
        f"bash scripts/run_{stage}.sh > reports/{stage}.stdout.log 2> reports/{stage}.stderr.log; "
        "code=$?; "
        f"printf \"%s\" \"$code\" > reports/{stage}.exitcode'"
    )
    return f'{ssh_prefix} "{remote_command}"'


def _stage_suffix(stage: str) -> str:
    if stage == "baseline":
        return "base"
    if stage == "modified":
        return "mod"
    return stage


def _build_sync_command(
    workspace: ExperimentWorkspace,
    ssh_remote: SSHRemoteConfig,
    remote_experiment_dir: str,
    *,
    use_sshpass: bool = False,
) -> str:
    local_dir = Path(workspace.worktree_dir)
    ssh_transport = f"ssh -p {ssh_remote.port}"
    scp_prefix = f"scp -P {ssh_remote.port}"
    if use_sshpass:
        ssh_transport = f"sshpass -e ssh -p {ssh_remote.port}"
        scp_prefix = f"SSHPASS=${{{ssh_remote.password_env}:-}} sshpass -e scp -P {ssh_remote.port}"
    if shutil.which("rsync"):
        return (
            f"rsync -avz -e \"{ssh_transport}\" "
            f"{local_dir}/ {ssh_remote.user}@{ssh_remote.host}:{remote_experiment_dir}/"
        )
    return (
        f"{scp_prefix} -r "
        f"{local_dir} {ssh_remote.user}@{ssh_remote.host}:{remote_experiment_dir.rsplit('/', 1)[0]}/"
    )


def _build_fetch_command(
    workspace: ExperimentWorkspace,
    ssh_remote: SSHRemoteConfig,
    remote_experiment_dir: str,
    *,
    use_sshpass: bool = False,
) -> str:
    reports_dir = Path(workspace.reports_dir)
    local_target = reports_dir
    scp_prefix = f"scp -P {ssh_remote.port}"
    if use_sshpass:
        scp_prefix = f"SSHPASS=${{{ssh_remote.password_env}:-}} sshpass -e scp -P {ssh_remote.port}"
    return (
        f"{scp_prefix} -r "
        f"{ssh_remote.user}@{ssh_remote.host}:{remote_experiment_dir}/reports/. {local_target}/"
    )
