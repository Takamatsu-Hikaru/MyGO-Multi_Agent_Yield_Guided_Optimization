from __future__ import annotations

import os
import shlex
from datetime import datetime
from pathlib import Path, PurePosixPath
import time

import paramiko

from research_scout.utils import ensure_dir, slugify, write_json


def run_remote_flux(
    *,
    host: str,
    port: int,
    user: str,
    password: str | None,
    password_env: str,
    prompt: str,
    steps: int,
    width: int,
    height: int,
    guidance: float,
    seed: int,
    model_name: str,
    conda_env: str,
    remote_repo_root: Path,
    remote_output_root: Path,
    local_output_root: Path,
    remote_reference_folder: Path | None = None,
) -> dict[str, object]:
    resolved_password = password or _password_from_env(password_env)
    if not resolved_password:
        raise ValueError("remote SSH password is required via --password or --password-env")

    run_id = _build_run_id(prompt)
    local_run_dir = ensure_dir(local_output_root.resolve() / run_id)
    remote_repo_root_posix = PurePosixPath(remote_repo_root.as_posix())
    remote_output_root_posix = PurePosixPath(remote_output_root.as_posix())
    remote_run_dir = remote_output_root_posix / run_id
    remote_prompt_path = remote_repo_root_posix / f"{run_id}.txt"
    remote_reference_folder_posix = (
        PurePosixPath(remote_reference_folder.as_posix()) if remote_reference_folder is not None else None
    )

    prompt_text = prompt.rstrip() + "\n"
    command = _build_remote_command(
        conda_env=conda_env,
        remote_repo_root=remote_repo_root_posix,
        remote_run_dir=remote_run_dir,
        remote_prompt_path=remote_prompt_path,
        steps=steps,
        width=width,
        height=height,
        guidance=guidance,
        seed=seed,
        model_name=model_name,
    )

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, port=port, username=user, password=resolved_password, timeout=40, banner_timeout=40, auth_timeout=40)
    try:
        sftp = client.open_sftp()
        try:
            _ensure_remote_dir(sftp, remote_output_root_posix)
            _ensure_remote_dir(sftp, remote_run_dir)
            with sftp.open(remote_prompt_path.as_posix(), "w") as handle:
                handle.write(prompt_text)
        finally:
            sftp.close()

        start = time.perf_counter()
        stdin, stdout, stderr = client.exec_command(command, timeout=7200)
        execution = {
            "command": command,
            "stdout": stdout.read().decode("utf-8", errors="replace"),
            "stderr": stderr.read().decode("utf-8", errors="replace"),
            "exit_status": stdout.channel.recv_exit_status(),
            "elapsed_sec": round(time.perf_counter() - start, 3),
        }

        metrics = None
        if execution["exit_status"] == 0 and remote_reference_folder_posix is not None:
            metrics = _run_remote_evaluation(
                client=client,
                conda_env=conda_env,
                remote_run_dir=remote_run_dir,
                remote_reference_folder=remote_reference_folder_posix,
            )

        sftp = client.open_sftp()
        try:
            image_paths = _fetch_remote_images(sftp, remote_run_dir, local_run_dir)
        finally:
            sftp.close()
    finally:
        client.close()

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
        "remote_repo_root": remote_repo_root_posix.as_posix(),
        "remote_run_dir": remote_run_dir.as_posix(),
        "local_run_dir": str(local_run_dir),
        "images": [str(path) for path in image_paths],
        "execution": execution,
        "metrics": metrics,
    }
    write_json(local_run_dir / "remote_flux_run.json", payload)
    return payload


def _password_from_env(password_env: str) -> str | None:
    if not password_env:
        return None
    value = os.environ.get(password_env, "").strip()
    return value or None


def _build_run_id(prompt: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{timestamp}-{slugify(prompt)[:48]}"


def _build_remote_command(
    *,
    conda_env: str,
    remote_repo_root: PurePosixPath,
    remote_run_dir: PurePosixPath,
    remote_prompt_path: PurePosixPath,
    steps: int,
    width: int,
    height: int,
    guidance: float,
    seed: int,
    model_name: str,
) -> str:
    parts = [
        "source /root/miniconda3/etc/profile.d/conda.sh",
        f"conda activate {shlex.quote(conda_env)}",
        f"mkdir -p {shlex.quote(remote_run_dir.as_posix())}",
        f"cd {shlex.quote(remote_repo_root.as_posix())}",
        (
            "python src/sample.py "
            f"--prompt_file {shlex.quote(remote_prompt_path.as_posix())} "
            f"--width {width} "
            f"--height {height} "
            f"--num_steps {steps} "
            f"--guidance {guidance} "
            f"--seed {seed} "
            "--num_images_per_prompt 1 "
            "--batch_size 1 "
            f"--model_name {shlex.quote(model_name)} "
            f"--output_dir {shlex.quote(remote_run_dir.as_posix())}"
        ),
    ]
    return "bash -lc " + shlex.quote(" && ".join(parts))


def _ensure_remote_dir(sftp: paramiko.SFTPClient, path: PurePosixPath) -> None:
    current = PurePosixPath("/")
    for part in path.parts[1:]:
        current = current / part
        try:
            sftp.stat(current.as_posix())
        except FileNotFoundError:
            sftp.mkdir(current.as_posix())


def _fetch_remote_images(
    sftp: paramiko.SFTPClient,
    remote_run_dir: PurePosixPath,
    local_run_dir: Path,
) -> list[Path]:
    entries = sorted(item.filename for item in sftp.listdir_attr(remote_run_dir.as_posix()) if item.filename.lower().endswith(".jpg"))
    fetched: list[Path] = []
    for name in entries:
        local_path = local_run_dir / name
        sftp.get((remote_run_dir / name).as_posix(), str(local_path))
        fetched.append(local_path)
    return fetched


def _run_remote_evaluation(
    *,
    client: paramiko.SSHClient,
    conda_env: str,
    remote_run_dir: PurePosixPath,
    remote_reference_folder: PurePosixPath,
) -> dict[str, object]:
    script_path = remote_run_dir / "_evaluate_metrics.py"
    sftp = client.open_sftp()
    try:
        with sftp.open(script_path.as_posix(), "w") as handle:
            handle.write(_remote_eval_script())
    finally:
        sftp.close()

    command = "bash -lc " + shlex.quote(
        " && ".join(
            [
                "source /root/miniconda3/etc/profile.d/conda.sh",
                f"conda activate {shlex.quote(conda_env)}",
                (
                    f"python {shlex.quote(script_path.as_posix())} "
                    f"--test_folder {shlex.quote(remote_run_dir.as_posix())} "
                    f"--reference_folder {shlex.quote(remote_reference_folder.as_posix())}"
                ),
            ]
        )
    )
    start = time.perf_counter()
    stdin, stdout, stderr = client.exec_command(command, timeout=7200)
    stdout_text = stdout.read().decode("utf-8", errors="replace")
    stderr_text = stderr.read().decode("utf-8", errors="replace")
    exit_status = stdout.channel.recv_exit_status()
    lines = [line.strip() for line in stdout_text.splitlines() if line.strip()]
    payload: dict[str, object]
    if lines:
        last = lines[-1]
        try:
            import json

            payload = json.loads(last)
        except Exception:
            payload = {"raw_stdout": stdout_text}
    else:
        payload = {"raw_stdout": stdout_text}
    payload["exit_status"] = exit_status
    payload["stderr"] = stderr_text
    payload["elapsed_sec"] = round(time.perf_counter() - start, 3)
    payload["reference_folder"] = remote_reference_folder.as_posix()
    return payload


def _remote_eval_script() -> str:
    return """\
import argparse
import json
import os
import re

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim


def get_sorted_image_files(folder_path):
    image_files = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith((\".jpg\", \".jpeg\", \".png\", \".bmp\", \".tif\", \".tiff\")):
            image_files.append(filename)

    def natural_sort_key(filename):
        match = re.search(r'img_(\\d+)\\.', filename)
        return int(match.group(1)) if match else 0

    return sorted(image_files, key=natural_sort_key)


def calculate_psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))


def calculate_ssim(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    return ssim(gray1, gray2, data_range=255)


def preprocess_for_lpips(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return img * 2 - 1


def evaluate_all_metrics(test_folder, reference_folder):
    device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")
    lpips_model = lpips.LPIPS(net='alex', verbose=False).to(device)

    image_files = get_sorted_image_files(test_folder)
    psnr_values = []
    ssim_values = []
    lpips_values = []

    for filename in image_files:
        img_path = os.path.join(test_folder, filename)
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

    return {
        \"image_count\": len(psnr_values),
        \"psnr\": float(np.mean(psnr_values)) if psnr_values else None,
        \"ssim\": float(np.mean(ssim_values)) if ssim_values else None,
        \"lpips\": float(np.mean(lpips_values)) if lpips_values else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(\"--test_folder\", required=True)
    parser.add_argument(\"--reference_folder\", required=True)
    args = parser.parse_args()
    try:
        payload = evaluate_all_metrics(args.test_folder, args.reference_folder)
    except Exception as exc:
        payload = {
            \"image_count\": 0,
            \"psnr\": None,
            \"ssim\": None,
            \"lpips\": None,
            \"error\": f\"{type(exc).__name__}: {exc}\",
        }
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == \"__main__\":
    main()
"""
