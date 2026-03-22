from __future__ import annotations

import argparse
import html
import mimetypes
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from research_scout.remote_flux import run_remote_flux
from research_scout.remote_flux_experiment import run_remote_flux_experiment
from research_scout.utils import ensure_dir


@dataclass
class FrontendConfig:
    bind_host: str
    bind_port: int
    default_host: str
    default_port: int
    default_user: str
    default_password_env: str
    default_conda_env: str
    default_remote_repo_root: Path
    default_remote_output_root: Path
    default_local_output_root: Path
    default_reference_folder: str
    default_suite_baseline_remote_repo_root: Path
    default_suite_modified_local_repo_root: Path
    default_suite_remote_work_root: Path
    default_suite_local_report_root: Path


class FrontendState:
    def __init__(self, config: FrontendConfig):
        self.config = config
        self.last_payload: dict[str, Any] | None = None
        self.last_error: str | None = None
        self.last_action: str = ""
        self.single_form = self._default_single_form()
        self.suite_form = self._default_suite_form()

    def _default_single_form(self) -> dict[str, str]:
        return {
            "host": self.config.default_host,
            "port": str(self.config.default_port),
            "user": self.config.default_user,
            "password": "",
            "password_env": self.config.default_password_env,
            "prompt": "A red colored car.",
            "steps": "12",
            "width": "512",
            "height": "512",
            "guidance": "3.5",
            "seed": "0",
            "model_name": "flux-dev",
            "conda_env": self.config.default_conda_env,
            "remote_repo_root": str(self.config.default_remote_repo_root),
            "remote_output_root": str(self.config.default_remote_output_root),
            "local_output_root": str(self.config.default_local_output_root),
            "reference_folder": self.config.default_reference_folder,
        }

    def _default_suite_form(self) -> dict[str, str]:
        return {
            "host": self.config.default_host,
            "port": str(self.config.default_port),
            "user": self.config.default_user,
            "password": "",
            "password_env": self.config.default_password_env,
            "prompt": "A red colored car.",
            "steps": "1",
            "width": "512",
            "height": "512",
            "guidance": "3.5",
            "seed": "0",
            "model_name": "flux-dev",
            "conda_env": self.config.default_conda_env,
            "baseline_remote_repo_root": str(self.config.default_suite_baseline_remote_repo_root),
            "modified_local_repo_root": str(self.config.default_suite_modified_local_repo_root),
            "remote_work_root": str(self.config.default_suite_remote_work_root),
            "local_report_root": str(self.config.default_suite_local_report_root),
            "adopt_run_dir": "",
            "skip_flops_eval": "on",
        }

    def allowed_file_roots(self) -> list[Path]:
        roots = [
            self.config.default_local_output_root.resolve(),
            self.config.default_suite_local_report_root.resolve(),
        ]
        payload = self.last_payload or {}
        local_run_dir = payload.get("local_run_dir")
        if isinstance(local_run_dir, str) and local_run_dir.strip():
            roots.append(Path(local_run_dir).resolve())
        adoption = payload.get("adoption")
        if isinstance(adoption, dict):
            for key in ["adopted_run_dir", "adopted_reports_dir"]:
                raw_path = adoption.get(key)
                if isinstance(raw_path, str) and raw_path.strip():
                    roots.append(Path(raw_path).resolve())
        return roots


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mygo-remote-flux-ui", description="Separate remote FLUX frontend")
    parser.add_argument("--bind-host", default="127.0.0.1")
    parser.add_argument("--bind-port", type=int, default=8765)
    parser.add_argument("--host", default="connect.westd.seetacloud.com")
    parser.add_argument("--port", type=int, default=31050)
    parser.add_argument("--user", default="root")
    parser.add_argument("--password-env", default="REMOTE_FLUX_PASSWORD")
    parser.add_argument("--conda-env", default="FLUX_BW")
    parser.add_argument("--remote-repo-root", default="/root/TaylorSeer-FLUX")
    parser.add_argument("--remote-output-root", default="/root/TaylorSeer-FLUX/src/remote_runs")
    parser.add_argument("--local-output-root", default="lab/reports/remote_flux_outputs")
    parser.add_argument("--reference-folder", default="")
    parser.add_argument("--suite-baseline-remote-repo-root", default="/root/TaylorSeer-FLUX")
    parser.add_argument("--suite-modified-local-repo-root", default="D:/python/gpugpugpu/TaylorSeer/TaylorSeer-FLUX")
    parser.add_argument("--suite-remote-work-root", default="/root/autodl-tmp/mygov5_remote_flux")
    parser.add_argument("--suite-local-report-root", default="lab/reports/remote_flux_experiments")
    args = parser.parse_args(argv)

    config = FrontendConfig(
        bind_host=args.bind_host,
        bind_port=args.bind_port,
        default_host=args.host,
        default_port=args.port,
        default_user=args.user,
        default_password_env=args.password_env,
        default_conda_env=args.conda_env,
        default_remote_repo_root=Path(args.remote_repo_root),
        default_remote_output_root=Path(args.remote_output_root),
        default_local_output_root=Path(args.local_output_root).resolve(),
        default_reference_folder=args.reference_folder,
        default_suite_baseline_remote_repo_root=Path(args.suite_baseline_remote_repo_root),
        default_suite_modified_local_repo_root=Path(args.suite_modified_local_repo_root).resolve(),
        default_suite_remote_work_root=Path(args.suite_remote_work_root),
        default_suite_local_report_root=Path(args.suite_local_report_root).resolve(),
    )
    ensure_dir(config.default_local_output_root)
    ensure_dir(config.default_suite_local_report_root)
    state = FrontendState(config)
    server = ThreadingHTTPServer((config.bind_host, config.bind_port), _handler_factory(state))
    print(f"Remote FLUX UI: http://{config.bind_host}:{config.bind_port}")
    server.serve_forever()
    return 0


def _handler_factory(state: FrontendState):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/files":
                self._serve_file(parsed.query)
                return
            self._render_index()

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path not in {"/generate", "/run-suite"}:
                self.send_error(HTTPStatus.NOT_FOUND, "Unknown path")
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            form = {key: values[0] for key, values in parse_qs(body).items()}
            try:
                if parsed.path == "/generate":
                    state.single_form = {**state.single_form, **form}
                    payload = run_remote_flux(
                        host=form.get("host", state.config.default_host),
                        port=int(form.get("port", state.config.default_port)),
                        user=form.get("user", state.config.default_user),
                        password=form.get("password") or None,
                        password_env=form.get("password_env", state.config.default_password_env),
                        prompt=form.get("prompt", "").strip(),
                        steps=int(form.get("steps", "12")),
                        width=int(form.get("width", "512")),
                        height=int(form.get("height", "512")),
                        guidance=float(form.get("guidance", "3.5")),
                        seed=int(form.get("seed", "0")),
                        model_name=form.get("model_name", "flux-dev"),
                        conda_env=form.get("conda_env", state.config.default_conda_env),
                        remote_repo_root=Path(form.get("remote_repo_root", str(state.config.default_remote_repo_root))),
                        remote_output_root=Path(form.get("remote_output_root", str(state.config.default_remote_output_root))),
                        local_output_root=Path(form.get("local_output_root", str(state.config.default_local_output_root))),
                        remote_reference_folder=(
                            Path(form["reference_folder"]) if form.get("reference_folder", "").strip() else None
                        ),
                    )
                    state.single_form["password"] = ""
                    state.last_action = "generate"
                else:
                    state.suite_form = {**state.suite_form, **form}
                    payload = run_remote_flux_experiment(
                        host=form.get("host", state.config.default_host),
                        port=int(form.get("port", state.config.default_port)),
                        user=form.get("user", state.config.default_user),
                        password=form.get("password") or None,
                        password_env=form.get("password_env", state.config.default_password_env),
                        baseline_remote_repo_root=Path(
                            form.get(
                                "baseline_remote_repo_root",
                                str(state.config.default_suite_baseline_remote_repo_root),
                            )
                        ),
                        modified_local_repo_root=Path(
                            form.get(
                                "modified_local_repo_root",
                                str(state.config.default_suite_modified_local_repo_root),
                            )
                        ),
                        remote_work_root=Path(
                            form.get("remote_work_root", str(state.config.default_suite_remote_work_root))
                        ),
                        local_report_root=Path(
                            form.get("local_report_root", str(state.config.default_suite_local_report_root))
                        ),
                        prompt=form.get("prompt", "").strip(),
                        steps=int(form.get("steps", "1")),
                        width=int(form.get("width", "512")),
                        height=int(form.get("height", "512")),
                        guidance=float(form.get("guidance", "3.5")),
                        seed=int(form.get("seed", "0")),
                        model_name=form.get("model_name", "flux-dev"),
                        conda_env=form.get("conda_env", state.config.default_conda_env),
                        run_flops_eval="skip_flops_eval" not in form,
                        adopt_run_dir=Path(form["adopt_run_dir"]) if form.get("adopt_run_dir", "").strip() else None,
                    )
                    state.suite_form["password"] = ""
                    state.last_action = "suite"
                state.last_payload = payload
                state.last_error = None
            except Exception as exc:  # noqa: BLE001
                state.last_error = f"{type(exc).__name__}: {exc}"
            self._redirect("/")

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _redirect(self, location: str) -> None:
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", location)
            self.end_headers()

        def _serve_file(self, raw_query: str) -> None:
            query = parse_qs(raw_query)
            raw_path = query.get("path", [""])[0]
            candidate = Path(unquote(raw_path)).resolve() if raw_path else None
            if candidate is None or not any(_is_relative_to(candidate, root) for root in state.allowed_file_roots()):
                self.send_error(HTTPStatus.FORBIDDEN, "Invalid file path")
                return
            if not candidate.exists() or not candidate.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            mime_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(candidate.stat().st_size))
            self.end_headers()
            self.wfile.write(candidate.read_bytes())

        def _render_index(self) -> None:
            page = _render_page(state)
            encoded = page.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return Handler


def _render_page(state: FrontendState) -> str:
    payload = state.last_payload or {}
    error_html = ""
    if state.last_error:
        error_html = (
            "<div class='card error'>"
            "<strong>运行失败</strong>"
            f"<div>{html.escape(state.last_error)}</div>"
            "</div>"
        )

    result_html = "<div class='card muted'>还没有运行。左侧可以点“单图生成”或“实验闭环”。</div>"
    if payload:
        if state.last_action == "suite":
            result_html = _render_suite_result(payload)
        else:
            result_html = _render_single_result(payload)

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Remote FLUX Runner</title>
  <style>
    :root {{
      --bg: #f5f1e8;
      --ink: #1e1c18;
      --muted: #6a6254;
      --accent: #b64222;
      --accent-dark: #7d2b15;
      --line: #d9cbb6;
      --good: #1e6b49;
      --bad: #8c2e2e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", "Noto Sans SC", sans-serif;
      background:
        radial-gradient(circle at top left, rgba(182, 66, 34, 0.18), transparent 28%),
        radial-gradient(circle at bottom right, rgba(30, 107, 73, 0.14), transparent 25%),
        var(--bg);
      color: var(--ink);
    }}
    .wrap {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 28px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 34px;
      letter-spacing: 0.02em;
    }}
    .sub {{
      color: var(--muted);
      margin-bottom: 20px;
      line-height: 1.6;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 460px 1fr;
      gap: 18px;
      align-items: start;
    }}
    .stack {{
      display: grid;
      gap: 18px;
    }}
    .card {{
      background: rgba(255, 250, 240, 0.94);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
      box-shadow: 0 18px 50px rgba(73, 48, 24, 0.08);
    }}
    .card.muted {{
      color: var(--muted);
    }}
    .card.error {{
      border-color: rgba(140, 46, 46, 0.35);
      background: rgba(255, 238, 238, 0.95);
      color: var(--bad);
      margin-bottom: 14px;
    }}
    .section-title {{
      margin: 0 0 10px;
      font-size: 18px;
    }}
    .section-sub {{
      margin: 0 0 14px;
      font-size: 13px;
      color: var(--muted);
      line-height: 1.6;
    }}
    form {{
      display: grid;
      gap: 10px;
    }}
    label {{
      display: grid;
      gap: 6px;
      font-size: 13px;
      color: var(--muted);
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    input, textarea, select {{
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px 12px;
      font-size: 14px;
      background: #fffdf8;
      color: var(--ink);
    }}
    textarea {{
      min-height: 92px;
      resize: vertical;
      line-height: 1.5;
    }}
    .row {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }}
    .row3 {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
    }}
    .toggle {{
      display: flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 13px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .toggle input {{
      width: auto;
      margin: 0;
    }}
    button {{
      border: 0;
      border-radius: 999px;
      padding: 12px 18px;
      background: linear-gradient(135deg, var(--accent), var(--accent-dark));
      color: white;
      font-size: 15px;
      font-weight: 700;
      cursor: pointer;
    }}
    .helper {{
      font-size: 12px;
      color: var(--muted);
      line-height: 1.5;
    }}
    .result-head {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: baseline;
      margin-bottom: 14px;
    }}
    .meta {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }}
    .metric {{
      padding: 12px;
      border-radius: 14px;
      background: #fff;
      border: 1px solid var(--line);
    }}
    .metric strong {{
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .gallery {{
      display: grid;
      gap: 12px;
      margin-top: 14px;
    }}
    .gallery.two {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .panel-grid {{
      display: grid;
      gap: 14px;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      margin-top: 14px;
    }}
    img.preview {{
      width: 100%;
      border-radius: 18px;
      border: 1px solid var(--line);
      display: block;
      background: white;
    }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 12px;
      font-size: 12px;
      color: var(--muted);
    }}
    @media (max-width: 1100px) {{
      .grid {{ grid-template-columns: 1fr; }}
      .meta {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .panel-grid {{ grid-template-columns: 1fr; }}
      .gallery.two {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Remote FLUX Runner</h1>
    <div class="sub">这个页面独立于 MYGOV5 主前端。上半部分用于单张远程生成，下半部分用于完整实验闭环：同步本地 TaylorSeer-FLUX、跑 baseline、跑 modified、做评估并把报告拉回本地。</div>
    {error_html}
    <div class="grid">
      <div class="stack">
        <div class="card">
          <div class="section-title">单图生成</div>
          <div class="section-sub">适合快速 smoke。会回传图片，并在你提供参考图目录时计算 PSNR / SSIM / LPIPS。</div>
          {_render_single_form(state.single_form)}
        </div>
        <div class="card">
          <div class="section-title">实验闭环</div>
          <div class="section-sub">适合真正比较 baseline 与 modified。会自动同步本地仓库到远端、跑两次生成、执行评估，并写出 experiment_report。</div>
          {_render_suite_form(state.suite_form)}
        </div>
      </div>
      <div>
        {result_html}
      </div>
    </div>
  </div>
</body>
</html>"""


def _render_single_form(form: dict[str, str]) -> str:
    return f"""
    <form method="post" action="/generate">
      <label>Prompt<textarea name="prompt">{html.escape(form["prompt"])}</textarea></label>
      <div class="row3">
        <label>Steps<input name="steps" value="{html.escape(form["steps"])}"></label>
        <label>Width<input name="width" value="{html.escape(form["width"])}"></label>
        <label>Height<input name="height" value="{html.escape(form["height"])}"></label>
      </div>
      <div class="row3">
        <label>Guidance<input name="guidance" value="{html.escape(form["guidance"])}"></label>
        <label>Seed<input name="seed" value="{html.escape(form["seed"])}"></label>
        <label>Model
          <select name="model_name">
            {_render_model_options(form["model_name"])}
          </select>
        </label>
      </div>
      <div class="row">
        <label>Host<input name="host" value="{html.escape(form["host"])}"></label>
        <label>Port<input name="port" value="{html.escape(form["port"])}"></label>
      </div>
      <div class="row">
        <label>User<input name="user" value="{html.escape(form["user"])}"></label>
        <label>Conda Env<input name="conda_env" value="{html.escape(form["conda_env"])}"></label>
      </div>
      <div class="row">
        <label>Password<input type="password" name="password" value=""></label>
        <label>Password Env<input name="password_env" value="{html.escape(form["password_env"])}"></label>
      </div>
      <div class="helper">建议优先填 Password Env，在本地先设好环境变量；临时密码也可以直接输，但页面不会回显保存。</div>
      <label>Remote Repo Root<input name="remote_repo_root" value="{html.escape(form["remote_repo_root"])}"></label>
      <label>Remote Output Root<input name="remote_output_root" value="{html.escape(form["remote_output_root"])}"></label>
      <label>Local Output Root<input name="local_output_root" value="{html.escape(form["local_output_root"])}"></label>
      <label>Reference Folder<input name="reference_folder" value="{html.escape(form["reference_folder"])}" placeholder="/root/path/to/reference_images"></label>
      <button type="submit">Generate</button>
    </form>
    """


def _render_suite_form(form: dict[str, str]) -> str:
    checked = " checked" if form.get("skip_flops_eval") else ""
    return f"""
    <form method="post" action="/run-suite">
      <label>Prompt<textarea name="prompt">{html.escape(form["prompt"])}</textarea></label>
      <div class="row3">
        <label>Steps<input name="steps" value="{html.escape(form["steps"])}"></label>
        <label>Width<input name="width" value="{html.escape(form["width"])}"></label>
        <label>Height<input name="height" value="{html.escape(form["height"])}"></label>
      </div>
      <div class="row3">
        <label>Guidance<input name="guidance" value="{html.escape(form["guidance"])}"></label>
        <label>Seed<input name="seed" value="{html.escape(form["seed"])}"></label>
        <label>Model
          <select name="model_name">
            {_render_model_options(form["model_name"])}
          </select>
        </label>
      </div>
      <div class="row">
        <label>Host<input name="host" value="{html.escape(form["host"])}"></label>
        <label>Port<input name="port" value="{html.escape(form["port"])}"></label>
      </div>
      <div class="row">
        <label>User<input name="user" value="{html.escape(form["user"])}"></label>
        <label>Conda Env<input name="conda_env" value="{html.escape(form["conda_env"])}"></label>
      </div>
      <div class="row">
        <label>Password<input type="password" name="password" value=""></label>
        <label>Password Env<input name="password_env" value="{html.escape(form["password_env"])}"></label>
      </div>
      <label>Baseline Remote Repo Root<input name="baseline_remote_repo_root" value="{html.escape(form["baseline_remote_repo_root"])}"></label>
      <label>Modified Local Repo Root<input name="modified_local_repo_root" value="{html.escape(form["modified_local_repo_root"])}"></label>
      <label>Remote Work Root<input name="remote_work_root" value="{html.escape(form["remote_work_root"])}"></label>
      <label>Local Report Root<input name="local_report_root" value="{html.escape(form["local_report_root"])}"></label>
      <label>Adopt Run Dir<input name="adopt_run_dir" value="{html.escape(form["adopt_run_dir"])}" placeholder="D:/python/gpugpugpu/runs/20260320-153517"></label>
      <label class="toggle"><input type="checkbox" name="skip_flops_eval"{checked}> 跳过 FLOPs 探针，仅跑 baseline / modified / 质量评估</label>
      <button type="submit">Run Suite</button>
    </form>
    """


def _render_single_result(payload: dict[str, Any]) -> str:
    images = payload.get("images", [])
    execution = payload.get("execution", {}) if isinstance(payload.get("execution"), dict) else {}
    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else None
    metrics_html = "<div class='metric'><strong>Metrics</strong>没有提供参考图目录，本次跳过指标计算。</div>"
    if metrics is not None:
        metric_blocks = [
            _metric_card("PSNR", metrics.get("psnr")),
            _metric_card("SSIM", metrics.get("ssim")),
            _metric_card("LPIPS", metrics.get("lpips")),
            _metric_card("Eval Time", metrics.get("elapsed_sec")),
            _metric_card("Image Count", metrics.get("image_count")),
        ]
        error_text = str(metrics.get("error", "")).strip()
        if error_text:
            metric_blocks.append(_metric_card("Eval Error", error_text))
        metrics_html = "".join(metric_blocks)

    return f"""
    <div class="card">
      <div class="result-head">
        <div>
          <strong>单图结果</strong>
          <div style="color: var(--muted); margin-top: 4px;">run_id: {html.escape(str(payload.get("run_id", "")))}</div>
        </div>
        <div style="color: {'var(--good)' if execution.get('exit_status') == 0 else 'var(--bad)'};">
          exit={html.escape(str(execution.get("exit_status", "")))}
        </div>
      </div>
      <div class="meta">
        {_metric_card("Run Time", execution.get("elapsed_sec"))}
        {_metric_card("Steps", payload.get("steps"))}
        {_metric_card("Size", f'{payload.get("width")}x{payload.get("height")}')}
        {_metric_card("Seed", payload.get("seed"))}
      </div>
      <div class="meta">{metrics_html}</div>
      {_render_image_gallery(images)}
      <div style="margin-top: 14px;"><strong>Prompt</strong><pre>{html.escape(str(payload.get("prompt", "")))}</pre></div>
      <div style="margin-top: 14px;"><strong>Local Run Dir</strong><pre>{html.escape(str(payload.get("local_run_dir", "")))}</pre></div>
      <div style="margin-top: 14px;"><strong>Remote Run Dir</strong><pre>{html.escape(str(payload.get("remote_run_dir", "")))}</pre></div>
      <div style="margin-top: 14px;"><strong>Execution Log</strong><pre>{html.escape(str(execution.get("stderr", ""))[:8000] or str(execution.get("stdout", ""))[:8000])}</pre></div>
    </div>
    """


def _render_suite_result(payload: dict[str, Any]) -> str:
    baseline = payload.get("baseline", {}) if isinstance(payload.get("baseline"), dict) else {}
    modified = payload.get("modified", {}) if isinstance(payload.get("modified"), dict) else {}
    eval_payload = payload.get("eval", {}) if isinstance(payload.get("eval"), dict) else {}
    experiment_report = payload.get("experiment_report", {}) if isinstance(payload.get("experiment_report"), dict) else {}
    adoption = payload.get("adoption", {}) if isinstance(payload.get("adoption"), dict) else {}
    baseline_exec = baseline.get("execution", {}) if isinstance(baseline.get("execution"), dict) else {}
    modified_exec = modified.get("execution", {}) if isinstance(modified.get("execution"), dict) else {}

    return f"""
    <div class="card">
      <div class="result-head">
        <div>
          <strong>实验闭环结果</strong>
          <div style="color: var(--muted); margin-top: 4px;">run_id: {html.escape(str(payload.get("run_id", "")))}</div>
        </div>
        <div style="color: var(--good);">
          suite complete
        </div>
      </div>
      <div class="meta">
        {_metric_card("Baseline Time", baseline_exec.get("elapsed_sec"))}
        {_metric_card("Modified Time", modified_exec.get("elapsed_sec"))}
        {_metric_card("Speedup", experiment_report.get("parsed_metrics", {}).get("speedup_vs_baseline"))}
        {_metric_card("Image Count", eval_payload.get("image_count"))}
      </div>
      <div class="meta">
        {_metric_card("PSNR", eval_payload.get("psnr"))}
        {_metric_card("SSIM", eval_payload.get("ssim"))}
        {_metric_card("LPIPS", eval_payload.get("lpips"))}
        {_metric_card("Eval Time", eval_payload.get("elapsed_sec"))}
      </div>
      <div class="panel-grid">
        <div>
          <strong>Baseline Images</strong>
          {_render_image_gallery(baseline.get("images", []), two_column=False)}
        </div>
        <div>
          <strong>Modified Images</strong>
          {_render_image_gallery(modified.get("images", []), two_column=False)}
        </div>
      </div>
      <div style="margin-top: 14px;"><strong>Experiment Report</strong><pre>{html.escape(_pretty_json(experiment_report))}</pre></div>
      <div style="margin-top: 14px;"><strong>Baseline Log</strong><pre>{html.escape(str(baseline_exec.get("stderr", ""))[:6000] or str(baseline_exec.get("stdout", ""))[:6000])}</pre></div>
      <div style="margin-top: 14px;"><strong>Modified Log</strong><pre>{html.escape(str(modified_exec.get("stderr", ""))[:6000] or str(modified_exec.get("stdout", ""))[:6000])}</pre></div>
      <div style="margin-top: 14px;"><strong>Local Run Dir</strong><pre>{html.escape(str(payload.get("local_run_dir", "")))}</pre></div>
      <div style="margin-top: 14px;"><strong>Remote Run Dir</strong><pre>{html.escape(str(payload.get("remote_run_dir", "")))}</pre></div>
      <div style="margin-top: 14px;"><strong>Adopted Run Dir</strong><pre>{html.escape(str(adoption.get("adopted_run_dir", "")))}</pre></div>
      <div style="margin-top: 14px;"><strong>Adopted Reports Dir</strong><pre>{html.escape(str(adoption.get("adopted_reports_dir", "")))}</pre></div>
    </div>
    """


def _render_image_gallery(images: Any, *, two_column: bool = False) -> str:
    if not isinstance(images, list) or not images:
        return "<div class='card muted'>本次没有拉回图片。</div>"
    css_class = "gallery two" if two_column else "gallery"
    blocks = []
    for image in images:
        image_path = Path(str(image)).resolve()
        blocks.append(
            "<div>"
            f"<img class='preview' src='/files?path={html.escape(str(image_path))}' alt='generated image'>"
            f"<pre>{html.escape(str(image_path))}</pre>"
            "</div>"
        )
    return f"<div class='{css_class}'>{''.join(blocks)}</div>"


def _render_model_options(selected: str) -> str:
    options = []
    for value in ["flux-dev", "flux-schnell"]:
        is_selected = " selected" if value == selected else ""
        options.append(f"<option value='{html.escape(value)}'{is_selected}>{html.escape(value)}</option>")
    return "".join(options)


def _metric_card(label: str, value: Any) -> str:
    rendered = "n/a"
    if isinstance(value, float):
        rendered = f"{value:.4f}"
    elif value is not None:
        rendered = str(value)
    return f"<div class='metric'><strong>{html.escape(label)}</strong>{html.escape(rendered)}</div>"


def _pretty_json(payload: dict[str, Any]) -> str:
    if not payload:
        return "{}"
    return __import__("json").dumps(payload, indent=2, ensure_ascii=False)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
