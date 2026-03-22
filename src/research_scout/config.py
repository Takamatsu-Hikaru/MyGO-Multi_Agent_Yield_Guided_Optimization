from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gemini-2.5-pro"
    timeout_sec: int = 120
    max_retries: int = 2
    retry_backoff_sec: float = 2.0
    backup_api_key: str = ""
    backup_base_url: str = ""
    backup_model: str = ""
    mock: bool = False


@dataclass
class RetrievalConfig:
    semantic_scholar_limit: int = 6
    openalex_limit: int = 4
    arxiv_limit: int = 4


@dataclass
class AutoDLConfig:
    enabled: bool = False
    endpoint: str = ""
    api_key_env: str = "AUTODL_API_KEY"
    username_env: str = "AUTODL_USERNAME"
    password_env: str = "AUTODL_PASSWORD"
    default_image: str = ""
    default_instance_type: str = ""
    workspace_mount: str = "/root/autodl-tmp/mygo"
    submit_mode: str = "manual"


@dataclass
class SSHRemoteConfig:
    enabled: bool = False
    host: str = ""
    port: int = 22
    user: str = "root"
    remote_workdir: str = "/root/autodl-tmp/mygo"
    password_env: str = "AUTODL_PASSWORD"
    session_prefix: str = "mygo"


@dataclass
class FluxConfig:
    enabled: bool = True
    local_repo_path: str = str(Path("D:/python/gpugpugpu/TaylorSeer/TaylorSeer-FLUX"))
    hf_token_env: str = "HF_TOKEN"
    remote_weights_root: str = "/root/autodl-tmp/pretrained_models"
    default_model_name: str = "flux-dev"
    default_width: int = 1024
    default_height: int = 1024
    default_steps: int = 50
    remote_host: str = ""
    remote_port: int = 22
    remote_user: str = "root"
    remote_password_env: str = "REMOTE_FLUX_PASSWORD"
    remote_conda_env: str = "FLUX_BW"
    remote_baseline_repo_root: str = "/root/TaylorSeer-FLUX"
    remote_work_root: str = "/root/autodl-tmp/mygov5_remote_flux"
    skip_flops_eval: bool = True


@dataclass
class RuntimeConfig:
    output_root: Path = Path("runs")
    lab_root: Path = Path("lab")
    max_hypotheses: int = 3
    max_papers: int = 10


@dataclass
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    autodl: AutoDLConfig = field(default_factory=AutoDLConfig)
    ssh_remote: SSHRemoteConfig = field(default_factory=SSHRemoteConfig)
    flux: FluxConfig = field(default_factory=FluxConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @classmethod
    def from_env(cls, *, mock: bool = False, output_root: str | None = None) -> "AppConfig":
        _load_dotenv(Path(".env"))
        api_key = os.environ.get("RESEARCH_SCOUT_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        return cls(
            llm=LLMConfig(
                api_key=api_key,
                base_url=os.environ.get("RESEARCH_SCOUT_BASE_URL", "https://api.openai.com/v1"),
                model=os.environ.get("RESEARCH_SCOUT_MODEL", "gemini-2.5-pro"),
                timeout_sec=int(os.environ.get("RESEARCH_SCOUT_TIMEOUT_SEC", "120")),
                max_retries=int(os.environ.get("RESEARCH_SCOUT_MAX_RETRIES", "2")),
                retry_backoff_sec=float(os.environ.get("RESEARCH_SCOUT_RETRY_BACKOFF_SEC", "2.0")),
                backup_api_key=os.environ.get("RESEARCH_SCOUT_BACKUP_API_KEY", ""),
                backup_base_url=os.environ.get("RESEARCH_SCOUT_BACKUP_BASE_URL", ""),
                backup_model=os.environ.get("RESEARCH_SCOUT_BACKUP_MODEL", ""),
                mock=mock,
            ),
            autodl=AutoDLConfig(
                enabled=os.environ.get("RESEARCH_SCOUT_AUTODL_ENABLED", "false").lower() in {"1", "true", "yes", "on"},
                endpoint=os.environ.get("RESEARCH_SCOUT_AUTODL_ENDPOINT", ""),
                api_key_env=os.environ.get("RESEARCH_SCOUT_AUTODL_API_KEY_ENV", "AUTODL_API_KEY"),
                username_env=os.environ.get("RESEARCH_SCOUT_AUTODL_USERNAME_ENV", "AUTODL_USERNAME"),
                password_env=os.environ.get("RESEARCH_SCOUT_AUTODL_PASSWORD_ENV", "AUTODL_PASSWORD"),
                default_image=os.environ.get("RESEARCH_SCOUT_AUTODL_IMAGE", ""),
                default_instance_type=os.environ.get("RESEARCH_SCOUT_AUTODL_INSTANCE", ""),
                workspace_mount=os.environ.get("RESEARCH_SCOUT_AUTODL_MOUNT", "/root/autodl-tmp/mygo"),
                submit_mode=os.environ.get("RESEARCH_SCOUT_AUTODL_SUBMIT_MODE", "manual"),
            ),
            ssh_remote=SSHRemoteConfig(
                enabled=os.environ.get("RESEARCH_SCOUT_SSH_ENABLED", "false").lower() in {"1", "true", "yes", "on"},
                host=os.environ.get("RESEARCH_SCOUT_SSH_HOST", ""),
                port=int(os.environ.get("RESEARCH_SCOUT_SSH_PORT", "22")),
                user=os.environ.get("RESEARCH_SCOUT_SSH_USER", "root"),
                remote_workdir=os.environ.get("RESEARCH_SCOUT_SSH_REMOTE_WORKDIR", "/root/autodl-tmp/mygo"),
                password_env=os.environ.get("RESEARCH_SCOUT_SSH_PASSWORD_ENV", "AUTODL_PASSWORD"),
                session_prefix=os.environ.get("RESEARCH_SCOUT_SSH_SESSION_PREFIX", "mygo"),
            ),
            flux=FluxConfig(
                enabled=os.environ.get("RESEARCH_SCOUT_FLUX_ENABLED", "true").lower() in {"1", "true", "yes", "on"},
                local_repo_path=os.environ.get("RESEARCH_SCOUT_FLUX_REPO_PATH", str(Path("D:/python/gpugpugpu/TaylorSeer/TaylorSeer-FLUX"))),
                hf_token_env=os.environ.get("RESEARCH_SCOUT_FLUX_HF_TOKEN_ENV", "HF_TOKEN"),
                remote_weights_root=os.environ.get("RESEARCH_SCOUT_FLUX_REMOTE_WEIGHTS_ROOT", "/root/autodl-tmp/pretrained_models"),
                default_model_name=os.environ.get("RESEARCH_SCOUT_FLUX_MODEL_NAME", "flux-dev"),
                default_width=int(os.environ.get("RESEARCH_SCOUT_FLUX_WIDTH", "1024")),
                default_height=int(os.environ.get("RESEARCH_SCOUT_FLUX_HEIGHT", "1024")),
                default_steps=int(os.environ.get("RESEARCH_SCOUT_FLUX_STEPS", "50")),
                remote_host=os.environ.get("RESEARCH_SCOUT_FLUX_REMOTE_HOST", os.environ.get("RESEARCH_SCOUT_SSH_HOST", "")),
                remote_port=int(os.environ.get("RESEARCH_SCOUT_FLUX_REMOTE_PORT", os.environ.get("RESEARCH_SCOUT_SSH_PORT", "22"))),
                remote_user=os.environ.get("RESEARCH_SCOUT_FLUX_REMOTE_USER", os.environ.get("RESEARCH_SCOUT_SSH_USER", "root")),
                remote_password_env=os.environ.get("RESEARCH_SCOUT_FLUX_REMOTE_PASSWORD_ENV", os.environ.get("RESEARCH_SCOUT_SSH_PASSWORD_ENV", "REMOTE_FLUX_PASSWORD")),
                remote_conda_env=os.environ.get("RESEARCH_SCOUT_FLUX_REMOTE_CONDA_ENV", "FLUX_BW"),
                remote_baseline_repo_root=os.environ.get("RESEARCH_SCOUT_FLUX_REMOTE_BASELINE_REPO_ROOT", "/root/TaylorSeer-FLUX"),
                remote_work_root=os.environ.get("RESEARCH_SCOUT_FLUX_REMOTE_WORK_ROOT", "/root/autodl-tmp/mygov5_remote_flux"),
                skip_flops_eval=os.environ.get("RESEARCH_SCOUT_FLUX_SKIP_FLOPS_EVAL", "true").lower() in {"1", "true", "yes", "on"},
            ),
            runtime=RuntimeConfig(
                output_root=Path(output_root or "runs"),
                lab_root=Path(os.environ.get("RESEARCH_SCOUT_LAB_ROOT", "lab")),
            ),
        )
