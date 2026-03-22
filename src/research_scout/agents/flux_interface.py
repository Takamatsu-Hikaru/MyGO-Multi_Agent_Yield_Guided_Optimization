from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from research_scout.config import FluxConfig
from research_scout.llm import LLMClient
from research_scout.models import CandidateHypothesis, Critique, FluxExperimentRequest
from research_scout.trace import TraceRecorder


FLUX_INTERFACE_SYSTEM = """
你是 FluxInterfaceAgent。

你的任务不是判断论文好坏，而是把当前研究假设转换成一个可执行的 TaylorSeer-FLUX 实验请求。

要求：
1. 只输出 JSON。
2. 必须使用中文。
3. 必须面向单卡 H800 AutoDL 环境。
4. 优先生成最小可执行的推理与评测实验，而不是训练实验。
5. prompt_items 不要超过 3 条，每条都应适合 text-to-image 生成测试。
6. 必须选择一个明确的 model_name（flux-dev 或 flux-schnell）。
7. 必须给出 evaluation_mode，并明确当前是否已有现成质量打分器。

输出格式：
{
  "summary": "string",
  "confidence": 0.0,
  "model_name": "flux-dev",
  "width": 1024,
  "height": 1024,
  "num_steps": 50,
  "guidance": 3.5,
  "batch_size": 1,
  "num_images_per_prompt": 1,
  "seed": 0,
  "prompt_items": ["string", "string"],
  "evaluation_mode": "string",
  "quality_scoring_status": "string",
  "efficiency_metric": "string",
  "thought_candidates": ["string", "string", "string"],
  "selected_thought": "string",
  "reflection": "string",
  "notes": ["string"]
}
""".strip()


@dataclass
class FluxInterfaceContext:
    question: str
    hypothesis: CandidateHypothesis
    critique: Critique


class FluxInterfaceAgent:
    def __init__(self, llm: LLMClient, trace: TraceRecorder, flux: FluxConfig) -> None:
        self.llm = llm
        self.trace = trace
        self.flux = flux

    def run(self, context: FluxInterfaceContext) -> FluxExperimentRequest:
        self.trace.heading("flux interface agent")
        if self.llm.mock:
            request = self._heuristic_request(context)
            self._record(request)
            return request
        prompt = self._build_prompt(context)
        try:
            data = self.llm.chat_json(system=FLUX_INTERFACE_SYSTEM, prompt=prompt)
            request = FluxExperimentRequest(
                enabled=True,
                summary=_as_str(data.get("summary")),
                confidence=_as_float(data.get("confidence"), default=0.72),
                source_repo_path=self.flux.local_repo_path,
                target_repo_dirname="TaylorSeer-FLUX",
                model_name=_pick_model_name(data.get("model_name"), self.flux.default_model_name),
                width=_as_int(data.get("width"), self.flux.default_width),
                height=_as_int(data.get("height"), self.flux.default_height),
                num_steps=_as_int(data.get("num_steps"), self.flux.default_steps),
                guidance=_as_float(data.get("guidance"), default=3.5),
                batch_size=max(1, _as_int(data.get("batch_size"), 1)),
                num_images_per_prompt=max(1, _as_int(data.get("num_images_per_prompt"), 1)),
                seed=_as_int(data.get("seed"), 0),
                prompt_items=_as_list(data.get("prompt_items"), fallback=_default_prompts(context))[:3],
                evaluation_mode=_as_str(data.get("evaluation_mode")) or "fidelity_plus_flops",
                quality_scoring_status=_as_str(data.get("quality_scoring_status")) or "quality scoring script is not built-in; first stage uses generation outputs, FLOPs, and Geneval-format artifacts",
                efficiency_metric=_as_str(data.get("efficiency_metric")) or "latency and FLOPs",
                hf_token_env=self.flux.hf_token_env,
                remote_weights_root=self.flux.remote_weights_root,
                baseline_entry="python -m flux",
                modified_entry="python src/sample.py",
                eval_entry="python src/sample.py --test_FLOPs plus Geneval-format generation",
                thought_candidates=_fix_thoughts(_as_list(data.get("thought_candidates"), fallback=[])),
                selected_thought=_as_str(data.get("selected_thought")),
                reflection=_as_str(data.get("reflection")),
                notes=_as_list(data.get("notes"), fallback=[]),
            )
        except Exception:
            request = self._heuristic_request(context)
        self._record(request)
        return request

    def _build_prompt(self, context: FluxInterfaceContext) -> str:
        return (
            f"研究问题: {context.question}\n"
            f"候选假设: {json.dumps(context.hypothesis.__dict__, ensure_ascii=False, indent=2)}\n"
            f"批判审查: {json.dumps(context.critique.__dict__, ensure_ascii=False, indent=2)}\n"
            f"本地 TaylorSeer-FLUX 路径: {self.flux.local_repo_path}\n"
            f"默认 FLUX 模型: {self.flux.default_model_name}\n"
            "请把当前研究假设转换成一个最小可执行的 FLUX 推理与评测实验请求。"
        )

    def _heuristic_request(self, context: FluxInterfaceContext) -> FluxExperimentRequest:
        model_name = "flux-dev" if "quality" in context.question.lower() or "fair" in context.question.lower() else self.flux.default_model_name
        return FluxExperimentRequest(
            enabled=True,
            summary="将当前研究假设转成 TaylorSeer-FLUX 的最小推理实验：先跑原生 FLUX baseline，再跑 TaylorSeer 加速版，并记录输出图像、耗时和 FLOPs。",
            confidence=0.78,
            source_repo_path=self.flux.local_repo_path,
            target_repo_dirname="TaylorSeer-FLUX",
            model_name=model_name,
            width=self.flux.default_width,
            height=self.flux.default_height,
            num_steps=self.flux.default_steps,
            guidance=3.5,
            batch_size=1,
            num_images_per_prompt=1,
            seed=0,
            prompt_items=_default_prompts(context),
            evaluation_mode="baseline_vs_taylorseer_generation_plus_flops",
            quality_scoring_status="quality scoring script is not built-in; first stage uses generated outputs, FLOPs, and Geneval-format artifacts",
            efficiency_metric="latency and FLOPs",
            hf_token_env=self.flux.hf_token_env,
            remote_weights_root=self.flux.remote_weights_root,
            baseline_entry="python -m flux",
            modified_entry="python src/sample.py",
            eval_entry="python src/sample.py --test_FLOPs plus Geneval-format generation",
            thought_candidates=[
                "先只验证代码能否在 AutoDL 上生成一张图。",
                "先比较原生 FLUX 与 TaylorSeer 的推理耗时与 FLOPs。",
                "先生成小规模 prompt 集并保留后续质量打分接口。",
            ],
            selected_thought="先做 baseline 与 TaylorSeer 的最小生成对比，并记录 FLOPs 与输出图像，为后续质量打分留接口。",
            reflection="TaylorSeer-FLUX 主要是推理加速代码，不应被误当成训练仓库；第一阶段先闭环推理、输出与效率评测。",
            notes=[
                "需要 Hugging Face 权重与访问令牌。",
                "首轮实验不依赖训练。",
                "首轮质量评估以人工检查、输出保留和 Geneval 格式数据为主。",
            ],
        )

    def _record(self, request: FluxExperimentRequest) -> None:
        self.trace.bullet_list("思路候选", request.thought_candidates)
        self.trace.text("最终采用的思路", request.selected_thought or request.summary)
        self.trace.text("反思", request.reflection or "未提供反思。")
        self.trace.json_block("Flux experiment request", request)


def _default_prompts(context: FluxInterfaceContext) -> list[str]:
    return [
        "A cinematic portrait of a traveler under neon rain, highly detailed, realistic lighting.",
        "A glass greenhouse in a snowy mountain valley at sunrise, ultra detailed, atmospheric perspective.",
        "A futuristic research lab with warm volumetric light and reflective metallic surfaces, high fidelity.",
    ]


def _as_str(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _as_int(value: object, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


_CONF_MAP = {"高": 0.85, "中": 0.55, "低": 0.25}


def _as_float(value: object, default: float) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = _as_str(value)
    if text in _CONF_MAP:
        return _CONF_MAP[text]
    try:
        return float(text)
    except Exception:
        return default


def _as_list(value: object, fallback: list[str]) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return fallback


def _fix_thoughts(items: list[str]) -> list[str]:
    cleaned = [item for item in items if item]
    defaults = [
        "先确认 FLUX baseline 能生成图片。",
        "再确认 TaylorSeer 版本能生成图片并统计 FLOPs。",
        "最后再保留质量打分接口，不先假装已有评分器。",
    ]
    while len(cleaned) < 3:
        cleaned.append(defaults[len(cleaned)])
    return cleaned[:3]


def _pick_model_name(value: object, default: str) -> str:
    text = _as_str(value)
    if text in {"flux-dev", "flux-schnell"}:
        return text
    return default
