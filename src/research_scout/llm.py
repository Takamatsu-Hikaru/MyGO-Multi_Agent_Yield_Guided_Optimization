from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from research_scout.config import LLMConfig


@dataclass
class LLMResponse:
    content: str
    model: str


@dataclass
class _EndpointConfig:
    name: str
    api_key: str
    base_url: str
    model: str

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)


class LLMClient:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    @property
    def mock(self) -> bool:
        return self.config.mock

    def chat_json(self, *, system: str, prompt: str) -> dict:
        content = self.chat(system=system, prompt=prompt).content
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"raw_text": content}

    def chat(self, *, system: str, prompt: str) -> LLMResponse:
        if self.mock:
            return self._mock_response()

        if not self.config.api_key:
            raise RuntimeError("未检测到 RESEARCH_SCOUT_API_KEY，真实模式下不会自动回退到 mock。")

        providers = [
            _EndpointConfig(
                name="primary",
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                model=self.config.model or "gemini-2.5-pro",
            ),
            _EndpointConfig(
                name="backup",
                api_key=self.config.backup_api_key.strip(),
                base_url=self.config.backup_base_url.strip(),
                model=self.config.backup_model.strip(),
            ),
        ]
        failures: list[str] = []
        for provider in providers:
            if not provider.is_configured:
                continue
            try:
                return self._request_with_retries(provider=provider, system=system, prompt=prompt)
            except RuntimeError as exc:
                failures.append(str(exc))
                if provider.name == "primary" and providers[1].is_configured:
                    self._log(
                        f"Primary provider failed. Switching to backup provider "
                        f"{providers[1].model}@{providers[1].base_url}."
                    )
        raise RuntimeError("LLM 请求失败: " + " | ".join(failures))

    def _request_with_retries(self, *, provider: _EndpointConfig, system: str, prompt: str) -> LLMResponse:
        attempts = max(1, self.config.max_retries + 1)
        failures: list[str] = []
        for attempt in range(1, attempts + 1):
            try:
                return self._request_once(provider=provider, system=system, prompt=prompt)
            except RuntimeError as exc:
                failures.append(str(exc))
                if attempt >= attempts:
                    break
                self._log(
                    f"{provider.name} attempt {attempt}/{attempts} failed: {exc}. "
                    f"Retrying in {self.config.retry_backoff_sec:.1f}s."
                )
                time.sleep(max(0.0, self.config.retry_backoff_sec))
        raise RuntimeError(f"{provider.name} provider exhausted: {' | '.join(failures)}")

    def _request_once(self, *, provider: _EndpointConfig, system: str, prompt: str) -> LLMResponse:
        model = provider.model or "gemini-2.5-pro"
        url = provider.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {provider.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_sec) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{provider.name} {exc.code} {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", str(exc))
            raise RuntimeError(f"{provider.name} {reason}") from exc
        return LLMResponse(
            content=data["choices"][0]["message"]["content"],
            model=data.get("model", model),
        )

    def _mock_response(self) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "thought_candidates": [
                        "先把结论严格绑定到检索证据。",
                        "优先怀疑结构性 benchmark 问题，而不是个别案例。",
                        "把假设压缩成最小可验证实验。",
                    ],
                    "selected_thought": "先绑定证据，再输出最小可验证假设。",
                    "reflection": "避免过度外推，明确新颖性风险和实验边界。",
                },
                ensure_ascii=False,
            ),
            model="mock",
        )

    def _log(self, message: str) -> None:
        sys.stderr.write(f"[llm] {message}\n")
        sys.stderr.flush()
