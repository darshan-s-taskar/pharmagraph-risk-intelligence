"""Small LLM client with template, OpenAI-compatible, and Ollama modes."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import requests


ALLOWED_MODES = {"template", "openai_compatible", "ollama"}


@dataclass(frozen=True)
class LLMResponse:
    """Structured text-generation result with fallback metadata."""

    text: str
    requested_mode: str
    used_mode: str
    fallback_used: bool
    attempts: int
    error_message: str | None
    latency_seconds: float


class LLMProviderError(RuntimeError):
    """Provider error that is safe to surface in sanitized form."""


class GroundedLLMClient:
    """Generate grounded text with provider fallback to template text."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config.get("genai", config)
        self.mode = str(self.config.get("mode", "template"))
        self.timeout_seconds = float(self.config.get("timeout_seconds", 20))
        self.max_retries = int(self.config.get("max_retries", 1))
        self.temperature = float(self.config.get("temperature", 0.0))
        self.max_tokens = int(self.config.get("max_tokens", 1400))
        self._validate_common_config()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        template_fallback: str,
    ) -> LLMResponse:
        """Generate text, returning template fallback whenever providers fail."""
        started = time.perf_counter()
        if self.mode == "template":
            return LLMResponse(
                text=template_fallback,
                requested_mode="template",
                used_mode="template",
                fallback_used=False,
                attempts=0,
                error_message=None,
                latency_seconds=time.perf_counter() - started,
            )

        provider = self._generate_openai_compatible if self.mode == "openai_compatible" else self._generate_ollama
        attempts = 0
        last_error: str | None = None
        for _ in range(self.max_retries + 1):
            try:
                attempts += 1
                text = provider(system_prompt, user_prompt)
                return LLMResponse(
                    text=text,
                    requested_mode=self.mode,
                    used_mode=self.mode,
                    fallback_used=False,
                    attempts=attempts,
                    error_message=None,
                    latency_seconds=time.perf_counter() - started,
                )
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                last_error = self._sanitize_error(str(exc))

        return LLMResponse(
            text=template_fallback,
            requested_mode=self.mode,
            used_mode="template",
            fallback_used=True,
            attempts=attempts,
            error_message=last_error,
            latency_seconds=time.perf_counter() - started,
        )

    def _validate_common_config(self) -> None:
        if self.mode not in ALLOWED_MODES:
            raise ValueError(
                f"genai.mode must be one of {sorted(ALLOWED_MODES)}; got {self.mode!r}."
            )
        if self.timeout_seconds <= 0:
            raise ValueError("genai.timeout_seconds must be greater than 0.")
        if self.max_retries < 0:
            raise ValueError("genai.max_retries must be at least 0.")
        if self.temperature < 0:
            raise ValueError("genai.temperature must be non-negative.")
        if self.max_tokens <= 0:
            raise ValueError("genai.max_tokens must be greater than 0.")

    def _generate_openai_compatible(self, system_prompt: str, user_prompt: str) -> str:
        settings = self.config.get("openai_compatible", {})
        endpoint = str(settings.get("endpoint", "")).strip()
        model = str(settings.get("model", "")).strip()
        api_key_env = str(settings.get("api_key_env", "PHARMAGRAPH_LLM_API_KEY")).strip()
        api_key = os.environ.get(api_key_env, "")
        if not endpoint:
            raise LLMProviderError("OpenAI-compatible endpoint is not configured.")
        if not model:
            raise LLMProviderError("OpenAI-compatible model is not configured.")
        if not api_key:
            raise LLMProviderError(f"API key environment variable {api_key_env} is not set.")

        payload = {
            "model": model,
            "messages": _messages(system_prompt, user_prompt),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        response = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout_seconds,
        )
        self._raise_for_bad_status(response)
        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError("OpenAI-compatible response was malformed.") from exc
        return _require_text(text, "OpenAI-compatible response text was blank.")

    def _generate_ollama(self, system_prompt: str, user_prompt: str) -> str:
        settings = self.config.get("ollama", {})
        endpoint = str(settings.get("endpoint", "")).strip()
        model = str(settings.get("model", "")).strip()
        if not endpoint:
            raise LLMProviderError("Ollama endpoint is not configured.")
        if not model:
            raise LLMProviderError("Ollama model is not configured.")

        payload = {
            "model": model,
            "messages": _messages(system_prompt, user_prompt),
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        response = requests.post(endpoint, json=payload, timeout=self.timeout_seconds)
        self._raise_for_bad_status(response)
        try:
            data = response.json()
            text = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMProviderError("Ollama response was malformed.") from exc
        return _require_text(text, "Ollama response text was blank.")

    def _raise_for_bad_status(self, response: requests.Response) -> None:
        status_code = int(getattr(response, "status_code", 0))
        if 200 <= status_code < 300:
            return
        reason = str(getattr(response, "text", ""))[:160].strip()
        suffix = f": {reason}" if reason else ""
        raise LLMProviderError(f"LLM provider returned HTTP {status_code}{suffix}")

    def _sanitize_error(self, message: str) -> str:
        sanitized = message
        openai_settings = self.config.get("openai_compatible", {})
        api_key_env = str(openai_settings.get("api_key_env", "PHARMAGRAPH_LLM_API_KEY")).strip()
        api_key = os.environ.get(api_key_env, "")
        if api_key:
            sanitized = sanitized.replace(api_key, "[REDACTED]")
        return " ".join(sanitized.split())[:300]


def _messages(system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _require_text(value: Any, error_message: str) -> str:
    if not isinstance(value, str):
        raise LLMProviderError(error_message)
    text = value.strip()
    if not text:
        raise LLMProviderError(error_message)
    return text
