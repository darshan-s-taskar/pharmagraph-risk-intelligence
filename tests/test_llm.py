"""Tests for the Day 13 LLM client abstraction."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from src.genai.llm import GroundedLLMClient


class DummyResponse:
    """Tiny requests.Response stand-in for provider tests."""

    def __init__(self, status_code: int = 200, data: Any | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._data = data
        self.text = text

    def json(self) -> Any:
        if isinstance(self._data, Exception):
            raise self._data
        return self._data


def _config(mode: str = "template", **updates: Any) -> dict[str, Any]:
    genai = {
        "mode": mode,
        "timeout_seconds": 20,
        "max_retries": 1,
        "temperature": 0.0,
        "max_tokens": 1400,
        "openai_compatible": {
            "endpoint": "https://llm.local/v1/chat/completions",
            "model": "test-model",
            "api_key_env": "TEST_PHARMAGRAPH_LLM_KEY",
        },
        "ollama": {
            "endpoint": "http://localhost:11434/api/chat",
            "model": "llama3-test",
        },
    }
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(genai.get(key), dict):
            genai[key].update(value)
        else:
            genai[key] = value
    return {"genai": genai}


def test_template_mode_returns_fallback_unchanged() -> None:
    client = GroundedLLMClient(_config("template"))
    response = client.generate("system", "user", "  fallback text  ")
    assert response.text == "  fallback text  "
    assert response.requested_mode == "template"
    assert response.used_mode == "template"
    assert response.fallback_used is False
    assert response.attempts == 0


def test_template_mode_performs_no_http_request(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_post(*args: Any, **kwargs: Any) -> DummyResponse:
        raise AssertionError("template mode should not perform HTTP")

    monkeypatch.setattr("src.genai.llm.requests.post", fail_post)
    response = GroundedLLMClient(_config("template")).generate("system", "user", "fallback")
    assert response.text == "fallback"


def test_openai_compatible_success_parses_chat_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_PHARMAGRAPH_LLM_KEY", "secret")
    calls: list[dict[str, Any]] = []

    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        calls.append(kwargs)
        return DummyResponse(200, {"choices": [{"message": {"content": " provider text "}}]})

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("openai_compatible")).generate("system", "user", "fallback")
    assert response.text == "provider text"
    assert response.used_mode == "openai_compatible"
    assert response.fallback_used is False
    assert response.attempts == 1
    assert calls[0]["headers"]["Authorization"] == "Bearer secret"
    assert calls[0]["json"]["messages"][0]["role"] == "system"


def test_ollama_success_parses_message_content(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        nonlocal calls
        calls += 1
        return DummyResponse(200, {"message": {"content": " local text "}})

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("ollama")).generate("system", "user", "fallback")
    assert response.text == "local text"
    assert response.used_mode == "ollama"
    assert response.fallback_used is False
    assert calls == 1


def test_missing_openai_endpoint_falls_back_without_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PHARMAGRAPH_LLM_KEY", "secret")

    def fail_post(*args: Any, **kwargs: Any) -> DummyResponse:
        raise AssertionError("configuration failure should not perform HTTP")

    monkeypatch.setattr("src.genai.llm.requests.post", fail_post)
    response = GroundedLLMClient(
        _config("openai_compatible", openai_compatible={"endpoint": ""})
    ).generate("system", "user", "fallback")
    assert response.text == "fallback"
    assert response.used_mode == "template"
    assert response.fallback_used is True


def test_missing_openai_model_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PHARMAGRAPH_LLM_KEY", "secret")
    response = GroundedLLMClient(
        _config("openai_compatible", openai_compatible={"model": ""})
    ).generate("system", "user", "fallback")
    assert response.text == "fallback"
    assert response.fallback_used is True


def test_missing_openai_api_key_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_PHARMAGRAPH_LLM_KEY", raising=False)
    response = GroundedLLMClient(_config("openai_compatible")).generate("system", "user", "fallback")
    assert response.text == "fallback"
    assert response.used_mode == "template"
    assert response.fallback_used is True


def test_missing_ollama_model_falls_back() -> None:
    response = GroundedLLMClient(_config("ollama", ollama={"model": ""})).generate(
        "system",
        "user",
        "fallback",
    )
    assert response.text == "fallback"
    assert response.fallback_used is True


def test_http_exception_triggers_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PHARMAGRAPH_LLM_KEY", "secret")
    calls = 0

    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        nonlocal calls
        calls += 1
        raise requests.RequestException("temporary failure")

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("openai_compatible")).generate("system", "user", "fallback")
    assert response.text == "fallback"
    assert response.attempts == 2
    assert calls == 2


def test_timeout_triggers_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        nonlocal calls
        calls += 1
        raise requests.Timeout("timed out")

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("ollama")).generate("system", "user", "fallback")
    assert response.text == "fallback"
    assert response.attempts == 2
    assert calls == 2


def test_non_success_http_response_triggers_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PHARMAGRAPH_LLM_KEY", "secret")

    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        return DummyResponse(500, {"error": "bad"}, text="server error")

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("openai_compatible")).generate("system", "user", "fallback")
    assert response.text == "fallback"
    assert "HTTP 500" in str(response.error_message)


def test_malformed_json_triggers_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PHARMAGRAPH_LLM_KEY", "secret")

    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        return DummyResponse(200, ValueError("not json"))

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("openai_compatible")).generate("system", "user", "fallback")
    assert response.text == "fallback"
    assert response.fallback_used is True


def test_missing_response_fields_trigger_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        return DummyResponse(200, {"message": {}})

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("ollama")).generate("system", "user", "fallback")
    assert response.text == "fallback"
    assert response.fallback_used is True


def test_blank_provider_response_triggers_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PHARMAGRAPH_LLM_KEY", "secret")

    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        return DummyResponse(200, {"choices": [{"message": {"content": "   "}}]})

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("openai_compatible")).generate("system", "user", "fallback")
    assert response.text == "fallback"
    assert response.fallback_used is True


def test_max_retries_one_produces_no_more_than_two_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        nonlocal calls
        calls += 1
        raise requests.RequestException("no route")

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("ollama", max_retries=1)).generate(
        "system",
        "user",
        "fallback",
    )
    assert calls == 2
    assert response.attempts == 2


def test_successful_first_request_does_not_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        nonlocal calls
        calls += 1
        return DummyResponse(200, {"message": {"content": "done"}})

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("ollama", max_retries=3)).generate(
        "system",
        "user",
        "fallback",
    )
    assert response.text == "done"
    assert response.attempts == 1
    assert calls == 1


def test_api_key_is_not_included_in_error_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PHARMAGRAPH_LLM_KEY", "TOPSECRET")

    def fake_post(*args: Any, **kwargs: Any) -> DummyResponse:
        return DummyResponse(401, {"error": "bad key"}, text="bad key TOPSECRET")

    monkeypatch.setattr("src.genai.llm.requests.post", fake_post)
    response = GroundedLLMClient(_config("openai_compatible")).generate("system", "user", "fallback")
    assert response.error_message is not None
    assert "TOPSECRET" not in response.error_message
    assert "[REDACTED]" in response.error_message


def test_invalid_mode_raises_clear_value_error() -> None:
    with pytest.raises(ValueError, match="genai.mode"):
        GroundedLLMClient(_config("bad_mode"))


def test_invalid_timeout_raises_clear_value_error() -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        GroundedLLMClient(_config("template", timeout_seconds=0))


def test_same_template_input_produces_identical_output() -> None:
    client = GroundedLLMClient(_config("template"))
    first = client.generate("system", "user", "fallback")
    second = client.generate("system", "user", "fallback")
    assert first.text == second.text == "fallback"
