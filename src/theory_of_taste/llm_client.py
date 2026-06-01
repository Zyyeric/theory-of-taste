from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Any


logger = logging.getLogger(__name__)


class LLMClientError(RuntimeError):
    pass


@dataclass(slots=True)
class LLMSettings:
    provider: str
    openai_api_key: str | None
    openai_base_url: str | None
    default_model: str
    chef_model: str
    orchestrator_model: str
    static_fixture_path: Path | None
    env_path: Path | None

    @classmethod
    def load(cls, project_root: Path | None = None) -> "LLMSettings":
        root = project_root or Path(__file__).resolve().parents[2]
        env_candidates = (root / "env" / ".env", root / ".env")
        file_values: dict[str, str] = {}
        active_env_path: Path | None = None
        for candidate in env_candidates:
            if not candidate.exists():
                continue
            file_values.update(_parse_env_file(candidate))
            active_env_path = candidate
        merged = {**file_values, **os.environ}

        provider = merged.get("THEORY_OF_TASTE_LLM_PROVIDER", "").strip().lower()
        if not provider:
            if merged.get("OPENAI_API_KEY"):
                provider = "openai"
            elif merged.get("THEORY_OF_TASTE_STATIC_LLM_FIXTURE"):
                provider = "static"
            else:
                provider = "openai"

        default_model = (
            merged.get("THEORY_OF_TASTE_OPENAI_MODEL")
            or merged.get("OPENAI_MODEL")
            or "gpt-5.4-mini"
        )
        chef_model = merged.get("THEORY_OF_TASTE_CHEF_MODEL") or default_model
        orchestrator_model = (
            merged.get("THEORY_OF_TASTE_ORCHESTRATOR_MODEL")
            or "gpt-5.4-mini"
        )
        fixture_path = _resolve_optional_path(
            root,
            merged.get("THEORY_OF_TASTE_STATIC_LLM_FIXTURE"),
        )
        return cls(
            provider=provider,
            openai_api_key=merged.get("OPENAI_API_KEY"),
            openai_base_url=merged.get("OPENAI_BASE_URL"),
            default_model=default_model,
            chef_model=chef_model,
            orchestrator_model=orchestrator_model,
            static_fixture_path=fixture_path,
            env_path=active_env_path,
        )


class LLMClient(ABC):
    @abstractmethod
    def generate_structured(
        self,
        *,
        operation_name: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError


class OpenAIResponsesClient(LLMClient):
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
    ) -> None:
        if not api_key:
            raise LLMClientError("OPENAI_API_KEY is required for the OpenAI client.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMClientError(
                "The openai package is not installed. Add the OpenAI SDK dependency first."
            ) from exc

        client_kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(**client_kwargs)

    def generate_structured(
        self,
        *,
        operation_name: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> dict[str, Any]:
        call_start = perf_counter()
        logger.info(
            "OpenAI structured response started: operation=%s model=%s",
            operation_name,
            model,
        )
        try:
            response = self._client.responses.create(
                model=model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": operation_name,
                        "strict": True,
                        "schema": json_schema,
                    }
                },
            )
        except Exception as exc:
            logger.exception(
                "OpenAI structured response failed: operation=%s model=%s elapsed=%.2fs",
                operation_name,
                model,
                perf_counter() - call_start,
            )
            raise LLMClientError(
                _format_openai_error(
                    exc,
                    operation_name=operation_name,
                    model=model,
                )
            ) from exc
        output_text = getattr(response, "output_text", "") or ""
        if not output_text:
            raise LLMClientError(
                f"OpenAI returned an empty structured response for {operation_name}."
            )
        try:
            payload = json.loads(output_text)
        except json.JSONDecodeError as exc:
            raise LLMClientError(
                f"OpenAI returned invalid JSON for {operation_name}: {output_text[:200]!r}"
            ) from exc
        if not isinstance(payload, dict):
            raise LLMClientError(
                f"OpenAI returned a non-object payload for {operation_name}."
            )
        logger.info(
            "OpenAI structured response finished: operation=%s model=%s output_chars=%s elapsed=%.2fs",
            operation_name,
            model,
            len(output_text),
            perf_counter() - call_start,
        )
        return payload


class StaticFixtureLLMClient(LLMClient):
    def __init__(self, fixture_path: Path) -> None:
        if not fixture_path.exists():
            raise LLMClientError(
                f"Static LLM fixture file not found: {fixture_path}"
            )
        self._fixture_path = fixture_path
        self._fixture = json.loads(fixture_path.read_text())
        self._cursors: dict[str, int] = {}

    def generate_structured(
        self,
        *,
        operation_name: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> dict[str, Any]:
        del model, system_prompt, user_prompt, json_schema
        logger.info("Static LLM fixture response started: operation=%s", operation_name)
        if operation_name not in self._fixture:
            raise LLMClientError(
                f"Static LLM fixture does not define operation {operation_name!r}."
            )
        payload = self._fixture[operation_name]
        if isinstance(payload, list):
            cursor = self._cursors.get(operation_name, 0)
            if cursor >= len(payload):
                cursor = len(payload) - 1
            self._cursors[operation_name] = cursor + 1
            selected = payload[cursor]
        else:
            selected = payload
        if not isinstance(selected, dict):
            raise LLMClientError(
                f"Static fixture for {operation_name!r} must resolve to an object."
            )
        logger.info("Static LLM fixture response finished: operation=%s", operation_name)
        return deepcopy(selected)


def resolve_llm_client(project_root: Path | None = None) -> LLMClient:
    settings = LLMSettings.load(project_root=project_root)
    logger.debug(
        "Resolving LLM client: provider=%s env_file=%s openai_key_present=%s",
        settings.provider,
        settings.env_path,
        bool(settings.openai_api_key),
    )
    if settings.provider == "openai":
        if not settings.openai_api_key:
            env_hint = (
                f" via {settings.env_path}"
                if settings.env_path is not None
                else ""
            )
            logger.error(
                "OPENAI_API_KEY missing for provider=openai: env_file=%s",
                settings.env_path,
            )
            raise LLMClientError(
                "OPENAI_API_KEY was not found. Configure it in the shell environment "
                f"or an env/.env file{env_hint}."
            )
        return OpenAIResponsesClient(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
    if settings.provider == "static":
        if settings.static_fixture_path is None:
            raise LLMClientError(
                "THEORY_OF_TASTE_STATIC_LLM_FIXTURE is required when "
                "THEORY_OF_TASTE_LLM_PROVIDER=static."
            )
        return StaticFixtureLLMClient(settings.static_fixture_path)
    raise LLMClientError(
        f"Unsupported LLM provider {settings.provider!r}. "
        "Supported providers are openai and static."
    )


def _format_openai_error(
    exc: Exception,
    *,
    operation_name: str,
    model: str,
) -> str:
    status_code = getattr(exc, "status_code", None)
    error_code = getattr(exc, "code", None)
    body = getattr(exc, "body", None)
    body_code = None
    body_message = None
    if isinstance(body, dict):
        error_payload = body.get("error")
        if isinstance(error_payload, dict):
            body_code = error_payload.get("code")
            body_message = error_payload.get("message")
    code = body_code or error_code
    message = body_message or str(exc)
    prefix = (
        f"OpenAI request failed for operation={operation_name!r}, model={model!r}"
    )
    if status_code == 429 and code == "insufficient_quota":
        return (
            f"{prefix}: insufficient API quota. Check the OpenAI project billing, "
            "usage limits, and whether this API key belongs to a project with "
            "available credits. Original message: "
            f"{message}"
        )
    if status_code == 429:
        return (
            f"{prefix}: rate limit or quota exceeded. Retry later, reduce request "
            f"volume, or check project limits. Original message: {message}"
        )
    return f"{prefix}: {message}"


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in {'"', "'"}
        ):
            value = value[1:-1]
        values[key] = value
    return values


def _resolve_optional_path(project_root: Path, raw_value: str | None) -> Path | None:
    if raw_value is None or not raw_value.strip():
        return None
    candidate = Path(raw_value.strip())
    if candidate.is_absolute():
        return candidate
    return project_root / candidate
