"""Adapter for Ollama's decision endpoint (POST /v1/systemone), used by Tev1.

Request:  {"model", "state", "questions": {name: question}, "keep_alive"}
  choice: {"type": "choice", "instructions": str, "criteria": {key: option text}}  (2..24 options)
  noul:   {"type": "noul", "instructions": str}                                   (true/false)
Response: {"answers": {name: {"probabilities": {key: p}} | {"noul": p}}}
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, cast

from .base import NO_KEY, YES_KEY, Adapter, ChoiceQuestion, ModelError, Question, YesNoQuestion

DEFAULT_TIMEOUT_SECONDS: Final = 120.0
ERROR_DETAIL_MAX_CHARS: Final = 300
TOO_MANY_REQUESTS: Final = 429
FIRST_SERVER_ERROR: Final = 500
YES_NO_AS_CHOICE: Final = MappingProxyType({YES_KEY: "Yes", NO_KEY: "No"})


def _is_retryable_status(status: int) -> bool:
    return status >= FIRST_SERVER_ERROR or status == TOO_MANY_REQUESTS


def _as_json_object(value: object) -> Mapping[str, object] | None:
    """A value parsed by json.load as an object, else None. JSON object keys are always str."""
    return cast("Mapping[str, object]", value) if isinstance(value, dict) else None


class OllamaSystemOneAdapter(Adapter):
    def _encode(self, question: Question) -> dict[str, object]:
        if isinstance(question, ChoiceQuestion):
            return {
                "type": "choice",
                "instructions": question.instructions,
                "criteria": dict(question.options),
            }
        if self.capabilities.native_yes_no:
            return {"type": "noul", "instructions": question.instructions}
        return {
            "type": "choice",
            "instructions": question.instructions,
            "criteria": dict(YES_NO_AS_CHOICE),
        }

    def _decode(self, question: Question, answer: Mapping[str, object]) -> Mapping[str, object]:
        if isinstance(question, YesNoQuestion) and self.capabilities.native_yes_no:
            yes = answer.get("noul")
            if isinstance(yes, bool) or not isinstance(yes, int | float):
                return {YES_KEY: yes, NO_KEY: None}  # rejected by validate_answers
            return {YES_KEY: yes, NO_KEY: 1 - yes}
        return _as_json_object(answer.get("probabilities")) or {}

    def _request(
        self, state: str, questions: Mapping[str, Question]
    ) -> Mapping[str, Mapping[str, object]]:
        endpoint = self.model_config.endpoint
        body: dict[str, object] = {
            "model": endpoint["model"],
            "state": state,
            "questions": {name: self._encode(question) for name, question in questions.items()},
        }
        if endpoint.get("keep_alive"):
            body["keep_alive"] = endpoint["keep_alive"]
        request = urllib.request.Request(
            endpoint["url"], json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        timeout_seconds = float(endpoint.get("timeout_s", DEFAULT_TIMEOUT_SECONDS))
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:ERROR_DETAIL_MAX_CHARS]
            raise ModelError(
                f"HTTP {error.code}: {detail}", retryable=_is_retryable_status(error.code)
            ) from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise ModelError(f"connection/timeout: {error}") from error
        except json.JSONDecodeError as error:
            raise ModelError(f"invalid JSON: {error}") from error
        response_object = _as_json_object(data)
        if response_object is None:
            raise ModelError("response is not a JSON object")
        if "error" in response_object:
            raise ModelError(f"server error: {response_object['error']}", retryable=False)
        answers = _as_json_object(response_object.get("answers"))
        if answers is None:
            raise ModelError("response has no answers")
        return {
            name: self._decode(question, _as_json_object(answers.get(name)) or {})
            for name, question in questions.items()
        }
