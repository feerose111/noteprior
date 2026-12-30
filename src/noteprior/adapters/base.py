"""Model-independent adapter interface.

The scorer only ever asks two kinds of question:
  ChoiceQuestion  - pick one of several options; the adapter returns a probability per option key
  YesNoQuestion   - true/false; the adapter returns {"yes": p, "no": 1 - p}
An adapter translates these into the model's own request format and checks the answers.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Protocol

from ..config import ConfigError, ModelConfig

DEFAULT_RETRIES: Final = 3
DEFAULT_BACKOFF_SECONDS: Final = 2.0
YES_KEY: Final = "yes"
NO_KEY: Final = "no"
# Question kind names that are part of every cache key. They predate the current class names and
# must not change, or every cached model answer would be invalidated.
CACHE_KIND_CHOICE: Final = "ChoiceQ"
CACHE_KIND_YES_NO: Final = "YesNoQ"


class ModelError(Exception):
    """The model could not give a usable answer (after retries)."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class ChoiceQuestion:
    instructions: str
    options: Mapping[str, str]  # key -> option text; order is kept


@dataclass(frozen=True, slots=True)
class YesNoQuestion:
    instructions: str


type Question = ChoiceQuestion | YesNoQuestion
type Probabilities = Mapping[str, float]
type Answers = Mapping[str, Probabilities]


def _question_for_cache_key(question: Question) -> dict[str, object]:
    if isinstance(question, ChoiceQuestion):
        return {
            "kind": CACHE_KIND_CHOICE,
            "instructions": question.instructions,
            "options": dict(question.options),
        }
    return {"kind": CACHE_KIND_YES_NO, "instructions": question.instructions}


def request_key(
    model_id: str,
    endpoint_model: str,
    state: str,
    questions: Mapping[str, Question],
    native_yes_no: bool,
) -> str:
    blob = json.dumps(
        {
            "m": endpoint_model,
            "id": model_id,
            "yn": native_yes_no,
            "s": state,
            "q": {name: _question_for_cache_key(question) for name, question in questions.items()},
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


class Cache(Protocol):
    """Store of raw answers, keyed by the exact request (implemented by store.Store)."""

    def get(self, request_key: str) -> tuple[Answers, float] | None: ...

    def put(self, request_key: str, answers: Answers, latency_ms: float) -> None: ...


class Adapter(ABC):
    """Shared request logic: option-limit checks, chunking, caching, retries and validation.
    Subclasses implement one raw request in _request()."""

    def __init__(
        self,
        model_config: ModelConfig,
        cache: Cache | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model_config.capabilities.returns_probabilities:
            raise ConfigError(
                f"model {model_config.id}: returns_probabilities is false. Models that only "
                "return a choice are not supported."
            )
        self.model_config = model_config
        self.capabilities = model_config.capabilities
        self.cache = cache
        self.sleep = sleep
        self.calls = 0  # real (uncached) requests made
        self.latency_ms = 0.0  # model time spent, cached requests included

    # -- to implement per model family
    @abstractmethod
    def _request(
        self, state: str, questions: Mapping[str, Question]
    ) -> Mapping[str, Mapping[str, object]]:
        """One request, no retries. Raise ModelError(..., retryable=False) for permanent failures.
        Answers are checked by validate_answers afterwards, so values may be of any type."""

    # -- shared logic
    def ask(self, state: str, questions: Mapping[str, Question]) -> Answers:
        max_options = self.capabilities.max_options_per_question
        oversized = next(
            (
                (name, len(question.options))
                for name, question in questions.items()
                if isinstance(question, ChoiceQuestion)
                and not 2 <= len(question.options) <= max_options
            ),
            None,
        )
        if oversized is not None:
            name, option_count = oversized
            raise ModelError(
                f"question {name}: {option_count} options, model allows 2..{max_options}"
            )
        names = tuple(questions)
        step = self.capabilities.max_questions_per_request
        chunks = (
            {name: questions[name] for name in names[start : start + step]}
            for start in range(0, len(names), step)
        )
        return {
            name: probabilities
            for chunk in chunks
            for name, probabilities in self._ask_chunk(state, chunk).items()
        }

    def _ask_chunk(self, state: str, questions: Mapping[str, Question]) -> Answers:
        key = request_key(
            self.model_config.id,
            str(self.model_config.endpoint.get("model")),
            state,
            questions,
            self.capabilities.native_yes_no,
        )
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                answers, latency_ms = hit
                self.latency_ms += latency_ms
                return answers
        retries = int(self.model_config.endpoint.get("retries", DEFAULT_RETRIES))
        backoff_seconds = float(
            self.model_config.endpoint.get("backoff_s", DEFAULT_BACKOFF_SECONDS)
        )
        last_error: ModelError | None = None
        for attempt in range(retries + 1):
            started = time.perf_counter()
            try:
                answers = validate_answers(questions, self._request(state, questions))
            except ModelError as error:
                last_error = error
                if not error.retryable or attempt == retries:
                    break
                self.sleep(backoff_seconds * (2**attempt))
                continue
            elapsed_ms = (time.perf_counter() - started) * 1000
            self.calls += 1
            self.latency_ms += elapsed_ms
            if self.cache is not None:
                self.cache.put(key, answers, elapsed_ms)
            return answers
        raise ModelError(f"{self.model_config.id}: {last_error}")


def _checked_probability(question_name: str, option_key: str, value: object) -> float:
    problem = ModelError(f"question {question_name}: bad probability for {option_key!r}: {value!r}")
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise problem
    if not math.isfinite(value) or value < 0:
        raise problem
    return float(value)


def validate_answers(
    questions: Mapping[str, Question],
    raw_answers: Mapping[str, Mapping[str, object]],
) -> Answers:
    """Every question answered, every option present, finite non-negative probabilities;
    probabilities renormalized to sum to 1."""
    return {
        name: _validate_answer(name, question, raw_answers.get(name))
        for name, question in questions.items()
    }


def _validate_answer(
    name: str,
    question: Question,
    raw_answer: Mapping[str, object] | None,
) -> Probabilities:
    if raw_answer is None:
        raise ModelError(f"no answer for question {name}")
    option_keys = (
        tuple(question.options) if isinstance(question, ChoiceQuestion) else (YES_KEY, NO_KEY)
    )
    values = {key: _checked_probability(name, key, raw_answer.get(key)) for key in option_keys}
    total = sum(values.values())
    if total <= 0:
        raise ModelError(f"question {name}: probabilities sum to 0")
    return {key: value / total for key, value in values.items()}
