"""Turn note fields into a distribution over the fixed category list.

Pipeline per field value ("segment" = the whole value, plus each clause when it has several):
  round 1   the categories are cut into fixed groups that fit the model's option limit, each with
            a "none of these" option, asked together with a yes/no "is there any product signal"
            question. Merge: within-group probability x (1 - P(none)), normalized over all
            categories.
  final     (optional, per model) re-decide among the top k of round 1 and combine with
            round 1 so that a real second interest is kept (see combine_final).
  mix       field = whole_weight * whole + (1 - whole_weight) * signal-weighted mean of clauses;
            segments whose signal is below the threshold are dropped.
  fields    weighted mean over fields that have signal; none -> no_signal.
  calibrate temperature scaling of the final vector.

Everything except Scorer.score_raw / Scorer.classify (which ask the model) is pure.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, NotRequired, TypedDict

from .adapters import Adapter, ChoiceQuestion, ModelError, Probabilities, Question, YesNoQuestion
from .config import Calibration, ModelConfig, PromptSpec
from .normalize import NormalizedInput, normalize_input, split_clauses

NONE_KEY: Final = "none"
SIGNAL_QUESTION: Final = "signal"
FINAL_QUESTION: Final = "final"
YES_KEY: Final = "yes"
COMBINED_SEGMENT: Final = "combined"
INPUT_FORMAT_JOINER: Final = ". "
COMBINE_NONE: Final = "none"
COMBINE_REPLACE: Final = "replace"
COMBINE_MEAN: Final = "mean"
MIN_FINAL_ROUND_K: Final = 2
NEGLIGIBLE_MASS: Final = 1e-12
DEFAULT_FIELD_WEIGHT: Final = 1.0
# Input budget: the state plus the longest question must fit max_input_tokens.
CHARS_PER_TOKEN: Final = 3.5
RESERVED_TOKENS: Final = 64
OPTION_OVERHEAD_CHARS: Final = 4
MIN_FIELD_CHARS: Final = 50
SCORE_DECIMALS: Final = 6
TOP_DECIMALS: Final = 4
TOP_COUNT: Final = 3

type Distribution = Mapping[str, float]


class ClassificationResult(TypedDict):
    """The output contract for one input (see README "Output")."""

    no_signal: bool
    scores: dict[str, float] | None
    top: list[tuple[str, float]]
    model: str
    prompt_version: str
    categories_version: str
    calibration_version: str
    input_hash: str
    created_at: str
    error: NotRequired[str]
    _meta: NotRequired[dict[str, object]]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def without_meta(result: ClassificationResult) -> ClassificationResult:
    """The result without its internal _meta (what is stored and printed by default)."""
    public = result.copy()
    public.pop("_meta", None)
    return public


# ---------------------------------------------------------------- grouping


def option_key(index: int) -> str:
    return f"c{index}"


def make_groups(names: Sequence[str], max_options: int) -> tuple[tuple[str, ...], ...]:
    """Fixed, deterministic split of the ordered category list into contiguous groups that each
    fit max_options together with a 'none' option. Sizes differ by at most one. The list is
    ordered so related categories sit together, so contiguous groups keep them together."""
    capacity = max_options - 1
    if capacity < 1:
        raise ValueError("max_options must be >= 2")
    group_count = max(1, math.ceil(len(names) / capacity))
    base_size, larger_groups = divmod(len(names), group_count)
    sizes = tuple(base_size + (1 if index < larger_groups else 0) for index in range(group_count))
    starts = (0, *itertools.accumulate(sizes))[:-1]
    return tuple(
        tuple(names[start : start + size]) for start, size in zip(starts, sizes, strict=True)
    )


def _group_shares(group: Sequence[str], probabilities: Probabilities) -> dict[str, float]:
    inside = sum(probabilities[option_key(index)] for index in range(len(group)))
    kept = 1.0 - probabilities.get(NONE_KEY, 0.0)
    return {
        name: (probabilities[option_key(index)] / inside if inside > 0 else 0.0) * kept
        for index, name in enumerate(group)
    }


def merge_groups(
    groups: Sequence[Sequence[str]],
    answers: Sequence[Probabilities],
) -> dict[str, float]:
    """answers[j] maps 'c<i>' (i = index in groups[j]) and 'none' to probabilities."""
    return normalize_distribution(
        {
            name: share
            for group, probabilities in zip(groups, answers, strict=True)
            for name, share in _group_shares(group, probabilities).items()
        }
    )


def normalize_distribution(distribution: Distribution) -> dict[str, float]:
    """Scale to sum 1; an all-zero distribution becomes uniform."""
    total = sum(distribution.values())
    if total <= NEGLIGIBLE_MASS:
        return {name: 1.0 / len(distribution) for name in distribution}
    return {name: value / total for name, value in distribution.items()}


def top_categories(distribution: Distribution, order: Sequence[str], count: int) -> tuple[str, ...]:
    """The count highest categories; ties go to the earlier one in order."""
    position = {name: index for index, name in enumerate(order)}
    ranked = sorted(distribution, key=lambda name: (-distribution[name], position[name]))
    return tuple(ranked[:count])


def combine_final(
    merged: Distribution,
    final: Distribution | None,
    method: str,
) -> dict[str, float]:
    """How the final-round answer over the top k is folded into the round-1 distribution.
    replace: the top-k keep their total round-1 mass, redistributed by the final round
    mean:    average of round 1 and the final round
    none:    ignore the final round"""
    if final is None or method == COMBINE_NONE:
        return dict(merged)
    if method == COMBINE_REPLACE:
        top_mass = sum(merged[name] for name in final)
        return normalize_distribution(
            {**merged, **{name: top_mass * share for name, share in final.items()}}
        )
    if method == COMBINE_MEAN:
        return normalize_distribution(
            {name: 0.5 * merged[name] + 0.5 * final.get(name, 0.0) for name in merged}
        )
    raise ValueError(f"unknown combine method {method!r}")


def apply_temperature(distribution: Distribution, temperature: float) -> dict[str, float]:
    """p^(1/T), renormalized. Computed relative to the max for numerical safety; zeros stay zero."""
    if abs(temperature - 1.0) < NEGLIGIBLE_MASS:
        return dict(distribution)
    peak = max(distribution.values())
    if peak <= 0:
        return dict(distribution)
    return normalize_distribution(
        {
            name: (value / peak) ** (1.0 / temperature) if value > 0 else 0.0
            for name, value in distribution.items()
        }
    )


def round_scores(
    distribution: Distribution,
    order: Sequence[str],
    decimals: int = SCORE_DECIMALS,
) -> dict[str, float]:
    """All categories, in list order, rounded; the rounding remainder goes to the largest so the
    stored scores sum to exactly 1 (up to float representation)."""
    rounded = {name: round(distribution.get(name, 0.0), decimals) for name in order}
    largest = max(order, key=rounded.__getitem__)
    remainder = 1.0 - sum(rounded.values())
    return {**rounded, largest: round(rounded[largest] + remainder, decimals)}


# ---------------------------------------------------------------- raw scores


@dataclass(frozen=True)
class SegmentScore:
    text: str
    signal: float
    merged: Distribution
    final: Distribution | None = None


@dataclass(frozen=True)
class FieldScore:
    field_name: str
    whole: SegmentScore
    clauses: tuple[SegmentScore, ...] = ()


@dataclass(frozen=True, slots=True)
class Strategy:
    whole_weight: float
    combine: str
    final_round: bool
    final_k: int

    def label(self) -> str:
        round_label = f"final{self.final_k}:{self.combine}" if self.final_round else "round1"
        return f"w={self.whole_weight:g} {round_label}"


def resolve_segment(segment: SegmentScore, strategy: Strategy) -> dict[str, float]:
    final = segment.final if strategy.final_round else None
    return combine_final(segment.merged, final, strategy.combine)


def _signal_weighted_mean(
    clauses: Sequence[SegmentScore],
    strategy: Strategy,
    names: Sequence[str],
) -> dict[str, float]:
    resolved = tuple((clause.signal, resolve_segment(clause, strategy)) for clause in clauses)
    signal_total = sum(signal for signal, _ in resolved)
    return {
        name: sum(signal * distribution[name] for signal, distribution in resolved) / signal_total
        for name in names
    }


def field_distribution(
    field_score: FieldScore,
    strategy: Strategy,
    threshold: float,
) -> dict[str, float] | None:
    """Mix of the whole value and its clauses, using only segments with signal >= threshold.
    None when no segment has signal."""
    has_whole_signal = field_score.whole.signal >= threshold
    clauses = tuple(clause for clause in field_score.clauses if clause.signal >= threshold)
    if not has_whole_signal and not clauses:
        return None
    names = tuple(field_score.whole.merged)
    whole_part = (
        ((strategy.whole_weight if clauses else 1.0, resolve_segment(field_score.whole, strategy)),)
        if has_whole_signal
        else ()
    )
    clause_part = (
        (
            (
                (1.0 - strategy.whole_weight) if has_whole_signal else 1.0,
                _signal_weighted_mean(clauses, strategy, names),
            ),
        )
        if clauses
        else ()
    )
    parts = whole_part + clause_part
    total_weight = sum(weight for weight, _ in parts)
    if total_weight <= 0:
        return None
    return normalize_distribution(
        {
            name: sum(weight * distribution[name] for weight, distribution in parts) / total_weight
            for name in names
        }
    )


class Scorer:
    """Scores one input with one model, prompt and calibration."""

    def __init__(
        self,
        adapter: Adapter,
        spec: PromptSpec,
        model_config: ModelConfig,
        calibration: Calibration,
        fields: Sequence[str],
        max_field_chars: int,
        field_weights: Mapping[str, float] | None = None,
        id_key: str = "person_id",
        clock: Callable[[], str] = utc_now_iso,
    ) -> None:
        self.adapter = adapter
        self.spec = spec
        self.model_config = model_config
        self.calibration = calibration
        self.fields = tuple(fields)
        self.field_weights: Mapping[str, float] = field_weights or {}
        self.id_key = id_key
        self.clock = clock
        self.names = spec.names
        capabilities = model_config.capabilities
        self.groups = make_groups(self.names, capabilities.max_options_per_question)
        self.final_k = min(model_config.final_round_k, capabilities.max_options_per_question)
        self.strategy = Strategy(
            whole_weight=float(spec.scoring["whole_weight"]),
            combine=spec.scoring["final_round_combine"],
            final_round=model_config.final_round,
            final_k=self.final_k,
        )
        self.max_field_chars = max(
            MIN_FIELD_CHARS, min(max_field_chars, self._input_budget_chars())
        )

    def _input_budget_chars(self) -> int:
        """Characters left for the state once the longest round-1 question is in the request."""
        instructions_chars = len(self.spec.instructions["category_choice"])
        longest_question_chars = max(
            instructions_chars
            + sum(len(self.spec.option_text(name)) + OPTION_OVERHEAD_CHARS for name in group)
            for group in self.groups
        )
        max_tokens = self.model_config.capabilities.max_input_tokens
        budget_tokens = max_tokens - longest_question_chars / CHARS_PER_TOKEN - RESERVED_TOKENS
        return int(budget_tokens * CHARS_PER_TOKEN)

    @property
    def final_round_k(self) -> int | None:
        """The final-round size this scorer uses, or None when its model skips the final round."""
        return self.final_k if self.strategy.final_round else None

    # -- questions
    def _group_question(self, group: Sequence[str]) -> ChoiceQuestion:
        options = {
            option_key(index): self.spec.option_text(name) for index, name in enumerate(group)
        }
        return ChoiceQuestion(
            self.spec.instructions["category_choice"],
            {**options, NONE_KEY: self.spec.instructions["none_option"]},
        )

    def _final_choice(self, text: str, merged: Distribution, final_k: int) -> dict[str, float]:
        candidates = top_categories(merged, self.names, final_k)
        question = ChoiceQuestion(
            self.spec.instructions["final_choice"],
            {
                option_key(index): self.spec.option_text(name)
                for index, name in enumerate(candidates)
            },
        )
        answer = self.adapter.ask(text, {FINAL_QUESTION: question})[FINAL_QUESTION]
        return {name: answer[option_key(index)] for index, name in enumerate(candidates)}

    def score_segment(self, text: str, final_k: int | None) -> SegmentScore:
        group_questions: dict[str, Question] = {
            f"g{index}": self._group_question(group) for index, group in enumerate(self.groups)
        }
        questions = {
            **group_questions,
            SIGNAL_QUESTION: YesNoQuestion(self.spec.instructions["signal"]),
        }
        answers = self.adapter.ask(text, questions)
        merged = merge_groups(self.groups, tuple(answers[name] for name in group_questions))
        final = (
            self._final_choice(text, merged, final_k)
            if final_k is not None and final_k >= MIN_FINAL_ROUND_K
            else None
        )
        return SegmentScore(text, answers[SIGNAL_QUESTION][YES_KEY], merged, final)

    def segments_of(self, normalized: NormalizedInput) -> tuple[tuple[str, str], ...]:
        """(name, text) pairs to score. With an input_format in the prompt file, all fields are
        joined into one labelled text ("Event: ... . Occasion: ..."); otherwise one per field."""
        input_format = self.spec.input_format
        if not input_format:
            return tuple(normalized.fields.items())
        parts = tuple(
            input_format[name].format(value)
            for name, value in normalized.fields.items()
            if name in input_format
        )
        return ((COMBINED_SEGMENT, INPUT_FORMAT_JOINER.join(parts)),) if parts else ()

    def _clauses_of(self, text: str) -> tuple[str, ...]:
        segmentation = self.spec.segmentation
        if not segmentation.get("enabled", True):
            return ()
        clauses = split_clauses(
            text,
            segmentation["split_regex"],
            int(segmentation["min_clause_chars"]),
            int(segmentation["max_clauses"]),
        )
        return clauses if len(clauses) > 1 else ()

    def score_raw(self, normalized: NormalizedInput, final_k: int | None) -> tuple[FieldScore, ...]:
        """Ask the model about every segment. Raises ModelError."""
        return tuple(
            FieldScore(
                field_name=name,
                whole=self.score_segment(text, final_k),
                clauses=tuple(
                    self.score_segment(clause, final_k) for clause in self._clauses_of(text)
                ),
            )
            for name, text in self.segments_of(normalized)
        )

    # -- combination (pure; reused by evaluate/calibrate without new model calls)
    def distribution(
        self,
        raw: Sequence[FieldScore],
        strategy: Strategy,
        threshold: float,
    ) -> dict[str, float] | None:
        weighted = tuple(
            (self.field_weights.get(field_score.field_name, DEFAULT_FIELD_WEIGHT), distribution)
            for field_score in raw
            if (distribution := field_distribution(field_score, strategy, threshold)) is not None
        )
        if sum(weight for weight, _ in weighted) <= 0:
            return None
        return normalize_distribution(
            {
                name: sum(weight * distribution[name] for weight, distribution in weighted)
                for name in self.names
            }
        )

    # -- public
    def normalize(self, raw_input: Mapping[str, object]) -> NormalizedInput:
        return normalize_input(
            raw_input, self.fields, self.max_field_chars, skip_keys=(self.id_key,)
        )

    def classify(self, raw_input: Mapping[str, object]) -> ClassificationResult:
        """Contract result for one input. Never raises for model failures: returns an error
        result (scores null) instead."""
        normalized = self.normalize(raw_input)
        started = time.perf_counter()
        meta: dict[str, object] = {
            "truncated": list(normalized.truncated),
            "ignored_fields": list(normalized.ignored),
        }
        if not normalized.fields:
            return self.result(normalized, None, meta={**meta, "reason": "no scored fields"})
        try:
            raw = self.score_raw(normalized, self.final_round_k)
        except ModelError as error:
            return self.result(normalized, None, error=str(error), meta=meta)
        distribution = self.distribution(raw, self.strategy, self.calibration.signal_threshold)
        calibrated = (
            apply_temperature(distribution, self.calibration.temperature)
            if distribution is not None
            else None
        )
        latency_ms = round((time.perf_counter() - started) * 1000)
        return self.result(normalized, calibrated, meta={**meta, "latency_ms": latency_ms})

    def result(
        self,
        normalized: NormalizedInput,
        distribution: Distribution | None,
        error: str | None = None,
        meta: Mapping[str, object] | None = None,
    ) -> ClassificationResult:
        scores = round_scores(distribution, self.names) if distribution is not None else None
        top = (
            [
                (name, round(score, TOP_DECIMALS))
                for name, score in sorted(scores.items(), key=lambda item: -item[1])[:TOP_COUNT]
            ]
            if scores
            else []
        )
        result = ClassificationResult(
            no_signal=distribution is None and error is None,
            scores=scores,
            top=top,
            model=self.model_config.id,
            prompt_version=self.spec.prompt_version,
            categories_version=self.spec.categories_version,
            calibration_version=self.calibration.version,
            input_hash=normalized.input_hash,
            created_at=self.clock(),
        )
        if error:
            result["error"] = error
        result["_meta"] = dict(meta or {})
        return result
