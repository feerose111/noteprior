"""Reference set, metrics, calibration fitting and the consistency gate."""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import reduce
from pathlib import Path
from typing import Final

from .adapters import ModelError
from .scorer import Distribution, FieldScore, Scorer, Strategy, apply_temperature

PROBABILITY_FLOOR: Final = 1e-6
ECE_BINS: Final = 10
LATENCY_PERCENTILE: Final = 0.95
DIFF_PERCENTILE: Final = 0.9
TOP3_COUNT: Final = 3
WORST_DIFFERENCES_SHOWN: Final = 8
DEFAULT_SIGNAL_THRESHOLD: Final = 0.5
THRESHOLD_GRID: Final = tuple(percent / 100 for percent in range(5, 96))
# Temperature search: a log-spaced grid (~0.14 .. ~20), then golden-section refinement around
# the best grid point.
TEMPERATURE_GRID: Final = tuple(math.exp(step / 20) for step in range(-40, 61))
TEMPERATURE_REFINE_FACTOR: Final = 1.06
GOLDEN_RATIO: Final = 1.618
GOLDEN_SECTION_STEPS: Final = 40
TEMPERATURE_DECIMALS: Final = 4
DEFAULT_TOP3_MIN_SHARED: Final = 2

type Progress = Callable[[int, int], None]
type Metrics = Mapping[str, float | int | None]


class ItemKind(StrEnum):
    SINGLE = "single"
    MULTI = "multi"
    NO_SIGNAL = "no_signal"


class PredictionStatus(StrEnum):
    OK = "ok"
    NO_SIGNAL = "no_signal"
    ERROR = "error"


# ---------------------------------------------------------------- reference set


@dataclass(frozen=True)
class ReferenceItem:
    id: str
    fields: Mapping[str, object]
    kind: ItemKind
    expected: Mapping[str, float] | None
    also_ok: tuple[str, ...]
    source: str

    @property
    def expected_category(self) -> str:
        """The single expected category of a SINGLE item."""
        if not self.expected:
            raise ValueError(f"reference item {self.id} has no expected category")
        return next(iter(self.expected))


def _parse_reference_line(
    path: Path,
    line_number: int,
    line: str,
    names: Collection[str],
) -> ReferenceItem:
    document = json.loads(line)
    also_ok = tuple(document.get("also_ok", []))
    raw_expected: Mapping[str, float] | None = document.get("expected")
    expected = None
    if raw_expected is not None:
        unknown = [name for name in (*raw_expected, *also_ok) if name not in names]
        if unknown:
            raise ValueError(f"{path}:{line_number}: unknown categories {unknown}")
        total = sum(raw_expected.values())
        expected = {name: share / total for name, share in raw_expected.items()}
    inferred_kind = (
        ItemKind.NO_SIGNAL
        if expected is None
        else ItemKind.MULTI
        if len(expected) > 1
        else ItemKind.SINGLE
    )
    return ReferenceItem(
        id=document["id"],
        fields=document["fields"],
        kind=ItemKind(document["kind"]) if document.get("kind") else inferred_kind,
        expected=expected,
        also_ok=also_ok,
        source=document.get("source", ""),
    )


def load_reference(path: Path, names: Collection[str]) -> tuple[ReferenceItem, ...]:
    return tuple(
        _parse_reference_line(path, line_number, line, names)
        for line_number, line in enumerate(path.read_text().splitlines(), 1)
        if line.strip()
    )


# ---------------------------------------------------------------- running a model over it


@dataclass(frozen=True)
class RawRun:
    item: ReferenceItem
    raw: tuple[FieldScore, ...] | None  # None when the model failed
    latency_ms: float
    error: str | None = None


@dataclass(frozen=True)
class Prediction:
    status: PredictionStatus
    distribution: Distribution | None = None


def _run_one(scorer: Scorer, item: ReferenceItem, final_k: int | None) -> RawRun:
    latency_before = scorer.adapter.latency_ms
    try:
        raw = scorer.score_raw(scorer.normalize(item.fields), final_k)
    except ModelError as error:
        return RawRun(item, None, scorer.adapter.latency_ms - latency_before, str(error))
    return RawRun(item, raw, scorer.adapter.latency_ms - latency_before)


def _run_each(
    scorer: Scorer,
    items: Sequence[ReferenceItem],
    final_k: int | None,
    progress: Progress | None,
) -> Iterator[RawRun]:
    for index, item in enumerate(items, 1):
        yield _run_one(scorer, item, final_k)
        if progress:
            progress(index, len(items))


def run_raw(
    scorer: Scorer,
    items: Sequence[ReferenceItem],
    final_k: int | None,
    progress: Progress | None = None,
) -> tuple[RawRun, ...]:
    """Ask the model about every item (cached answers are reused). Model failures are recorded."""
    return tuple(_run_each(scorer, items, final_k, progress))


def max_signal(raw: Sequence[FieldScore]) -> float:
    return max(
        (
            segment.signal
            for field_score in raw
            for segment in (field_score.whole, *field_score.clauses)
        ),
        default=0.0,
    )


def predictions(
    scorer: Scorer,
    runs: Sequence[RawRun],
    strategy: Strategy,
    threshold: float,
    temperature: float,
) -> tuple[Prediction, ...]:
    return tuple(_predict(scorer, run, strategy, threshold, temperature) for run in runs)


def _predict(
    scorer: Scorer,
    run: RawRun,
    strategy: Strategy,
    threshold: float,
    temperature: float,
) -> Prediction:
    if run.raw is None:
        return Prediction(PredictionStatus.ERROR)
    distribution = scorer.distribution(run.raw, strategy, threshold)
    if distribution is None:
        return Prediction(PredictionStatus.NO_SIGNAL)
    return Prediction(PredictionStatus.OK, apply_temperature(distribution, temperature))


# ---------------------------------------------------------------- metrics


def top_names(distribution: Distribution, count: int) -> tuple[str, ...]:
    ranked = sorted(distribution.items(), key=lambda item: -item[1])
    return tuple(name for name, _ in ranked[:count])


def ece(confidence_and_correct: Sequence[tuple[float, bool]], bins: int = ECE_BINS) -> float:
    """Expected calibration error of top-1 confidence."""
    if not confidence_and_correct:
        return float("nan")

    def bin_error(bin_index: int) -> float:
        low, high = bin_index / bins, (bin_index + 1) / bins
        selected = tuple(
            (confidence, correct)
            for confidence, correct in confidence_and_correct
            if (low < confidence <= high) or (bin_index == 0 and confidence == 0)
        )
        if not selected:
            return 0.0
        mean_confidence = sum(confidence for confidence, _ in selected) / len(selected)
        accuracy = sum(correct for _, correct in selected) / len(selected)
        return len(selected) * abs(mean_confidence - accuracy)

    return sum(bin_error(bin_index) for bin_index in range(bins)) / len(confidence_and_correct)


def cross_entropy(prediction_list: Sequence[Prediction], runs: Sequence[RawRun]) -> float:
    """Mean cross-entropy of expected shares under the predicted distribution (signal items)."""
    values = tuple(
        -sum(
            share * math.log(max(prediction.distribution[name], PROBABILITY_FLOOR))
            for name, share in run.item.expected.items()
        )
        for prediction, run in zip(prediction_list, runs, strict=True)
        if prediction.status is PredictionStatus.OK
        and prediction.distribution is not None
        and run.item.expected
    )
    return sum(values) / len(values) if values else float("nan")


def _rate(count: float, total: int) -> float | None:
    return count / total if total else None


def _percentile(values: Sequence[float], share: float) -> float | None:
    return sorted(values)[int(share * (len(values) - 1))] if values else None


def _scored(prediction: Prediction) -> Distribution | None:
    return prediction.distribution if prediction.status is PredictionStatus.OK else None


def metrics(prediction_list: Sequence[Prediction], runs: Sequence[RawRun]) -> Metrics:
    pairs = tuple(zip(prediction_list, runs, strict=True))
    single = tuple(
        (_scored(prediction), run.item)
        for prediction, run in pairs
        if run.item.kind is ItemKind.SINGLE
    )
    multi = tuple(
        (_scored(prediction), run.item)
        for prediction, run in pairs
        if run.item.kind is ItemKind.MULTI
    )

    single_scored = tuple(
        (distribution, item, top_names(distribution, TOP3_COUNT))
        for distribution, item in single
        if distribution is not None
    )
    top1_hits = sum(top[0] == item.expected_category for _, item, top in single_scored)
    top1_lenient_hits = sum(
        top[0] == item.expected_category or top[0] in item.also_ok for _, item, top in single_scored
    )
    top3_hits = sum(item.expected_category in top for _, item, top in single_scored)
    confidence = tuple(
        (distribution[top[0]], top[0] == item.expected_category)
        if distribution is not None and (top := top_names(distribution, TOP3_COUNT))
        else (0.0, False)
        for distribution, item in single
    )

    overlap = tuple(
        sum(min(distribution[name], share) for name, share in (item.expected or {}).items())
        if distribution is not None
        else 0.0
        for distribution, item in multi
    )
    multi_scored = tuple(
        (distribution, item.expected or {})
        for distribution, item in multi
        if distribution is not None
    )
    all_in_top = sum(
        set(expected) <= set(top_names(distribution, len(expected) + 1))
        for distribution, expected in multi_scored
    )
    primary_hits = sum(
        top_names(distribution, 1)[0] in expected for distribution, expected in multi_scored
    )

    # no-signal: positive class = "no signal"
    predicted_no_signal = tuple(
        (prediction.status is PredictionStatus.NO_SIGNAL, run.item.kind is ItemKind.NO_SIGNAL)
        for prediction, run in pairs
    )
    true_positives = sum(predicted and actual for predicted, actual in predicted_no_signal)
    false_positives = sum(predicted and not actual for predicted, actual in predicted_no_signal)
    false_negatives = sum(not predicted and actual for predicted, actual in predicted_no_signal)
    latencies = tuple(run.latency_ms for run in runs if run.raw is not None)
    single_count, multi_count = len(single), len(multi)
    return {
        "n": len(runs),
        "n_single": single_count,
        "n_multi": multi_count,
        "n_no_signal": sum(run.item.kind is ItemKind.NO_SIGNAL for run in runs),
        "errors": sum(
            prediction.status is PredictionStatus.ERROR for prediction in prediction_list
        ),
        "top1": _rate(top1_hits, single_count),
        "top1_incl_also_ok": _rate(top1_lenient_hits, single_count),
        "top3": _rate(top3_hits, single_count),
        "multi_share_overlap": _rate(sum(overlap), multi_count),
        "multi_all_in_topN+1": _rate(all_in_top, multi_count),
        "multi_top1_is_expected": _rate(primary_hits, multi_count),
        "no_signal_precision": _rate(true_positives, true_positives + false_positives),
        "no_signal_recall": _rate(true_positives, true_positives + false_negatives),
        "ece_top1": ece(confidence),
        "cross_entropy": cross_entropy(prediction_list, runs),
        "latency_ms_mean": statistics.mean(latencies) if latencies else None,
        "latency_ms_p95": _percentile(latencies, LATENCY_PERCENTILE),
    }


# ---------------------------------------------------------------- calibration


def fit_signal_threshold(runs: Sequence[RawRun]) -> float:
    """Threshold on the strongest segment signal that best separates no-signal notes
    (balanced accuracy; ties -> closest to 0.5, then the higher threshold)."""
    points = tuple(
        (max_signal(run.raw), run.item.kind is ItemKind.NO_SIGNAL)
        for run in runs
        if run.raw is not None
    )
    positives = sum(is_no_signal for _, is_no_signal in points)
    negatives = len(points) - positives
    if not positives or not negatives:
        return DEFAULT_SIGNAL_THRESHOLD

    def ranking(threshold: float) -> tuple[float, float, float]:
        true_positive_rate = (
            sum(1 for signal, is_no_signal in points if is_no_signal and signal < threshold)
            / positives
        )
        true_negative_rate = (
            sum(1 for signal, is_no_signal in points if not is_no_signal and signal >= threshold)
            / negatives
        )
        balanced_accuracy = (true_positive_rate + true_negative_rate) / 2
        return balanced_accuracy, -abs(threshold - DEFAULT_SIGNAL_THRESHOLD), threshold

    return max(THRESHOLD_GRID, key=ranking)


def _golden_section_step(
    loss: Callable[[float], float],
    bounds: tuple[float, float],
) -> tuple[float, float]:
    low, high = bounds
    left = high - (high - low) / GOLDEN_RATIO
    right = low + (high - low) / GOLDEN_RATIO
    return (low, right) if loss(left) < loss(right) else (left, high)


def fit_temperature(
    scorer: Scorer,
    runs: Sequence[RawRun],
    strategy: Strategy,
    threshold: float,
) -> float:
    """Temperature minimising cross-entropy of expected shares (grid in log space, then refine)."""
    base = predictions(scorer, runs, strategy, threshold, 1.0)

    def loss(temperature: float) -> float:
        scaled = tuple(
            Prediction(prediction.status, apply_temperature(prediction.distribution, temperature))
            if prediction.distribution
            else prediction
            for prediction in base
        )
        return cross_entropy(scaled, runs)

    best_on_grid = min(TEMPERATURE_GRID, key=loss)
    low, high = reduce(
        lambda bounds, _: _golden_section_step(loss, bounds),
        range(GOLDEN_SECTION_STEPS),
        (best_on_grid / TEMPERATURE_REFINE_FACTOR, best_on_grid * TEMPERATURE_REFINE_FACTOR),
    )
    return round((low + high) / 2, TEMPERATURE_DECIMALS)


@dataclass(frozen=True, slots=True)
class CrosscheckFold:
    temperature: float
    threshold: float
    heldout_ece: float | int | None
    heldout_cross_entropy: float | int | None

    def as_dict(self) -> dict[str, float | int | None]:
        """The calibration file's established field names."""
        return {
            "T": self.temperature,
            "thr": self.threshold,
            "heldout_ece": self.heldout_ece,
            "heldout_ce": self.heldout_cross_entropy,
        }


def crosscheck(
    scorer: Scorer, runs: Sequence[RawRun], strategy: Strategy
) -> tuple[CrosscheckFold, ...]:
    """2-fold check that one fitted temperature generalises: fit on half, score the other."""
    halves = (tuple(runs[0::2]), tuple(runs[1::2]))
    return tuple(
        _crosscheck_fold(scorer, halves[fit_index], halves[1 - fit_index], strategy)
        for fit_index in (0, 1)
    )


def _crosscheck_fold(
    scorer: Scorer,
    fit_runs: Sequence[RawRun],
    heldout_runs: Sequence[RawRun],
    strategy: Strategy,
) -> CrosscheckFold:
    threshold = fit_signal_threshold(fit_runs)
    temperature = fit_temperature(scorer, fit_runs, strategy, threshold)
    heldout = metrics(
        predictions(scorer, heldout_runs, strategy, threshold, temperature), heldout_runs
    )
    return CrosscheckFold(temperature, threshold, heldout["ece_top1"], heldout["cross_entropy"])


# ---------------------------------------------------------------- gate


@dataclass(frozen=True, slots=True)
class GateCheck:
    name: str
    value: float
    threshold: float

    @property
    def passed(self) -> bool:
        return self.value >= self.threshold


@dataclass(frozen=True, slots=True)
class Difference:
    largest_diff: float
    item_id: str
    production_top2: tuple[str, ...]
    candidate_top2: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    compared_with_scores: int
    errors: int
    checks: tuple[GateCheck, ...]
    max_diff_median: float | None
    max_diff_p90: float | None
    worst: tuple[Difference, ...]
    no_signal_disagreements: tuple[tuple[str, str, str], ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks) and self.errors == 0


def compare(
    production_predictions: Sequence[Prediction],
    candidate_predictions: Sequence[Prediction],
    runs: Sequence[RawRun],
    thresholds: Mapping[str, float],
) -> GateReport:
    triples = tuple(zip(runs, production_predictions, candidate_predictions, strict=True))
    without_errors = tuple(
        (production, candidate)
        for _, production, candidate in triples
        if PredictionStatus.ERROR not in (production.status, candidate.status)
    )
    both_scored = tuple(
        (run.item.id, production_distribution, candidate_distribution)
        for run, production, candidate in triples
        if (production_distribution := _scored(production)) is not None
        and (candidate_distribution := _scored(candidate)) is not None
    )
    min_shared = int(thresholds.get("top3_min_shared", DEFAULT_TOP3_MIN_SHARED))
    max_score_diff = thresholds["max_score_diff"]
    same_top1 = sum(top_names(prod, 1) == top_names(cand, 1) for _, prod, cand in both_scored)
    shared_top3 = sum(
        len(set(top_names(prod, TOP3_COUNT)) & set(top_names(cand, TOP3_COUNT))) >= min_shared
        for _, prod, cand in both_scored
    )
    differences = tuple(
        Difference(
            largest_diff=max(abs(prod[name] - cand[name]) for name in prod),
            item_id=item_id,
            production_top2=top_names(prod, 2),
            candidate_top2=top_names(cand, 2),
        )
        for item_id, prod, cand in both_scored
    )
    diffs = tuple(difference.largest_diff for difference in differences)
    within = sum(diff <= max_score_diff for diff in diffs)
    same_no_signal = sum(
        (production.status is PredictionStatus.NO_SIGNAL)
        == (candidate.status is PredictionStatus.NO_SIGNAL)
        for production, candidate in without_errors
    )
    scored_count = len(both_scored) or 1
    checks = (
        GateCheck("same top category", same_top1 / scored_count, thresholds["min_top1_agreement"]),
        GateCheck(
            f">= {min_shared} shared top-3 categories",
            shared_top3 / scored_count,
            thresholds["min_top3_overlap_rate"],
        ),
        GateCheck(
            f"largest per-category diff <= {max_score_diff}",
            within / scored_count,
            thresholds["min_score_diff_rate"],
        ),
        GateCheck(
            "same no-signal decision",
            same_no_signal / (len(without_errors) or 1),
            thresholds["min_no_signal_agreement"],
        ),
    )
    worst = sorted(
        differences,
        key=lambda difference: (
            difference.largest_diff,
            difference.item_id,
            difference.production_top2,
            difference.candidate_top2,
        ),
        reverse=True,
    )
    disagreements = tuple(
        (run.item.id, str(production.status), str(candidate.status))
        for run, production, candidate in triples
        if (production.status is PredictionStatus.NO_SIGNAL)
        != (candidate.status is PredictionStatus.NO_SIGNAL)
    )
    return GateReport(
        compared_with_scores=len(both_scored),
        errors=len(triples) - len(without_errors),
        checks=checks,
        max_diff_median=statistics.median(diffs) if diffs else None,
        max_diff_p90=_percentile(diffs, DIFF_PERCENTILE),
        worst=tuple(worst[:WORST_DIFFERENCES_SHOWN]),
        no_signal_disagreements=disagreements,
    )
