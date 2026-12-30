"""noteprior CLI: classify, batch, calibrate, evaluate, gate, backfill, promote, check."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final, TextIO

from .adapters import make_adapter
from .config import (
    ConfigError,
    PromptSpec,
    Settings,
    calibration_path,
    check_against_taxonomy,
    load_calibration,
    load_model_config,
    load_prompt,
    load_settings,
)
from .evaluate import (
    Metrics,
    Prediction,
    ReferenceItem,
    compare,
    crosscheck,
    fit_signal_threshold,
    fit_temperature,
    load_reference,
    metrics,
    predictions,
    run_raw,
    top_names,
)
from .scorer import ClassificationResult, Scorer, Strategy, without_meta
from .store import ResultKey, Store

type Command = Callable[[CommandContext, argparse.Namespace], None]
type SubjectInput = tuple[object, Mapping[str, object]]  # (subject id or None, fields)

SWEEP_COLUMNS: Final = (
    "top1",
    "top1_incl_also_ok",
    "top3",
    "multi_share_overlap",
    "multi_all_in_topN+1",
    "no_signal_precision",
    "no_signal_recall",
    "ece_top1",
    "cross_entropy",
)
SWEEP_WHOLE_WEIGHTS: Final = (1.0, 0.75, 0.5, 0.25, 0.0)
SWEEP_ROUNDS: Final = ((False, "none"), (True, "replace"), (True, "mean"))
GATE_ACCURACY_ROWS: Final = (
    "top1",
    "top3",
    "multi_share_overlap",
    "no_signal_precision",
    "no_signal_recall",
    "ece_top1",
    "latency_ms_mean",
)
CALIBRATION_BEFORE_KEYS: Final = ("ece_top1", "cross_entropy", "top1")
CALIBRATION_AFTER_KEYS: Final = (
    *CALIBRATION_BEFORE_KEYS,
    "no_signal_precision",
    "no_signal_recall",
)
EVALUATION_TOP_SHOWN: Final = 3
EVALUATION_SCORE_DECIMALS: Final = 4


# ---------------------------------------------------------------- wiring


@dataclass(frozen=True)
class CommandContext:
    settings: Settings
    spec: PromptSpec
    store: Store
    use_cache: bool

    @classmethod
    def from_arguments(cls, arguments: argparse.Namespace) -> CommandContext:
        settings = load_settings(
            Path(arguments.root).resolve() if arguments.root else None, arguments.kind
        )
        return cls(
            settings=settings,
            spec=load_prompt(settings.prompt_file),
            store=Store(arguments.db or settings.db_path, kind=arguments.kind),
            use_cache=not getattr(arguments, "no_cache", False),
        )

    def scorer(self, model_id: str | None) -> Scorer:
        model_config = load_model_config(
            model_id or self.settings.production_model, self.settings.root
        )
        settings = self.settings
        return Scorer(
            make_adapter(model_config, self.store if self.use_cache else None),
            self.spec,
            model_config,
            load_calibration(model_config, self.spec),
            settings.fields,
            settings.max_field_chars,
            settings.field_weights,
            settings.id_key,
        )


def result_key(scorer: Scorer) -> ResultKey:
    return ResultKey(
        scorer.model_config.id,
        scorer.spec.prompt_version,
        scorer.spec.categories_version,
        scorer.calibration.version,
        scorer.model_config.config_hash,
    )


def compute(
    context: CommandContext,
    scorer: Scorer,
    fields: Mapping[str, object],
    retry_errors: bool = True,
) -> tuple[ClassificationResult, str]:
    """Stored result for these fields under the scorer's key, computing it if needed.
    Returns (result, 'cached' | 'computed')."""
    key = result_key(scorer)
    stored = context.store.get_result(scorer.normalize(fields).input_hash, key)
    if stored is not None and not (retry_errors and stored.get("error")):
        return stored, "cached"
    result = scorer.classify(fields)
    public = without_meta(result)
    context.store.put_result(key, public, result.get("_meta"))
    return public, "computed"


def print_progress(label: str, done: int, total: int) -> None:
    print(
        f"\r{label} {done}/{total}", end="" if done < total else "\n", file=sys.stderr, flush=True
    )


def progress_reporter(label: str) -> Callable[[int, int], None]:
    return lambda done, total: print_progress(label, done, total)


def read_jsonl(path: Path | str) -> Iterator[tuple[int, Any]]:
    with open(path, encoding="utf-8") as lines:
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path}:{line_number}: invalid JSON: {error}") from error


def format_value(value: object) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def store_subject(
    context: CommandContext, scorer: Scorer, subject_id: object, fields: Mapping[str, object]
) -> None:
    if subject_id is None:
        return
    normalized = scorer.normalize(fields)
    context.store.upsert_subject(str(subject_id), normalized.fields, normalized.input_hash)


# ---------------------------------------------------------------- commands


def classify_fields(arguments: argparse.Namespace) -> Mapping[str, object]:
    if arguments.json:
        return json.loads(arguments.json)
    if arguments.note:
        return {"note": arguments.note}
    event_fields = (
        ("event_title", arguments.event),
        ("occasion_title", arguments.occasion),
        ("occasion_type", arguments.occasion_type),
    )
    if any(value for _, value in event_fields):
        return {key: value for key, value in event_fields if value}
    return json.load(sys.stdin)


def command_classify(context: CommandContext, arguments: argparse.Namespace) -> None:
    fields = classify_fields(arguments)
    scorer = context.scorer(arguments.model)
    if arguments.store:
        store_subject(context, scorer, fields.get(context.settings.id_key), fields)
        result, _ = compute(context, scorer, fields)
    else:
        classified = scorer.classify(fields)
        result = classified if arguments.verbose else without_meta(classified)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def outcome_of(result: ClassificationResult) -> str:
    if result.get("error"):
        return "error"
    return "no_signal" if result["no_signal"] else "ok"


def run_subjects(
    context: CommandContext,
    scorer: Scorer,
    subjects: Iterable[SubjectInput],
    output_path: str | None = None,
    retry_errors: bool = True,
    label: str = "batch",
) -> Mapping[str, int]:
    """Compute (or reuse) every subject's result; stream them to output_path if given.
    Returns counts of how each result was obtained and what it was."""
    if output_path:
        with open(output_path, "w", encoding="utf-8") as output:
            return _run_subjects(context, scorer, tuple(subjects), output, retry_errors, label)
    return _run_subjects(context, scorer, tuple(subjects), None, retry_errors, label)


def _run_subjects(
    context: CommandContext,
    scorer: Scorer,
    subjects: Sequence[SubjectInput],
    output: TextIO | None,
    retry_errors: bool,
    label: str,
) -> Mapping[str, int]:
    tally: Counter[str] = Counter({"computed": 0, "cached": 0, "error": 0, "no_signal": 0, "ok": 0})
    for done, (subject_id, fields) in enumerate(subjects, 1):
        store_subject(context, scorer, subject_id, fields)
        result, how = compute(context, scorer, fields, retry_errors)
        tally.update((how, outcome_of(result)))
        if output:
            record = {context.settings.id_key: subject_id, **result}
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
        print_progress(label, done, len(subjects))
    print(json.dumps(dict(tally)), file=sys.stderr)
    return dict(tally)


def command_batch(context: CommandContext, arguments: argparse.Namespace) -> None:
    scorer = context.scorer(arguments.model)
    id_key = context.settings.id_key
    subjects = tuple((record.get(id_key), record) for _, record in read_jsonl(arguments.input))
    run_subjects(
        context, scorer, subjects, arguments.output, retry_errors=not arguments.no_retry_errors
    )


def command_backfill(context: CommandContext, arguments: argparse.Namespace) -> None:
    scorer = context.scorer(arguments.model)
    subjects = tuple((subject.subject_id, subject.fields) for subject in context.store.subjects())
    print(
        f"backfill ({context.settings.kind}): {len(subjects)} subjects with "
        f"{scorer.model_config.id} / {scorer.spec.prompt_version} / {scorer.calibration.version}",
        file=sys.stderr,
    )
    run_subjects(context, scorer, subjects, arguments.output, retry_errors=True, label="backfill")
    coverage = context.store.coverage(result_key(scorer))
    print(
        f"coverage under new key: {coverage.with_result}/{coverage.subjects} "
        f"(errors: {coverage.with_error})"
    )
    if arguments.promote:
        promote(context, scorer, allow_errors=False)


def promote(context: CommandContext, scorer: Scorer, allow_errors: bool) -> None:
    key = result_key(scorer)
    coverage = context.store.coverage(key)
    covered = coverage.with_result + (coverage.with_error if allow_errors else 0)
    if covered < coverage.subjects:
        raise SystemExit(
            f"refusing to promote: only {coverage.with_result}/{coverage.subjects} "
            f"{context.settings.kind} subjects have a result under {key} "
            f"(errors: {coverage.with_error}). Run backfill first."
        )
    context.store.set_production(key)
    print(f"production key set to {json.dumps(key.as_dict())}")


def command_promote(context: CommandContext, arguments: argparse.Namespace) -> None:
    promote(context, context.scorer(arguments.model), arguments.allow_errors)


def reference_items(
    context: CommandContext, arguments: argparse.Namespace
) -> tuple[ReferenceItem, ...]:
    path = Path(arguments.reference) if arguments.reference else context.settings.reference_path
    return load_reference(path, context.spec.names)


def print_sweep(scorer: Scorer, items: Sequence[ReferenceItem]) -> None:
    runs = run_raw(scorer, items, scorer.final_k, progress_reporter("evaluate"))
    threshold = scorer.calibration.signal_threshold
    print(
        f"\nstrategy sweep for {scorer.model_config.id} "
        f"(uncalibrated, signal threshold {threshold})"
    )
    print(f"{'strategy':28}" + "".join(f"{column[:12]:>13}" for column in SWEEP_COLUMNS))
    strategies = (
        Strategy(whole_weight, combine, final_round, scorer.final_k)
        for whole_weight in SWEEP_WHOLE_WEIGHTS
        for final_round, combine in SWEEP_ROUNDS
    )
    for strategy in strategies:
        result = metrics(predictions(scorer, runs, strategy, threshold, 1.0), runs)
        print(
            f"{strategy.label():28}"
            + "".join(f"{format_value(result[column]):>13}" for column in SWEEP_COLUMNS)
        )


def evaluation_record(
    item: ReferenceItem, prediction: Prediction, error: str | None
) -> dict[str, object]:
    distribution = prediction.distribution
    top = (
        tuple(
            (name, round(distribution[name], EVALUATION_SCORE_DECIMALS))
            for name in top_names(distribution, EVALUATION_TOP_SHOWN)
        )
        if distribution
        else ()
    )
    return {
        "id": item.id,
        "fields": dict(item.fields),
        "kind": item.kind,
        "expected": dict(item.expected) if item.expected is not None else None,
        "status": prediction.status,
        "error": error,
        "top": [list(pair) for pair in top],
    }


def command_evaluate(context: CommandContext, arguments: argparse.Namespace) -> None:
    scorer = context.scorer(arguments.model)
    items = reference_items(context, arguments)
    if arguments.sweep:
        print_sweep(scorer, items)
        return
    runs = run_raw(scorer, items, scorer.final_round_k, progress_reporter("evaluate"))
    calibration = scorer.calibration
    prediction_list = predictions(
        scorer, runs, scorer.strategy, calibration.signal_threshold, calibration.temperature
    )
    result = metrics(prediction_list, runs)
    print(
        f"\n{scorer.model_config.id}  {scorer.strategy.label()}  "
        f"calibration={calibration.version}  (model requests made now: {scorer.adapter.calls})"
    )
    for name, value in result.items():
        print(f"  {name:24} {format_value(value)}")
    if arguments.output:
        with open(arguments.output, "w", encoding="utf-8") as output:
            for run, prediction in zip(runs, prediction_list, strict=True):
                record = evaluation_record(run.item, prediction, run.error)
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"per-item results: {arguments.output}")


def selected(result: Metrics, keys: Iterable[str]) -> dict[str, float | int | None]:
    return {key: result[key] for key in keys}


def command_calibrate(context: CommandContext, arguments: argparse.Namespace) -> None:
    scorer = context.scorer(arguments.model)
    items = reference_items(context, arguments)
    runs = run_raw(scorer, items, scorer.final_round_k, progress_reporter("calibrate"))
    failed = tuple(run.item.id for run in runs if run.raw is None)
    if failed:
        raise SystemExit(
            f"model failed on {len(failed)} reference items ({list(failed[:5])}...); "
            "not calibrating"
        )
    strategy = scorer.strategy
    threshold = fit_signal_threshold(runs)
    temperature = fit_temperature(scorer, runs, strategy, threshold)
    before = metrics(predictions(scorer, runs, strategy, threshold, 1.0), runs)
    after = metrics(predictions(scorer, runs, strategy, threshold, temperature), runs)
    folds = crosscheck(scorer, runs, strategy)
    version = f"{scorer.model_config.id}@{date.today().isoformat()}"
    fitted_on = arguments.reference or context.settings.reference_path.relative_to(
        context.settings.root
    )
    calibration = {
        "model": scorer.model_config.id,
        "version": version,
        "temperature": temperature,
        "signal_threshold": threshold,
        "prompt_version": scorer.spec.prompt_version,
        "categories_version": scorer.spec.categories_version,
        "model_config_hash": scorer.model_config.config_hash,
        "strategy": strategy.label(),
        "fitted_on": str(fitted_on),
        "n_items": len(items),
        "before": selected(before, CALIBRATION_BEFORE_KEYS),
        "after": selected(after, CALIBRATION_AFTER_KEYS),
        "crosscheck": {"folds": [fold.as_dict() for fold in folds]},
    }
    path = calibration_path(scorer.model_config, scorer.spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration, indent=2) + "\n")
    print(json.dumps(calibration, indent=2))
    print(
        f"written {path}. Stored results now use calibration_version {version}; "
        f"run backfill to recompute them.",
        file=sys.stderr,
    )


def command_gate(context: CommandContext, arguments: argparse.Namespace) -> None:
    production, candidate = context.scorer(arguments.prod), context.scorer(arguments.candidate)
    items = reference_items(context, arguments)
    production_runs = run_raw(
        production, items, production.final_round_k, progress_reporter("prod")
    )
    candidate_runs = run_raw(
        candidate, items, candidate.final_round_k, progress_reporter("candidate")
    )
    production_predictions = predictions(
        production,
        production_runs,
        production.strategy,
        production.calibration.signal_threshold,
        production.calibration.temperature,
    )
    candidate_predictions = predictions(
        candidate,
        candidate_runs,
        candidate.strategy,
        candidate.calibration.signal_threshold,
        candidate.calibration.temperature,
    )
    report = compare(
        production_predictions, candidate_predictions, production_runs, context.settings.gate
    )
    production_metrics = metrics(production_predictions, production_runs)
    candidate_metrics = metrics(candidate_predictions, candidate_runs)
    print(
        f"\nGATE  production={production.model_config.id} ({production.calibration.version})  "
        f"candidate={candidate.model_config.id} ({candidate.calibration.version})"
    )
    print(
        f"reference: {len(items)} notes, compared with scores: {report.compared_with_scores}, "
        f"model errors: {report.errors}\n"
    )
    for check in report.checks:
        verdict = "PASS" if check.passed else "FAIL"
        print(f"  [{verdict}] {check.name:42} {check.value:.3f}  (need >= {check.threshold})")
    print(
        f"\n  largest per-category diff per note: median {format_value(report.max_diff_median)}, "
        f"p90 {format_value(report.max_diff_p90)}"
    )
    print("  largest differences (diff, id, prod top-2, candidate top-2):")
    for difference in report.worst:
        print(
            f"    {difference.largest_diff:.3f}  {difference.item_id:12} "
            f"{list(difference.production_top2)}  vs  {list(difference.candidate_top2)}"
        )
    if report.no_signal_disagreements:
        print(f"  no-signal disagreements: {list(report.no_signal_disagreements)}")
    print("\n  accuracy vs reference        production   candidate")
    for name in GATE_ACCURACY_ROWS:
        print(
            f"    {name:26} {format_value(production_metrics[name]):>12} "
            f"{format_value(candidate_metrics[name]):>11}"
        )
    print(f"\nRESULT: {'PASS' if report.passed else 'FAIL'}")
    sys.exit(0 if report.passed else 1)


def command_check(context: CommandContext, arguments: argparse.Namespace) -> None:
    problems = check_against_taxonomy(
        context.spec, context.settings.root / context.spec.taxonomy_file
    )
    for problem in problems:
        print("PROBLEM:", problem)
    print(
        f"{len(context.spec.names)} categories, prompt {context.spec.prompt_version}, "
        f"{context.spec.categories_version}: {'OK' if not problems else 'MISMATCH'}"
    )
    sys.exit(1 if problems else 0)


# ---------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="noteprior", description=__doc__)
    parser.add_argument(
        "--root", help="project root (default: nearest folder with config/settings.toml)"
    )
    parser.add_argument("--db", help="SQLite file (default from settings)")
    parser.add_argument(
        "--kind",
        default="person",
        help="input kind from settings.toml [kinds.*]: person (notes) or event (event + occasion)",
    )
    subcommands = parser.add_subparsers(dest="cmd", required=True)

    def add_command(
        name: str, command: Command, help_text: str, takes_model: bool = True
    ) -> argparse.ArgumentParser:
        subparser = subcommands.add_parser(name, help=help_text)
        if takes_model:
            subparser.add_argument(
                "--model", help="model config id (default: production_model in settings)"
            )
        subparser.set_defaults(command=command)
        return subparser

    classify = add_command("classify", command_classify, "one input -> output JSON")
    classify.add_argument("--note", help='person kind: shortcut for {"note": ...}')
    classify.add_argument("--event", help="event kind: event title")
    classify.add_argument("--occasion", help="event kind: occasion title")
    classify.add_argument(
        "--occasion-type", help="event kind: occasion type (birthday, holiday, ...)"
    )
    classify.add_argument("--json", help="input fields as a JSON object (else read from stdin)")
    classify.add_argument(
        "--store", action="store_true", help="store the result (and the person if person_id given)"
    )
    classify.add_argument(
        "--verbose", action="store_true", help="include _meta (truncation, latency)"
    )
    classify.add_argument("--no-cache", action="store_true", help="do not use cached model answers")

    batch = add_command("batch", command_batch, "JSONL in -> JSONL out; resumable and cached")
    batch.add_argument("input")
    batch.add_argument("output")
    batch.add_argument("--no-retry-errors", action="store_true", help="keep stored error results")

    calibrate = add_command(
        "calibrate",
        command_calibrate,
        "fit temperature and no-signal threshold on the reference set",
    )
    calibrate.add_argument("--reference")

    evaluate = add_command("evaluate", command_evaluate, "metrics on the reference set")
    evaluate.add_argument("--reference")
    evaluate.add_argument("--sweep", action="store_true", help="compare combination strategies")
    evaluate.add_argument("--output", help="write per-item predictions (JSONL)")

    gate = add_command(
        "gate",
        command_gate,
        "compare a candidate model with production; pass/fail",
        takes_model=False,
    )
    gate.add_argument("--prod", help="production model id (default from settings)")
    gate.add_argument("--candidate", required=True)
    gate.add_argument("--reference")

    backfill = add_command(
        "backfill", command_backfill, "recompute every stored person with a model"
    )
    backfill.add_argument("--output", help="also write all results as JSONL")
    backfill.add_argument(
        "--promote", action="store_true", help="make this the production key when complete"
    )

    promote_parser = add_command(
        "promote", command_promote, "make a model's result key the one downstream reads"
    )
    promote_parser.add_argument("--allow-errors", action="store_true")

    add_command(
        "check",
        command_check,
        "check the category list against the taxonomy CSV",
        takes_model=False,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    arguments = build_parser().parse_args(argv)
    try:
        context = CommandContext.from_arguments(arguments)
        try:
            arguments.command(context, arguments)
        finally:
            context.store.close()
    except ConfigError as error:
        raise SystemExit(f"config error: {error}") from error


if __name__ == "__main__":
    main()
