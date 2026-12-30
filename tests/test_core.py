"""Pure logic: grouping, merging, combination, calibration, normalization, config."""

import itertools
import json
from pathlib import Path

import pytest

from noteprior.adapters import ModelError, make_adapter
from noteprior.adapters.base import ChoiceQuestion, YesNoQuestion, request_key, validate_answers
from noteprior.config import (
    ConfigError,
    calibration_path,
    check_against_taxonomy,
    load_calibration,
    load_prompt,
    parse_model_config,
)
from noteprior.normalize import normalize_input, split_clauses, truncate
from noteprior.scorer import (
    apply_temperature,
    combine_final,
    make_groups,
    merge_groups,
    round_scores,
    top_categories,
)

REPO = Path(__file__).resolve().parent.parent
SPEC = load_prompt(REPO / "config/prompts/v1.json")
NAMES = SPEC.names
MINIMAL_MODEL_TOML = """
id = "x"
adapter = "ollama_systemone"
[endpoint]
url = "http://x"
model = "x"
[capabilities]
max_options_per_question = 10
max_questions_per_request = 4
max_input_tokens = 1000
returns_probabilities = {returns_probabilities}
"""


def test_categories_file_matches_taxonomy() -> None:
    assert len(NAMES) == 40
    assert check_against_taxonomy(SPEC, REPO / SPEC.taxonomy_file) == ()


@pytest.mark.parametrize("max_options", range(2, 60))
def test_groups_cover_all_fit_and_keep_order(max_options: int) -> None:
    groups = make_groups(NAMES, max_options)
    assert tuple(itertools.chain(*groups)) == NAMES  # every category once, order kept
    assert all(1 <= len(group) <= max_options - 1 for group in groups)  # fits with "none"
    assert max(map(len, groups)) - min(map(len, groups)) <= 1  # balanced
    assert make_groups(NAMES, max_options) == groups  # deterministic


def test_groups_known_sizes() -> None:
    assert [len(group) for group in make_groups(NAMES, 24)] == [20, 20]  # Tev1: Group A / B
    assert make_groups(NAMES, 24)[0][-1] == "Toys & Games"
    assert [len(group) for group in make_groups(NAMES, 41)] == [40]
    assert [len(group) for group in make_groups(NAMES, 12)] == [10, 10, 10, 10]


def test_groups_reject_too_few_options() -> None:
    with pytest.raises(ValueError, match="max_options"):
        make_groups(NAMES, 1)


def test_merge_groups() -> None:
    groups = (("a", "b"), ("c", "d"))
    answers = (
        {"c0": 0.6, "c1": 0.2, "none": 0.2},
        {"c0": 0.05, "c1": 0.05, "none": 0.9},
    )
    merged = merge_groups(groups, answers)
    raw = {"a": 0.75 * 0.8, "b": 0.25 * 0.8, "c": 0.5 * 0.1, "d": 0.5 * 0.1}
    total = sum(raw.values())
    assert merged == pytest.approx({name: value / total for name, value in raw.items()})


def test_combine_final_keeps_distribution() -> None:
    merged = {"a": 0.5, "b": 0.3, "c": 0.15, "d": 0.05}
    final = {"a": 0.4, "b": 0.6}
    replaced = combine_final(merged, final, "replace")
    assert sum(replaced.values()) == pytest.approx(1)
    assert replaced["a"] == pytest.approx(0.8 * 0.4)
    assert replaced["b"] == pytest.approx(0.8 * 0.6)
    assert replaced["c"] == pytest.approx(0.15)  # outside top-k untouched
    averaged = combine_final(merged, final, "mean")
    assert sum(averaged.values()) == pytest.approx(1) and averaged["d"] == pytest.approx(0.025)
    assert combine_final(merged, final, "none") == merged
    with pytest.raises(ValueError, match="unknown combine method"):
        combine_final(merged, final, "median")


def test_combine_final_does_not_mutate_inputs() -> None:
    merged = {"a": 0.5, "b": 0.3, "c": 0.2}
    final = {"a": 0.4, "b": 0.6}
    for method in ("replace", "mean", "none"):
        combine_final(merged, final, method)
    assert merged == {"a": 0.5, "b": 0.3, "c": 0.2}
    assert final == {"a": 0.4, "b": 0.6}


def test_temperature() -> None:
    distribution = {"a": 0.7, "b": 0.2, "c": 0.1, "z": 0.0}
    assert apply_temperature(distribution, 1.0) == distribution
    hot, cold = apply_temperature(distribution, 2.0), apply_temperature(distribution, 0.5)
    assert hot["a"] < 0.7 < cold["a"] and hot["z"] == 0
    assert sum(hot.values()) == pytest.approx(1)
    assert distribution == {"a": 0.7, "b": 0.2, "c": 0.1, "z": 0.0}  # input unchanged


def test_round_scores_sum_to_one() -> None:
    distribution = {name: 1 / 3 if index < 3 else 0.0 for index, name in enumerate(NAMES)}
    rounded = round_scores(distribution, NAMES)
    assert tuple(rounded) == NAMES and abs(sum(rounded.values()) - 1) < 1e-9


def test_top_categories_tie_break_is_list_order() -> None:
    assert top_categories(dict.fromkeys(NAMES, 0.025), NAMES, 3) == NAMES[:3]


def test_normalize_and_hash() -> None:
    raw = {"person_id": "p1", "note": "  likes   coffee ", "vibe": "energetic"}
    first = normalize_input(raw, ["note"], 1000, skip_keys=("person_id",))
    second = normalize_input({"vibe": "calm", "note": "likes coffee"}, ["note"], 1000)
    assert first.fields == {"note": "likes coffee"} and first.ignored == ("vibe",)
    assert first.input_hash == second.input_hash  # unscored fields do not change the hash
    different = normalize_input({"note": "likes tea"}, ["note"], 1000)
    assert different.input_hash != first.input_hash
    assert normalize_input({"note": "   "}, ["note"], 1000).fields == {}
    assert raw == {"person_id": "p1", "note": "  likes   coffee ", "vibe": "energetic"}


def test_truncate_records() -> None:
    text = "word " * 400
    truncated, was_cut = truncate(text.strip(), 100)
    assert was_cut and len(truncated) <= 100 and not truncated.endswith(" ")
    assert truncate("short", 100) == ("short", False)
    assert normalize_input({"note": text}, ["note"], 100).truncated == ("note",)


def test_split_clauses() -> None:
    pattern = SPEC.segmentation["split_regex"]
    assert split_clauses("fishing on weekends, drinks coffee, always on her phone", pattern) == (
        "fishing on weekends",
        "drinks coffee",
        "always on her phone",
    )
    assert split_clauses("plays guitar and reads novels", pattern) == (
        "plays guitar",
        "reads novels",
    )
    assert split_clauses("likes coffee with less sugar", pattern) == (
        "likes coffee with less sugar",
    )
    assert split_clauses("paid 2,500 for a bike", pattern) == ("paid 2,500 for a bike",)
    parts = split_clauses(", ".join(f"thing{index}" for index in range(10)), pattern, max_clauses=4)
    last_part = parts[-1]
    assert len(parts) <= 4 and "thing9" in last_part


def test_reject_choice_only_model(tmp_path: Path) -> None:
    model_config = parse_model_config(
        MINIMAL_MODEL_TOML.format(returns_probabilities="false"), tmp_path
    )
    with pytest.raises(ConfigError, match="returns_probabilities"):
        make_adapter(model_config)


def test_calibration_must_match_versions(tmp_path: Path) -> None:
    model_config = parse_model_config(
        MINIMAL_MODEL_TOML.format(returns_probabilities="true"), tmp_path
    )
    calibration_file = calibration_path(model_config, SPEC)
    calibration_file.parent.mkdir(parents=True)
    assert load_calibration(model_config, SPEC).version == "x@none"
    good = {
        "model": "x",
        "version": "x@2026-01-01",
        "temperature": 2.0,
        "signal_threshold": 0.6,
        "prompt_version": "v1",
        "categories_version": SPEC.categories_version,
        "model_config_hash": model_config.config_hash,
    }
    calibration_file.write_text(json.dumps(good))
    assert load_calibration(model_config, SPEC).temperature == 2.0
    calibration_file.write_text(json.dumps(good | {"prompt_version": "v0"}))
    assert load_calibration(model_config, SPEC).version == "x@none"  # stale: not used


def test_request_key_is_stable() -> None:
    """Cache keys must not change across refactors, or every cached model answer is lost."""
    questions = {
        "g0": ChoiceQuestion("pick", {"c0": "A", "none": "None"}),
        "signal": YesNoQuestion("any?"),
    }
    assert request_key("tev1:4b", "tev1:4b", "likes coffee", questions, True) == (
        "0d4bbdcfdcd338dded6dbbcf6154bb27f56259bf79c3cf711435e87b029f047a"
    )


def test_validate_answers_rejects_bad_probabilities() -> None:
    question = {"q": ChoiceQuestion("pick", {"a": "A", "b": "B"})}
    assert validate_answers(question, {"q": {"a": 3, "b": 1}}) == {"q": {"a": 0.75, "b": 0.25}}
    for bad in ({"a": 0.5}, {"a": -1, "b": 1}, {"a": float("nan"), "b": 1}, {"a": True, "b": 1}):
        with pytest.raises(ModelError):
            validate_answers(question, {"q": bad})
    with pytest.raises(ModelError, match="no answer"):
        validate_answers(question, {})
