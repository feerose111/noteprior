"""Adapter, scorer, storage and CLI commands against the mocked Ollama server."""

import json
from pathlib import Path

import pytest
from conftest import write_model
from mock_ollama import MockServer

from noteprior import cli
from noteprior.adapters import make_adapter
from noteprior.config import load_calibration, load_model_config, load_prompt, load_settings
from noteprior.scorer import ClassificationResult, Scorer
from noteprior.store import Store


def scorer_for(
    root: Path, model: str = "mock:a", store: Store | None = None, kind: str = "person"
) -> Scorer:
    settings = load_settings(root, kind)
    spec = load_prompt(settings.prompt_file)
    model_config = load_model_config(model, root)
    return Scorer(
        make_adapter(model_config, store, sleep=lambda _: None),
        spec,
        model_config,
        load_calibration(model_config, spec),
        settings.fields,
        settings.max_field_chars,
        settings.field_weights,
        settings.id_key,
    )


def lookup(db_path: Path, subject_id: str, kind: str = "person") -> ClassificationResult:
    with Store(db_path, kind=kind) as store:
        result = store.lookup(subject_id)
    assert result is not None
    return result


def run(root: Path, *args: str) -> int:
    try:
        cli.main(["--root", str(root), *args])
    except SystemExit as error:
        return error.code if isinstance(error.code, int) else 1
    return 0


# ---------------------------------------------------------------- scoring


def test_contract_and_multi_interest(root: Path, mock: MockServer) -> None:
    r = scorer_for(root).classify(
        {"note": "fishing on weekends, drinks coffee", "vibe": "energetic"}
    )
    assert set(r) >= {
        "no_signal",
        "scores",
        "top",
        "model",
        "prompt_version",
        "categories_version",
        "calibration_version",
        "input_hash",
        "created_at",
    }
    scores = r["scores"]
    assert r["no_signal"] is False and scores is not None and len(scores) == 40
    assert abs(sum(scores.values()) - 1) < 1e-9
    assert scores["Sports & Outdoors"] > 0.25 and scores["Grocery & Gourmet Food"] > 0.25
    assert r["calibration_version"] == "mock:a@none"
    # vibe is not a scored field: not sent to the model
    assert all("energetic" not in q["state"] for q in mock.requests)


def test_no_signal(root: Path) -> None:
    r = scorer_for(root).classify({"note": "very kind, always smiling"})
    assert r["no_signal"] is True and r["scores"] is None and r["top"] == []
    r = scorer_for(root).classify({"vibe": "energetic"})  # no scored field at all
    assert r["no_signal"] is True and r["scores"] is None


def test_requests_respect_capabilities(root: Path, mock: MockServer) -> None:
    write_model(
        root, "mock:tiny", mock.url, max_options=8, max_questions=2, native=False, final=True
    )
    r = scorer_for(root, "mock:tiny").classify({"note": "plays guitar"})
    assert r["top"][0][0] == "Musical Instruments"
    for body in mock.requests:
        assert len(body["questions"]) <= 2
        for q in body["questions"].values():
            assert q["type"] == "choice" and 2 <= len(q["criteria"]) <= 8  # yes/no became a choice


def test_retry_then_success(root: Path, mock: MockServer) -> None:
    mock.fail_next = 2  # retries = 2 in the mock config
    r = scorer_for(root).classify({"note": "loves coffee"})
    assert "error" not in r and r["top"][0][0] == "Grocery & Gourmet Food"


def test_failure_gives_error_result_without_scores(root: Path, mock: MockServer) -> None:
    mock.fail_always = True
    r = scorer_for(root).classify({"note": "loves coffee"})
    assert r.get("error", "") and r["scores"] is None and r["no_signal"] is False


def test_invalid_answer_is_an_error(root: Path, mock: MockServer) -> None:
    mock.bad_answers = True
    r = scorer_for(root).classify({"note": "loves coffee"})
    assert "bad probability" in r.get("error", "") and r["scores"] is None


def test_timeout_is_an_error(root: Path, mock: MockServer) -> None:
    write_model(root, "mock:slow", mock.url, timeout=0.2)
    mock.delay_s = 0.5
    r = scorer_for(root, "mock:slow").classify({"note": "loves coffee"})
    assert r["scores"] is None and "timeout" in r.get("error", "").lower()


# ---------------------------------------------------------------- storage + CLI


def test_classify_cli(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(root, "classify", "--note", "has two cats") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["top"][0][0] == "Pet Supplies" and "_meta" not in out


def test_batch_resumable_and_cached(root: Path, mock: MockServer, tmp_path: Path) -> None:
    inp = tmp_path / "in.jsonl"
    inp.write_text(
        "\n".join(
            json.dumps(x)
            for x in [
                {"person_id": "p1", "note": "loves coffee", "vibe": "energetic"},
                {"person_id": "p2", "note": "very kind, always smiling"},
                {"person_id": "p3", "note": "loves coffee", "hobby": "x"},  # same input as p1
            ]
        )
        + "\n"
    )
    out = tmp_path / "out.jsonl"
    assert run(root, "batch", str(inp), str(out)) == 0
    first = len(mock.requests)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["person_id"] for r in rows] == ["p1", "p2", "p3"]
    assert rows[1]["no_signal"] and rows[0]["scores"] == rows[2]["scores"]
    assert run(root, "batch", str(inp), str(out)) == 0  # rerun: everything from the DB
    assert len(mock.requests) == first
    assert len(out.read_text().splitlines()) == 3


def test_batch_errors_are_stored_then_retried(root: Path, mock: MockServer, tmp_path: Path) -> None:
    inp = tmp_path / "in.jsonl"
    inp.write_text(json.dumps({"person_id": "p1", "note": "loves coffee"}) + "\n")
    out = tmp_path / "out.jsonl"
    mock.fail_always = True
    run(root, "batch", str(inp), str(out))
    row = json.loads(out.read_text())
    assert row["error"] and row["scores"] is None
    mock.fail_always = False
    run(root, "batch", str(inp), str(out))
    assert json.loads(out.read_text())["scores"] is not None


def test_backfill_promote_and_no_mixing(root: Path, mock: MockServer, tmp_path: Path) -> None:
    inp = tmp_path / "in.jsonl"
    inp.write_text(
        "\n".join(
            json.dumps({"person_id": f"p{i}", "note": n})
            for i, n in enumerate(["loves coffee", "plays guitar", "my boss"])
        )
        + "\n"
    )
    run(root, "batch", str(inp), str(tmp_path / "o.jsonl"), "--model", "mock:a")
    assert run(root, "promote", "--model", "mock:a") == 0
    # a model with no results yet cannot be promoted
    assert run(root, "promote", "--model", "mock:b") != 0
    db_path = root / "data/noteprior.sqlite"
    assert lookup(db_path, "p0")["model"] == "mock:a"
    assert run(root, "backfill", "--model", "mock:b", "--promote") == 0
    assert lookup(db_path, "p0")["model"] == "mock:b" and lookup(db_path, "p1")["model"] == "mock:b"
    assert lookup(db_path, "p2")["no_signal"] is True
    with Store(db_path) as store:
        n = store.connection.execute("SELECT COUNT(DISTINCT model) FROM results").fetchone()[0]
    assert n == 2  # old results kept, under their own key


def test_changed_note_is_not_served_stale(root: Path, tmp_path: Path) -> None:
    db_path = root / "data/noteprior.sqlite"
    for note in ("loves coffee", "plays guitar"):
        inp = tmp_path / "in.jsonl"
        inp.write_text(json.dumps({"person_id": "p1", "note": note}) + "\n")
        run(root, "batch", str(inp), str(tmp_path / "o.jsonl"))
    run(root, "promote")
    assert lookup(db_path, "p1")["top"][0][0] == "Musical Instruments"


def test_calibrate_evaluate_gate(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(root, "calibrate", "--model", "mock:a") == 0
    cal = json.loads((root / "config/calibration/mock-a.v1.json").read_text())
    assert cal["temperature"] > 0 and 0 < cal["signal_threshold"] < 1
    assert cal["version"].startswith("mock:a@")
    capsys.readouterr()
    run(root, "classify", "--note", "loves coffee")
    assert json.loads(capsys.readouterr().out)["calibration_version"] == cal["version"]
    assert run(root, "evaluate", "--model", "mock:a") == 0
    assert "top1" in capsys.readouterr().out
    assert run(root, "gate", "--prod", "mock:a", "--candidate", "mock:a") == 0  # identical: passes
    assert "RESULT: PASS" in capsys.readouterr().out


def test_gate_fails_on_a_different_model(
    root: Path, mock: MockServer, capsys: pytest.CaptureFixture[str]
) -> None:
    write_model(root, "mock:bad", mock.url, endpoint_model="skewed")
    mock.skew_models.add("skewed")
    assert run(root, "gate", "--prod", "mock:a", "--candidate", "mock:bad") == 1
    out = capsys.readouterr().out
    assert "RESULT: FAIL" in out and "[FAIL] same top category" in out


# ---------------------------------------------------------------- event kind


def test_event_fields_are_joined_into_one_state(root: Path, mock: MockServer) -> None:
    sc = scorer_for(root, kind="event")
    r = sc.classify(
        {
            "event_id": "e1",
            "event_title": "Fishing trip at the lake",
            "occasion_title": "Ron's birthday",
            "occasion_type": "celebration",
            "note": "x",
        }
    )
    assert r["prompt_version"] == "event-v1" and r["top"][0][0] == "Sports & Outdoors"
    states = {b["state"] for b in mock.requests}
    assert states == {
        "Event: Fishing trip at the lake. Occasion: Ron's birthday. Occasion type: celebration"
    }
    r = sc.classify({"event_title": "Night out", "occasion_title": "Ram's birthday"})
    assert r["no_signal"] is True and r["scores"] is None


def test_event_kind_storage_is_separate(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = tmp_path / "ev.jsonl"
    inp.write_text(json.dumps({"event_id": "ev1", "event_title": "Coffee morning"}) + "\n")
    assert run(root, "--kind", "event", "batch", str(inp), str(tmp_path / "o.jsonl")) == 0
    assert json.loads((tmp_path / "o.jsonl").read_text())["event_id"] == "ev1"
    assert run(root, "--kind", "event", "promote") == 0
    db = root / "data/noteprior.sqlite"
    assert lookup(db, "ev1", kind="event")["top"][0][0] == "Grocery & Gourmet Food"
    with Store(db, kind="person") as store:
        assert store.lookup("ev1") is None
        assert store.production() is None
    capsys.readouterr()
    assert (
        run(
            root,
            "--kind",
            "event",
            "classify",
            "--event",
            "Fishing trip",
            "--occasion",
            "Ron birthday",
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["top"][0][0] == "Sports & Outdoors"
    assert run(root, "--kind", "event", "calibrate", "--model", "mock:a") == 0
    assert (root / "config/calibration/mock-a.event-v1.json").exists()
