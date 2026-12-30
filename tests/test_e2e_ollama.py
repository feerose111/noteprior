"""End-to-end against a real Ollama with Tev1. Run: uv run pytest -m e2e
Model: $NOTEPRIOR_E2E_MODEL (a model config id; default tev1:4b)."""

import json
import os
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

from noteprior import cli
from noteprior.store import Store

pytestmark = pytest.mark.e2e
MODEL: Final = os.environ.get("NOTEPRIOR_E2E_MODEL", "tev1:4b")
OLLAMA_VERSION_URL: Final = "http://localhost:11434/api/version"


@pytest.fixture(scope="module", autouse=True)
def need_ollama() -> Iterator[None]:
    try:
        urllib.request.urlopen(OLLAMA_VERSION_URL, timeout=3).close()
    except OSError:  # URLError, connection refused and timeouts are all OSError
        pytest.skip("Ollama not running")
    yield


def run(*args: str) -> int:
    try:
        cli.main(list(args))
    except SystemExit as error:
        return error.code if isinstance(error.code, int) else 1
    return 0


def test_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = str(tmp_path / "e2e.sqlite")
    input_path = tmp_path / "in.jsonl"
    notes = [
        {"person_id": "a", "note": "likes coffee with less sugar"},
        {
            "person_id": "b",
            "note": "loves fishing on weekends, likes coffee with less sugar, always on her phone",
            "vibe": "energetic",
        },
        {"person_id": "c", "note": "very kind, always smiling"},
        {
            "person_id": "d",
            "note": "plays guitar in a band " + "and loves music " * 200,
        },  # truncated
    ]
    input_path.write_text("\n".join(json.dumps(note) for note in notes) + "\n")
    output_path = tmp_path / "out.jsonl"
    assert run("--db", db, "batch", "--model", MODEL, str(input_path), str(output_path)) == 0
    rows = {row["person_id"]: row for row in map(json.loads, output_path.read_text().splitlines())}
    assert all("error" not in row for row in rows.values()), rows
    for row in rows.values():
        assert row["model"] == MODEL and row["prompt_version"] == "v1"
        if row["scores"]:
            assert len(row["scores"]) == 40 and abs(sum(row["scores"].values()) - 1) < 1e-6
    assert rows["a"]["top"][0][0] == "Grocery & Gourmet Food"
    top_b = {category for category, score in rows["b"]["top"] if score >= 0.1}
    assert {"Sports & Outdoors", "Cell Phones & Accessories"} <= top_b, rows["b"]["top"]
    assert rows["c"]["no_signal"] is True and rows["c"]["scores"] is None
    assert rows["d"]["top"][0][0] == "Musical Instruments"
    with Store(db) as store:
        meta = store.connection.execute(
            "SELECT meta_json FROM results WHERE input_hash=?", (rows["d"]["input_hash"],)
        ).fetchone()[0]
    assert json.loads(meta)["truncated"] == ["note"]
    # second run is served from storage
    capsys.readouterr()
    assert run("--db", db, "batch", "--model", MODEL, str(input_path), str(output_path)) == 0
    assert '"cached": 4' in capsys.readouterr().err
