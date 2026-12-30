"""Shared fixtures: a mocked Ollama server and a throwaway project root that uses it."""

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
from mock_ollama import MockServer

REPO: Final = Path(__file__).resolve().parent.parent

MODEL_TOML: Final = """
id = "{model_id}"
adapter = "ollama_systemone"
[endpoint]
url = "{url}"
model = "{endpoint_model}"
timeout_s = {timeout}
retries = 2
backoff_s = 0.0
[capabilities]
max_options_per_question = {max_options}
max_questions_per_request = {max_questions}
max_input_tokens = 1500
returns_probabilities = true
native_yes_no = {native}
[scoring]
final_round = {final}
final_round_k = 5
"""

PERSON_REFERENCE: Final = (
    '{"id":"s1","fields":{"note":"loves coffee"},"expected":{"Grocery & Gourmet Food":1}}',
    '{"id":"s2","fields":{"note":"goes fishing at the lake"},"expected":{"Sports & Outdoors":1}}',
    '{"id":"s3","fields":{"note":"plays guitar"},"expected":{"Musical Instruments":1}}',
    '{"id":"s4","fields":{"note":"has two cats"},"expected":{"Pet Supplies":1}}',
    '{"id":"m1","fields":{"note":"fishing and coffee"},'
    '"expected":{"Sports & Outdoors":0.5,"Grocery & Gourmet Food":0.5}}',
    '{"id":"n1","fields":{"note":"very kind, always smiling"},"expected":null}',
    '{"id":"n2","fields":{"note":"my boss"},"expected":null}',
)
EVENT_REFERENCE: Final = (
    '{"id":"e1","fields":{"event_title":"Fishing trip at the lake",'
    '"occasion_title":"Ron birthday"},"expected":{"Sports & Outdoors":1}}',
    '{"id":"e2","fields":{"event_title":"Coffee morning","occasion_type":"celebration"},'
    '"expected":{"Grocery & Gourmet Food":1}}',
    '{"id":"e3","fields":{"event_title":"Night out","occasion_title":"Ram birthday"},'
    '"expected":null}',
)


def write_model(
    root: Path,
    model_id: str,
    url: str,
    max_options: int = 24,
    max_questions: int = 64,
    native: bool = True,
    final: bool = False,
    timeout: float = 5,
    endpoint_model: str = "tev1:mock",
) -> None:
    safe_name = model_id.replace(":", "-").replace("/", "-")
    (root / "config/models" / f"{safe_name}.toml").write_text(
        MODEL_TOML.format(
            model_id=model_id,
            url=url,
            max_options=max_options,
            max_questions=max_questions,
            native=str(native).lower(),
            final=str(final).lower(),
            timeout=timeout,
            endpoint_model=endpoint_model,
        )
    )


@pytest.fixture
def mock() -> Iterator[MockServer]:
    server = MockServer()
    yield server
    server.close()


@pytest.fixture
def root(tmp_path: Path, mock: MockServer) -> Path:
    """A throwaway project root: real prompt file and settings, mock model configs."""
    (tmp_path / "config/models").mkdir(parents=True)
    (tmp_path / "config/prompts").mkdir()
    (tmp_path / "data").mkdir()
    for prompt in ("v1.json", "event-v1.json"):
        shutil.copy(REPO / "config/prompts" / prompt, tmp_path / "config/prompts" / prompt)
    settings = (REPO / "config/settings.toml").read_text()
    (tmp_path / "config/settings.toml").write_text(
        settings.replace('production_model = "tev1:4b"', 'production_model = "mock:a"')
    )
    write_model(tmp_path, "mock:a", mock.url)
    write_model(tmp_path, "mock:b", mock.url, max_options=12, native=False, final=True)
    (tmp_path / "data/reference.jsonl").write_text("\n".join(PERSON_REFERENCE) + "\n")
    (tmp_path / "data/reference_event.jsonl").write_text("\n".join(EVENT_REFERENCE) + "\n")
    return tmp_path
