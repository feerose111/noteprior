# noteprior

Scores a person's notes into a probability distribution over the 40 top-level Amazon
categories, using a local decision model (Tev1 in Ollama). Results are stored in SQLite and
the recommender only reads them. Results, experiments and diagrams are in
[report.html](report.html).

Tev1 is the model in use, but the project works with any decision model that returns a
probability for each option: its limits (options per question, questions per request, input
length, yes/no support) go in a config file, and the scoring adapts to them. See
[Switching model](#switching-model).

## Setup

```bash
ollama pull tev1:4b        # Ollama 0.40+, ~6 GB free RAM
uv sync                    # .venv with Python 3.12, no runtime dependencies
uv run noteprior check     # category list matches the taxonomy CSV
```

On small machines, set `OLLAMA_MAX_LOADED_MODELS=1`.

## Run

```bash
uv run noteprior classify --note "likes coffee, plays guitar"      # one input -> JSON
uv run noteprior batch in.jsonl out.jsonl                          # {"person_id": ..., "note": ...} per line
uv run noteprior evaluate --model tev1:4b [--sweep]                # metrics on data/reference.jsonl
uv run noteprior calibrate --model tev1:4b                         # fit temperature + no-signal threshold
uv run noteprior gate --prod tev1:4b --candidate NEW               # pass/fail, exit 0/1
uv run noteprior backfill --model NEW --promote                    # recompute everyone, then switch
uv run noteprior promote --model ID                                # switch the key downstream reads
```

* `--model` is a config id from `config/models/`; the default is `production_model` in `config/settings.toml`.
* `batch` is resumable: stored results are reused, and stored errors are retried.
* Model answers are cached in SQLite, so re-runs only call the model for new questions.

## Output

```json
{"no_signal": false, "scores": {"<40 categories>": 0.0}, "top": [["Sports & Outdoors", 0.5]],
 "model": "tev1:4b", "prompt_version": "v1", "categories_version": "amazon-categories-2026-04-03",
 "calibration_version": "tev1:4b@2026-12-18", "input_hash": "...", "created_at": "..."}
```

* `no_signal: true` → `scores: null`; use the population prior.
* A model failure gives `"error": "..."` and `scores: null`, never partial scores.
* Downstream reads `Store(path).lookup(person_id)`: the person's current notes, under the production key only.

## Switching model

1. Add `config/models/<name>.toml` (copy `tev1-4b.toml`; set `capabilities`).
2. `calibrate` → `gate` (must PASS) → `backfill --promote`.
3. Set `production_model` in `config/settings.toml`.

For a model with a different API, subclass `noteprior.adapters.base.Adapter`, implement
`_request()`, and register it in `noteprior/adapters/__init__.py`.

## Experiments

Both are written up in [report.html](report.html), board 15.

* **Strategy sweep** (`evaluate --sweep`, tev1:4b, 142 person notes): one round is enough for
  the 4B (top-1 97.8%), and weighting clauses over the whole note raises multi-interest overlap
  from 0.71 to 0.89. In use: `whole_weight = 0.25`, round 1 only.
* **12-option test** (`config/models/tev1-4b-g12.toml`): the same Tev1 4B, configured as if it
  took only 12 options (4 groups of 10) and had no native yes/no question. It rehearses
  switching to a more limited model, through calibration and the gate. Results: not recorded yet.

## Reference set

`uv run python data/build_reference.py` rebuilds `data/reference.jsonl` from the seed CSV, the
synthetic notes and `data/reference_real.jsonl`, if present. The real-notes file uses one line per note:

```json
{"id": "real-001", "fields": {"note": "..."}, "expected": {"Books": 0.5, "Pet Supplies": 0.5}, "also_ok": [], "source": "real"}
{"id": "real-002", "fields": {"note": "..."}, "expected": null, "source": "real"}
```

## Tests

```bash
uv run pytest              # mocked Ollama, no model needed
uv run pytest -m e2e       # real tev1:4b
```

Before pushing, run the quality gates (code follows the team Python style guide: typed,
immutable by default, collector-oriented):

```bash
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest
```

## Config

| file | holds |
|---|---|
| `config/settings.toml` | scored fields, field weights, DB path, gate thresholds, production model |
| `config/prompts/v1.json` | categories, instructions, scoring settings. Bump `prompt_version` on any change |
| `config/models/*.toml` | per-model endpoint and capabilities |
| `config/calibration/*.json` | fitted per model by `calibrate` |
