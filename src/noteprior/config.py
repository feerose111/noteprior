"""Loading of settings, the versioned prompt/categories file, model configs and calibrations.

Everything read from disk is parsed here into frozen, typed values; the rest of the package never
sees raw TOML or JSON from these files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

HOME_ENVIRONMENT_VARIABLE: Final = "NOTEPRIOR_HOME"
SETTINGS_RELATIVE_PATH: Final = Path("config") / "settings.toml"
MODELS_DIRECTORY: Final = Path("config") / "models"
CALIBRATION_DIRECTORY: Final = Path("config") / "calibration"
DEFAULT_DB_PATH: Final = "data/noteprior.sqlite"
DEFAULT_ID_KEY: Final = "id"
DEFAULT_MAX_FIELD_CHARS: Final = 1000
DEFAULT_FINAL_ROUND_K: Final = 5
CONFIG_HASH_LENGTH: Final = 12
FINAL_ROUND_COMBINE_METHODS: Final = frozenset({"none", "replace", "mean"})
REQUIRED_INSTRUCTIONS: Final = (
    "category_choice",
    "final_choice",
    "none_option",
    "option_format",
    "signal",
)


class ConfigError(Exception):
    """A configuration file is missing, malformed or inconsistent."""


def find_root(start: Path | None = None) -> Path:
    """Project root: $NOTEPRIOR_HOME, else the nearest parent holding config/settings.toml."""
    home = os.environ.get(HOME_ENVIRONMENT_VARIABLE)
    if home:
        return Path(home).resolve()
    start_directory = (start or Path.cwd()).resolve()
    root = next(
        (
            directory
            for directory in (start_directory, *start_directory.parents)
            if (directory / SETTINGS_RELATIVE_PATH).exists()
        ),
        None,
    )
    if root is None:
        raise ConfigError(
            f"{SETTINGS_RELATIVE_PATH} not found; run from the project or set "
            f"{HOME_ENVIRONMENT_VARIABLE}"
        )
    return root


# ---------------------------------------------------------------- prompt / categories


@dataclass(frozen=True, slots=True)
class Category:
    name: str
    description: str


@dataclass(frozen=True)
class PromptSpec:
    prompt_version: str
    categories_version: str
    taxonomy_file: str
    categories: tuple[Category, ...]
    instructions: Mapping[str, str]
    segmentation: Mapping[str, Any]
    scoring: Mapping[str, Any]
    input_format: Mapping[str, str] | None = None  # field -> label; fields are joined into one text
    categories_by_name: Mapping[str, Category] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_name = MappingProxyType({category.name: category for category in self.categories})
        object.__setattr__(self, "categories_by_name", by_name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(category.name for category in self.categories)

    def option_text(self, name: str) -> str:
        category = self.categories_by_name[name]
        return self.instructions["option_format"].format(
            name=category.name, description=category.description
        )


def load_prompt(path: Path) -> PromptSpec:
    document = json.loads(path.read_text())
    categories = tuple(
        Category(entry["name"], entry["description"]) for entry in document["categories"]
    )
    if len({category.name for category in categories}) != len(categories):
        raise ConfigError(f"{path}: duplicate category names")
    missing_instructions = [
        key for key in REQUIRED_INSTRUCTIONS if key not in document["instructions"]
    ]
    if missing_instructions:
        raise ConfigError(f"{path}: instructions.{missing_instructions[0]} missing")
    if document["scoring"].get("final_round_combine") not in FINAL_ROUND_COMBINE_METHODS:
        raise ConfigError(f"{path}: scoring.final_round_combine must be none, replace or mean")
    input_format = document.get("input_format")
    return PromptSpec(
        prompt_version=document["prompt_version"],
        categories_version=document["categories_version"],
        taxonomy_file=document["taxonomy_file"],
        categories=categories,
        instructions=MappingProxyType(dict(document["instructions"])),
        segmentation=MappingProxyType(dict(document["segmentation"])),
        scoring=MappingProxyType(dict(document["scoring"])),
        input_format=MappingProxyType(dict(input_format)) if input_format is not None else None,
    )


def check_against_taxonomy(spec: PromptSpec, csv_path: Path) -> tuple[str, ...]:
    """Problems found comparing the category list to the taxonomy's Depth=1 Paths (empty = OK)."""
    with csv_path.open(newline="", encoding="utf-8") as taxonomy_file:
        top_level_paths = tuple(
            row["Path"].strip()
            for row in csv.DictReader(taxonomy_file)
            if row["Depth"].strip() == "1"
        )
    missing = sorted(set(top_level_paths) - set(spec.names))
    extra = sorted(set(spec.names) - set(top_level_paths))
    has_duplicates = len(top_level_paths) != len(set(top_level_paths))
    return tuple(
        problem
        for problem, is_present in (
            (f"in taxonomy but not in prompt file: {missing}", bool(missing)),
            (f"in prompt file but not in taxonomy: {extra}", bool(extra)),
            ("taxonomy has duplicate top-level Paths", has_duplicates),
        )
        if is_present
    )


# ---------------------------------------------------------------- settings


@dataclass(frozen=True)
class Settings:
    """Settings for one input kind ("person" notes, "event" titles, ...)."""

    root: Path
    kind: str
    prompt_file: Path
    production_model: str
    fields: tuple[str, ...]
    id_key: str
    max_field_chars: int
    field_weights: Mapping[str, float]
    db_path: Path
    reference_path: Path
    gate: Mapping[str, float]


def load_settings(root: Path | None = None, kind: str = "person") -> Settings:
    project_root = root or find_root()
    document = tomllib.loads((project_root / SETTINGS_RELATIVE_PATH).read_text())
    kinds: Mapping[str, Any] = document.get("kinds", {})
    if kind not in kinds:
        raise ConfigError(f"unknown kind {kind!r}; settings.toml defines: {sorted(kinds)}")
    kind_settings = kinds[kind]
    return Settings(
        root=project_root,
        kind=kind,
        prompt_file=project_root / kind_settings["prompt_file"],
        production_model=document["production_model"],
        fields=tuple(kind_settings["fields"]),
        id_key=kind_settings.get("id_key", DEFAULT_ID_KEY),
        max_field_chars=int(kind_settings.get("max_field_chars", DEFAULT_MAX_FIELD_CHARS)),
        field_weights=MappingProxyType(
            {
                field_name: float(weight)
                for field_name, weight in kind_settings.get("field_weights", {}).items()
            }
        ),
        db_path=project_root / document.get("storage", {}).get("path", DEFAULT_DB_PATH),
        reference_path=project_root / kind_settings["reference"],
        gate=MappingProxyType(
            {name: float(threshold) for name, threshold in document.get("gate", {}).items()}
        ),
    )


# ---------------------------------------------------------------- model configs


@dataclass(frozen=True, slots=True)
class Capabilities:
    max_options_per_question: int
    max_questions_per_request: int
    max_input_tokens: int
    returns_probabilities: bool
    native_yes_no: bool = False


@dataclass(frozen=True)
class ModelConfig:
    id: str
    adapter: str
    endpoint: Mapping[str, Any]
    capabilities: Capabilities
    final_round: bool
    final_round_k: int
    root: Path
    config_hash: str  # hash of the file: any setting change gives new storage keys
    path: Path | None = None


def parse_model_config(text: str, root: Path, path: Path | None = None) -> ModelConfig:
    document = tomllib.loads(text)
    capabilities = Capabilities(**document["capabilities"])
    if capabilities.max_options_per_question < 2:
        raise ConfigError(f"{document['id']}: max_options_per_question must be >= 2")
    scoring = document.get("scoring", {})
    return ModelConfig(
        id=document["id"],
        adapter=document["adapter"],
        endpoint=MappingProxyType(dict(document.get("endpoint", {}))),
        capabilities=capabilities,
        final_round=bool(scoring.get("final_round", False)),
        final_round_k=int(scoring.get("final_round_k", DEFAULT_FINAL_ROUND_K)),
        root=root,
        config_hash=hashlib.sha256(text.encode()).hexdigest()[:CONFIG_HASH_LENGTH],
        path=path,
    )


def load_model_config(model_id: str, root: Path) -> ModelConfig:
    """Find config/models/*.toml whose id equals model_id (or whose file stem equals it)."""
    candidates = (
        parse_model_config(path.read_text(), root, path)
        for path in sorted((root / MODELS_DIRECTORY).glob("*.toml"))
    )
    matches: tuple[ModelConfig, ...] = tuple(
        model_config
        for model_config in candidates
        if model_config.path is not None and model_id in (model_config.id, model_config.path.stem)
    )
    match matches:
        case (model_config,):
            return model_config
        case ():
            raise ConfigError(f"no model config with id {model_id!r} in {MODELS_DIRECTORY}/")
        case _:
            raise ConfigError(f"several model configs with id {model_id!r}")


# ---------------------------------------------------------------- calibration


@dataclass(frozen=True, slots=True)
class Calibration:
    version: str  # e.g. "tev1:4b@2026-12-18", or "tev1:4b@none"
    temperature: float = 1.0
    signal_threshold: float = 0.5


def calibration_path(model_config: ModelConfig, spec: PromptSpec) -> Path:
    """One calibration per (model, prompt): config/calibration/<model>.<prompt_version>.json"""
    safe_id = model_config.id.replace(":", "-").replace("/", "-")
    return model_config.root / CALIBRATION_DIRECTORY / f"{safe_id}.{spec.prompt_version}.json"


def load_calibration(model_config: ModelConfig, spec: PromptSpec) -> Calibration:
    """The model's fitted calibration, or an identity calibration ('@none') if none was fitted
    for this prompt_version / categories_version / model config."""
    identity = Calibration(version=f"{model_config.id}@none")
    path = calibration_path(model_config, spec)
    if not path.exists():
        return identity
    document = json.loads(path.read_text())
    is_current = (
        document.get("model") == model_config.id
        and document.get("prompt_version") == spec.prompt_version
        and document.get("categories_version") == spec.categories_version
        and document.get("model_config_hash") == model_config.config_hash
    )
    if not is_current:
        return identity
    return Calibration(
        version=document["version"],
        temperature=float(document["temperature"]),
        signal_threshold=float(document["signal_threshold"]),
    )
