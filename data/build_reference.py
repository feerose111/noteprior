"""Builds data/reference.jsonl: 80 seed notes from tev1_top_category/test_results.csv plus
synthetic multi-category, mixed and no-signal notes (labelled by Claude, source "synthetic";
to be reviewed). Real labelled user notes go in data/reference_real.jsonl, which is appended
when present. Run: uv run python data/build_reference.py"""

import csv
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parent.parent
SEED_CSV: Final = ROOT / "tev1_top_category/test_results.csv"
REAL_NOTES: Final = ROOT / "data/reference_real.jsonl"
OUTPUT: Final = ROOT / "data/reference.jsonl"


def seed_items() -> tuple[dict[str, object], ...]:
    with SEED_CSV.open(newline="") as seed_file:
        return tuple(
            {
                "id": f"seed-{index:03d}",
                "fields": {"note": row["note"]},
                "kind": "single",
                "expected": {row["expected"]: 1.0},
                "also_ok": [name.strip() for name in row["also_ok"].split(";") if name.strip()],
                "source": "test_results.csv",
            }
            for index, row in enumerate(csv.DictReader(seed_file), 1)
        )


S, G, K, C = (
    "Sports & Outdoors",
    "Grocery & Gourmet Food",
    "Kitchen & Dining",
    "Cell Phones & Accessories",
)
MULTI = [
    ("loves fishing and coffee", {S: 1, G: 1}),
    (
        "loves fishing on weekends, likes coffee with less sugar, always on her phone",
        {S: 1, G: 1, C: 1},
    ),
    ("plays guitar and reads fantasy novels", {"Musical Instruments": 1, "Books": 1}),
    ("has two cats, drinks wine on fridays", {"Pet Supplies": 1, G: 1}),
    ("grows tomatoes in the backyard, plays golf on sundays", {"Patio, Lawn & Garden": 1, S: 1}),
    ("runs marathons, always listening to audiobooks", {S: 1, "Audible Books & Originals": 1}),
    (
        "skincare obsessed and loves board game nights",
        {"Beauty & Personal Care": 1, "Toys & Games": 1},
    ),
    ("car guy who also collects vinyl records", {"Automotive": 1, "CDs & Vinyl": 1}),
    ("new mom, loves her yoga classes", {"Baby": 1, S: 1}),
    ("plays playstation every night and snacks on chips", {"Video Games": 1, G: 1}),
    (
        "does woodworking in the garage, history buff who reads about ww2",
        {"Tools & Home Improvement": 1, "Books": 1},
    ),
    ("paints watercolors, has a golden retriever", {"Arts, Crafts & Sewing": 1, "Pet Supplies": 1}),
    (
        "programmer with a mechanical keyboard, into rock climbing",
        {"Computers & Accessories": 1, S: 1},
    ),
    (
        "loves scented candles, takes vitamin D daily",
        {"Home & Kitchen": 1, "Health & Household": 1},
    ),
    (
        "collects old coins and star wars memorabilia",
        {"Collectible Coins": 1, "Entertainment Collectibles": 1},
    ),
    (
        "binge watches crime series, lives in oversized hoodies",
        {"Movies & TV": 1, "Clothing, Shoes & Jewelry": 1},
    ),
    ("learning piano, phone battery always dying", {"Musical Instruments": 1, C: 1}),
    ("camping every summer, loves lego", {S: 1, "Toys & Games": 1}),
    ("makes espresso at home and wears silver jewelry", {K: 1, "Clothing, Shoes & Jewelry": 1}),
    ("rides a motorcycle, loves spicy food", {"Automotive": 1, G: 1}),
    (
        "keeps a saltwater aquarium; photographer with a mirrorless camera",
        {"Pet Supplies": 1, "Camera & Photo Products": 1},
    ),
    ("knits scarves, also loves crime novels", {"Arts, Crafts & Sewing": 1, "Books": 1}),
    (
        "plays golf, cooks big family dinners in cast iron, smart home nerd",
        {S: 1, K: 1, "Electronics": 1},
    ),
    ("into yoga, reads thrillers, has a dog", {S: 1, "Books": 1, "Pet Supplies": 1}),
    ("spends weekends hiking with her dog", {S: 1, "Pet Supplies": 1}),
    ("reads mystery novels with a cup of green tea", {"Books": 1, G: 1}),
    ("loves dark chocolate and painting her nails", {G: 1, "Beauty & Personal Care": 1}),
    ("dog lover who runs every morning", {"Pet Supplies": 1, S: 1}),
    ("expecting a baby in may, binge watches cooking shows", {"Baby": 1, "Movies & TV": 1}),
    (
        "bullet journals every night and plays the ukulele",
        {"Office Products": 1, "Musical Instruments": 1},
    ),
]
MIXED = [  # one interest plus words with no product signal -> single category
    ("very kind, always smiling, loves gardening", "Patio, Lawn & Garden", []),
    ("quiet guy, works in accounting, plays golf", S, []),
    ("my sister, 32, lives in Kathmandu, obsessed with skincare", "Beauty & Personal Care", []),
    ("funny and loud, big lego fan", "Toys & Games", []),
    ("board games, puzzles and card games", "Toys & Games", []),
    ("coffee, tea and hot chocolate lover", G, [K]),
    ("drinks green tea, no milk, no sugar", G, [K]),
    ("reads thrillers, mysteries and true crime", "Books", ["Kindle Store"]),
    ("a cyclist, rides every weekend, also does triathlons", S, []),
    ("tall, wears glasses, collects vinyl", "CDs & Vinyl", []),
]
NO_SIGNAL = [
    "very kind, always smiling",
    "my best friend from college",
    "born in 1990, lives in Pokhara",
    "hard worker, very loyal",
    "shy at first but warm once you know her",
    "my boss",
    "energetic",
    "calm and patient",
    "we met at work in 2019",
    "has a great laugh",
    "turning 40 next month",
    "my uncle on my mother's side",
    "honest, a bit stubborn",
    "introvert",
    "the neighbour across the street",
    "she is my grandmother",
    "generous and thoughtful",
    "moved to Canada last year",
    "always busy",
    "loyal friend, helped me move",
    "kind heart, good listener",
    "n/a",
]


def shares(weights: Mapping[str, int]) -> dict[str, float]:
    total = sum(weights.values())
    return {name: round(weight / total, 4) for name, weight in weights.items()}


def synthetic_items() -> Iterator[dict[str, object]]:
    for index, (note, weights) in enumerate(MULTI, 1):
        yield {
            "id": f"multi-{index:03d}",
            "fields": {"note": note},
            "kind": "multi",
            "expected": shares(weights),
            "source": "synthetic",
        }
    for index, (note, expected, also_ok) in enumerate(MIXED, 1):
        yield {
            "id": f"mixed-{index:03d}",
            "fields": {"note": note},
            "kind": "single",
            "expected": {expected: 1.0},
            "also_ok": also_ok,
            "source": "synthetic",
        }
    for index, note in enumerate(NO_SIGNAL, 1):
        yield {
            "id": f"nosig-{index:03d}",
            "fields": {"note": note},
            "kind": "no_signal",
            "expected": None,
            "source": "synthetic",
        }


def main() -> None:
    generated = (*seed_items(), *synthetic_items())
    real_lines = (
        tuple(line for line in REAL_NOTES.read_text().splitlines() if line.strip())
        if REAL_NOTES.exists()
        else ()
    )
    lines = (*(json.dumps(item, ensure_ascii=False) for item in generated), *real_lines)
    OUTPUT.write_text("\n".join(lines) + "\n")
    print(len(lines), "reference items")


if __name__ == "__main__":
    main()
