"""Builds data/reference_event.jsonl: event + occasion inputs labelled with the category a guest's
gift would come from. Synthetic, written and labelled by Claude ("source": "synthetic"); to be
reviewed. Real labelled events go in data/reference_event_real.jsonl (appended when present).
Run: uv run python data/build_reference_event.py"""

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parent.parent
REAL_EVENTS: Final = ROOT / "data/reference_event_real.jsonl"
OUTPUT: Final = ROOT / "data/reference_event.jsonl"
G, S, K, H, T = (
    "Grocery & Gourmet Food",
    "Sports & Outdoors",
    "Kitchen & Dining",
    "Home & Kitchen",
    "Toys & Games",
)


def ev(
    event: str | None = None, occasion: str | None = None, occasion_type: str | None = None
) -> dict[str, str]:
    pairs = (("event_title", event), ("occasion_title", occasion), ("occasion_type", occasion_type))
    return {key: value for key, value in pairs if value}


SINGLE = [  # (fields, expected, also_ok)
    (ev("Baby shower", "Sita's baby", "celebration"), "Baby", []),
    (ev("Housewarming party", "Anil's new flat", "celebration"), H, [K]),
    (ev("Tree decorating night", "Christmas", "holiday"), H, []),
    (ev("Kids' birthday party", "Aarav turns 5", "birthday"), T, []),
    (ev("Wine tasting evening", None, None), G, [K]),
    (ev("Camping weekend", "Ron's birthday", "birthday"), S, []),
    (ev("Board game night", "Rohan's birthday", "birthday"), T, []),
    (ev("FIFA tournament on the PS5", "Rohan's birthday", "birthday"), "Video Games", []),
    (ev("Book club meetup", "Maya's birthday", "birthday"), "Books", ["Kindle Store"]),
    (ev("Garden party", "Mom's 60th birthday", "birthday"), "Patio, Lawn & Garden", []),
    (ev("Yoga retreat", "Our anniversary", "anniversary"), S, []),
    (ev("Jam session", "Dad's birthday", "birthday"), "Musical Instruments", []),
    (ev("Spa day", "Sister's birthday", "birthday"), "Beauty & Personal Care", []),
    (ev("Puppy's first birthday party", None, "celebration"), "Pet Supplies", []),
    (ev("Coffee morning with neighbours", None, None), G, [K]),
    (ev("Baking day", "Grandma's birthday", "birthday"), K, [G]),
    (ev("Road trip to Mustang", "Uncle's birthday", "birthday"), "Automotive", [S]),
    (ev("Photo walk", "Aarati's birthday", "birthday"), "Camera & Photo Products", []),
    (ev("LAN party", None, None), "Computers & Accessories", ["Video Games"]),
    (ev("Painting workshop", "Mother's Day", "holiday"), "Arts, Crafts & Sewing", []),
    (ev("Trek to Annapurna base camp", "Firoj's birthday", "birthday"), S, []),
    (ev("Movie marathon", "New Year", "holiday"), "Movies & TV", [G]),
    (ev("Fishing trip", "Dad's retirement", "celebration"), S, []),
    (ev("Vinyl listening party", "Kiran's birthday", "birthday"), "CDs & Vinyl", []),
    (ev("Bike ride around Kathmandu valley", "Sanjay's birthday", "birthday"), S, []),
]
MULTI = [
    (
        ev("Barbeque at Ron's house", "Ron's birthday", "birthday"),
        {"Patio, Lawn & Garden": 1, G: 1},
    ),
    (ev("Picnic and kite flying", "Dashain", "holiday"), {G: 1, T: 1}),
    (
        ev("Tea party and knitting circle", "Grandma's 80th", "birthday"),
        {G: 1, "Arts, Crafts & Sewing": 1},
    ),
    (ev("Cooking class and wine", "Our anniversary", "anniversary"), {K: 1, G: 1}),
    (ev("Hiking with the dogs", "Maya's birthday", "birthday"), {S: 1, "Pet Supplies": 1}),
    (ev("Gaming and pizza night", "Bikash's birthday", "birthday"), {"Video Games": 1, G: 1}),
]
NO_SIGNAL = [
    ev("Birthday party", "Ram's birthday", "birthday"),
    ev("Night out", None, None),
    ev("Get together", "New Year", "holiday"),
    ev("Celebration", "Sita's promotion", "celebration"),
    ev("Party at Anish's", "Anish's birthday", "birthday"),
    ev("Surprise party", "Kiran's birthday", "birthday"),
    ev("Farewell", "Bikash leaving the office", "celebration"),
    ev("Reunion", "College batch of 2015", None),
    ev("Lunch", "Mom's birthday", "birthday"),
    ev(None, "Firoj's birthday", "birthday"),
]


def shares(weights: Mapping[str, int]) -> dict[str, float]:
    total = sum(weights.values())
    return {name: round(weight / total, 4) for name, weight in weights.items()}


def items() -> Iterator[dict[str, object]]:
    for index, (fields, expected, also_ok) in enumerate(SINGLE, 1):
        yield {
            "id": f"ev-single-{index:03d}",
            "fields": fields,
            "kind": "single",
            "expected": {expected: 1.0},
            "also_ok": also_ok,
            "source": "synthetic",
        }
    for index, (fields, weights) in enumerate(MULTI, 1):
        yield {
            "id": f"ev-multi-{index:03d}",
            "fields": fields,
            "kind": "multi",
            "expected": shares(weights),
            "source": "synthetic",
        }
    for index, fields in enumerate(NO_SIGNAL, 1):
        yield {
            "id": f"ev-nosig-{index:03d}",
            "fields": fields,
            "kind": "no_signal",
            "expected": None,
            "source": "synthetic",
        }


def main() -> None:
    real_lines = (
        tuple(line for line in REAL_EVENTS.read_text().splitlines() if line.strip())
        if REAL_EVENTS.exists()
        else ()
    )
    lines = (*(json.dumps(item, ensure_ascii=False) for item in items()), *real_lines)
    OUTPUT.write_text("\n".join(lines) + "\n")
    print(len(lines), "event reference items")


if __name__ == "__main__":
    main()
