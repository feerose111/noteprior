"""Map a free-text preference note to a top-level Amazon category with Tev1, locally via Ollama.

Usage
  ollama pull tev1:0.8b            # or tev1:4b
  python tev_top_category.py "likes coffee with less sugar"
  python tev_top_category.py --model tev1:4b "plays guitar in a band"     # 1 round by default

As a library
  from tev_top_category import classify
  classify("likes coffee with less sugar")
  -> {"category": "Grocery & Gourmet Food", "score": 0.93,
      "scores": {"Grocery & Gourmet Food": 0.93, "Kitchen & Dining": 0.07, ...}}

How it works (2 requests to Ollama's /v1/systemone endpoint)
  Round 1  Tev1 takes at most 24 options per question, and there are 40 top-level categories.
           So one request asks two questions: 20 categories + "none" each. The two answers are
           merged into one ranking: within-group probability x (1 - P(none)).
  Round 2  (0.8B) Tev1 re-decides among the top 5 from round 1. Its probabilities for those 5 are
           the output scores (they sum to 1; every other category scores 0).
           The 4B is accurate from round 1 alone, so it skips round 2 by default.
"""

import argparse
import json
import urllib.request
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

URL: Final = "http://localhost:11434/v1/systemone"
REQUEST_TIMEOUT_SECONDS: Final = 300
NONE_OPTION: Final = "None of these categories fit the preference."
DEFAULT_MODEL: Final = "tev1:0.8b"
SCORE_DECIMALS: Final = 4
INSTRUCTIONS: Final = (
    "The state is a note about a person's likes, habits or interests. "
    "Which Amazon top-level category would products matching this preference most likely come from?"
)

GROUP_A: Final = MappingProxyType(
    {
        "Grocery & Gourmet Food": "food, drinks, coffee, tea, snacks, candy, cooking ingredients",
        "Kitchen & Dining": "cookware, coffee makers, mugs, drinkware, kitchen gadgets, tableware",
        "Home & Kitchen": "home decor, bedding, furniture, candles, storage, cleaning, seasonal decor",
        "Health & Household": "vitamins, supplements, wellness, medical supplies, household essentials",
        "Beauty & Personal Care": "skincare, makeup, hair care, fragrance, grooming, nail care",
        "Clothing, Shoes & Jewelry": "apparel, shoes, jewelry, watches, handbags, accessories",
        "Baby": "baby gear, nursery, feeding, diapers, baby gifts",
        "Pet Supplies": "products for dogs, cats, fish, birds and other pets",
        "Patio, Lawn & Garden": "gardening, plants, outdoor furniture, grills, yard tools",
        "Tools & Home Improvement": "power and hand tools, hardware, lighting, home repair",
        "Appliances": "large and small household appliances, laundry, refrigeration",
        "Arts, Crafts & Sewing": "art supplies, painting, knitting, sewing, scrapbooking, craft kits",
        "Office Products": "office and school supplies, stationery, pens, notebooks, desk items",
        "Handmade Products": "handcrafted, artisan and personalized items",
        "Unique Finds": "quirky, novelty and unusual items",
        "Gift Cards": "gift cards and e-gift cards",
        "Industrial & Scientific": "lab equipment, professional and industrial supplies",
        "Automotive": "car parts, car accessories, car care, motorcycle gear",
        "Sports & Outdoors": "exercise, fitness, camping, hiking, fishing, team sports, cycling",
        "Toys & Games": "toys, board games, puzzles, dolls, building sets, kids' games",
    }
)
GROUP_B: Final = MappingProxyType(
    {
        "Electronics": "headphones, speakers, TVs, cameras, wearables, gadgets",
        "Computers & Accessories": "laptops, PCs, monitors, keyboards, computer parts",
        "Cell Phones & Accessories": "smartphones, phone cases, chargers, phone accessories",
        "Camera & Photo Products": "cameras, lenses, photography gear, photo accessories",
        "Amazon Devices & Accessories": "Kindle, Echo, Fire TV and other Amazon devices",
        "Amazon Renewed": "refurbished and renewed electronics and devices",
        "Video Games": "video games, consoles, gaming accessories",
        "Apps & Games": "mobile apps and app-store games",
        "Software": "computer software, productivity, security, design programs",
        "Books": "printed books of all genres",
        "Kindle Store": "e-books and digital reading",
        "Audible Books & Originals": "audiobooks and podcasts",
        "Movies & TV": "movies, TV shows, DVDs, Blu-ray, streaming video",
        "CDs & Vinyl": "music CDs and vinyl records",
        "Digital Music": "digital music albums and songs",
        "Musical Instruments": "guitars, keyboards, drums, music recording gear",
        "Digital Educational Resources": "digital learning materials and courses",
        "Collectible Coins": "coins and currency collecting",
        "Entertainment Collectibles": "movie, music and pop culture memorabilia",
        "Sports Collectibles": "sports memorabilia, trading cards, signed items",
    }
)
ALL: Final = MappingProxyType({**GROUP_A, **GROUP_B})


def _ask(model: str, state: str, questions: Mapping[str, object]) -> dict[str, Any]:
    body = json.dumps({"model": model, "state": state, "questions": questions}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.load(response)["answers"]


def _choice(options: Sequence[str], with_none: bool = False) -> dict[str, object]:
    criteria = {f"c{index}": f"{name}: {ALL[name]}" for index, name in enumerate(options)}
    return {
        "type": "choice",
        "instructions": INSTRUCTIONS,
        "criteria": {**criteria, "none": NONE_OPTION} if with_none else criteria,
    }


def _group_shares(probabilities: Mapping[str, float], group: Sequence[str]) -> dict[str, float]:
    inside = sum(value for key, value in probabilities.items() if key != "none") or 1.0
    kept = 1.0 - probabilities.get("none", 0.0)
    return {
        name: probabilities.get(f"c{index}", 0.0) / inside * kept
        for index, name in enumerate(group)
    }


def _verdict(scores: Mapping[str, float]) -> dict[str, object]:
    best = next(iter(scores))
    return {"category": best, "score": scores[best], "scores": dict(scores)}


def classify(
    text: str, model: str = DEFAULT_MODEL, rounds: int = 2, k: int = 5
) -> dict[str, object]:
    # round 1: two groups of 20 + "none"
    answers = _ask(
        model,
        text,
        {"a": _choice(list(GROUP_A), with_none=True), "b": _choice(list(GROUP_B), with_none=True)},
    )
    merged = {
        name: share
        for question, group in (("a", list(GROUP_A)), ("b", list(GROUP_B)))
        for name, share in _group_shares(answers[question]["probabilities"], group).items()
    }
    ranked = sorted(merged.items(), key=lambda item: -item[1])
    if rounds == 1:  # 4B: round 1 alone is enough; scores over all 40 sum to 1
        total = sum(merged.values()) or 1.0
        return _verdict({name: round(value / total, SCORE_DECIMALS) for name, value in ranked[:k]})
    top = [name for name, _ in ranked[:k]]
    # round 2: re-decide among the top k
    final = _ask(model, text, {"final": _choice(top)})["final"]["probabilities"]
    scores = {
        name: round(final.get(f"c{index}", 0.0), SCORE_DECIMALS) for index, name in enumerate(top)
    }
    return _verdict(dict(sorted(scores.items(), key=lambda item: -item[1])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="+")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--rounds",
        type=int,
        choices=(1, 2),
        default=None,
        help="default: 1 for 4B models, 2 for 0.8B",
    )
    arguments = parser.parse_args()
    is_large_model = "4b" in arguments.model or arguments.model == "tev1"
    rounds = arguments.rounds or (1 if is_large_model else 2)
    print(json.dumps(classify(" ".join(arguments.text), arguments.model, rounds=rounds), indent=2))


if __name__ == "__main__":
    main()
