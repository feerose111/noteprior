"""A small fake of Ollama's /v1/systemone endpoint for tests.

Choice: each option scores by word overlap with the state (plus a fixed keyword table, so
'coffee' -> Grocery, 'fishing' -> Sports, ...); 'none' gets a base score. Softmax -> probabilities.
noul:   high when the state contains a known interest word.
Failure modes are set per test through MockServer attributes.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import MappingProxyType
from typing import Any, Final

KEYWORDS: Final = MappingProxyType(
    {
        "coffee": "Grocery & Gourmet Food",
        "tea": "Grocery & Gourmet Food",
        "wine": "Grocery & Gourmet Food",
        "fishing": "Sports & Outdoors",
        "hiking": "Sports & Outdoors",
        "golf": "Sports & Outdoors",
        "phone": "Cell Phones & Accessories",
        "guitar": "Musical Instruments",
        "novels": "Books:",
        "cats": "Pet Supplies",
        "dog": "Pet Supplies",
        "lego": "Toys & Games",
        "knits": "Arts, Crafts",
    }
)
WORD_PATTERN: Final = re.compile(r"[a-z]+")
NONE_SCORE: Final = 5.0
WORD_OVERLAP_SCORE: Final = 2.0
KEYWORD_SCORE: Final = 6.0
SIGNAL_PROBABILITY: Final = 0.95
NO_SIGNAL_PROBABILITY: Final = 0.05
SKEWED_PROBABILITY: Final = 0.9
MAX_OPTIONS: Final = 24


def words_of(text: str) -> frozenset[str]:
    return frozenset(WORD_PATTERN.findall(text.lower()))


def choice_probabilities(state: str, criteria: dict[str, str]) -> dict[str, float]:
    if set(criteria) == {"yes", "no"}:  # yes/no asked as a choice
        yes = noul_probability(state)
        return {"yes": yes, "no": 1 - yes}
    state_words = words_of(state)
    hints = {category for keyword, category in KEYWORDS.items() if keyword in state_words}
    scores = {
        key: NONE_SCORE
        if key == "none"
        else len(state_words & words_of(text)) * WORD_OVERLAP_SCORE
        + sum(KEYWORD_SCORE for hint in hints if text.startswith(hint))
        for key, text in criteria.items()
    }
    peak = max(scores.values())
    exponentials = {key: math.exp(score - peak) for key, score in scores.items()}
    total = sum(exponentials.values())
    return {key: value / total for key, value in exponentials.items()}


def noul_probability(state: str) -> float:
    return SIGNAL_PROBABILITY if words_of(state) & KEYWORDS.keys() else NO_SIGNAL_PROBABILITY


def skewed(probabilities: dict[str, float]) -> dict[str, float]:
    """Always favour the second-last option."""
    keys = list(probabilities)
    rest = (1 - SKEWED_PROBABILITY) / (len(keys) - 1)
    return {key: SKEWED_PROBABILITY if key == keys[-2] else rest for key in keys}


class MockServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.fail_next = 0  # answer HTTP 500 this many times
        self.fail_always = False
        self.bad_answers = False  # drop one option from choice answers
        self.delay_s = 0.0
        self.skew_models: set[str] = set()  # these model names always favour the 2nd-last option
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/systemone"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()

    def answer(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        answers: dict[str, Any] = {}
        for name, question in body["questions"].items():
            if question["type"] == "noul":
                answers[name] = {"type": "noul", "noul": noul_probability(body["state"])}
                continue
            option_count = len(question["criteria"])
            if not 2 <= option_count <= MAX_OPTIONS:
                return 400, {"error": f"question {name!r}: 2-{MAX_OPTIONS} options"}
            probabilities = choice_probabilities(body["state"], question["criteria"])
            if body["model"] in self.skew_models:
                probabilities = skewed(probabilities)
            if self.bad_answers:
                probabilities.pop(next(iter(probabilities)))
            answers[name] = {
                "type": "choice",
                "choice": max(probabilities, key=probabilities.__getitem__),
                "probabilities": probabilities,
            }
        return 200, {"model": body["model"], "answers": answers}

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # stdlib signature
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append(body)
                if server.delay_s:
                    time.sleep(server.delay_s)
                if server.fail_always or server.fail_next > 0:
                    server.fail_next = max(0, server.fail_next - 1)
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b'{"error":"boom"}')
                    return
                self._send(*server.answer(body))

            def _send(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler
