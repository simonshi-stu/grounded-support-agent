"""Offline tests for the database check, retrieval and grading."""
import copy
import csv
import json

import numpy as np
import pytest

import build_kb
from agent import knowledge
from agent.retrieve import BM25, Retriever, Vectors, rrf, tokenize
from agent.rules import ROOT
from run_eval import grade

ENTRIES = knowledge.load()[0]
CASES = json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))
TABLES = {}
for _n in build_kb.KEYS:
    with open(ROOT / "knowledge" / f"{_n}.csv", encoding="utf-8-sig", newline="") as _f:
        TABLES[_n] = list(csv.DictReader(_f))


def test_demo_tables_are_valid():
    assert build_kb.validate(TABLES) == []


@pytest.mark.parametrize("table,row,change,message", [
    ("facts", 0, {"evidence": "9000 lumens"}, "evidence is not in"),
    ("facts", 0, {"source": "missing.md"}, "source file not found"),
    ("facts", 0, {"value": ""}, "marked ok but empty"),
    ("facts", 0, {"model": "P99"}, "not listed in company.json"),
    ("facts", 0, {"status": "maybe"}, "status must be"),
    ("facts", 1, {"field": "brightness"}, "appears twice"),
    ("faq", 0, {"answer": "Ask Northlight Optics"}, "banned word"),
    ("faq", 0, {"status": None}, "wrong number of columns"),
    ("prices", 0, {"valid_until": "2020-01-01"}, "expired"),
    ("prices", 0, {"valid_until": ""}, "fix unit_price or valid_until"),
    ("prices", 0, {"trade_term": ""}, "trade term is empty"),
])
def test_bad_rows_are_reported(table, row, change, message):
    t = copy.deepcopy(TABLES)
    t[table][row].update(change)
    assert any(message in e for e in build_kb.validate(t))


def test_tokenize_words_and_chinese_pairs():
    assert tokenize("P20 怎么充电？5V/3A") == ["p20", "怎么", "么充", "充电", "5v", "3a"]
    assert tokenize("How do I turn it off?") == ["turn", "off"]


def test_bm25_prefers_rare_word_and_short_text():
    s = BM25({"a": "press the button", "b": "press the button to reset", "c": "press the red light and wait for a long time"}).scores("reset the light")
    assert max(s, key=s.get) == "b" and s["c"] > s["a"]


def test_rrf_rewards_agreement():
    assert rrf([["a", "b", "c"], ["b", "d", "a"]])[0] == "b"


def test_vectors_adds_prefix_and_ranks():
    seen = []

    class Fake:
        def encode(self, texts, normalize_embeddings):
            seen.extend(texts)
            return np.array([[1.0, 0.0] if "rain" in t else [0.0, 1.0] for t in texts])
    s = Vectors({"x": "rain", "y": "music"}, encoder=Fake()).scores("rain?")
    assert s["x"] > s["y"] and seen == ["passage: rain", "passage: music", "query: rain?"]


def test_search_never_returns_another_model():
    ids = Retriever(ENTRIES, [BM25({i: t for i, (_, t) in ENTRIES.items()})]).search("How do I connect P10?", 20)
    assert ids and {ENTRIES[i][0] for i in ids} <= {"P10", "COMPANY", "PRICE"}


def test_eval_cases_point_to_existing_entries():
    assert not {i for c in CASES for i in c["gold"]} - set(ENTRIES)


def test_grade():
    c = {"actions": ["answer"], "any": ["3"], "none": ["5"]}
    assert grade(c, "answer", "3 seconds") == [] and len(grade(c, "handoff", "5")) == 3
