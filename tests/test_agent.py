"""Offline tests: a scripted model stands in for DeepSeek."""
import pytest

from agent import core, knowledge, rules
from agent.core import Agent, Session
from agent.llm import LLMError

ENTRIES, MISSING, HANDOFF = knowledge.load()


def src(*ids):
    return [ENTRIES[i] for i in ids]


@pytest.mark.parametrize("reply,ids,convo", [
    ("Use a 5V/3A adapter. It takes 3 hours.", ["F:P10.charging_time"], "P10 charger?"),
    ("1. Open Lumora Cast.\n2. Choose P10.", ["Q:P10-connect"], "P10 connect"),
    ("P-20 has 600 ANSI lumens.", ["F:P20.brightness"], "brightness of P 20"),
    ("P10 costs 79 USD per pc, EXW.", ["P:P10.200"], "P10 for 300 pcs"),
    ("The smallest order is 20 pcs. Feel free to ask more.", ["Q:COMPANY-retail"], "one unit?"),
])
def test_good_replies_pass(reply, ids, convo):
    assert rules.check(reply, src(*ids), convo) == []


@pytest.mark.parametrize("reply,ids,convo", [
    ("It has 900 lumens.", ["F:P20.brightness"], "P20 brightness"),
    ("P20 costs $150.", ["F:P20.brightness"], "P20 price"),
    ("Yes, P20 is FCC certified.", ["F:P20.app"], "P20 FCC?"),
    ("We offer a one year warranty.", ["Q:COMPANY-logo"], "warranty?"),
    ("Shipping is free.", ["S:shipping"], "shipping?"),
    ("Delivery takes two weeks.", ["S:shipping"], "lead time"),
    ("Made by Northlight Optics.", ["Q:COMPANY-factory"], "who makes it"),
    ("P10 has 600 ANSI lumens.", ["F:P20.brightness"], "P10 brightness"),
    ("Hold it for 3 seconds.", ["M:P20.power"], "turn off P10"),
    ("P77 is available.", ["Q:COMPANY-factory"], "P77?"),
    ("See https://example.com", ["Q:COMPANY-retail"], "link?"),
    ("", [], "hi"),
])
def test_bad_replies_blocked(reply, ids, convo):
    assert rules.check(reply, src(*ids), convo)


class Fake:
    def __init__(self, *out):
        self.out, self.seen = list(out), []

    def __call__(self, msgs, max_tokens=0):
        self.seen.append(msgs)
        x = self.out.pop(0)
        if isinstance(x, Exception):
            raise x
        return x


def draft(action="answer", reply="", ids=(), **k):
    return {"action": action, "language": "en", "used_ids": list(ids), "reply": reply, **k}


OK = {"ok": True}
GOOD = draft(reply="It is not waterproof.", ids=["F:P10.waterproof"])
WRONG = draft(reply="It has 999 lumens.", ids=["F:P10.brightness"])


def test_answer_and_disclosure_only_once():
    a, s = Agent(Fake(GOOD, OK, GOOD, OK)), Session()
    r = a.handle(s, "Is P10 waterproof?")
    assert r.action == "answer" and "automated assistant" in r.reply and r.sources
    assert "automated assistant" not in a.handle(s, "P10 rain?").reply


def test_bad_draft_retried_then_handed_off():
    r = Agent(Fake(WRONG, WRONG)).handle(Session(), "P10 brightness?")
    assert r.action == "handoff" and "999" not in r.reply and len(r.checks) == 2
    assert Agent(Fake(WRONG, GOOD, OK)).handle(Session(), "P10 waterproof?").action == "answer"


@pytest.mark.parametrize("verdict", [{"ok": False, "problem": "x"}, {"ok": "true"}, {}])
def test_reviewer_must_explicitly_approve(verdict):
    assert Agent(Fake(GOOD, verdict, GOOD, verdict)).handle(Session(), "P10?").action == "handoff"


@pytest.mark.parametrize("d", [{}, draft(reply="Yes."), draft(reply="Yes.", ids=["F:FAKE"]), draft("send", "Yes."),
                               {"action": ["answer"], "used_ids": "x", "reply": 3, "lead": []}])
def test_malformed_output_never_reaches_customer(d):
    r = Agent(Fake(d, d)).handle(Session(), "hi")
    assert r.action == "handoff" and "Yes" not in r.reply


def test_model_outage_hands_off():
    r = Agent(Fake(LLMError("offline"))).handle(Session(), "hi")
    assert r.action == "handoff" and "Our team" in r.reply and "offline" not in r.reply


def test_human_request_pauses_bot():
    f = Fake(draft("handoff", handoff_reason="ask_for_human"))
    a, s = Agent(f), Session()
    a.handle(s, "human please")
    assert a.handle(s, "hello?").reply == "" and len(f.seen) == 1


def test_refuse_uses_fixed_text_in_customer_language():
    r = Agent(Fake({**draft("refuse", "sure"), "language": "es"})).handle(Session(), "sensor")
    assert "sensor de protección ocular" in r.reply and "sure" not in r.reply


def test_pending_values_never_in_prompt():
    text = core.build_system(ENTRIES, MISSING, HANDOFF)
    assert "P10.weight" in MISSING and "P20.price" in MISSING
    assert "480 g" not in text and "199 USD" not in text and not rules.BANNED.search(text)


def test_search_limits_prompt_and_sees_earlier_question():
    asked = []

    def search(q):
        asked.append(q)
        return ["F:P10.waterproof"]
    f = Fake(GOOD, OK, GOOD, OK)
    a, s = Agent(f, search), Session()
    a.handle(s, "Is P10 waterproof?")
    a.handle(s, "and in the rain?")
    assert asked[1] == "Is P10 waterproof?\nand in the rain?"
    assert "<F:P10.waterproof>" in f.seen[0][0]["content"] and "<F:P20.app>" not in f.seen[0][0]["content"]
