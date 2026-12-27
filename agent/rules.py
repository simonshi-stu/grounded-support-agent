"""Fixed checks that run before a reply is sent. No model is involved, so the result is always the same."""
from __future__ import annotations
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMPANY = json.loads((ROOT / "knowledge" / "company.json").read_text(encoding="utf-8"))
MODELS = tuple(COMPANY["models"])
MODEL_RE = re.compile(COMPANY["model_pattern"], re.I)
BANNED = re.compile("|".join(map(re.escape, COMPANY["banned_words"])) or r"(?!)", re.I)
# A slip in one of these becomes a promise to the customer, so the word must be in the sources.
SENSITIVE = {
    "certificate or protection rating": r"\bCE\b|\bFCC\b|\bUKCA\b|\bRoHS\b|\bISO\s?\d*|\bIP[X\d]\d\b|\bUL\b",
    "warranty or refund": r"warrant|guarantee|refund|garant[ií]|reembols|rembours|保修|质保|退款",
    "discount or free": r"discount|(?<!feel )(?<!hands-)\bfree\b|descuento|desconto|gratis|gratuit|rabatt|折扣|优惠|免费",
    "stock": r"in stock|en stock|ready stock|现货",
    "link or email": r"https?://|www\.|\S+@\S+\.\w+",
}
WORD_NUMBER = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|sixty|ninety)"
    r"[\s-]+(hour|day|week|month|year|percent)s?\b", re.I)
MONEY = re.compile(r"[$€£¥]|\b(?:USD|EUR|GBP|RMB|CNY|dollars?|euros?|d[oó]lares)\b|美元|美金|人民币|欧元", re.I)


def models_in(text: str) -> set[str]:
    return {"".join(m.groups()).upper() for m in MODEL_RE.finditer(text)}


def numbers_in(text: str) -> set[str]:
    text = MODEL_RE.sub(" ", unicodedata.normalize("NFKC", text))
    text = re.sub(r"(?m)^\s*\d{1,2}[.)、]\s*", " ", text)  # step numbers
    out = set()
    for t in re.findall(r"\d+(?:[.,]\d+)*", text):
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", t):  # 1,000 or 1.000
            t = re.sub(r"[.,]", "", t)
        t = t.replace(",", ".")
        if t.count(".") == 1:
            t = t.rstrip("0").rstrip(".")
        out.add(str(int(t)) if t.isdigit() else t)
    return out


def check(reply: str, sources: list[tuple[str, str]], conversation: str, action: str = "answer") -> list[str]:
    """sources is [(model, text)]. Returns the problems found; an empty list means the reply passed."""
    if not reply.strip():
        return ["the reply is empty"]
    bad, src = [], "\n".join(t for _, t in sources)
    if len(reply) > 1200:
        bad.append("the reply is too long")
    if BANNED.search(reply):
        bad.append("a banned word such as a supplier name")
    extra = numbers_in(reply) - numbers_in(src)
    if extra:
        bad.append("numbers not in the sources: " + ", ".join(sorted(extra)))
    for m in WORD_NUMBER.finditer(reply):
        if m[0].lower() not in src.lower():
            bad.append(f"not in the sources: {m[0]}")
    if MONEY.search(reply) and not any(model == "PRICE" for model, _ in sources):
        bad.append("an amount of money without a price entry")
    for name, pattern in SENSITIVE.items():
        for m in re.finditer(pattern, reply, 0 if name.startswith("certificate") else re.I):
            if m[0].lower() not in src.lower():
                bad.append(f"{name} not in the sources: {m[0]}")
                break
    named, asked = models_in(reply), models_in(conversation)
    if action == "handoff":  # a handoff may repeat a model the customer named; the second review judges the claim
        named -= asked
    unknown = named - set(MODELS)
    if unknown:
        bad.append("unknown models: " + ", ".join(sorted(unknown)))
    from_sources = {m for m, _ in sources if m in MODELS} | models_in("\n".join(t for m, t in sources if m == "PRICE"))
    if action != "clarify" and named - unknown - from_sources:
        bad.append("models named without a source: " + ", ".join(sorted(named - unknown - from_sources)))
    if from_sources - named - asked:
        bad.append("sources of a model the customer did not ask about: " + ", ".join(sorted(from_sources - named - asked)))
    return bad
