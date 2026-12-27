"""Read the checked database and the manual sections."""
from __future__ import annotations
import sqlite3
from pathlib import Path

from .rules import MODELS, ROOT

DB = ROOT / "build" / "kb.sqlite"
MANUALS = ROOT / "knowledge" / "manuals"


def read_manual(path: Path) -> dict[str, str]:
    """{section name: text}. A section starts with '## '."""
    out, name = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            name = line[3:].strip()
            if name in out:
                raise ValueError(f"{path.name}: section {name} appears twice")
            out[name] = ""
        elif name:
            out[name] += line + "\n"
    return {k: v.strip() for k, v in out.items()}


def load():
    """entries {id: (model, text)}, names of unconfirmed items, handoff rules.

    id prefixes: F fact, Q question and answer, P price, S policy, M manual section.
    """
    db = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    entries = {}
    try:
        for m, f, v in db.execute("SELECT model,field,value FROM ok_facts"):
            entries[f"F:{m}.{f}"] = (m, f"{m} {f.replace('_', ' ')}: {v}")
        for i, m, q, a in db.execute("SELECT id,model,questions,answer FROM ok_faq"):
            entries[f"Q:{i}"] = (m, f"[{m}] {q}\n{a}")
        for m, lo, hi, p, c, t, u in db.execute("SELECT model,min_qty,max_qty,unit_price,currency,trade_term,valid_until FROM ok_prices"):
            entries[f"P:{m}.{lo}"] = ("PRICE", f"{m} price for {lo}{f'-{hi}' if hi else '+'} pcs: {p} {c} per pc, {t}, valid until {u}")
        for k, v in db.execute("SELECT key,value FROM ok_policies"):
            entries[f"S:{k}"] = ("COMPANY", f"{k}: {v}")
        # Only the names of unconfirmed items leave the database, never their values.
        missing = [f"{m}.{f}" for m, f in db.execute("SELECT model,field FROM facts WHERE status<>'ok'")]
        missing += [f"faq.{i}" for i, in db.execute("SELECT id FROM faq WHERE status<>'ok'")]
        missing += [f"policy.{k}" for k, in db.execute("SELECT key FROM policies WHERE status<>'ok'")]
        priced = {m for m, in db.execute("SELECT DISTINCT model FROM ok_prices")}
        missing += [f"{m}.price" for m in MODELS if m not in priced]
        handoff = db.execute('SELECT "trigger",action FROM handoff_rules').fetchall()
    finally:
        db.close()
    for p in sorted(MANUALS.glob("*.md")):
        for name, text in read_manual(p).items():
            entries[f"M:{p.stem}.{name}"] = (p.stem, f"{p.stem} {name.replace('-', ' ')}\n{text}")
    return entries, missing, handoff
