"""Check knowledge/*.csv and write build/kb.sqlite. On any error nothing is written.

Run: python scripts/build_kb.py
"""
import csv
import os
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent.rules import BANNED, MODELS  # noqa: E402

KEYS = {"facts": ("model", "field"), "faq": ("id",), "prices": ("model", "min_qty"), "policies": ("key",), "handoff_rules": ("trigger",)}
SHOWN = {"facts": "value", "faq": "answer", "policies": "value"}  # columns a customer may see


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def validate(tables: dict[str, list[dict]], root: Path = ROOT) -> list[str]:
    err = []
    for name, key in KEYS.items():
        seen = set()
        for r in tables[name]:
            k = ".".join(r[x] or "" for x in key)
            where = f"{name} {k}"
            if None in r or None in r.values():
                err.append(f"{where}: wrong number of columns, check the quotes and commas")
                continue
            if k in seen:
                err.append(f"{where}: appears twice")
            seen.add(k)
            if name == "handoff_rules":
                continue
            if r["status"] not in ("ok", "pending"):
                err.append(f"{where}: status must be ok or pending")
            if r.get("model") and r["model"] not in (*MODELS, "COMPANY"):
                err.append(f"{where}: model is not listed in company.json")
            if r["status"] != "ok":
                continue
            text = r.get(SHOWN.get(name, ""), "")
            if name in SHOWN and not text:
                err.append(f"{where}: marked ok but empty")
            if BANNED.search(text):
                err.append(f"{where}: contains a banned word")
            if name == "facts":
                src = root / r["source"]
                if not r["source"] or not src.is_file():
                    err.append(f"{where}: source file not found")
                elif not r["evidence"] or norm(r["evidence"]) not in norm(src.read_text(encoding="utf-8")):
                    err.append(f"{where}: evidence is not in {r['source']}")
            if name == "prices":
                try:
                    if float(r["unit_price"]) <= 0:
                        err.append(f"{where}: price must be above 0")
                    if date.fromisoformat(r["valid_until"]) < date.today():
                        err.append(f"{where}: price has expired")
                except ValueError:
                    err.append(f"{where}: fix unit_price or valid_until (YYYY-MM-DD)")
                if not r["currency"] or not r["trade_term"]:
                    err.append(f"{where}: currency or trade term is empty")
    return err


def main() -> int:
    tables = {}
    for name in KEYS:
        with open(ROOT / "knowledge" / f"{name}.csv", encoding="utf-8-sig", newline="") as f:
            tables[name] = list(csv.DictReader(f))
    err = validate(tables)
    if err:
        print("Not built:", *err, sep="\n- ")
        return 1
    out = ROOT / "build"
    out.mkdir(exist_ok=True)
    tmp = out / "kb.tmp.sqlite"
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    for name, rows in tables.items():
        cols = list(rows[0])
        db.execute("CREATE TABLE %s (%s)" % (name, ",".join('"%s"' % c for c in cols)))
        db.executemany("INSERT INTO %s VALUES (%s)" % (name, ",".join("?" * len(cols))), [[r[c] for c in cols] for r in rows])
    # The agent reads values only through these views, so pending values never reach the prompt.
    db.execute("CREATE VIEW ok_facts AS SELECT model,field,value FROM facts WHERE status='ok'")
    db.execute("CREATE VIEW ok_faq AS SELECT id,model,questions,answer FROM faq WHERE status='ok'")
    db.execute("CREATE VIEW ok_prices AS SELECT model,CAST(min_qty AS INT) min_qty,CAST(NULLIF(max_qty,'') AS INT) max_qty,"
               "unit_price,currency,trade_term,valid_until FROM prices WHERE status='ok' AND valid_until>=date('now','localtime')")
    db.execute("CREATE VIEW ok_policies AS SELECT key,value FROM policies WHERE status='ok'")
    db.commit()
    db.close()
    os.replace(tmp, out / "kb.sqlite")
    for name in ("facts", "faq", "prices", "policies"):
        ok = sum(r["status"] == "ok" for r in tables[name])
        print(f"{name}: {ok} ok, {len(tables[name]) - ok} pending")
    return 0


if __name__ == "__main__":
    sys.exit(main())
