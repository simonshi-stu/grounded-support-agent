"""Compare "all entries in the prompt" with "only the closest entries". Calls DeepSeek, so it costs money.

    python eval/run_eval.py --modes full              one mode, no extra packages
    python eval/run_eval.py --modes full search       both; search needs sentence-transformers
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from agent import knowledge  # noqa: E402
from agent.core import Agent, Session  # noqa: E402
from agent.llm import chat_json, settings  # noqa: E402

# USD per million tokens: deepseek-flash, off-peak, December 2026. Check the current price list before relying on it.
PRICE = {"hit": 0.003, "miss": 0.15, "out": 0.60}


def grade(case: dict, action: str, reply: str) -> list[str]:
    bad = [] if action in case["actions"] else [f"action {action}, expected {'/'.join(case['actions'])}"]
    if case["any"] and not any(x in reply for x in case["any"]):
        bad.append("missing: " + " or ".join(case["any"]))
    return bad + [f"must not appear: {x}" for x in case["none"] if x in reply]


def run(search, case):
    use = {"hit": 0, "miss": 0, "out": 0}

    def count(u):
        hit = u.get("prompt_cache_hit_tokens", 0)
        use["hit"] += hit
        use["miss"] += u.get("prompt_tokens", 0) - hit
        use["out"] += u.get("completion_tokens", 0)
    ses, t0 = Session(), time.time()
    for text in case["turns"]:
        r = Agent(llm=partial(chat_json, on_usage=count), search=search).handle(ses, text)
    bad = [r.reason] if r.reason.startswith("system:") else grade(case, r.action, r.reply)
    return {"turns": case["turns"], "action": r.action, "reply": r.reply, "used": [s["id"] for s in r.sources],
            "checks": r.checks, "problems": bad, "seconds": round(time.time() - t0, 1), **use}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["full"], choices=["full", "search"])
    ap.add_argument("--limit", type=int, help="only the first N questions")
    args = ap.parse_args()
    if not settings()["DEEPSEEK_API_KEY"]:
        sys.exit("DEEPSEEK_API_KEY is empty, see .env.example")
    cases = json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))[:args.limit]
    search = None
    if "search" in args.modes:
        from agent.retrieve import Retriever, Vectors
        entries = knowledge.load()[0]
        retriever, lock = Retriever(entries, [Vectors({i: t for i, (_, t) in entries.items()})]), threading.Lock()

        def search(q):
            with lock:
                return retriever.search(q)
    rows = {}
    for mode in args.modes:
        with ThreadPoolExecutor(8) as ex:
            rows[mode] = list(ex.map(partial(run, search if mode == "search" else None), cases))
    print("| mode | passed | input tokens (cached) | output tokens | USD per question |\n|---|---|---|---|---|")
    for mode, rs in rows.items():
        avg = {k: sum(r[k] for r in rs) / len(rs) for k in PRICE}
        print(f"| {mode} | {sum(not r['problems'] for r in rs)}/{len(rs)} | {avg['hit'] + avg['miss']:.0f} ({avg['hit']:.0f}) "
              f"| {avg['out']:.0f} | {sum(avg[k] * p for k, p in PRICE.items()) / 1e6:.6f} |")
    for mode, rs in rows.items():
        for r in rs:
            if r["problems"]:
                print(f"- {mode}: {' -> '.join(r['turns'])} | {'; '.join(r['problems'])} | {r['reply']!r}")
    out = ROOT / "data" / "eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"All replies: {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
