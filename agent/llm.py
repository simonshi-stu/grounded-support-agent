"""DeepSeek client. The key is read from .env on every request, so you can edit it without a restart."""
from __future__ import annotations
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class LLMError(Exception):
    pass


def settings() -> dict:
    out = {"DEEPSEEK_API_KEY": "", "DEEPSEEK_MODEL": "deepseek-flash", "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
           "SUPPORT_MODE": "full"}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() in out and v.strip():
                out[k.strip()] = v.strip().strip("\"'")
    return out


def chat_json(messages: list[dict], max_tokens: int = 1500, on_usage=None) -> dict:
    """Ask for one JSON object. on_usage receives the token counts of every billed response."""
    s = settings()
    if not s["DEEPSEEK_API_KEY"]:
        raise LLMError("DEEPSEEK_API_KEY is empty")
    body = json.dumps({"model": s["DEEPSEEK_MODEL"], "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                       "response_format": {"type": "json_object"}, "thinking": {"type": "disabled"}}).encode()
    err = "unknown error"
    for i in range(3):
        if i:
            time.sleep(i * 1.5)
        req = urllib.request.Request(s["DEEPSEEK_BASE_URL"].rstrip("/") + "/chat/completions", body,
                                     {"Content-Type": "application/json", "Authorization": "Bearer " + s["DEEPSEEK_API_KEY"]})
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                answer = json.load(r)
            if on_usage:
                on_usage(answer.get("usage") or {})
            data = json.loads(answer["choices"][0]["message"]["content"])
            if isinstance(data, dict):
                return data
            err = "the model did not return a JSON object"
        except urllib.error.HTTPError as e:
            err = {401: "wrong API key", 402: "no balance left"}.get(e.code, f"HTTP {e.code}")
            if e.code not in (429, 500, 502, 503):
                break
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            err = f"connection or parsing failed ({type(e).__name__})"
    raise LLMError(err)
