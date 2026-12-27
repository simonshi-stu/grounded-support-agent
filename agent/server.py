"""Local chat page, listens on 127.0.0.1 only. Run: python -m agent.server --open"""
from __future__ import annotations
import json
import sys
import threading
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import knowledge
from .core import Agent, Session
from .llm import ROOT, settings

PORT = 8765
HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
sessions, lock = {}, threading.Lock()
agent = Agent()


def make_agent() -> Agent:
    if settings()["SUPPORT_MODE"] != "search":
        return Agent()
    from .retrieve import Retriever, Vectors
    entries = knowledge.load()[0]
    return Agent(search=Retriever(entries, [Vectors({i: t for i, (_, t) in entries.items()})]).search)


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.headers.get("Host") not in HOSTS:
            return self.send(403, {"error": "forbidden"})
        if self.path == "/":
            return self.send(200, (ROOT / "web" / "index.html").read_bytes(), "text/html")
        if self.path == "/api/status":
            s = settings()
            return self.send(200, {"key": bool(s["DEEPSEEK_API_KEY"]), "model": s["DEEPSEEK_MODEL"],
                                   "mode": "search" if agent.search else "full"})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        # The Host and Content-Type checks stop other web pages from using this server.
        if self.headers.get("Host") not in HOSTS or "application/json" not in self.headers.get("Content-Type", ""):
            return self.send(403, {"error": "forbidden"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 20000:
                raise ValueError
            d = json.loads(self.rfile.read(n))
            sid, text = str(d["session"])[:64], str(d.get("text", "")).strip()
        except (ValueError, KeyError, TypeError):
            return self.send(400, {"error": "bad request"})
        with lock:
            ses, turn = sessions.setdefault(sid, (Session(), threading.Lock()))
        if self.path == "/api/resume":
            ses.paused = False
            return self.send(200, {"ok": True})
        if self.path != "/api/chat" or not text:
            return self.send(400, {"error": "bad request"})
        try:
            with turn:  # messages of one customer are answered in order
                r = asdict(agent.handle(ses, text))
        except Exception as e:  # never show program errors in the chat
            self.log_error("%r", e)
            return self.send(500, {"error": "server error, see the terminal"})
        self.send(200, {**r, "paused": ses.paused})

    def log_request(self, *a):
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows this keeps two programs off the same port


if __name__ == "__main__":
    if not knowledge.DB.exists():
        sys.exit("Run this first: python scripts/build_kb.py")
    agent = make_agent()
    url = f"http://127.0.0.1:{PORT}"
    try:
        srv = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit(f"Port {PORT} is in use. If the page is already running, open {url}")
    if "--open" in sys.argv:
        webbrowser.open(url)
    print(f"Running at {url} (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
