"""Localhost dashboard for the review experiment queue. Run: python scripts/kbs/review_dashboard.py  -> http://localhost:8765"""
import html, json, re, subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS, OUT = ROOT / "logs" / "kbs", ROOT / "outputs" / "kbs" / "review"
STEPS = ["seeds", "adam", "t5clean", "judge", "e2e", "img", "asr", "exp18c", "muril", "asrbn"]
CUTOFF = "[2026-12-24 18:05"  # earlier queue-log lines are from aborted attempts


def tail(p, n=4000):
    try:
        b = p.read_bytes()[-n:].decode("utf-8", "replace")
    except OSError:
        return ""
    return b.replace("\r", "\n")


def status():
    q = [l for l in tail(LOGS / "review_queue.log", 200000).splitlines() if l[:17] >= CUTOFF[:17]]
    rows, done = [], 0
    for s in STEPS:
        m = [l for l in q if re.search(rf"(START|END  ) {s}( |$)", l)]
        last = m[-1] if m else ""
        st = ("DONE" if f"END   {s} (exit 0)" in last else "FAILED" if f"END   {s}" in last
              else "RUNNING" if f"START {s}" in last else "waiting")
        done += st == "DONE"
        lines = [l for l in tail(LOGS / f"review_{s}.log").splitlines() if l.strip()]
        tests = [l for l in tail(LOGS / f"review_{s}.log", 400000).splitlines() if "TEST" in l]
        rows.append((s, st, lines[-1][:160] if lines and st in ("RUNNING", "FAILED") else "", tests[-12:]))
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        gpu = "n/a"
    seeds = len(list(OUT.glob("review_seeds_*.json")))
    return rows, done, gpu, seeds


PAGE = """<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=15>
<title>KrishokAI review queue</title><style>
body{{font:14px system-ui;margin:24px;background:#0f1115;color:#e6e6e6}} h1{{font-size:20px}}
.bar{{height:14px;background:#2a2e37;border-radius:7px;overflow:hidden;width:420px}} .bar div{{height:100%;background:#3fb950}}
table{{border-collapse:collapse;margin-top:16px;width:100%}} td,th{{padding:8px;border-bottom:1px solid #2a2e37;text-align:left;vertical-align:top}}
.DONE{{color:#3fb950}} .RUNNING{{color:#e3b341}} .FAILED{{color:#f85149}} .waiting{{color:#8b949e}}
code{{font-size:12px;color:#c9d1d9;white-space:pre-wrap}}</style>
<h1>KrishokAI review queue</h1>
<p>{done}/{n} steps done ({pct}%) &nbsp;·&nbsp; seed runs {seeds}/10 &nbsp;·&nbsp; GPU (util, used, total): {gpu}</p>
<div class=bar><div style="width:{pct}%"></div></div>
<table><tr><th>Step</th><th>Status</th><th>Latest line / test results</th></tr>{rows}</table>
<p style="color:#8b949e">Auto-refreshes every 15 s.</p>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        rows, done, gpu, seeds = status()
        tr = "".join(f"<tr><td>{s}</td><td class={st}>{st}</td><td><code>{html.escape(l)}"
                     f"{chr(10) + html.escape(chr(10).join(t)) if t else ''}</code></td></tr>" for s, st, l, t in rows)
        body = PAGE.format(done=done, n=len(STEPS), pct=done * 100 // len(STEPS), seeds=seeds, gpu=html.escape(gpu), rows=tr).encode()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
