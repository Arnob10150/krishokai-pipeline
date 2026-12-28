"""
Live status server for the KBS experiment queue.

Serves a dashboard at http://127.0.0.1:8777 that polls /api/status every few
seconds. Reads only the log and result files the experiments already write, so
it never interferes with the running jobs.

    python scripts/kbs/status_server.py [port]
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs" / "kbs"
OUT = ROOT / "outputs" / "kbs"
FIG = ROOT / "release" / "kbs_manuscript" / "figures"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8777

STEPS = ["optimizers", "ablation", "optuna", "pso", "t5", "imgtrain", "imgeval",
         "gradcam", "backbones", "rag", "stats"]
STEP_LABEL = {
    "optimizers": "Optimizer study (8 optimizers)",
    "ablation": "Head ablation (7 variants)",
    "optuna": "Optuna-TPE search (20 trials + retrain)",
    "pso": "Particle swarm search (20 evals + retrain)",
    "t5": "BanglaT5, 50 epochs + early stop",
    "imgtrain": "EfficientNet-B0 + MobileNetV3 training",
    "imgeval": "Vision test evaluation (3 models)",
    "gradcam": "Grad-CAM / Grad-CAM++ explanations",
    "backbones": "Base-model study (8 encoders)",
    "rag": "Retrieval depth sweep (7 values of k)",
    "stats": "Statistical tests + deployed-model rescoring",
}
# rough total work per step, for the progress bar
STEP_UNITS = {"optimizers": 8 * 6, "ablation": 7 * 6, "optuna": 20 * 4 + 14, "pso": 20 * 4 + 14,
              "t5": 50, "imgtrain": 12, "imgeval": 3, "gradcam": 8, "backbones": 8 * 6,
              "rag": 28, "stats": 6}

EP_RE = re.compile(r"\[([\w\- .()+]+) ep(\d+)\].*?wF1=([\d.]+)")
T5_RE = re.compile(r"\[t5_50ep ep(\d+)\] loss=([\d.]+) vloss=([\d.]+) valBLEU=([\d.]+)")
TEST_RE = re.compile(r"\[([\w\- .()+]+)\] TEST acc=([\d.]+) mF1=([\d.]+) kappa=([\d.]+)")
IMG_RE = re.compile(r"\[([\w\-]+) ep(\d+)\] loss=([\d.]+) val_acc=([\d.]+) val_f1=([\d.]+)")
RAG_RE = re.compile(r"k=\s*(\d+) (\w+)\s+P=([\d.]+) R=([\d.]+) F1=([\d.]+)")
PSO_RE = re.compile(r"=== PSO iter (\d+): gbest=([\d.]+)")
TRIAL_RE = re.compile(r"Trial (\d+) finished with value: ([\d.]+)")


def tail(path: Path, n=4000):
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-n * 120:]
    except OSError:
        return ""


def queue_state():
    log = LOGS / "queue.log"
    started, ended = {}, {}
    for line in tail(log).splitlines():
        m = re.match(r"\[(\d\d:\d\d:\d\d)\] (START|END)\s+(\w+)", line)
        if m:
            (started if m.group(2) == "START" else ended)[m.group(3)] = m.group(1)
    return started, ended


def gpu():
    try:
        q = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().split(", ")
        return {"util": float(out[0]), "mem_used": float(out[1]), "mem_total": float(out[2]),
                "temp": float(out[3]), "power": float(out[4])}
    except Exception:
        return None


def collect():
    started, ended = queue_state()
    steps = []
    for s in STEPS:
        log = LOGS / f"{s}.log"
        txt = tail(log)
        done_units, detail, last = 0, "", ""
        if s in ("optimizers", "ablation", "backbones", "optuna", "pso"):
            eps = EP_RE.findall(txt)
            done_units = len(eps)
            if eps:
                last = f"{eps[-1][0]} epoch {eps[-1][1]}, val wF1 {float(eps[-1][2]):.4f}"
        elif s == "t5":
            eps = T5_RE.findall(txt)
            done_units = len(eps)
            if eps:
                last = f"epoch {eps[-1][0]}, loss {eps[-1][1]}, val BLEU {eps[-1][3]}"
        elif s == "imgtrain":
            eps = IMG_RE.findall(txt)
            done_units = len(eps)
            if eps:
                last = f"{eps[-1][0]} epoch {eps[-1][1]}, val acc {float(eps[-1][3]):.4f}"
        elif s == "rag":
            rows = RAG_RE.findall(txt)
            done_units = len(rows)
            if rows:
                last = f"k={rows[-1][0]} {rows[-1][1]}, context F1 {float(rows[-1][4])*100:.2f}%"
        else:
            last = txt.strip().splitlines()[-1][:120] if txt.strip() else ""
            done_units = STEP_UNITS.get(s, 1) if s in ended else 0
        # A step is only "done" if it also produced its result file: the queue
        # log records END even for a crashed step.
        RESULT = {"t5": OUT / "t5_50ep_summary.json", "optuna": OUT / "optuna_summary.json",
                  "pso": OUT / "pso_summary.json", "rag": OUT / "rag_k_sweep.csv",
                  "imgeval": OUT / "image" / "image_models_summary.json",
                  "stats": OUT / "stats_model_families.json"}
        ok = RESULT[s].exists() if s in RESULT else True
        finished = s in ended and ok
        if finished:
            done_units = STEP_UNITS.get(s, 1)
        state = "done" if finished else ("running" if s in started else "queued")
        if s in ended and not ok:
            state, err_note = "running", True
        err = "Traceback" in txt or "!! " in txt or "fatal exception" in txt
        steps.append({"id": s, "label": STEP_LABEL[s], "state": state, "error": err,
                      "pct": min(100, round(100 * done_units / max(1, STEP_UNITS.get(s, 1)))),
                      "started": started.get(s, ""), "ended": ended.get(s, ""), "last": last})

    # finished model results, newest first
    results = []
    for s in ("optimizers", "ablation", "backbones"):
        for m in TEST_RE.finditer(tail(LOGS / f"{s}.log")):
            name = m.group(1).replace(f"{s}_", "").replace("_", " ")
            results.append({"family": s, "model": name, "acc": float(m.group(2)),
                            "f1": float(m.group(3)), "kappa": float(m.group(4))})
    # PSO / Optuna search progress
    search = {}
    pso = PSO_RE.findall(tail(LOGS / "pso.log"))
    if pso:
        search["pso"] = {"iter": int(pso[-1][0]) + 1, "gbest": float(pso[-1][1])}
    trials = TRIAL_RE.findall(tail(LOGS / "optuna.log"))
    if trials:
        search["optuna"] = {"trials": len(trials), "best": max(float(t[1]) for t in trials)}

    figs = sorted(p.name for p in FIG.glob("*.png"))
    tabs = sorted(p.name for p in (ROOT / "release/kbs_manuscript/tables").glob("tab_*.tex")
                  if p.stat().st_size > 40)
    return {"time": datetime.now().strftime("%H:%M:%S"), "steps": steps, "results": results,
            "search": search, "gpu": gpu(), "figures": figs, "tables": tabs,
            "artifacts": sorted(p.name for p in OUT.glob("*.json"))}


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>KrishokAI KBS experiment monitor</title>
<style>
:root{--bg:#fcfcfb;--fg:#0b0b0b;--mut:#52514e;--line:#e5e4df;--card:#fff;
--blue:#2a78d6;--green:#008300;--amber:#eda100;--red:#e34948;}
@media(prefers-color-scheme:dark){:root{--bg:#1a1a19;--fg:#fff;--mut:#c3c2b7;--line:#33322f;--card:#232322;--blue:#3987e5;--green:#3ea33e;--amber:#c98500;--red:#e66767;}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
.wrap{max-width:1000px;margin:0 auto;padding:24px 16px 60px}
h1{font-size:19px;margin:0 0 2px}.sub{color:var(--mut);font-size:12.5px;margin-bottom:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:14px}
.row{display:flex;align-items:center;gap:10px;padding:7px 0;border-bottom:1px solid var(--line)}
.row:last-child{border-bottom:none}
.dot{width:9px;height:9px;border-radius:50%;flex:none}
.done{background:var(--green)}.running{background:var(--blue);animation:p 1.4s infinite}
.queued{background:var(--line)}.err{background:var(--red)}
@keyframes p{0%,100%{opacity:1}50%{opacity:.3}}
.name{flex:none;width:250px;font-size:13px}
.bar{flex:1;height:7px;background:var(--line);border-radius:4px;overflow:hidden}
.fill{height:100%;background:var(--blue);border-radius:4px;transition:width .4s}
.fill.done{background:var(--green)}
.pct{width:42px;text-align:right;color:var(--mut);font-variant-numeric:tabular-nums;font-size:12px}
.last{color:var(--mut);font-size:11.5px;margin:-4px 0 4px 269px}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th{text-align:left;color:var(--mut);font-weight:500;padding:4px 6px;border-bottom:1px solid var(--line)}
td{padding:4px 6px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
td.n{text-align:right}tr.best td{font-weight:600}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);margin:0 0 10px}
.gpu{display:flex;gap:18px;flex-wrap:wrap;font-size:12.5px;color:var(--mut)}
.gpu b{color:var(--fg);font-weight:600}
.chips{display:flex;flex-wrap:wrap;gap:5px}
.chip{font-size:11px;background:var(--bg);border:1px solid var(--line);border-radius:20px;padding:2px 9px;color:var(--mut)}
@media(max-width:640px){.name{width:130px}.last{margin-left:0}}
</style></head><body><div class=wrap>
<h1>KrishokAI — Knowledge-Based Systems experiment queue</h1>
<div class=sub id=sub>connecting…</div>
<div class=card><h2>Pipeline</h2><div id=steps></div></div>
<div class=card><h2>GPU</h2><div class=gpu id=gpu></div></div>
<div class=card><h2>Finished test evaluations</h2><div id=res></div></div>
<div class=card><h2>Generated artifacts</h2><div class=chips id=art></div></div>
</div><script>
async function tick(){
 try{
  const d=await (await fetch('/api/status')).json();
  document.getElementById('sub').textContent='updated '+d.time+' · '+
    d.steps.filter(s=>s.state==='done').length+' of '+d.steps.length+' steps complete';
  document.getElementById('steps').innerHTML=d.steps.map(s=>{
   const cls=s.error?'err':s.state;
   return `<div class=row><span class="dot ${cls}"></span><span class=name>${s.label}</span>
     <span class=bar><span class="fill ${s.state==='done'?'done':''}" style="width:${s.pct}%"></span></span>
     <span class=pct>${s.state==='queued'?'—':s.pct+'%'}</span></div>`+
     (s.last?`<div class=last>${s.last}</div>`:'');}).join('');
  const g=d.gpu;
  document.getElementById('gpu').innerHTML=g?
   `<span>utilisation <b>${g.util}%</b></span><span>memory <b>${(g.mem_used/1024).toFixed(1)} / ${(g.mem_total/1024).toFixed(0)} GB</b></span>
    <span>temperature <b>${g.temp}°C</b></span><span>power <b>${g.power} W</b></span>`:'<span>not available</span>';
  const r=d.results;
  if(r.length){
   const best={};r.forEach(x=>{if(!best[x.family]||x.acc>best[x.family])best[x.family]=x.acc;});
   document.getElementById('res').innerHTML='<table><tr><th>Study</th><th>Variant</th>'+
    '<th class=n>Accuracy</th><th class=n>Macro-F1</th><th class=n>κ</th></tr>'+
    r.map(x=>`<tr class="${x.acc===best[x.family]?'best':''}"><td>${x.family}</td><td>${x.model}</td>
      <td class=n>${(x.acc*100).toFixed(2)}%</td><td class=n>${(x.f1*100).toFixed(2)}%</td>
      <td class=n>${x.kappa.toFixed(3)}</td></tr>`).join('')+'</table>';
  } else document.getElementById('res').innerHTML='<span style="color:var(--mut)">none yet</span>';
  document.getElementById('art').innerHTML=
    d.figures.map(f=>`<span class=chip>🖼 ${f}</span>`).join('')+
    d.tables.map(t=>`<span class=chip>▦ ${t}</span>`).join('');
 }catch(e){document.getElementById('sub').textContent='monitor offline — '+e;}
}
tick();setInterval(tick,5000);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/status"):
            body = json.dumps(collect()).encode()
            ctype = "application/json"
        else:
            body = PAGE.encode()
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"KBS monitor:  http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
