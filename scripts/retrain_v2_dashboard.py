"""Local read-only dashboard for retrain campaign v2 (_retrain_v2/)."""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "retrain_campaign_2026-11-29.md"


def data_root() -> Path:
    r = os.environ.get("MARINEX_DATA_ROOT", "").strip()
    return Path(r).expanduser() if r else Path.home() / "marinex_data"


def rv2_dir() -> Path:
    return data_root() / "_retrain_v2"


def _tail(path: Path, n: int = 40) -> list:
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n:]
    except OSError:
        return []


def _pid_alive(pid: int) -> bool:
    try:
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if h:
            ctypes.windll.kernel32.CloseHandle(h)
            return True
    except Exception:
        pass
    return False


def status() -> dict:
    d = rv2_dir()
    d.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in ("sanity_gate", "phase0", "train"):
        pidf = d / ("%s.pid" % name)
        logf = d / ("%s.log" % name)
        pid = 0
        alive = False
        if pidf.exists():
            try:
                pid = int(pidf.read_text(encoding="utf-8").strip())
                alive = _pid_alive(pid)
            except ValueError:
                pass
        jobs.append({
            "name": name,
            "pid": pid,
            "alive": alive,
            "log": str(logf),
            "log_tail": _tail(logf, 30),
            "log_bytes": logf.stat().st_size if logf.exists() else 0,
        })
    runs = []
    exp_root = ROOT / "experiments" / "real_s1"
    for p in sorted(exp_root.glob("v2_*")):
        ck = p / "checkpoints" / "checkpoint_last.pt"
        runs.append({
            "id": p.name,
            "has_checkpoint": ck.exists(),
            "metrics_mtime": (p / "metrics.json").stat().st_mtime if (p / "metrics.json").exists() else None,
        })
    refs = list(d.glob("v2_ref_*"))
    free_gb = shutil.disk_usage(d).free / (1024 ** 3)
    rep_excerpt = ""
    if REPORT.exists():
        rep_excerpt = "\n".join(REPORT.read_text(encoding="utf-8", errors="replace").splitlines()[:35])
    return {
        "track": "retrain_v2",
        "ts": datetime.now(timezone.utc).isoformat(),
        "data_root": str(d),
        "disk_free_gb": round(free_gb, 2),
        "jobs": jobs,
        "v2_experiments": runs,
        "eval_outputs": [x.name for x in refs],
        "report_path": str(REPORT),
        "report_excerpt": rep_excerpt,
    }


PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>MARINeX retrain v2</title>
<style>
body{font-family:system-ui;margin:1rem;background:#0f1115;color:#e6e8eb}
.card{background:#171a21;border:1px solid #2a2f3a;border-radius:8px;padding:12px;margin:8px 0}
pre{white-space:pre-wrap;font-size:12px;color:#98a2b3}
h1{font-size:1.2rem} .ok{color:#32d583}.bad{color:#f97066}
</style></head><body>
<h1>Retrain campaign v2</h1>
<div id="meta" class="card">loading…</div>
<div id="jobs" class="card"></div>
<div id="runs" class="card"></div>
<div id="log" class="card"><b>Log tail</b><pre id="tail"></pre></div>
<script>
async function tick(){
  const r=await fetch('/api/status'); const d=await r.json();
  $('meta').innerHTML=`<b>Disk</b> ${d.disk_free_gb} GB free · <b>Updated</b> ${d.ts}`;
  $('jobs').innerHTML='<b>Jobs</b><br>'+d.jobs.map(j=>
    `${j.name}: pid ${j.pid} <span class="${j.alive?'ok':'bad'}">${j.alive?'alive':'stopped'}</span> · log ${j.log_bytes} B`).join('<br>');
  $('runs').innerHTML='<b>v2 runs</b><br>'+(d.v2_experiments.length?d.v2_experiments.map(x=>x.id+(x.has_checkpoint?' ✓ckpt':'')).join(', '):'(none yet)');
  const sg=d.jobs.find(x=>x.name==='sanity_gate');
  $('tail').textContent=sg&&sg.log_tail?sg.log_tail.join('\\n'):'(no log yet — eval still starting)';
}
function $(id){return document.getElementById(id)}
setInterval(tick,3000); tick();
</script></body></html>"""


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8767)
    args = ap.parse_args()

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="text/plain"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.startswith("/api/status"):
                self._send(200, json.dumps(status(), default=str).encode(), "application/json")
            elif self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), H)
    print("retrain v2 dashboard http://127.0.0.1:%d/" % args.port, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()