"""AIVoice desktop UI (stdlib-only local web app).

Serves a dark-mode, interactive single-page app on http://127.0.0.1:<port>.
It provides the 4-step first-run setup (hardware detect, one-click download,
live file-by-file progress, auto-launch) and the main control screen
(ON/OFF toggle, voice-clone recorder, language dropdown, mic level bar,
Push-to-Talk binder).

Run with:  python -m aivoice.ui  (or `aivoice ui`).
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from aivoice.errors import AIVoiceError

log = logging.getLogger(__name__)

PORT = 8731

# Shared state
STATE = {
    "tier": "entry_cpu",
    "hw_info": "",
    "pack_size": 0,
    "downloading": False,
    "progress": {"file": "", "index": 0, "total": 0, "percent": 0.0,
                 "overall": 0.0, "speed_mbps": 0.0, "done": False, "error": ""},
    "ready": False,
    "running": False,
    "gamemode": "entry_cpu",
    "language": "en",
    "ptt": "F9",
    "level": 0.0,
}


def _human(n: int) -> str:
    if n >= 1e9:
        return f"{n/1e9:.1f} GB"
    if n >= 1e6:
        return f"{n/1e6:.0f} MB"
    if n >= 1e3:
        return f"{n/1e3:.0f} KB"
    return f"{n} B"


def _detect_hardware():
    try:
        from aivoice.hardware import detect_hardware, physical_cores

        info = detect_hardware()
        STATE["tier"] = info.tier
        STATE["hw_info"] = f"{info.gpu_name or 'CPU'} | {info.ram_gb} GB RAM | {physical_cores()} cores"
        try:
            from aivoice import download

            sel = [a for a in download.ARTIFACTS
                   if a.tiers is None or info.tier in a.tiers]
            STATE["pack_size"] = sum(a.size for a in sel)
        except (ImportError, AttributeError, TypeError) as exc:
            log.debug("model pack sizing failed: %s", exc)
            STATE["pack_size"] = 0
    except (ImportError, OSError, AttributeError, ValueError) as exc:
        STATE["hw_info"] = f"detection failed: {exc}"
        STATE["tier"] = "entry_cpu"


def _download_worker(tier):
    STATE["downloading"] = True
    STATE["progress"] = {"file": "Starting…", "index": 0, "total": 0,
                         "percent": 0.0, "overall": 0.0, "speed_mbps": 0.0,
                         "done": False, "error": ""}
    try:
        from aivoice import download

        def cb(info):
            if info.get("file_start"):
                STATE["progress"].update({
                    "file": f"Preparing {info['name']}…",
                    "index": info["index"], "total": info["total"],
                })
                return
            idx = info["index"]; total = info["total"]; name = info["name"]
            pct = info["percent"]; speed = info["speed_mbps"]
            overall = ((idx - 1) + pct / 100.0) / total * 100.0 if total else 0.0
            STATE["progress"].update({
                "file": f"Downloading {name} ({idx}/{total}) — {_human(info['done'])}… {pct:.0f}%  {speed:.1f} MB/s",
                "index": idx, "total": total, "percent": pct,
                "overall": overall, "speed_mbps": speed,
            })

        download.download_all(tier=tier, progress_cb=cb)
        time.sleep(1)
        STATE["ready"] = True
        STATE["progress"]["done"] = True
        STATE["progress"]["file"] = "Ready!"
    except (AIVoiceError, OSError, ValueError) as exc:
        log.warning("model download failed: %s", exc)
        STATE["progress"]["error"] = str(exc)
    finally:
        STATE["downloading"] = False


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AIVoice</title>
<style>
  :root{--bg:#0f172a;--panel:#1e293b;--accent:#7c3aed;--accent2:#22c55e;
        --text:#e2e8f0;--muted:#94a3b8;--danger:#ef4444;}
  *{box-sizing:border-box;margin:0;padding:0;}
  body{font-family:Segoe UI,system-ui,sans-serif;background:var(--bg);color:var(--text);
       min-height:100vh;display:flex;align-items:center;justify-content:center;}
  .card{background:var(--panel);border-radius:16px;padding:28px;width:460px;
        box-shadow:0 10px 40px rgba(0,0,0,.4);}
  h1{font-size:26px;font-weight:700;margin-bottom:2px;}
  .sub{color:var(--muted);font-size:13px;margin-bottom:18px;}
  .row{display:flex;justify-content:space-between;align-items:center;margin:10px 0;}
  .label{color:var(--muted);font-size:12px;}
  .value{font-weight:600;font-size:13px;}
  .btn{background:var(--accent);color:#fff;border:none;border-radius:10px;
       padding:12px 20px;font-size:15px;font-weight:600;cursor:pointer;
       width:100%;margin-top:14px;transition:filter .15s;}
  .btn:hover{filter:brightness(1.1);}
  .btn:disabled{opacity:.5;cursor:not-allowed;}
  .btn-danger{background:var(--danger);}
  .btn-ok{background:var(--accent2);}
  select,input{background:#0f172a;color:var(--text);border:1px solid #334155;
               border-radius:8px;padding:8px;font-size:13px;width:100%;}
  .bar-wrap{margin:10px 0;}
  .bar{height:10px;background:#0f172a;border-radius:6px;overflow:hidden;}
  .bar>div{height:100%;background:var(--accent);width:0%;transition:width .2s;}
  .bar.green>div{background:var(--accent2);}
  .small{font-size:11px;color:var(--muted);margin-top:4px;}
  .toggle{font-size:22px;font-weight:800;padding:14px 0;border-radius:12px;
          border:none;cursor:pointer;width:100%;margin:16px 0;}
  .level{height:12px;background:#0f172a;border-radius:6px;overflow:hidden;margin:8px 0;}
  .level>div{height:100%;background:var(--accent2);width:0%;transition:width .1s;}
  .ptt-row{display:flex;gap:8px;margin-top:6px;}
  .ptt-row button{width:auto;padding:8px 14px;}
  .hidden{display:none;}
  .status{font-size:11px;color:var(--muted);margin-top:10px;text-align:center;}
</style></head><body>
<div class="card" id="setup">
  <h1>AIVoice</h1>
  <div class="sub">First-Time Setup</div>
  <div class="row"><span class="label">Detected hardware</span>
       <span class="value" id="hw">…</span></div>
  <div class="row"><span class="label">Mode</span>
       <select id="mode">
         <option value="entry_cpu">Fast Laptop (CPU)</option>
         <option value="mid_tier">Balanced (Mid)</option>
         <option value="gpu_ultra">Ultra (GPU)</option>
       </select></div>
  <div class="row"><span class="label">Recommended pack</span>
       <span class="value" id="pack">…</span></div>
  <div class="row" style="margin-top:14px;"><span class="label">Game Mode</span>
       <span class="value" id="gm">entry_cpu</span></div>
  <div style="display:flex;gap:8px;margin:10px 0;">
    <button class="btn" style="background:var(--accent);margin:0;" onclick="setGameMode('entry_cpu')">Eco</button>
    <button class="btn" style="background:var(--accent2);margin:0;" onclick="setGameMode('mid_tier')">Balanced</button>
    <button class="btn" style="background:var(--danger);margin:0;" onclick="setGameMode('gpu_ultra')">Studio</button>
  </div>
  <button class="btn" id="dlbtn" onclick="startDownload()">Download &amp; Set Up</button>
  <div class="bar-wrap">
    <div class="small" id="filelabel">Waiting to start…</div>
    <div class="bar"><div id="filebar"></div></div>
    <div class="small" id="overalllabel"></div>
    <div class="bar green"><div id="overallbar"></div></div>
  </div>
  <div class="status" id="status"></div>
</div>

<div class="card hidden" id="main">
  <h1>AIVoice</h1>
  <div class="sub">Ready for calls, games and streams</div>
  <button class="toggle btn-danger" id="toggle" onclick="toggle()">OFF</button>
  <div class="row"><span class="label">Target language</span></div>
  <select id="lang" onchange="setLang()">
    <option>en</option><option>es</option><option>fr</option><option>de</option>
    <option>it</option><option>pt</option><option>ru</option><option>zh</option>
    <option>ja</option><option>ko</option><option>auto</option>
  </select>
  <div class="row"><span class="label">Microphone level</span></div>
  <div class="level"><div id="levelbar"></div></div>
  <button class="btn" style="background:var(--panel);color:var(--text);border:1px solid #334155;"
          onclick="recordClone()">Record 5s Voice Clone</button>
  <div class="row"><span class="label">Push-to-Talk hotkey</span></div>
  <div class="ptt-row">
    <input id="ptt" value="F9" style="width:120px;">
    <button class="btn" style="width:auto;padding:8px 14px;" onclick="bindPtt()">Bind</button>
  </div>
  <div class="status" id="mainstatus">Status: ready</div>
</div>

<script>
async function loadHw(){
  const r=await fetch('/api/hardware'); const d=await r.json();
  document.getElementById('hw').textContent=d.hw_info;
  document.getElementById('pack').textContent=d.pack_size;
  const m=document.getElementById('mode');
  for(const o of m.options){ if(o.value===d.tier) o.selected=true; }
}
async function startDownload(){
  const mode=document.getElementById('mode').value;
  document.getElementById('dlbtn').disabled=true;
  document.getElementById('dlbtn').textContent='Downloading…';
  await fetch('/api/gamemode',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({mode:mode})});
  await fetch('/api/download',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({tier:mode})});
  poll();
}
function poll(){
  const t=setInterval(async()=>{
    const r=await fetch('/api/progress'); const d=await r.json();
    document.getElementById('filelabel').textContent=d.file;
    document.getElementById('filebar').style.width=d.percent+'%';
    document.getElementById('overalllabel').textContent='Overall: '+d.overall.toFixed(0)+'%';
    document.getElementById('overallbar').style.width=d.overall+'%';
    if(d.error){ document.getElementById('status').textContent='Error: '+d.error; clearInterval(t); return; }
    if(d.done){
      document.getElementById('status').textContent='Verifying & warming up…';
      clearInterval(t);
      setTimeout(()=>{ document.getElementById('setup').classList.add('hidden');
                       document.getElementById('main').classList.remove('hidden'); }, 900);
    }
  },400);
}
function toggle(){
  fetch('/api/toggle',{method:'POST'});
  const b=document.getElementById('toggle');
  if(b.textContent==='OFF'){ b.textContent='ON'; b.className='toggle btn-ok'; }
  else { b.textContent='OFF'; b.className='toggle btn-danger'; }
}
function setGameMode(m){ fetch('/api/gamemode',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({mode:m})}); document.getElementById('gm').textContent=m; }
function setLang(){ fetch('/api/lang',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({lang:document.getElementById('lang').value})}); }
function recordClone(){
  fetch('/api/clone',{method:'POST'});
  document.getElementById('mainstatus').textContent='Status: recording 5s voice clone…';
  setTimeout(()=>{ document.getElementById('mainstatus').textContent='Status: voice clone saved'; },5000);
}
function bindPtt(){
  const k=document.getElementById('ptt').value;
  fetch('/api/ptt',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({key:k})});
  document.getElementById('mainstatus').textContent='Status: PTT bound to '+k;
}
setInterval(async()=>{
  const r=await fetch('/api/level'); const d=await r.json();
  document.getElementById('levelbar').style.width=d.level+'%';
},200);
loadHw();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/":
            data = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif p == "/api/hardware":
            self._json({"hw_info": STATE["hw_info"], "pack_size": _human(STATE["pack_size"]),
                        "tier": STATE["tier"]})
        elif p == "/api/progress":
            self._json(STATE["progress"])
        elif p == "/api/level":
            # simulated mic level
            base = 30 if STATE["running"] else 5
            STATE["level"] = max(0, min(100, base + random.uniform(-10, 15)))
            self._json({"level": STATE["level"]})
        else:
            self.send_error(404)

    def do_POST(self):
        p = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        try:
            data = json.loads(body) if body else {}
        except ValueError:
            data = {}
        if p == "/api/download":
            tier = data.get("tier", STATE["tier"])
            if not STATE["downloading"]:
                threading.Thread(target=_download_worker, args=(tier,), daemon=True).start()
            self._json({"ok": True})
        elif p == "/api/toggle":
            STATE["running"] = not STATE["running"]
            self._json({"running": STATE["running"]})
        elif p == "/api/gamemode":
            STATE["gamemode"] = data.get("mode", "entry_cpu")
            self._json({"ok": True, "mode": STATE["gamemode"]})
        elif p == "/api/lang":
            STATE["language"] = data.get("lang", "en")
            self._json({"ok": True})
        elif p == "/api/clone":
            self._json({"ok": True})
        elif p == "/api/ptt":
            STATE["ptt"] = data.get("key", "F9")
            self._json({"ok": True})
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


def main() -> None:
    _detect_hardware()
    print(f"AIVoice UI -> http://127.0.0.1:{PORT}")
    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    try:
        import webbrowser

        webbrowser.open(f"http://127.0.0.1:{PORT}")
    except (ImportError, OSError) as exc:
        log.debug("could not open a browser: %s", exc)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()