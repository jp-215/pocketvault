#!/usr/bin/env python3
"""PocketVault - a private, self-hosted photo vault with local multimodal RAG.

Everything runs on this host (a Jetson Orin): photos, thumbnails, the SQLite
vector index, and the models. The phone is a thin PWA client over Tailscale.

Pipeline (per uploaded photo, in a background worker):
  upload -> thumbnail (Pillow) -> llava DESCRIPTION + TEXT(OCR)
         -> nomic-embed vector -> SQLite

Features
  * Semantic search  : query text -> embed -> cosine over photo vectors
  * Ask (visual RAG) : question -> retrieve best photo -> llava answers from it
  * Similar photos   : nearest neighbours of any image
  * OCR field        : transcribed in-image text, searchable
  * EXIF capture date
  * HEIC ingest      : if the optional `pillow_heif` package is installed
  * WebDAV (browse)  : mount the vault read-only in the iOS Files app at /dav/
  * PWA              : installable, fullscreen, no URL bar

Stdlib + numpy + Pillow only (HEIC optional). Same-origin, bound to the tailnet
IP, no CORS, no cloud.

Run:
  python3 pocketvault.py --host 0.0.0.0 --port 8091
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import io
import json
import os
import re
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageDraw

# Optional HEIC/HEIF support (iPhone default format). Install once with:
#   python3 -m pip install pillow-heif      (needs pip; or apt install python3-pillow-heif)
try:
    import pillow_heif  # type: ignore
    pillow_heif.register_heif_opener()
    HEIC_OK = True
except Exception:  # noqa: BLE001
    HEIC_OK = False

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
VISION_MODEL = os.environ.get("PV_VISION_MODEL", "llava:7b")
EMBED_MODEL = os.environ.get("PV_EMBED_MODEL", "nomic-embed-text")
VAULT = os.environ.get("PV_VAULT", os.path.expanduser("~/.pocketvault"))
PHOTOS = os.path.join(VAULT, "photos")
THUMBS = os.path.join(VAULT, "thumbs")
APPDIR = os.path.join(VAULT, "app")
DB = os.path.join(VAULT, "index.db")
THUMB_MAX = 512  # long-edge px for thumbnails (also what we feed llava)

CAPTION_PROMPT = (
    "Look at this image and reply in EXACTLY this format, nothing else:\n"
    "DESCRIPTION: one detailed paragraph naming the main objects, the scene or "
    "setting, notable colors, and any people or activity.\n"
    "TEXT: transcribe ALL text visible in the image verbatim (signs, labels, "
    "screenshots, receipts, handwriting). If there is no text, write NONE."
)

_dblock = threading.Lock()


# ----------------------------- storage / db --------------------------------
def db():
    c = sqlite3.connect(DB, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def _columns(c, table):
    return {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}


def init_db():
    for d in (PHOTOS, THUMBS, APPDIR):
        os.makedirs(d, exist_ok=True)
    with db() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS photos(
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 sha TEXT UNIQUE,
                 orig_name TEXT,
                 ext TEXT,
                 w INTEGER, h INTEGER, bytes INTEGER,
                 created REAL, taken REAL,
                 caption TEXT, ocr TEXT,
                 embedding BLOB,
                 indexed INTEGER DEFAULT 0,
                 tries INTEGER DEFAULT 0,
                 error TEXT)"""
        )
        # lightweight migrations for older DBs
        cols = _columns(c, "photos")
        for col, ddl in (("ext", "ext TEXT"), ("taken", "taken REAL"),
                         ("ocr", "ocr TEXT"), ("tries", "tries INTEGER DEFAULT 0")):
            if col not in cols:
                c.execute(f"ALTER TABLE photos ADD COLUMN {ddl}")
        c.execute("CREATE INDEX IF NOT EXISTS ix_indexed ON photos(indexed)")
        # backfill ext for legacy rows from the file actually on disk
        for r in c.execute("SELECT id FROM photos WHERE ext IS NULL").fetchall():
            for fn in os.listdir(PHOTOS):
                if os.path.splitext(fn)[0] == str(r["id"]):
                    c.execute("UPDATE photos SET ext=? WHERE id=?",
                              (os.path.splitext(fn)[1], r["id"]))
                    break


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def exif_epoch(im) -> float | None:
    """Best-effort EXIF capture timestamp (seconds since epoch)."""
    try:
        ex = im.getexif()
        dt = None
        try:
            ifd = ex.get_ifd(0x8769)  # Exif sub-IFD
            dt = ifd.get(36867) or ifd.get(36868)  # DateTimeOriginal / Digitized
        except Exception:  # noqa: BLE001
            pass
        dt = dt or ex.get(306)  # DateTime
        if dt:
            return datetime.datetime.strptime(str(dt).strip(),
                                              "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:  # noqa: BLE001
        return None
    return None


def make_thumb(raw: bytes):
    """Return (jpeg_bytes, w, h, taken_epoch) or None if the image is undecodable."""
    try:
        im = Image.open(io.BytesIO(raw))
        taken = exif_epoch(im)
        im = im.convert("RGB")
    except Exception:  # noqa: BLE001
        return None
    w, h = im.size
    im.thumbnail((THUMB_MAX, THUMB_MAX))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return buf.getvalue(), w, h, taken


# ----------------------------- ollama calls --------------------------------
def _post(path: str, payload: dict, timeout: int):
    req = urllib.request.Request(
        f"{OLLAMA}{path}", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as up:
        return json.loads(up.read())


def llava_generate(prompt: str, jpeg: bytes | None = None, timeout: int = 600) -> str:
    payload = {"model": VISION_MODEL, "prompt": prompt, "stream": False}
    if jpeg is not None:
        payload["images"] = [base64.b64encode(jpeg).decode()]
    out = _post("/api/generate", payload, timeout=timeout)
    return (out.get("response") or "").strip()


def parse_caption(text: str):
    """Split llava's 'DESCRIPTION: ... TEXT: ...' reply into (caption, ocr).

    Robust to llava ignoring the format: the description never collapses to an
    empty string or a bare 'NONE' (it falls back to the whole reply), so a photo
    always gets *some* embeddable text.
    """
    raw = (text or "").strip()
    parts = re.split(r"(?im)^\s*TEXT\s*:\s*", raw, maxsplit=1)
    desc = re.sub(r"(?im)^\s*DESCRIPTION\s*:\s*", "", parts[0]).strip()
    ocr = parts[1].strip() if len(parts) == 2 else ""
    if ocr.upper().startswith("NONE"):
        ocr = ""
    if not desc or desc.upper().strip(". ") == "NONE":
        desc = re.sub(r"(?im)^\s*(DESCRIPTION|TEXT)\s*:\s*", "", raw).strip()
        if desc.upper().strip(". ") == "NONE":
            desc = ""
    return desc, ocr


def embed_text(text: str) -> np.ndarray:
    out = _post("/api/embeddings", {"model": EMBED_MODEL, "prompt": text}, timeout=120)
    v = np.asarray(out.get("embedding", []), dtype=np.float32)
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n  # L2-normalize so cosine == dot product
    return v


# ----------------------------- background indexer --------------------------
def indexer_loop():
    while True:
        pid = None
        try:
            with db() as c:
                row = c.execute(
                    "SELECT id FROM photos WHERE indexed=0 AND error IS NULL "
                    "ORDER BY id LIMIT 1"
                ).fetchone()
            if not row:
                time.sleep(2)
                continue
            pid = row["id"]
            with open(os.path.join(THUMBS, f"{pid}.jpg"), "rb") as f:
                thumb = f.read()
            desc, ocr = parse_caption(llava_generate(CAPTION_PROMPT, thumb))
            blob = desc + (("\n" + ocr) if ocr else "")
            vec = embed_text(blob if blob.strip() else "untitled photo")
            with _dblock, db() as c:
                c.execute(
                    "UPDATE photos SET caption=?, ocr=?, embedding=?, indexed=1 WHERE id=?",
                    (desc, ocr, vec.tobytes(), pid),
                )
            print(f"[index] photo {pid} done (desc {len(desc)}c, ocr {len(ocr)}c)", flush=True)
        except Exception as e:  # noqa: BLE001
            try:
                if pid is None:
                    raise RuntimeError("no pid")
                with _dblock, db() as c:
                    c.execute("UPDATE photos SET tries=tries+1 WHERE id=?", (pid,))
                    c.execute("UPDATE photos SET error=? WHERE id=? AND tries>=5",
                              (str(e)[:300], pid))
            except Exception:  # noqa: BLE001
                pass
            print(f"[index] error on {pid}: {e}", flush=True)
            time.sleep(3)


# ----------------------------- search / retrieval --------------------------
def _matrix():
    with db() as c:
        rows = c.execute(
            "SELECT id, caption, ocr, created, taken, embedding FROM photos "
            "WHERE indexed=1 AND embedding IS NOT NULL"
        ).fetchall()
    if not rows:
        return [], None
    mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    return rows, mat


def _pack(r, score=None):
    d = {"id": r["id"], "caption": r["caption"], "ocr": r["ocr"],
         "created": r["created"], "taken": r["taken"]}
    if score is not None:
        d["score"] = round(float(score), 3)
    return d


def search(query: str, k: int = 40):
    rows, mat = _matrix()
    if not rows:
        return []
    scores = mat @ embed_text(query)
    order = np.argsort(-scores)[:k]
    return [_pack(rows[int(i)], scores[int(i)]) for i in order]


def similar(pid: int, k: int = 24):
    rows, mat = _matrix()
    if not rows:
        return []
    idx = {r["id"]: n for n, r in enumerate(rows)}
    if pid not in idx:
        return []
    qv = mat[idx[pid]]
    scores = mat @ qv
    order = [int(i) for i in np.argsort(-scores) if rows[int(i)]["id"] != pid][:k]
    return [_pack(rows[i], scores[i]) for i in order]


def ask(question: str):
    hits = search(question, k=3)
    if not hits:
        return {"answer": "Nothing is indexed yet - upload some photos first.", "sources": []}
    top = hits[0]
    with open(os.path.join(THUMBS, f"{top['id']}.jpg"), "rb") as f:
        thumb = f.read()
    prompt = (
        "You are answering a question about the user's photo. Use ONLY what is "
        "visible in this image. Be concise. If the answer is not visible, say you "
        f"can't tell from this photo.\n\nQuestion: {question}"
    )
    answer = llava_generate(prompt, thumb)
    return {"answer": answer, "sources": hits}


def recent(limit: int, offset: int):
    with db() as c:
        rows = c.execute(
            "SELECT id, caption, ocr, created, taken, indexed FROM photos "
            "ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset),
        ).fetchall()
    return [dict(r) for r in rows]


def status():
    with db() as c:
        total = c.execute("SELECT COUNT(*) n FROM photos").fetchone()["n"]
        done = c.execute("SELECT COUNT(*) n FROM photos WHERE indexed=1").fetchone()["n"]
        err = c.execute("SELECT COUNT(*) n FROM photos WHERE error IS NOT NULL").fetchone()["n"]
    return {"total": total, "indexed": done, "pending": total - done - err,
            "errors": err, "heic": HEIC_OK}


def photo_path(pid: int):
    with db() as c:
        r = c.execute("SELECT ext FROM photos WHERE id=?", (pid,)).fetchone()
    if not r:
        return None
    p = os.path.join(PHOTOS, f"{pid}{r['ext'] or '.jpg'}")
    if os.path.exists(p):
        return p
    # legacy/mismatch: find the stored file by its id prefix
    for fn in os.listdir(PHOTOS):
        if os.path.splitext(fn)[0] == str(pid):
            return os.path.join(PHOTOS, fn)
    return None


# ----------------------------- PWA assets ----------------------------------
def ensure_icons():
    for size in (192, 512):
        p = os.path.join(APPDIR, f"icon-{size}.png")
        if os.path.exists(p):
            continue
        im = Image.new("RGB", (size, size), "#0d1117")
        d = ImageDraw.Draw(im)
        pad = size // 8
        d.rounded_rectangle([pad, pad, size - pad, size - pad],
                            radius=size // 6, fill="#1f6feb")
        cx = cy = size // 2
        r = size // 4
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline="#e6edf3",
                  width=max(3, size // 40))
        d.ellipse([cx - r // 4, cy - r // 4, cx + r // 4, cy + r // 4], fill="#e6edf3")
        im.save(p, format="PNG")


MANIFEST = json.dumps({
    "name": "PocketVault", "short_name": "Vault",
    "description": "Private photo vault with local AI search",
    "start_url": "/", "display": "standalone",
    "background_color": "#0d1117", "theme_color": "#0d1117",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png",
         "purpose": "any maskable"},
    ],
})

SW = r"""
const CACHE='pocketvault-v2';
const SHELL=['/','/manifest.webmanifest','/icon-192.png','/icon-512.png'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(CACHE).then(c=>c.addAll(SHELL)));self.skipWaiting();});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==CACHE).map(k=>caches.delete(k)))));self.clients.claim();});
self.addEventListener('fetch',e=>{
  const u=new URL(e.request.url);
  if(u.pathname.startsWith('/api/')||u.pathname.startsWith('/thumb/')||u.pathname.startsWith('/photo/')||u.pathname.startsWith('/dav')) return;
  e.respondWith(fetch(e.request).then(r=>{const cp=r.clone();caches.open(CACHE).then(c=>c.put(e.request,cp));return r;}).catch(()=>caches.match(e.request)));
});
"""

PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>PocketVault</title>
<link rel="manifest" href="/manifest.webmanifest">
<link rel="apple-touch-icon" href="/icon-192.png">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="PocketVault">
<meta name="theme-color" content="#0d1117">
<style>
  :root{--bg:#0d1117;--panel:#161b22;--bd:#30363d;--tx:#e6edf3;--mut:#8b949e;--acc:#2f81f7;--ok:#3fb950}
  *{box-sizing:border-box}
  body{margin:0;min-height:100dvh;background:var(--bg);color:var(--tx);-webkit-text-size-adjust:100%;
       font:16px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;display:flex;flex-direction:column}
  header{position:sticky;top:0;z-index:5;background:var(--panel);border-bottom:1px solid var(--bd);
         padding:max(.6rem,env(safe-area-inset-top)) max(.7rem,env(safe-area-inset-right)) .6rem max(.7rem,env(safe-area-inset-left));
         display:flex;flex-direction:column;gap:.5rem}
  .top{display:flex;gap:.5rem;align-items:center}
  .top b{font-size:1rem}
  .stat{font-size:.72rem;color:var(--mut);margin-left:auto;text-align:right}
  .btn{background:var(--acc);color:#fff;border:0;border-radius:10px;min-height:40px;padding:0 .9rem;
       font-weight:600;font-size:.95rem;touch-action:manipulation;cursor:pointer}
  .btn.ghost{background:var(--bg);color:var(--tx);border:1px solid var(--bd)}
  .srch{display:flex;gap:.5rem}
  #q{flex:1;background:var(--bg);color:var(--tx);border:1px solid var(--bd);border-radius:10px;
     padding:.55rem .7rem;font:inherit;font-size:16px}
  .seg{display:flex;border:1px solid var(--bd);border-radius:10px;overflow:hidden}
  .seg button{background:var(--bg);color:var(--mut);border:0;padding:0 .8rem;font:inherit;font-size:.9rem;cursor:pointer}
  .seg button.on{background:var(--acc);color:#fff;font-weight:600}
  #answer{display:none;margin:.6rem;padding:.7rem .85rem;background:var(--panel);border:1px solid var(--bd);
          border-radius:12px;font-size:.95rem;white-space:pre-wrap}
  #answer.show{display:block}
  #answer .lbl{font-size:.7rem;color:var(--mut);text-transform:uppercase;letter-spacing:.04em;margin-bottom:.3rem}
  #grid{flex:1;display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:4px;
        padding:4px max(4px,env(safe-area-inset-right)) max(4px,env(safe-area-inset-bottom)) max(4px,env(safe-area-inset-left))}
  .cell{position:relative;aspect-ratio:1;overflow:hidden;background:var(--panel);border-radius:6px;cursor:pointer}
  .cell img{width:100%;height:100%;object-fit:cover;display:block}
  .cell .sc{position:absolute;top:3px;right:3px;background:#000a;color:#fff;font-size:.62rem;padding:1px 4px;border-radius:5px}
  .cell.pending{display:flex;align-items:center;justify-content:center;color:var(--mut);font-size:.7rem}
  .empty{color:var(--mut);text-align:center;padding:3rem 1rem;grid-column:1/-1}
  #modal{position:fixed;inset:0;background:#000d;display:none;flex-direction:column;z-index:20;
         padding:env(safe-area-inset-top) 0 env(safe-area-inset-bottom)}
  #modal.open{display:flex}
  #modal img{flex:1;min-height:0;object-fit:contain;width:100%}
  #cap{background:var(--panel);border-top:1px solid var(--bd);padding:.8rem;max-height:40dvh;overflow:auto;font-size:.9rem}
  #cap .meta{color:var(--mut);font-size:.75rem;margin-bottom:.4rem}
  #cap .ocr{margin-top:.5rem;padding-top:.5rem;border-top:1px solid var(--bd);color:var(--mut);font-size:.82rem;white-space:pre-wrap}
  #mbar{display:flex;gap:1rem;padding:.6rem .8rem;background:var(--panel)}
  #mbar a,#mbar span{color:var(--acc);font-size:.9rem;text-decoration:none;cursor:pointer}
  #mbar .x{margin-left:auto;color:var(--mut)}
  .toast{position:fixed;left:50%;bottom:calc(1rem + env(safe-area-inset-bottom));transform:translateX(-50%);
         background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:.5rem .9rem;font-size:.85rem;z-index:30;display:none}
  @media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
  :focus-visible{outline:2px solid var(--acc);outline-offset:2px}
</style></head>
<body>
<header>
  <div class="top">
    <b>&#128274; PocketVault</b>
    <span class="stat" id="stat">&hellip;</span>
    <button class="btn" id="add">&#65291; Add</button>
    <input id="file" type="file" accept="image/*" multiple hidden>
  </div>
  <div class="srch">
    <div class="seg"><button id="mFind" class="on">Find</button><button id="mAsk">Ask</button></div>
    <input id="q" type="search" enterkeyhint="search" placeholder="Search your photos&hellip;">
    <button class="btn" id="go">Go</button>
  </div>
</header>
<div id="answer"></div>
<div id="grid"><div class="empty">Loading&hellip;</div></div>

<div id="modal">
  <div id="mbar"><a id="dl" download>&#8595; Download</a><span id="sim">&#9783; Similar</span><span class="x" id="close">&#10005;</span></div>
  <img id="mimg" alt="">
  <div id="cap"></div>
</div>
<div class="toast" id="toast"></div>

<script>
const $=s=>document.querySelector(s);
const grid=$('#grid'), stat=$('#stat'), q=$('#q'), ans=$('#answer');
let mode='recent', ask=false;

function toast(t){const e=$('#toast');e.textContent=t;e.style.display='block';clearTimeout(e._t);e._t=setTimeout(()=>e.style.display='none',2200);}
function fmtDate(p){const t=(p.taken||p.created); if(!t)return''; try{return new Date(t*1000).toLocaleDateString();}catch(e){return'';}}

function cell(p){
  const d=document.createElement('div');
  if(!p.indexed && mode==='recent'){d.className='cell pending';d.textContent='indexing…';}
  else{
    d.className='cell';
    const img=document.createElement('img');img.loading='lazy';img.src='/thumb/'+p.id;img.alt=p.caption||'';
    d.appendChild(img);
    if(p.score!=null){const s=document.createElement('span');s.className='sc';s.textContent=p.score;d.appendChild(s);}
  }
  d.onclick=()=>open_(p.id);
  return d;
}
function paint(list){grid.innerHTML='';if(!list.length){grid.innerHTML='<div class="empty">Nothing here yet.</div>';return;}list.forEach(p=>grid.appendChild(cell(p)));}

async function loadRecent(){
  mode='recent'; ans.classList.remove('show');
  const j=await (await fetch('/api/photos?limit=200')).json();
  if(!j.length){grid.innerHTML='<div class="empty">No photos yet. Tap <b>&#65291; Add</b> to upload from your library.</div>';return;}
  paint(j);
}

async function run(){
  const text=q.value.trim(); if(!text){loadRecent();return;}
  if(ask){
    mode='ask'; ans.classList.add('show'); ans.innerHTML='<div class="lbl">Answer</div>Thinking…';
    grid.innerHTML='<div class="empty">finding the photo…</div>';
    const j=await (await fetch('/api/ask?q='+encodeURIComponent(text))).json();
    ans.innerHTML='<div class="lbl">Answer</div>'+(j.answer||'(no answer)');
    paint(j.sources||[]);
  }else{
    mode='search'; ans.classList.remove('show');
    grid.innerHTML='<div class="empty">searching…</div>';
    const j=await (await fetch('/api/search?q='+encodeURIComponent(text))).json();
    paint(j);
  }
}

let cur=null;
async function open_(id){
  cur=id;
  $('#mimg').src='/photo/'+id; $('#dl').href='/photo/'+id;
  $('#cap').innerHTML='Loading…'; $('#modal').classList.add('open');
  const j=await (await fetch('/api/photo/'+id)).json();
  let html='<div class="meta">'+(fmtDate(j)||'')+'</div>'+(j.caption||'(not indexed yet)');
  if(j.ocr) html+='<div class="ocr"><b>Text:</b> '+j.ocr+'</div>';
  $('#cap').innerHTML=html;
}
$('#close').onclick=()=>$('#modal').classList.remove('open');
$('#sim').onclick=async()=>{
  if(cur==null)return; $('#modal').classList.remove('open');
  mode='similar'; ans.classList.remove('show'); grid.innerHTML='<div class="empty">finding similar…</div>';
  const j=await (await fetch('/api/similar/'+cur)).json(); paint(j);
};

async function refreshStat(){
  try{const j=await (await fetch('/api/status')).json();
    stat.textContent=j.total+' photos · '+j.indexed+' searchable'+(j.pending?(' · '+j.pending+' indexing'):'')+(j.errors?(' · '+j.errors+' err'):'');
    return j.pending && mode==='recent';
  }catch(e){stat.textContent='offline';}
  return false;
}

$('#mFind').onclick=()=>{ask=false;$('#mFind').classList.add('on');$('#mAsk').classList.remove('on');q.placeholder='Search your photos…';ans.classList.remove('show');};
$('#mAsk').onclick=()=>{ask=true;$('#mAsk').classList.add('on');$('#mFind').classList.remove('on');q.placeholder='Ask about your photos… (e.g. how much was the receipt?)';};
$('#add').onclick=()=>$('#file').click();
$('#file').onchange=async e=>{
  const files=[...e.target.files]; if(!files.length)return;
  let ok=0,bad=0;
  for(const f of files){
    try{const r=await fetch('/api/upload',{method:'POST',
        headers:{'X-Filename':encodeURIComponent(f.name),'Content-Type':f.type||'application/octet-stream'},body:f});
      if(r.ok)ok++; else bad++;
      toast('Uploaded '+ok+'/'+files.length+(bad?(' · '+bad+' skipped'):''));
    }catch(err){bad++;toast('Upload failed: '+err);}
  }
  e.target.value=''; loadRecent(); refreshStat();
};
$('#go').onclick=run;
q.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();run();}});
q.addEventListener('search',()=>{if(!q.value.trim())loadRecent();});
setInterval(async()=>{if(await refreshStat())loadRecent();},5000);
if('serviceWorker' in navigator){navigator.serviceWorker.register('/sw.js').catch(()=>{});}
loadRecent(); refreshStat();
</script></body></html>"""


# ----------------------------- HTTP / WebDAV -------------------------------
class H(BaseHTTPRequestHandler):
    server_version = "PocketVault"

    def _send(self, code, ctype, body, cache=False, extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if cache:
            self.send_header("Cache-Control", "public, max-age=31536000")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, "application/json", json.dumps(obj))

    def _file(self, path, ctype, cache=True):
        if not path or not os.path.exists(path):
            self.send_error(404)
            return
        with open(path, "rb") as f:
            self._send(200, ctype, f.read(), cache=cache)

    # ----- GET -----
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        p, qs = u.path, urllib.parse.parse_qs(u.query)
        if p in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", PAGE)
        elif p == "/manifest.webmanifest":
            self._send(200, "application/manifest+json", MANIFEST)
        elif p == "/sw.js":
            self._send(200, "application/javascript", SW)
        elif p in ("/icon-192.png", "/icon-512.png"):
            self._file(os.path.join(APPDIR, p.lstrip("/")), "image/png")
        elif p == "/api/status":
            self._json(status())
        elif p == "/api/photos":
            lim = int(qs.get("limit", ["200"])[0]); off = int(qs.get("offset", ["0"])[0])
            self._json(recent(min(lim, 500), off))
        elif p == "/api/search":
            term = qs.get("q", [""])[0]
            self._json(search(term) if term.strip() else [])
        elif p == "/api/ask":
            term = qs.get("q", [""])[0]
            self._json(ask(term) if term.strip() else {"answer": "", "sources": []})
        elif p.startswith("/api/similar/"):
            self._int(p.rsplit("/", 1)[-1], lambda pid: self._json(similar(pid)))
        elif p.startswith("/api/photo/"):
            self._int(p.rsplit("/", 1)[-1], self._meta)
        elif p.startswith("/thumb/"):
            self._file(os.path.join(THUMBS, p.rsplit("/", 1)[-1] + ".jpg"), "image/jpeg")
        elif p.startswith("/photo/"):
            self._int(p.rsplit("/", 1)[-1],
                      lambda pid: self._file(photo_path(pid), "application/octet-stream", cache=False))
        elif p == "/dav" or p.startswith("/dav/"):
            self._dav_get(p)
        else:
            self.send_error(404)

    def _int(self, sid, fn):
        try:
            fn(int(sid))
        except ValueError:
            self.send_error(400)

    def _meta(self, pid):
        with db() as c:
            r = c.execute("SELECT id,caption,ocr,created,taken,indexed FROM photos WHERE id=?",
                          (pid,)).fetchone()
        if not r:
            self.send_error(404); return
        self._json(dict(r))

    # ----- upload -----
    def do_POST(self):
        if self.path != "/api/upload":
            self.send_error(404); return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 60 * 1024 * 1024:
            self._json({"error": "bad size"}, 400); return
        raw = self.rfile.read(length)
        name = urllib.parse.unquote(self.headers.get("X-Filename", "photo"))
        sha = sha256(raw)
        with db() as c:
            ex = c.execute("SELECT id FROM photos WHERE sha=?", (sha,)).fetchone()
        if ex:
            self._json({"id": ex["id"], "dup": True}); return
        thumb = make_thumb(raw)
        if not thumb:
            msg = "could not decode image"
            if not HEIC_OK:
                msg += " (HEIC needs the optional pillow-heif package)"
            self._json({"error": msg}, 415); return
        tjpeg, w, h, taken = thumb
        ext = os.path.splitext(name)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".heic", ".heif"):
            ext = ".jpg"
        with _dblock, db() as c:
            cur = c.execute(
                "INSERT INTO photos(sha,orig_name,ext,w,h,bytes,created,taken,indexed) "
                "VALUES(?,?,?,?,?,?,?,?,0)",
                (sha, name, ext, w, h, len(raw), time.time(), taken),
            )
            pid = cur.lastrowid
        with open(os.path.join(PHOTOS, f"{pid}{ext}"), "wb") as f:
            f.write(raw)
        with open(os.path.join(THUMBS, f"{pid}.jpg"), "wb") as f:
            f.write(tjpeg)
        self._json({"id": pid})

    # ----- WebDAV (read-only browse for the iOS Files app) -----
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("DAV", "1")
        self.send_header("Allow", "OPTIONS, GET, HEAD, PROPFIND")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_PROPFIND(self):
        if not (self.path == "/dav" or self.path.startswith("/dav")):
            self.send_error(404); return
        depth = self.headers.get("Depth", "1")
        # drain request body if any
        cl = int(self.headers.get("Content-Length", "0") or 0)
        if cl:
            self.rfile.read(cl)
        responses = [self._dav_node("/dav/", None)]
        if depth != "0":
            with db() as c:
                rows = c.execute("SELECT id,ext,bytes,created FROM photos ORDER BY id").fetchall()
            for r in rows:
                fn = f"{r['id']}{r['ext'] or '.jpg'}"
                responses.append(self._dav_node("/dav/" + fn, r))
        xml = ('<?xml version="1.0" encoding="utf-8"?>\n'
               '<D:multistatus xmlns:D="DAV:">' + "".join(responses) + "</D:multistatus>")
        self._send(207, 'application/xml; charset="utf-8"', xml)

    def _dav_node(self, href, r):
        if r is None:  # collection
            return (f"<D:response><D:href>{href}</D:href><D:propstat><D:prop>"
                    "<D:resourcetype><D:collection/></D:resourcetype>"
                    "<D:displayname>PocketVault</D:displayname>"
                    "</D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>")
        ctype = "image/jpeg"
        lm = formatdate(r["created"] or time.time(), usegmt=True)
        return (f"<D:response><D:href>{href}</D:href><D:propstat><D:prop>"
                "<D:resourcetype/>"
                f"<D:getcontentlength>{r['bytes'] or 0}</D:getcontentlength>"
                f"<D:getcontenttype>{ctype}</D:getcontenttype>"
                f"<D:getlastmodified>{lm}</D:getlastmodified>"
                f"<D:displayname>{href.rsplit('/',1)[-1]}</D:displayname>"
                "</D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>")

    def _dav_get(self, p):
        if p in ("/dav", "/dav/"):
            self._send(200, "text/plain", "PocketVault WebDAV (read-only). PROPFIND to list.")
            return
        fn = p.rsplit("/", 1)[-1]
        try:
            pid = int(os.path.splitext(fn)[0])
        except ValueError:
            self.send_error(404); return
        self._file(photo_path(pid), "image/jpeg", cache=False)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    args = ap.parse_args()
    init_db()
    ensure_icons()
    threading.Thread(target=indexer_loop, daemon=True).start()
    print(f"PocketVault on http://{args.host}:{args.port}  vault={VAULT}  "
          f"ollama={OLLAMA}  heic={HEIC_OK}", flush=True)
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()


if __name__ == "__main__":
    main()
