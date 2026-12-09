"""Local review page for correcting model drafts.

Plays each clip straight out of your own episode files (cut on the fly with ffmpeg),
shows the model's draft, and saves your corrections to drafts/corrections.jsonl.
Nothing leaves this Mac.

Run:
  cd ~/Desktop/Work/Seshat/pipeline
  python3 review_server.py                 # then open http://127.0.0.1:8765
  python3 review_server.py --export        # write drafts/train_manifest.jsonl from finished clips

Uses only the Python standard library + ffmpeg, so the system python3 is fine.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
TAGS = ["[kuseka]", "[music]", "[inaudible]", "[crosstalk]", "[noise]"]


def slug(name: str) -> str:
    """Must match slug() in colab/kaggle_draft_episodes.py."""
    s = Path(name).stem.lower()
    s = re.sub(r"_(\d+kbps|mp3)$", "", s)
    return re.sub(r"[^a-z0-9]+", "", s)


def clean_label(s: str) -> str:
    """Training form: lowercase, no tags, no punctuation except apostrophes."""
    s = re.sub(r"\[[^\]]*\]", " ", s.lower()).replace("’", "'").replace("‘", "'")
    s = re.sub(r"[^\w' ]+", " ", s)
    return " ".join(s.split())


class Store:
    def __init__(self, drafts: Path, corrections: Path, audio_dir: Path):
        self.lock = threading.Lock()
        self.corrections_path = corrections
        self.items: list[dict] = []
        self.by_id: dict[str, dict] = {}
        for line in drafts.open(encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                d.setdefault("episode_key", slug(d["episode"]))
                self.items.append(d)
        self.items.sort(key=lambda d: (d["episode_key"], d["start"]))
        self.by_id = {d["id"]: d for d in self.items}

        local = {slug(p.name): p for p in audio_dir.rglob("*") if p.suffix.lower() in AUDIO_EXT}
        self.files: dict[str, Path] = {}
        self.missing: list[str] = []
        for key in dict.fromkeys(d["episode_key"] for d in self.items):
            if key in local:
                self.files[key] = local[key]
            else:
                self.missing.append(next(d["episode"] for d in self.items if d["episode_key"] == key))

        self.saved: dict[str, dict] = {}
        if corrections.exists():
            for line in corrections.open(encoding="utf-8"):
                if line.strip():
                    c = json.loads(line)
                    self.saved[c["id"]] = c  # latest wins

    def payload(self) -> dict:
        out = []
        for d in self.items:
            if d["episode_key"] not in self.files:
                continue
            c = self.saved.get(d["id"], {})
            out.append({
                "id": d["id"], "episode": self.files[d["episode_key"]].stem, "start": d["start"], "end": d["end"],
                "draft": d.get("draft", ""), "flag": d.get("flag", ""),
                "status": c.get("status", "todo"), "text": c.get("text"),
                "s": c.get("start", d["start"]), "e": c.get("end", d["end"]),
            })
        return {"items": out, "missing": self.missing, "tags": TAGS}

    def save(self, rec: dict) -> dict:
        d = self.by_id.get(rec.get("id"))
        if not d:
            raise ValueError("unknown clip id")
        status = rec.get("status")
        if status not in ("done", "skipped", "todo"):
            raise ValueError("bad status")
        start, end = float(rec.get("start", d["start"])), float(rec.get("end", d["end"]))
        if not (0 <= start < end) or end - start > 60:
            raise ValueError("bad start/end")
        c = {
            "id": d["id"], "episode": d["episode"], "status": status,
            "text": " ".join(str(rec.get("text", "")).split()),
            "start": round(start, 3), "end": round(end, 3),
            "draft": d.get("draft", ""), "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with self.lock:
            with self.corrections_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
            self.saved[c["id"]] = c
        return c

    def cut(self, clip_id: str, start: float, end: float) -> bytes:
        d = self.by_id[clip_id]
        path = self.files[d["episode_key"]]
        start = max(0.0, start)
        dur = max(0.05, min(60.0, end - start))
        # -ss before -i = fast seek; same ffmpeg decoder the drafting step used, so times agree
        return subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path),
             "-ac", "1", "-ar", "22050", "-f", "wav", "-"],
            capture_output=True, check=True,
        ).stdout


def make_handler(store: Store):

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the terminal quiet
            pass

        def send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj, code=200):
            self.send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/":
                    # read fresh each time, so page fixes show up on refresh
                    return self.send(200, (HERE / "review.html").read_bytes(), "text/html; charset=utf-8")
                if u.path == "/api/items":
                    return self.json(store.payload())
                if u.path == "/audio":
                    cid = q["id"][0]
                    if cid not in store.by_id:
                        return self.json({"error": "unknown clip"}, 404)
                    wav = store.cut(cid, float(q["start"][0]), float(q["end"][0]))
                    return self.send(200, wav, "audio/wav")
                return self.json({"error": "not found"}, 404)
            except (KeyError, ValueError) as e:
                return self.json({"error": str(e)}, 400)
            except subprocess.CalledProcessError as e:
                return self.json({"error": "ffmpeg failed: " + e.stderr.decode(errors="ignore")[:200]}, 500)

        def do_POST(self):
            if urlparse(self.path).path != "/api/save":
                return self.json({"error": "not found"}, 404)
            try:
                n = int(self.headers.get("Content-Length", 0))
                return self.json(store.save(json.loads(self.rfile.read(n) or b"{}")))
            except (ValueError, json.JSONDecodeError) as e:
                return self.json({"error": str(e)}, 400)

    return H


def export(store: Store, out: Path):
    rows = []
    for c in store.saved.values():
        if c["status"] != "done":
            continue
        d = store.by_id.get(c["id"])
        if not d or d["episode_key"] not in store.files:
            continue
        text = clean_label(c["text"])
        if text:
            rows.append({"audio": str(store.files[d["episode_key"]]), "episode": c["episode"],
                         "start": c["start"], "end": c["end"], "text": text, "text_raw": c["text"]})
    rows.sort(key=lambda r: (r["episode"], r["start"]))
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hours = sum(r["end"] - r["start"] for r in rows) / 3600
    print(f"{len(rows)} finished clips, {hours:.2f} h -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafts", type=Path, default=ROOT / "drafts" / "drafts.jsonl")
    ap.add_argument("--corrections", type=Path, default=ROOT / "drafts" / "corrections.jsonl")
    ap.add_argument("--audio-dir", type=Path, default=ROOT / "Podcasts")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    ap.add_argument("--export", action="store_true", help="write drafts/train_manifest.jsonl and exit")
    args = ap.parse_args()

    if not args.drafts.exists():
        sys.exit(f"No drafts file at {args.drafts}\nDownload drafts.jsonl from Kaggle and put it there.")
    args.corrections.parent.mkdir(parents=True, exist_ok=True)
    store = Store(args.drafts, args.corrections, args.audio_dir)
    if store.missing:
        print("These episodes are in the drafts but not in", args.audio_dir, "- their clips are hidden:")
        for m in store.missing:
            print("  -", m)
    if args.export:
        return export(store, args.drafts.parent / "train_manifest.jsonl")

    done = sum(1 for c in store.saved.values() if c["status"] == "done")
    print(f"{len(store.items)} clips loaded, {done} already corrected.")
    print(f"Open http://127.0.0.1:{args.port}   (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store)).serve_forever()


if __name__ == "__main__":
    main()
