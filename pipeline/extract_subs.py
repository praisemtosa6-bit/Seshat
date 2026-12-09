"""Read burned-in subtitles off reel videos and turn them into timed cues.

For every video in the input folder this writes:
  <out>/<name>.srt          the recovered subtitles, for eyeballing in any player
  <out>/<name>.wav          16 kHz mono audio, ready for alignment / training
  <out>/manifest.jsonl      one line per cue: video, start, end, text, OCR confidence

Usage:
  .venv/bin/python extract_subs.py ../Reels --out ../Reels/_extracted
  .venv/bin/python extract_subs.py ../Reels --crop 0.55,0.85   # force the subtitle strip (top,bottom fractions);
                                                                # by default it is found automatically
  .venv/bin/python extract_subs.py ../Reels --debug            # also save the frames + what OCR saw

OCR is Apple Vision (built into macOS) with language correction OFF, so it does not
"fix" Chichewa words into English ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import objc
import Vision
from Foundation import NSData
from rapidfuzz import fuzz

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}


# ---------------------------------------------------------------- OCR

def ocr_frame(bgr, min_conf: float) -> list[tuple[str, float, float, float, float]]:
    """Return [(text, conf, x_center, y_top, height)] in 0..1 image coordinates, top-left origin."""
    ok, png = cv2.imencode(".png", bgr)
    if not ok:
        return []
    data = NSData.dataWithBytes_length_(png.tobytes(), len(png))
    out = []
    with objc.autorelease_pool():
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(0)            # accurate
        req.setUsesLanguageCorrection_(False)  # keep Chichewa spelling as-is
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        handler.performRequests_error_([req], None)
        for obs in req.results() or []:
            cand = obs.topCandidates_(1)
            if not cand:
                continue
            text, conf = str(cand[0].string()).strip(), float(cand[0].confidence())
            if not text or conf < min_conf:
                continue
            bb = obs.boundingBox()  # origin bottom-left
            x, y, w, h = bb.origin.x, bb.origin.y, bb.size.width, bb.size.height
            out.append((text, conf, x + w / 2, 1 - (y + h), h))
    return out


def normalise(s: str) -> str:
    return " ".join(s.lower().split())


def clean_label(s: str) -> str:
    """Training-label form: lowercase, straight apostrophes, no caption punctuation.

    Apostrophes stay because Chichewa uses them (m'dim'di, ng'ombe) as does English (don't).
    """
    s = s.lower().replace("’", "'").replace("‘", "'").replace("`", "'")
    s = re.sub(r"[^\w' ]+", " ", s)
    return " ".join(s.split())


# ---------------------------------------------------------------- data

@dataclass
class Sample:
    t: float
    boxes: list  # [(text, conf, xc, ytop, h)]
    text: str = ""
    conf: float = 0.0


@dataclass
class Cue:
    start: float
    end: float
    variants: list = field(default_factory=list)  # [(text, conf)]

    @property
    def text(self) -> str:
        # most frequent reading wins; ties go to the higher-confidence one
        counts = Counter(normalise(t) for t, _ in self.variants)
        best = max(self.variants, key=lambda v: (counts[normalise(v[0])], v[1]))
        return best[0]

    @property
    def conf(self) -> float:
        return sum(c for _, c in self.variants) / len(self.variants)


# ---------------------------------------------------------------- pipeline

def sample_video(path: Path, fps: float, crop, debug_dir: Path | None, min_conf: float,
                 upscale: float = 1.0, quiet: bool = False):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(native / fps))
    samples, idx = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h = frame.shape[0]
            y0 = 0
            if crop:
                y0, y1 = int(crop[0] * h), int(crop[1] * h)
                frame = frame[y0:y1]
            if upscale != 1.0:  # small (e.g. 360p) text reads better enlarged
                frame = cv2.resize(frame, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
            boxes = ocr_frame(frame, min_conf)
            if crop:  # map back to full-frame coordinates
                fh = y1 - y0  # crop height in original pixels (before any upscale)
                boxes = [(t, c, xc, (y0 + yt * fh) / h, bh * fh / h) for t, c, xc, yt, bh in boxes]
            t = idx / native
            samples.append(Sample(t, boxes))
            if debug_dir is not None:
                cv2.imwrite(str(debug_dir / f"{t:08.2f}.jpg"), frame)
            if n_frames and not quiet:
                print(f"\r  reading subtitles: {100 * idx / n_frames:5.1f}%", end="", flush=True)
        idx += 1
    cap.release()
    if not quiet:
        print("\r  reading subtitles: 100.0%")
    return samples, idx / native, 1.0 / fps


def drop_static_text(samples: list[Sample], frac: float = 0.5):
    """Logos / watermarks / handles stay on screen the whole time; subtitles don't."""
    if not samples:
        return set()
    seen = Counter()
    for s in samples:
        for k in {normalise(b[0]) for b in s.boxes}:
            seen[k] += 1
    static = {k for k, n in seen.items() if n >= frac * len(samples)}
    for s in samples:
        s.boxes = [b for b in s.boxes if normalise(b[0]) not in static]
    return static


def find_caption_band(samples: list[Sample], bins: int = 50, pad: float = 0.03):
    """Find the horizontal strip where subtitles live.

    Headlines, logos and watermarks repeat the same few strings; subtitles keep
    changing. So score each strip of the frame by how much *different* text shows
    up there, and keep the busiest strip (plus its neighbours).
    """
    seen: dict[int, set] = {}
    for s in samples:
        for t, c, xc, yt, h in s.boxes:
            if c < 0.5:
                continue
            seen.setdefault(min(bins - 1, int((yt + h / 2) * bins)), set()).add(normalise(t))
    if not seen:
        return None
    score = {b: sum(len(t) for t in texts) for b, texts in seen.items()}
    peak = max(score, key=score.get)
    lo = hi = peak
    while score.get(lo - 1, 0) >= 0.15 * score[peak]:
        lo -= 1
    while score.get(hi + 1, 0) >= 0.15 * score[peak]:
        hi += 1
    return max(0.0, lo / bins - pad), min(1.0, (hi + 1) / bins + pad)


def join_lines(samples: list[Sample]):
    """Turn the boxes left on each frame into one subtitle string, read top-to-bottom, left-to-right."""
    for s in samples:
        if not s.boxes:
            continue
        rows = []
        for b in sorted(s.boxes, key=lambda b: b[3]):
            if rows and abs(b[3] - rows[-1][0][3]) < 0.6 * b[4]:
                rows[-1].append(b)
            else:
                rows.append([b])
        s.text = " ".join(" ".join(b[0] for b in sorted(r, key=lambda b: b[2])) for r in rows)
        s.conf = sum(b[1] for b in s.boxes) / len(s.boxes)


def group_cues(samples: list[Sample], half: float, sim: int) -> list[Cue]:
    cues: list[Cue] = []
    for s in samples:
        if not s.text:
            continue
        if cues:
            last = cues[-1]
            contiguous = s.t - last.end <= half * 1.5
            same = fuzz.ratio(normalise(s.text), normalise(last.text)) >= sim
            if contiguous and same:
                last.end = s.t + half
                last.variants.append((s.text, s.conf))
                continue
        cues.append(Cue(max(0.0, s.t - half), s.t + half, [(s.text, s.conf)]))
    return cues


def merge_partial(cues: list[Cue], gap: float) -> list[Cue]:
    """Collapse neighbouring cues where one is just part of the other.

    Animated captions get read mid-animation: words pop in one at a time
    ('ndipo' -> 'ndipo amene'), or a highlighted word is read alone, or the
    same line flickers off for a frame. Keep the fullest reading.
    """
    changed = True
    while changed:
        changed = False
        out: list[Cue] = []
        for c in cues:
            if out and c.start - out[-1].end <= gap:
                prev = out[-1]
                a, b = normalise(prev.text), normalise(c.text)
                short, long_ = (a, b) if len(a) <= len(b) else (b, a)
                if fuzz.partial_ratio(short, long_) >= 90 and len(short) >= 0.25 * len(long_):
                    keep = c if len(b) > len(a) else prev
                    out[-1] = Cue(prev.start, max(prev.end, c.end),
                                  [v for v in prev.variants + c.variants if normalise(v[0]) == normalise(keep.text)])
                    changed = True
                    continue
            out.append(c)
        cues = out
    return cues


def merge_single_words(cues: list[Cue], gap: float, max_len: float) -> list[Cue]:
    """One-word-at-a-time captions: stitch neighbours into phrases, breaking at pauses."""
    out: list[Cue] = []
    for c in cues:
        if out and c.start - out[-1].end <= gap and c.end - out[-1].start <= max_len:
            prev = out[-1]
            out[-1] = Cue(prev.start, c.end, [(prev.text + " " + c.text, (prev.conf + c.conf) / 2)])
        else:
            out.append(Cue(c.start, c.end, [(c.text, c.conf)]))
    return out


def fmt_ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_srt(cues: list[Cue], path: Path):
    with path.open("w", encoding="utf-8") as f:
        for i, c in enumerate(cues, 1):
            f.write(f"{i}\n{fmt_ts(c.start)} --> {fmt_ts(c.end)}\n{c.text}\n\n")


def extract_audio(video: Path, wav: Path) -> bool:
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        print(f"  ! audio extraction failed: {r.stderr.strip()[:200]}")
    return r.returncode == 0


def process(video: Path, out: Path, args) -> list[dict]:
    debug_dir = None
    if args.debug:
        debug_dir = out / "_debug" / video.stem
        debug_dir.mkdir(parents=True, exist_ok=True)
    crop = args.crop
    if crop is None and not args.no_band:
        # quick look at the whole frame once a second to find where the subtitles sit
        probe, _, _ = sample_video(video, 1.0, None, None, args.min_conf, quiet=True)
        drop_static_text(probe)
        crop = find_caption_band(probe)
        if crop:
            print(f"  subtitles found between {crop[0]:.0%} and {crop[1]:.0%} of the frame height")
    samples, duration, step = sample_video(video, args.fps, crop, debug_dir, args.min_conf, upscale=args.upscale)
    static = drop_static_text(samples)
    if static:
        print(f"  ignoring on-screen text that never changes: {sorted(static)}")
    join_lines(samples)
    cues = group_cues(samples, step / 2, args.similarity)
    cues = merge_partial(cues, gap=max(step * 1.5, 0.6))
    if cues:
        durs = sorted(c.end - c.start for c in cues)
        words = sorted(len(c.text.split()) for c in cues)
        if words[len(words) // 2] <= 1 or durs[len(durs) // 2] < 0.6:
            print("  captions look word-by-word; stitching into phrases")
            cues = merge_single_words(cues, gap=args.phrase_gap, max_len=8.0)
    cues = [c for c in cues if c.end - c.start >= args.min_cue]
    for c in cues:
        c.end = min(c.end, duration)

    write_srt(cues, out / f"{video.stem}.srt")
    has_audio = extract_audio(video, out / f"{video.stem}.wav")
    if args.debug:
        with (debug_dir / "ocr.jsonl").open("w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps({"t": round(s.t, 2), "text": s.text, "conf": round(s.conf, 3)}, ensure_ascii=False) + "\n")
    print(f"  {len(cues)} cues, {sum(c.end - c.start for c in cues):.1f}s of subtitled speech out of {duration:.1f}s")
    return [
        {
            "video": video.name,
            "audio": f"{video.stem}.wav" if has_audio else None,
            "start": round(c.start, 2),
            "end": round(c.end, 2),
            "text": c.text,
            "text_norm": clean_label(c.text),
            "ocr_conf": round(c.conf, 3),
            "frames": len(c.variants),
        }
        for c in cues
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="folder of reel videos (or a single video)")
    ap.add_argument("--out", type=Path, help="output folder (default: <input>/_extracted)")
    ap.add_argument("--fps", type=float, default=4.0, help="frames read per second (default 4)")
    ap.add_argument("--crop", type=lambda s: tuple(float(x) for x in s.split(",")),
                    help="only read a horizontal band, as top,bottom fractions e.g. 0.6,0.9")
    ap.add_argument("--upscale", type=float, default=2.0, help="enlarge the subtitle strip before OCR (default 2; helps 360p downloads)")
    ap.add_argument("--no-band", action="store_true", help="read the whole frame instead of auto-finding the subtitle strip")
    ap.add_argument("--min-conf", type=float, default=0.4, help="drop OCR boxes below this confidence")
    ap.add_argument("--similarity", type=int, default=85, help="0-100; frames this similar count as the same cue")
    ap.add_argument("--phrase-gap", type=float, default=0.35, help="max pause (s) inside a stitched phrase")
    ap.add_argument("--min-cue", type=float, default=0.2, help="drop cues shorter than this (s)")
    ap.add_argument("--debug", action="store_true", help="save sampled frames and raw OCR per video")
    args = ap.parse_args()

    src = args.input
    videos = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        sys.exit(f"no videos found in {src}")
    out = args.out or (src.parent if src.is_file() else src) / "_extracted"
    out.mkdir(parents=True, exist_ok=True)

    # skip exact duplicate files (same video saved twice)
    unique, hashes = [], {}
    for v in videos:
        h = hashlib.md5(v.read_bytes()).hexdigest()
        if h in hashes:
            print(f"skipping {v.name}: identical to {hashes[h]}")
            continue
        hashes[h] = v.name
        unique.append(v)
    videos = unique

    rows = []
    for v in videos:
        print(f"[{videos.index(v) + 1}/{len(videos)}] {v.name}")
        try:
            rows += process(v, out, args)
        except Exception as e:  # keep going; one bad file shouldn't kill a batch
            print(f"  ! skipped: {e}")
    with (out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total = sum(r["end"] - r["start"] for r in rows)
    print(f"\nDone: {len(rows)} cues, {total / 60:.1f} min of subtitled speech -> {out}")


if __name__ == "__main__":
    main()
