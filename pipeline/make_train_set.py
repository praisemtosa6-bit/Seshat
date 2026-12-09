"""Pack your corrected clips into one zip for fine-tuning on Kaggle.

  cd ~/Desktop/Work/Seshat
  pipeline/.venv/bin/python pipeline/make_train_set.py

Writes colab/seshat_train.zip containing:
  train/*.wav + train.jsonl      corrected podcast clips the model learns from
  test/*.wav  + test.jsonl       corrected podcast clips it never trains on (fixed forever, see below)
  gold/*.wav  + gold.jsonl       the hand-typed clips in Podcasts/Usable Data (also never trained on)

The podcast test set is chosen once (every 7th finished clip of each episode) and saved in
drafts/test_ids.json, so every future model is scored on exactly the same clips.
Clips you finish later always go to training, unless they come from an episode that has no
test clips yet.
"""

from __future__ import annotations

import io
import json
import re
import wave
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from review_server import Store, clean_label  # noqa: E402

TEST_EVERY = 7
SKIP_TAGS = ("[inaudible]", "[crosstalk]")  # label is missing words the audio has: don't train on it
GOLD_DIR = ROOT / "Podcasts" / "Usable Data"
OUT = ROOT / "colab" / "seshat_train.zip"


def wav16k(src: Path, start: float | None, end: float | None) -> bytes:
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}"]
    cmd += ["-i", str(src), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    pcm = subprocess.run(cmd, capture_output=True, check=True).stdout
    buf = io.BytesIO()  # proper WAV header (ffmpeg can't write the length when piping)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
    return buf.getvalue()


def main():
    store = Store(ROOT / "drafts" / "drafts.jsonl", ROOT / "drafts" / "corrections.jsonl", ROOT / "Podcasts")
    done = []
    skipped_tags = 0
    for c in store.saved.values():
        d = store.by_id.get(c["id"])
        if c["status"] != "done" or not d or d["episode_key"] not in store.files:
            continue
        if any(t in c["text"].lower() for t in SKIP_TAGS):
            skipped_tags += 1
            continue
        text = clean_label(c["text"])
        if text:
            done.append((d, c, text))
    done.sort(key=lambda x: (x[0]["episode_key"], x[1]["start"]))

    test_path = ROOT / "drafts" / "test_ids.json"
    test_ids = set(json.loads(test_path.read_text())) if test_path.exists() else set()
    eps_with_test = {store.by_id[i]["episode_key"] for i in test_ids if i in store.by_id}
    by_ep: dict[str, list] = {}
    for x in done:
        by_ep.setdefault(x[0]["episode_key"], []).append(x)
    for key, xs in by_ep.items():
        if key not in eps_with_test and len(xs) >= 20:
            test_ids.update(x[1]["id"] for x in xs[TEST_EVERY // 2::TEST_EVERY])
    test_path.write_text(json.dumps(sorted(test_ids), indent=0))

    OUT.parent.mkdir(exist_ok=True)
    stats = {"train": [0, 0.0], "test": [0, 0.0], "gold": [0, 0.0]}
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        rows = {"train": [], "test": [], "gold": []}
        for d, c, text in done:
            split = "test" if c["id"] in test_ids else "train"
            name = f"{split}/{c['id']}.wav"
            z.writestr(name, wav16k(store.files[d["episode_key"]], c["start"], c["end"]))
            dur = c["end"] - c["start"]
            rows[split].append({"file": name, "text": text, "text_raw": c["text"], "dur": round(dur, 3),
                                "episode": store.files[d["episode_key"]].stem, "draft": c.get("draft", "")})
            stats[split][0] += 1
            stats[split][1] += dur

        md = (GOLD_DIR / "transcription.md").read_text(encoding="utf-8")
        refs = {int(m.group(1)): m.group(2) for m in re.finditer(r"(?im)^podcast (\d+)\s+(.+)$", md)}
        audio = {int(m.group(1)): p for p in GOLD_DIR.iterdir()
                 if (m := re.fullmatch(r"(?i)podcast (\d+)\.(wav|mp3|m4a)", p.name))}
        for n in sorted(refs):
            if n not in audio or not clean_label(refs[n]):
                continue
            wav = wav16k(audio[n], None, None)
            name = f"gold/podcast_{n:03d}.wav"
            z.writestr(name, wav)
            dur = (len(wav) - 44) / 32000
            rows["gold"].append({"file": name, "text": clean_label(refs[n]), "text_raw": refs[n], "dur": round(dur, 3),
                                 "episode": "hand-typed clips"})
            stats["gold"][0] += 1
            stats["gold"][1] += dur

        for split, rs in rows.items():
            z.writestr(f"{split}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))

    for split, (n, s) in stats.items():
        print(f"{split:5}  {n:4} clips  {s / 60:5.1f} min")
    print(f"left out {skipped_tags} finished clips that contain [inaudible] or [crosstalk]")
    print(f"-> {OUT}  ({OUT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
