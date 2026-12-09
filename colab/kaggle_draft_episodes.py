# Draft transcripts for every podcast episode with Omnilingual CTC 1B - KAGGLE.
#
# What it does: finds the speech in each episode, cuts it into 1.5-15 s clips,
# has the model write a first draft of each, and saves one small file
# (drafts.jsonl, a few MB) with where each clip starts/ends and its draft.
# No audio comes back: the review page on your Mac plays clips straight from
# your own copies of the episodes.
#
# ONE-TIME SETUP (notebook settings panel):
#   1. Accelerator -> GPU T4 x2 (or P100)      2. Internet -> On
#   3. Add Input -> Upload -> New dataset -> drop in the episode mp3s from Seshat/Podcasts
#      (the full episodes only, not "Usable Data"). ~1 GB, uploaded once, reused forever.
#      Adding more episodes later: open the dataset -> New version -> add files.
#
# Then paste each block into its own cell, in order.

# ============================ CELL 1: install (~3-5 min) ============================
!pip -q install uv
!uv venv -q --clear /kaggle/working/omni --python 3.12
!uv pip install -q --python /kaggle/working/omni/bin/python omnilingual-asr silero-vad soundfile "torch==2.8.0" "torchaudio==2.8.0" "pyarrow==21.0.0"
!/kaggle/working/omni/bin/python -c "import torch, omnilingual_asr, silero_vad; print('ready, GPU:', torch.cuda.is_available())"
!which ffmpeg

%%writefile /kaggle/working/draft.py
# ============================ CELL 2: write the drafting script ============================
# (the %%writefile line above must be the very first line of the cell)
import glob, json, os, re, subprocess, sys, time
import numpy as np, soundfile as sf, torch
from silero_vad import load_silero_vad, get_speech_timestamps
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

SR = 16000
MIN_CLIP, MAX_CLIP, JOIN_GAP = 1.5, 15.0, 0.35   # seconds
OUT = "/kaggle/working/drafts.jsonl"
SEG_DIR = "/kaggle/working/segs"
AUDIO_EXT = (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus")

def slug(name):
    """Same rule the review page uses, so Kaggle's file renaming can't break the match."""
    s = os.path.splitext(os.path.basename(name))[0].lower()
    s = re.sub(r"_(\d+kbps|mp3)$", "", s)
    return re.sub(r"[^a-z0-9]+", "", s)

def decode(path):
    """ffmpeg -> 16 kHz mono float32. The review page cuts clips with ffmpeg too, so times line up."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)

def make_clips(speech, total):
    """Join speech bits separated by tiny pauses, cap length, drop scraps too short to transcribe reliably."""
    clips = []
    for s, e in speech:
        if clips and s - clips[-1][1] <= JOIN_GAP and e - clips[-1][0] <= MAX_CLIP:
            clips[-1][1] = e
        else:
            clips.append([s, e])
    return [(max(0.0, s), min(total, e)) for s, e in clips if e - s >= MIN_CLIP]

def non_latin(text):
    return bool(re.search(r"[^\x00-\x7F’‘]", text))

done = set()
if os.path.exists(OUT):                       # resume: skip episodes already drafted
    for line in open(OUT, encoding="utf-8"):
        done.add(json.loads(line)["episode_key"])

def find_audio(root):
    return sorted(p for p in glob.glob(f"{root}/**/*", recursive=True)
                  if p.lower().endswith(AUDIO_EXT) and "usable data" not in p.lower())

episodes = find_audio("/kaggle/input")
if not episodes:                              # uploaded as a .zip Kaggle didn't unpack? unpack it ourselves
    import zipfile
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        print("unpacking", z, flush=True)
        zipfile.ZipFile(z).extractall("/kaggle/working/episodes")
    episodes = find_audio("/kaggle/working/episodes")
if not episodes:
    print("No audio files found. This is what's attached under /kaggle/input:")
    for p in sorted(glob.glob("/kaggle/input/**/*", recursive=True))[:60]:
        print("  ", p)
    sys.exit("Add the episodes dataset (right panel -> Add Input) and run this cell again.")
print(f"{len(episodes)} episodes found, {len(done)} already drafted", flush=True)

vad = load_silero_vad()
asr = ASRInferencePipeline(model_card="omniASR_CTC_1B")
os.makedirs(SEG_DIR, exist_ok=True)

for n, path in enumerate(episodes, 1):
    key = slug(path)
    if key in done:
        continue
    t0 = time.time()
    audio = decode(path)
    total = len(audio) / SR
    ts = get_speech_timestamps(torch.from_numpy(audio.copy()), vad, sampling_rate=SR,
                               min_silence_duration_ms=250, speech_pad_ms=120,
                               max_speech_duration_s=MAX_CLIP, return_seconds=True)
    clips = make_clips([(t["start"], t["end"]) for t in ts], total)

    paths = []
    for i, (s, e) in enumerate(clips):
        p = f"{SEG_DIR}/{key}_{i:05d}.wav"
        sf.write(p, audio[int(s * SR):int(e * SR)], SR)
        paths.append(p)
    drafts = asr.transcribe(paths, batch_size=16)

    with open(OUT, "a", encoding="utf-8") as f:
        for (s, e), d in zip(clips, drafts):
            d = " ".join(str(d).split())
            f.write(json.dumps({
                "id": f"{key}_{int(s * 1000):08d}",
                "episode": os.path.basename(path),
                "episode_key": key,
                "start": round(s, 3), "end": round(e, 3),
                "draft": d,
                "flag": "wrong_script" if non_latin(d) else ("empty" if not d else ""),
            }, ensure_ascii=False) + "\n")
    for p in paths:
        os.remove(p)
    speech_min = sum(e - s for s, e in clips) / 60
    print(f"[{n}/{len(episodes)}] {os.path.basename(path)}: {len(clips)} clips, "
          f"{speech_min:.0f} of {total / 60:.0f} min kept, {time.time() - t0:.0f}s", flush=True)

rows = [json.loads(l) for l in open(OUT, encoding="utf-8")] if os.path.exists(OUT) else []
print(f"\nDone: {len(rows)} clips, {sum(r['end'] - r['start'] for r in rows) / 3600:.1f} h of speech -> {OUT}")
print(f"{sum(1 for r in rows if r['flag'])} clips flagged (wrong script / empty)")

# ============================ CELL 3: run it ============================
!/kaggle/working/omni/bin/python /kaggle/working/draft.py

# ============================ CELL 4: download drafts.jsonl ============================
# Then put the file in Seshat/drafts/ on your Mac.
from IPython.display import FileLink
FileLink("drafts.jsonl")
