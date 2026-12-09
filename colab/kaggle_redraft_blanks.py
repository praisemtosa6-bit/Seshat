# Redo the clips the first run left blank (or wrote in the wrong script) - KAGGLE.
#
# The first run sent clips to the model 16 at a time and ~1/3 came back blank, although
# they're full of speech. Suspect: batching. This first TESTS on 40 blank clips
# (one at a time, and with the language-aware LLM model), then redoes all of them
# with whichever works.
#
# Needs, attached to the notebook:  your episodes dataset (same as before)
#                                   drafts.jsonl  - if this session is new, upload it as a dataset too
# Uses the same /kaggle/working/omni environment as the drafting notebook (run its CELL 1 first
# if this is a fresh session).

%%writefile /kaggle/working/redraft.py
# ======================= CELL A: write the script (keep %%writefile as line 1) =======================
import glob, json, os, random, re, subprocess, sys, time
import numpy as np, soundfile as sf
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

SR = 16000
MODE = sys.argv[1]                       # "test" or "all"
CARD = sys.argv[2] if len(sys.argv) > 2 else "omniASR_CTC_1B"
BS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
AUDIO_EXT = (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus")

def slug(name):
    s = os.path.splitext(os.path.basename(name))[0].lower()
    s = re.sub(r"_(\d+kbps|mp3)$", "", s)
    return re.sub(r"[^a-z0-9]+", "", s)

def non_latin(text):
    return bool(re.search(r"[^\x00-\x7F’‘]", text))

src = "/kaggle/working/drafts.jsonl"
if not os.path.exists(src):
    found = glob.glob("/kaggle/input/**/drafts.jsonl", recursive=True)
    if not found:
        sys.exit("drafts.jsonl not found - upload it as a dataset and attach it")
    src = found[0]
rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
todo = [r for r in rows if r["flag"]]
print(f"{len(rows)} clips, {len(todo)} blank / wrong script", flush=True)

files = {slug(p): p for p in glob.glob("/kaggle/input/**/*", recursive=True) + glob.glob("/kaggle/working/episodes/**/*", recursive=True)
         if p.lower().endswith(AUDIO_EXT) and "usable data" not in p.lower()}

if MODE == "test":
    random.seed(0)
    todo = random.sample([r for r in todo if r["flag"] == "empty"], 40)

os.makedirs("/kaggle/working/redo", exist_ok=True)
by_ep = {}
for r in todo:
    by_ep.setdefault(r["episode_key"], []).append(r)
paths, order = [], []
for key, rs in by_ep.items():
    if key not in files:
        print("episode not attached:", key); continue
    for r in rs:   # cut each clip with ffmpeg straight from the episode (same decoder as before)
        p = f"/kaggle/working/redo/{r['id']}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{r['start']:.3f}", "-t", f"{r['end'] - r['start']:.3f}",
                        "-i", files[key], "-ac", "1", "-ar", str(SR), p], check=True)
        paths.append(p); order.append(r)
print(f"cut {len(paths)} clips; transcribing with {CARD}, batch size {BS}", flush=True)

pipe = ASRInferencePipeline(model_card=CARD)
kw = {"batch_size": BS}
if "LLM" in CARD:
    kw["lang"] = ["nya_Latn"] * len(paths)
t0 = time.time()
hyps = [" ".join(str(h).split()) for h in pipe.transcribe(paths, **kw)]
got = sum(1 for h in hyps if h and not non_latin(h))
print(f"\n{CARD} bs={BS}: {got} of {len(hyps)} now have a proper draft ({time.time() - t0:.0f}s)\n", flush=True)

if MODE == "test":
    for r, h in list(zip(order, hyps))[:12]:
        print(f"  {r['end'] - r['start']:4.1f}s | {h[:110] or '(still blank)'}")
    sys.exit(0)

new = {r["id"]: h for r, h in zip(order, hyps)}
out = "/kaggle/working/drafts_v2.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        if r["id"] in new:
            h = new[r["id"]]
            r = {**r, "draft": h, "flag": "wrong_script" if non_latin(h) else ("empty" if not h else ""),
                 "redraft": f"{CARD}/bs{BS}"}
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
left = sum(1 for l in open(out, encoding="utf-8") if json.loads(l)["flag"])
print(f"wrote {out}: {len(rows)} clips, {left} still flagged")

# ======================= CELL B: test - one at a time, same model =======================
!/kaggle/working/omni/bin/python /kaggle/working/redraft.py test omniASR_CTC_1B 1

# ======================= CELL C: test - language-aware model =======================
!/kaggle/working/omni/bin/python /kaggle/working/redraft.py test omniASR_LLM_1B 1

# ======================= CELL D: redo ALL blanks with the winner =======================
# Put the better of B / C here (model name and batch size), e.g.:
!/kaggle/working/omni/bin/python /kaggle/working/redraft.py all omniASR_CTC_1B 1

# ======================= CELL E: download =======================
from IPython.display import FileLink
FileLink("drafts_v2.jsonl")
