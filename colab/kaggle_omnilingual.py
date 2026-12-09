# Meta Omnilingual ASR (bigger LLM models) vs your 28 hand-typed clips - KAGGLE version.
#
# ONE-TIME SETUP (right-hand "Session options" / settings panel of the notebook):
#   1. Accelerator  -> GPU T4 x2   (or GPU P100)
#   2. Internet     -> On          (needs your phone number verified once)
#   3. Add Input -> Upload -> New dataset -> drop in seshat_clips.zip
#      (Kaggle unzips it for you; any dataset name is fine)
#
# Then paste each block below into its own cell and run them in order.

# ============================ CELL 1: install (~3-5 min) ============================
# Omnilingual's core library only supports Python 3.10-3.12, so it gets its own 3.12 env.
!python --version
!pip -q install uv
!uv venv -q --clear /kaggle/working/omni --python 3.12
!uv pip install -q --python /kaggle/working/omni/bin/python omnilingual-asr jiwer librosa soundfile "torch==2.8.0" "torchaudio==2.8.0" "pyarrow==21.0.0"
!/kaggle/working/omni/bin/python -c "import torch, omnilingual_asr; print('ready, GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
!free -g | head -2

%%writefile /kaggle/working/score_omni.py
# ============================ CELL 2: write the test script ============================
# (the %%writefile line above must be the very first line of the cell)
import gc, glob, os, re, sys
import jiwer, librosa, soundfile as sf, torch
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

# find the uploaded clips wherever Kaggle put the dataset
md = glob.glob("/kaggle/input/**/transcription.md", recursive=True)
if not md:
    sys.exit("Couldn't find transcription.md under /kaggle/input - did you add seshat_clips.zip as an input?")
clip_dir = os.path.dirname(md[0])

def clean(s):
    s = re.sub(r"\[.*?\]", " ", s.lower())
    s = re.sub(r"[^\w' ]+", " ", s)
    return " ".join(s.split())

refs = {}
for line in open(md[0], encoding="utf-8"):
    m = re.match(r"\s*podcast\s+(\d{3})\s+(.*)", line, re.I)
    if m and clean(m.group(2)):
        refs[m.group(1)] = clean(m.group(2))

os.makedirs("/kaggle/working/wav", exist_ok=True)
ids, wavs = [], []
for path in sorted(glob.glob(os.path.join(clip_dir, "*"))):
    m = re.search(r"(\d{3})", os.path.basename(path))
    if path.endswith(".md") or not m or m.group(1) not in refs:
        continue
    audio, _ = librosa.load(path, sr=16000)
    out = f"/kaggle/working/wav/{m.group(1)}.wav"
    sf.write(out, audio, 16000)
    ids.append(m.group(1)); wavs.append(out)
print(f"{len(ids)} clips found in {clip_dir}", flush=True)

# model names come from the command line, e.g.  score_omni.py omniASR_LLM_3B
for card in sys.argv[1:]:
    print(f"\n===== {card} =====", flush=True)
    pipe = ASRInferencePipeline(model_card=card)
    kwargs = {"batch_size": 2}
    if "LLM" in card:                       # LLM models can be told the language
        kwargs["lang"] = ["nya_Latn"] * len(wavs)
    hyps = [clean(h) for h in pipe.transcribe(wavs, **kwargs)]
    for i, h in zip(ids, hyps):
        print(f"{i}\n  you:  {refs[i]}\n  omni: {h}")
    r = [refs[i] for i in ids]
    print(f"\n{card}: {jiwer.wer(r, hyps):.1%} of words wrong, {jiwer.cer(r, hyps):.1%} of letters wrong", flush=True)
    with open("/kaggle/working/results.txt", "a") as f:   # survives if a later model crashes
        f.write(f"{card}\t{jiwer.wer(r, hyps):.4f}\t{jiwer.cer(r, hyps):.4f}\n")
    del pipe; gc.collect(); torch.cuda.empty_cache()

print("\nSo far:  Seamless M4T v2 66.8% words / 40.7% letters wrong;  Omni CTC 1B 71.5% / 28.9%")

# ============================ CELL 3: run the 3B model ============================
!/kaggle/working/omni/bin/python /kaggle/working/score_omni.py omniASR_LLM_3B

# ============================ CELL 4 (optional): try the 7B model ============================
# Biggest and most accurate, but it may not fit in memory even here. If it stalls at
# "parameter load 0/..." for 5+ minutes, stop it - the 3B result is already saved.
!/kaggle/working/omni/bin/python /kaggle/working/score_omni.py omniASR_LLM_7B
