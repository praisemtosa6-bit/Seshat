# Meta Omnilingual ASR vs your 28 hand-typed clips.
#
# Why this looks different from the Seamless cell: Omnilingual's core library
# (fairseq2) only ships for Python 3.10-3.12, and Colab now runs a newer Python.
# So we build a small Python 3.12 environment inside Colab and run the test there.
#
# Use a FRESH runtime (Runtime > Disconnect and delete runtime), GPU = T4.
# Paste each block below into its own cell and run them in order.

# ============================ CELL 1: install (~3-5 min) ============================
!python --version
!pip -q install uv
!uv venv -q --clear /content/omni --python 3.12
# Pins, because omnilingual-asr doesn't pin these itself:
#  - torch/torchaudio together: fairseq2 needs torch 2.8.0; a newer torchaudio crashes against it.
#  - pyarrow 21: fairseq2 needs NumPy 1.x, and pyarrow 26+ refuses to load without NumPy 2.
!uv pip install -q --python /content/omni/bin/python omnilingual-asr jiwer librosa soundfile "torch==2.8.0" "torchaudio==2.8.0" "pyarrow==21.0.0"
!/content/omni/bin/python -c "import torch, omnilingual_asr; print('ready, GPU:', torch.cuda.is_available())"

# ============================ CELL 2: upload seshat_clips.zip ============================
import zipfile
from google.colab import files
up = files.upload()
zipfile.ZipFile(next(iter(up))).extractall("/content/clips")

%%writefile /content/score_omni.py
# ============================ CELL 3: write the test script ============================
# (the %%writefile line above must be the very first line of the cell)
import gc, glob, os, re
import jiwer, librosa, soundfile as sf, torch
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

def clean(s):
    s = re.sub(r"\[.*?\]", " ", s.lower())
    s = re.sub(r"[^\w' ]+", " ", s)
    return " ".join(s.split())

refs = {}
for line in open("/content/clips/transcription.md", encoding="utf-8"):
    m = re.match(r"\s*podcast\s+(\d{3})\s+(.*)", line, re.I)
    if m and clean(m.group(2)):
        refs[m.group(1)] = clean(m.group(2))

os.makedirs("/content/wav", exist_ok=True)
ids, wavs = [], []
for path in sorted(glob.glob("/content/clips/*")):
    m = re.search(r"(\d{3})", os.path.basename(path))
    if path.endswith(".md") or not m or m.group(1) not in refs:
        continue
    audio, _ = librosa.load(path, sr=16000)
    out = f"/content/wav/{m.group(1)}.wav"
    sf.write(out, audio, 16000)
    ids.append(m.group(1)); wavs.append(out)

# CTC = literal, sound-by-sound (cannot paraphrase). LLM = smarter, told the language.
# LLM_3B hangs at "parameter load 0/1111" on free Colab (runs out of RAM), so use LLM_1B there.
for card, lang in [("omniASR_CTC_1B", None), ("omniASR_LLM_1B", "nya_Latn")]:
    print(f"\n===== {card} =====", flush=True)
    pipe = ASRInferencePipeline(model_card=card)
    kwargs = {"batch_size": 4}
    if lang:
        kwargs["lang"] = [lang] * len(wavs)
    hyps = [clean(h) for h in pipe.transcribe(wavs, **kwargs)]
    for i, h in zip(ids, hyps):
        print(f"{i}\n  you:  {refs[i]}\n  omni: {h}")
    r = [refs[i] for i in ids]
    print(f"\n{card}: {jiwer.wer(r, hyps):.1%} of words wrong, {jiwer.cer(r, hyps):.1%} of letters wrong", flush=True)
    del pipe; gc.collect(); torch.cuda.empty_cache()

print("\nFor comparison - Seamless M4T v2: 66.8% words wrong, 40.7% letters wrong")

# ============================ CELL 4: run it ============================
!/content/omni/bin/python /content/score_omni.py
