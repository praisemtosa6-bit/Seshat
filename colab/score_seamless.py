# Paste this whole thing into ONE Colab cell (after Runtime > Restart session).
# When it asks, upload seshat_clips.zip from Seshat/colab/.
!pip -q install jiwer
import glob, os, re, zipfile
import jiwer, librosa, torch
from google.colab import files
from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

up = files.upload()
zipfile.ZipFile(next(iter(up))).extractall("clips")

MODEL = "facebook/seamless-m4t-v2-large"
proc = AutoProcessor.from_pretrained(MODEL)
model = SeamlessM4Tv2ForSpeechToText.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")

def clean(s):
    s = re.sub(r"\[.*?\]", " ", s.lower())      # drop [kuseka] etc.
    s = re.sub(r"[^\w' ]+", " ", s)             # drop punctuation, keep apostrophes
    return " ".join(s.split())

refs = {}
for line in open("clips/transcription.md", encoding="utf-8"):
    m = re.match(r"\s*podcast\s+(\d{3})\s+(.*)", line, re.I)
    if m and clean(m.group(2)):
        refs[m.group(1)] = clean(m.group(2))

rows = []
for path in sorted(glob.glob("clips/*")):
    m = re.search(r"(\d{3})", os.path.basename(path))
    if path.endswith(".md") or not m or m.group(1) not in refs:
        continue
    audio, _ = librosa.load(path, sr=16000)
    feats = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
    feats = {k: (v.to("cuda", torch.float16) if v.is_floating_point() else v.to("cuda")) for k, v in feats.items()}
    with torch.no_grad():
        ids = model.generate(**feats, tgt_lang="nya")
    hyp = clean(proc.tokenizer.decode(ids[0], skip_special_tokens=True))
    rows.append((m.group(1), refs[m.group(1)], hyp))
    print(f"{m.group(1)}\n  you:      {refs[m.group(1)]}\n  seamless: {hyp}\n")

wer = jiwer.wer([r for _, r, _ in rows], [h for _, _, h in rows])
print(f"Seamless M4T v2 on {len(rows)} clips: {wer:.1%} of words wrong")
