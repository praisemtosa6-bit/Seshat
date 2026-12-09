# Fine-tune Omnilingual CTC 1B on your corrected clips, then redraft every episode with it - KAGGLE.
#
# ONE-TIME SETUP (notebook settings panel):
#   1. Accelerator -> GPU T4 x2 (or P100)      2. Internet -> On
#   3. Add Input -> Upload -> New dataset -> seshat_train.zip   (from Seshat/colab, ~50 MB)
#   For the redraft (CELL D) also attach, as before:
#      your episodes dataset   and   a dataset with drafts.jsonl
#
# Each block below goes into its own cell, in order. Keep %%writefile as the first line of its cell.
# Use a notebook that has ONLY these five cells: "Save & Run All" runs every cell in the notebook,
# old ones included.
# Next round (more corrected clips): rebuild the zip on the Mac, upload it as a NEW VERSION of the
# same dataset, run this again.

# ============================ CELL A: install (skip if this session already has it) ============================
!pip -q install uv
!uv venv -q --clear /kaggle/working/omni --python 3.12
!uv pip install -q --python /kaggle/working/omni/bin/python omnilingual-asr soundfile "torch==2.8.0" "torchaudio==2.8.0" "pyarrow==21.0.0"
!/kaggle/working/omni/bin/python -c "import torch, omnilingual_asr; print('ready, GPU:', torch.cuda.get_device_name(0))"

%%writefile /kaggle/working/finetune.py
# ============================ CELL B: write the script ============================
import glob, json, math, os, random, re, subprocess, sys, time, zipfile
import numpy as np, soundfile as sf, torch
from torch.nn.functional import layer_norm
from fairseq2.nn.batch_layout import BatchLayout
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

# ---- settings ----
CARD = "omniASR_CTC_1B"
EPOCHS = 10        # round 1 stopped improving after ~6-10
LR = 3e-5
BATCH_SECONDS = 60        # audio per training step; lower to 30 if you get "CUDA out of memory"
FREEZE_FRACTION = 0.5     # bottom half of the model stays as Meta trained it (less forgetting, less memory)
CKPT = "/kaggle/working/seshat_ctc.pt"
SR = 16000
MODE = sys.argv[1] if len(sys.argv) > 1 else "train"

random.seed(0); np.random.seed(0); torch.manual_seed(0)
dev = torch.device("cuda")


def clean(s):
    s = re.sub(r"\[[^\]]*\]", " ", s.lower()).replace("’", "'").replace("‘", "'")
    s = re.sub(r"[^\w' ]+", " ", s)
    return " ".join(s.split())


def edits(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]


def non_latin(t):
    return bool(re.search(r"[^\x00-\x7F’‘]", t))


def score(rows, hyps):
    ce = cn = we = wn = blank = 0
    for r, h in zip(rows, hyps):
        h = clean(h)
        ce += edits(h, r["text"]); cn += len(r["text"])
        we += edits(h.split(), r["text"].split()); wn += len(r["text"].split())
        blank += (not h)
    return 100 * ce / cn, 100 * we / wn, blank


def load_pipe(dtype):
    pipe = ASRInferencePipeline(model_card=CARD, dtype=dtype)
    return pipe, pipe.model


# =====================================================================================
if MODE == "train":
    found = glob.glob("/kaggle/input/**/train.jsonl", recursive=True)
    if not found:
        z = glob.glob("/kaggle/input/**/seshat_train*.zip", recursive=True)
        if not z:
            sys.exit("Can't find seshat_train.zip / train.jsonl under /kaggle/input - attach the dataset")
        zipfile.ZipFile(z[0]).extractall("/kaggle/working/data")
        found = ["/kaggle/working/data/train.jsonl"]
    ROOT = os.path.dirname(found[0])
    data = {}
    for split in ("train", "test", "gold"):
        data[split] = [json.loads(l) for l in open(f"{ROOT}/{split}.jsonl", encoding="utf-8") if l.strip()]
        for r in data[split]:
            r["path"] = f"{ROOT}/{r['file']}"
        print(f"{split:5} {len(data[split]):4} clips {sum(r['dur'] for r in data[split]) / 60:5.1f} min")

    pipe, model = load_pipe(torch.float32)
    enc = pipe.tokenizer.create_encoder()
    vi = pipe.tokenizer.vocab_info
    pad_idx = vi.pad_idx if vi.pad_idx is not None else 0

    unknown = set()
    for r in data["train"]:
        r["ids"] = enc(r["text"])
        for ch in set(r["text"]):
            if vi.unk_idx is not None and (enc(ch) == vi.unk_idx).any():
                unknown.add(ch)
    if unknown:
        print("characters the model has no letter for (it will learn to skip them):", "".join(sorted(unknown)))

    def evaluate(split):
        model.eval()
        with torch.inference_mode():
            hyps = [" ".join(str(h).split()) for h in pipe.transcribe([r["path"] for r in data[split]], batch_size=1)]
        return score(data[split], hyps), hyps

    t0 = time.time()
    before = {s: evaluate(s) for s in ("test", "gold")}
    for s, ((c, w, b), _) in before.items():
        print(f"BEFORE  {s:5}: letters wrong {c:5.1f}%  words wrong {w:5.1f}%  blank {b}", flush=True)

    # ---- what trains ----
    layers = model.encoder.layers
    n_frozen = int(len(layers) * FREEZE_FRACTION)
    for p in model.parameters():
        p.requires_grad = False
    for layer in list(layers)[n_frozen:]:
        for p in layer.parameters():
            p.requires_grad = True
    for name, m in model.named_children():
        if name not in ("encoder_frontend", "encoder", "masker"):
            for p in m.parameters():
                p.requires_grad = True
    for name, p in model.encoder.named_parameters():
        if not name.startswith("layers."):
            p.requires_grad = True   # final layer norm
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"{len(layers)} layers, bottom {n_frozen} frozen; training {sum(p.numel() for p in trainable) / 1e6:.0f}M "
          f"of {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M weights", flush=True)
    try:
        from fairseq2.models.utils.ac import apply_layerwise_ac
        apply_layerwise_ac(layers, 1)   # recompute activations instead of storing them: less memory
    except Exception as e:
        print("activation checkpointing off:", e)

    # ---- batches of similar length ----
    rows = sorted(data["train"], key=lambda r: r["dur"])
    batches, cur, secs = [], [], 0.0
    for r in rows:
        if cur and (secs + r["dur"] > BATCH_SECONDS or len(cur) >= 16):
            batches.append(cur); cur, secs = [], 0.0
        cur.append(r); secs += r["dur"]
    if cur:
        batches.append(cur)
    audio_cache = {}

    def wav(r):
        if r["path"] not in audio_cache:
            w, sr = sf.read(r["path"], dtype="float32")
            assert sr == SR, r["path"]
            t = torch.from_numpy(w if w.ndim == 1 else w.mean(1))
            audio_cache[r["path"]] = layer_norm(t, t.shape)   # same normalisation the model uses when transcribing
        return audio_cache[r["path"]]

    def make_batch(b):
        ws = [wav(r) for r in b]
        src = torch.zeros(len(b), max(len(w) for w in ws))
        for i, w in enumerate(ws):
            src[i, : len(w)] = w
        tg = torch.full((len(b), max(len(r["ids"]) for r in b)), pad_idx, dtype=torch.int64)
        for i, r in enumerate(b):
            tg[i, : len(r["ids"])] = r["ids"]
        src, tg = src.to(dev), tg.to(dev)
        return (src, BatchLayout(src.shape, seq_lens=[len(w) for w in ws], device=dev),
                tg, BatchLayout(tg.shape, seq_lens=[len(r["ids"]) for r in b], device=dev))

    bf16 = torch.cuda.get_device_capability()[0] >= 8
    amp = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not bf16)
    opt = torch.optim.AdamW(trainable, lr=LR, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
    total = EPOCHS * len(batches)
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))

    best_cer, best_state, best_epoch = before["test"][0][0], None, 0
    print(f"\ntraining: {EPOCHS} rounds x {len(batches)} steps\n", flush=True)
    for ep in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(batches)
        losses = []
        for b in batches:
            src, sl, tg, tl = make_batch(b)
            with torch.autocast("cuda", dtype=amp):
                loss = model(src, sl, tg, tl) / len(b)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
        (c, w, bl), _ = evaluate("test")
        mark = ""
        if c < best_cer:
            best_cer, best_epoch, mark = c, ep, "  <- best so far"
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        print(f"round {ep:2}: loss {np.mean(losses):6.1f} | test letters wrong {c:5.1f}%  words wrong {w:5.1f}%  "
              f"blank {bl}{mark}   ({(time.time() - t0) / 60:.0f} min)", flush=True)
        torch.cuda.empty_cache()

    if best_state is None:
        sys.exit("\nThe model never beat the original on your test clips - nothing saved. Tell Claude the numbers above.")
    model.load_state_dict(best_state)
    after = {s: evaluate(s) for s in ("test", "gold")}

    print(f"\n================ RESULT (best was round {best_epoch}) ================")
    print("                           letters wrong     words wrong")
    names = {"test": "podcast test clips", "gold": "your hand-typed clips"}
    for s in ("test", "gold"):
        (c0, w0, _), _ = before[s]
        (c1, w1, _), _ = after[s]
        print(f"{names[s]:24}  {c0:5.1f}% -> {c1:5.1f}%    {w0:5.1f}% -> {w1:5.1f}%")

    with open("/kaggle/working/test_predictions.jsonl", "w", encoding="utf-8") as f:
        for s in ("test", "gold"):
            for r, h0, h1 in zip(data[s], before[s][1], after[s][1]):
                f.write(json.dumps({"split": s, "file": r["file"], "you": r["text"], "before": clean(h0),
                                    "after": clean(h1)}, ensure_ascii=False) + "\n")
    print("\nexamples (you / before / after):")
    for r, h0, h1 in list(zip(data["test"], before["test"][1], after["test"][1]))[:6]:
        print(f"  you:    {r['text'][:100]}\n  before: {clean(h0)[:100]}\n  after:  {clean(h1)[:100]}\n")

    sd = {k.replace("_checkpoint_wrapped_module.", ""): v.half() if v.is_floating_point() else v
          for k, v in best_state.items()}
    torch.save(sd, CKPT)
    print(f"saved {CKPT} ({os.path.getsize(CKPT) / 1e9:.1f} GB)")

# =====================================================================================
elif MODE == "redraft":
    BS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    AUDIO_EXT = (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus")

    def slug(name):
        s = os.path.splitext(os.path.basename(name))[0].lower()
        s = re.sub(r"_(\d+kbps|mp3)$", "", s)
        return re.sub(r"[^a-z0-9]+", "", s)

    if not os.path.exists(CKPT):
        sys.exit("No fine-tuned model in this session - run CELL C first")
    src = glob.glob("/kaggle/input/**/drafts.jsonl", recursive=True)
    if not src:
        sys.exit("drafts.jsonl not found - attach it as a dataset")
    rows = [json.loads(l) for l in open(src[0], encoding="utf-8") if l.strip()]
    files = {slug(p): p for p in glob.glob("/kaggle/input/**/*", recursive=True) + glob.glob("/kaggle/working/episodes/**/*", recursive=True)
             if p.lower().endswith(AUDIO_EXT) and "usable data" not in p.lower()}

    pipe, model = load_pipe(torch.bfloat16)
    sd = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(sd)
    model.eval()

    out = "/kaggle/working/drafts_v2.jsonl"
    new = {}
    if os.path.exists(out):   # carry on from an earlier run that stopped part-way
        for l in open(out, encoding="utf-8"):
            r = json.loads(l)
            if r.get("redraft") == "seshat_ctc":
                new[r["id"]] = r["draft"]
        print(f"resuming: {len(new)} clips already redone", flush=True)

    def write_out():
        tmp = out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                if r["id"] in new:
                    h = new[r["id"]]
                    r = {**r, "draft_v0": r.get("draft_v0", r["draft"]), "draft": h,
                         "flag": "wrong_script" if non_latin(h) else ("empty" if not h else ""), "redraft": "seshat_ctc"}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, out)

    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["episode_key"], []).append(r)
    t0 = time.time()
    for n, (key, rs) in enumerate(by_ep.items(), 1):
        if all(r["id"] in new for r in rs):
            print(f"[{n}/{len(by_ep)}] {rs[0]['episode'][:50]}: already done", flush=True); continue
        if key not in files:
            print("episode not attached, keeping old drafts:", rs[0]["episode"]); continue
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", files[key], "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        audio = np.frombuffer(raw, dtype=np.float32)
        clips = [{"waveform": audio[int(r["start"] * SR): int(r["end"] * SR)].copy(), "sample_rate": SR} for r in rs]
        with torch.inference_mode():
            hyps = [" ".join(str(h).split()) for h in pipe.transcribe(clips, batch_size=BS)]
        for r, h in zip(rs, hyps):
            new[r["id"]] = h
        write_out()   # saved after every episode, so a stop loses at most one episode
        blanks = sum(1 for h in hyps if not h)
        print(f"[{n}/{len(by_ep)}] {rs[0]['episode'][:50]}: {len(rs)} clips, {blanks} blank, saved  ({(time.time() - t0) / 60:.0f} min)", flush=True)

    write_out()
    left = sum(1 for l in open(out, encoding="utf-8") if json.loads(l)["flag"])
    print(f"wrote {out}: {len(rows)} clips, {len(new)} redone, {left} blank or wrong script")

# ============================ CELL C: fine-tune (~20-40 min) ============================
!/kaggle/working/omni/bin/python /kaggle/working/finetune.py train

# ============================ CELL D: redraft every episode with the new model (~45 min) ============================
# Only if CELL C's RESULT shows the podcast test clips got better.
# Saves after every episode. If it stops part-way (same session), just run this cell again: it carries on.
!/kaggle/working/omni/bin/python /kaggle/working/finetune.py redraft 1

# ============================ CELL E: download the new drafts ============================
from IPython.display import FileLink
FileLink("drafts_v2.jsonl")
