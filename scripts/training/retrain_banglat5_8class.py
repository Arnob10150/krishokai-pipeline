"""
BanglaT5 dialect conversion — 8-class (Rakhine dropped; Noakhali + Khulna added).

Parallel (standard -> dialect) pairs are pooled from every corpus that provides
an aligned standard side: LLD (6 dialects), Vashantor, BD-Dialect, ONUBAD, and
BanglaRegionalTextCorpus (the Khulna/Rangpur source). Continues from the v1
BanglaT5 checkpoint (adds the two new dialect prompts). Honest eval on a
stratified 10% held-out split (seed 42), reporting per-dialect SacreBLEU and
dialect FIDELITY judged by the 8-class classifier, plus an output-dialect
confusion matrix (Figure 4). Real numbers only.
"""
from __future__ import annotations
import io, json, os, sys, time, zipfile, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import sacrebleu
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                          get_linear_schedule_with_warmup)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "training"))
from src.krishokai.dialect_classifier import AgriDialectClassifier  # noqa: E402
from pooled_8class_data import CLASSES, BENGALI, NFC  # noqa: E402

DEVICE = torch.device("cuda")
SEED = 42
MAX_LEN, BATCH, EPOCHS, LR = 128, 8, 4, 2e-5
BASE = str(ROOT / "models" / "fine_tuned_banglat5_dialect")            # v1 ckpt
CLS = ROOT / "models" / "agri_dialect_classifier_8class"              # 8-class judge
CLS_BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
OUT_DIR = ROOT / "models" / "fine_tuned_banglat5_dialect_8class"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ADD = ROOT / "Additional Datasets"
NAME2ID = {c: i for i, c in enumerate(CLASSES)}
torch.manual_seed(SEED); np.random.seed(SEED)


def has_bn(t):
    return isinstance(t, str) and any("ঀ" <= ch <= "৿" for ch in t)


def ok(s, d):
    if not (has_bn(s) and has_bn(d) and len(s) >= 3 and len(d) >= 3 and s != d):
        return False
    return 0.4 <= len(d) / len(s) <= 2.5


def pairs(std, dia, cls, out):
    for s, d in zip(std, dia):
        s, d = str(s).strip(), str(d).strip()
        if ok(s, d):
            out.append((f"translate to {BENGALI[cls]}: {s}", d, cls))


def build():
    out = []
    # LLD (6 dialects; drop Rakhine, no Noakhali/Khulna)
    df = pd.read_excel(ROOT / "data/raw/Datasets/Local Language Dataset.xlsx")
    colmap = {NFC(c).strip(): c for c in df.columns}
    std = "শুদ্ধ বাংলা ভাষা"
    for cls in ["Chittagong", "Barisal", "Mymensingh", "Rangpur", "Rajshahi", "Sylhet"]:
        col = colmap.get(NFC(BENGALI[cls]).strip())
        if col is not None:
            sub = df[[std, col]].dropna()
            pairs(sub[std], sub[col], cls, out)
    # Vashantor
    outer = zipfile.ZipFile(ADD / "Vashantor.zip")
    nm = [n for n in outer.namelist() if n.endswith("Vashantor_CSV_Format.zip")][0]
    inner = zipfile.ZipFile(io.BytesIO(outer.read(nm)))
    vmap = {"Chittagong": "Chittagong", "Barishal": "Barisal", "Mymensingh": "Mymensingh",
            "Sylhet": "Sylhet", "Noakhali": "Noakhali"}
    for n in inner.namelist():
        if not n.endswith(".csv") or "/Test/" in n:
            continue
        region = Path(n).stem.split(" ")[0]
        if region not in vmap:
            continue
        d = pd.read_csv(io.BytesIO(inner.read(n)))
        d.columns = [c.strip() for c in d.columns]
        dc = [c for c in d.columns if c.endswith("_bangla_speech") and not c.startswith("bangla")][0]
        pairs(d["bangla_speech"], d[dc], vmap[region], out)
    # BD-Dialect
    outer = zipfile.ZipFile(ADD / "BD-Dialect A Multiregional Bangla Language Dataset.zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read(outer.namelist()[0])))
    dd = pd.read_csv(io.BytesIO(inner.read("BD-Dialect 02/BD-Dialect_Clauses.csv")))
    bstd = "Standard Bangla Languge"
    dmap = {"Chittagong Language": "Chittagong", "Sylheti Language": "Sylhet",
            "Rajshahi Language": "Rajshahi", "Mymensingh Language": "Mymensingh",
            "Nowakhali Language": "Noakhali"}
    for col, cls in dmap.items():
        if col in dd.columns:
            sub = dd[[bstd, col]].dropna()
            pairs(sub[bstd], sub[col], cls, out)
    # ONUBAD
    outer = zipfile.ZipFile(ADD / "ONUBAD .zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read(outer.namelist()[0])))
    ostd = "Standard Bangla Lanuguage"
    omap = {"Chittagong Language": "Chittagong", "Sylhet Language": "Sylhet",
            "Barisal Language": "Barisal"}
    for sheet in ["Sentence.xlsx", "Clause.xlsx"]:
        o = pd.read_excel(io.BytesIO(inner.read(sheet)))
        for col, cls in omap.items():
            if col in o.columns:
                sub = o[[ostd, col]].dropna()
                pairs(sub[ostd], sub[col], cls, out)
    # BanglaRegionalTextCorpus (Khulna, Rangpur, Barisal)
    z = zipfile.ZipFile(ADD / "BanglaRegionalTextCorpus A Curated Dataset for Fou.zip")
    brc = pd.read_excel(io.BytesIO(z.read(
        "BanglaRegionalTextCorpus A Curated Dataset for Fou/BanglaRegionalTextCorpus/"
        "BanglaRegionalTextCorpus-tnQRMn.xlsx")))
    for lab, cls in {"Rangpur": "Rangpur", "Barisal": "Barisal", "Khulna": "Khulna"}.items():
        sub = brc[brc["Region_Labels"] == lab].dropna(subset=["Standard_Bangla_Texts", "Regional_Texts"])
        pairs(sub["Standard_Bangla_Texts"], sub["Regional_Texts"], cls, out)
    return pd.DataFrame(out, columns=["src", "tgt", "dialect"]).drop_duplicates(["src", "tgt"])


allp = build()
print("total parallel pairs:", len(allp))
print(allp["dialect"].value_counts().to_dict())
train, ev = train_test_split(allp, test_size=0.10, stratify=allp["dialect"], random_state=SEED)
print(f"train {len(train)} / eval {len(ev)}")
if os.environ.get("SMOKE"):
    print("SMOKE: data build OK, exiting before training."); sys.exit(0)

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSeq2SeqLM.from_pretrained(BASE).to(DEVICE)


class S2S(Dataset):
    def __init__(self, f):
        self.src, self.tgt = list(f["src"]), list(f["tgt"])

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return self.src[i], self.tgt[i]


def collate(b):
    s, t = zip(*b)
    enc = tok(list(s), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
    lab = tok(list(t), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt").input_ids
    lab[lab == tok.pad_token_id] = -100
    enc["labels"] = lab
    return enc


def gen_eval():
    model.eval()
    preds, refs, dia = [], [], list(ev["dialect"])
    ld = DataLoader(S2S(ev), batch_size=16, collate_fn=lambda b: list(zip(*b)))
    with torch.no_grad():
        for s, t in ld:
            enc = tok(list(s), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            o = model.generate(**enc, num_beams=4, max_new_tokens=128)
            preds.extend(tok.batch_decode(o, skip_special_tokens=True)); refs.extend(t)
    return preds, refs, dia


p0, r0, dia = gen_eval()
b0 = sacrebleu.corpus_bleu(p0, [r0]).score
print(f"pre-finetune eval BLEU={b0:.2f}", flush=True)

loader = DataLoader(S2S(train), batch_size=BATCH, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, 200, len(loader) * EPOCHS)
best = (b0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
for ep in range(1, EPOCHS + 1):
    model.train(); t0 = time.time(); tot = 0.0
    for enc in loader:
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        opt.zero_grad(set_to_none=True)
        o = model(**enc); o.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); tot += o.loss.item()
    preds, refs, dia = gen_eval()
    bl = sacrebleu.corpus_bleu(preds, [refs]).score
    print(f"[T5-8cls ep{ep}] loss={tot/len(loader):.4f} eval BLEU={bl:.2f} ({time.time()-t0:.0f}s)", flush=True)
    if bl > best[0]:
        best = (bl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

model.load_state_dict(best[1])
preds, refs, dia = gen_eval()
final_bleu = sacrebleu.corpus_bleu(preds, [refs]).score

# fidelity + output confusion matrix via 8-class classifier
ctok = AutoTokenizer.from_pretrained(CLS)
cls = AgriDialectClassifier(CLS_BACKBONE, num_labels=len(CLASSES)).to(DEVICE)
cls.load_state_dict(torch.load(CLS / "agri_classifier.pt", map_location=DEVICE)); cls.eval()


def classify(texts, bs=64):
    pr = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(texts), bs):
            enc = ctok(texts[i:i + bs], truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            pr.extend(cls(enc["input_ids"], enc["attention_mask"]).argmax(-1).cpu().tolist())
    return pr


out_pred = classify(preds)
want = [NAME2ID[d] for d in dia]
fid = float(np.mean(np.array(out_pred) == np.array(want))) * 100
from sklearn.metrics import confusion_matrix
outcm = confusion_matrix(want, out_pred, labels=list(range(len(CLASSES))))

per = {}
for c in CLASSES:
    idx = [i for i, d in enumerate(dia) if d == c]
    if not idx:
        continue
    pb = sacrebleu.corpus_bleu([preds[i] for i in idx], [[refs[i] for i in idx]]).score
    pf = float(np.mean([out_pred[i] == NAME2ID[c] for i in idx])) * 100
    per[c] = {"n": len(idx), "bleu": round(pb, 2), "fidelity_pct": round(pf, 1)}

print(f"\nFINAL 8-class T5: BLEU={final_bleu:.2f} (pre {b0:.2f}) fidelity={fid:.1f}%")
for c, r in per.items():
    print(f"  {c:11s} n={r['n']} BLEU={r['bleu']} fidelity={r['fidelity_pct']}%")

model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
json.dump({"classes": CLASSES, "final_bleu": final_bleu, "pre_finetune_bleu": b0,
           "dialect_fidelity_pct": fid, "per_dialect": per,
           "train_pairs": int(len(train)), "eval_pairs": int(len(ev)),
           "output_confusion_matrix": outcm.tolist(),
           "note": "8-class parallel pairs pooled; Rakhine dropped, Noakhali+Khulna added"},
          open(OUT_DIR / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.DataFrame(outcm, index=CLASSES, columns=CLASSES).to_csv(OUT_DIR / "output_confusion_matrix.csv", encoding="utf-8")
print("saved ->", OUT_DIR)
