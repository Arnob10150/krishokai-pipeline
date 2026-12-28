"""
Review revision (Q1-019, Q1-011): crop-disease backbones on a near-duplicate-free split.

  python exp17_image_dedup.py split    # pHash all images, group near-duplicates, write the split
  python exp17_image_dedup.py train    # ResNet-50 / EfficientNet-B0 / MobileNetV3-Large x seeds 42, 1, 2

Images whose 64-bit DCT perceptual hashes differ in <= 4 bits are linked; linked
components are kept in one split (StratifiedGroupKFold, 20 folds -> 14/3/3 =
70/15/15). The ResNet-50 recipe of exp7 (AdamW 3e-5, batch 32, 6 epochs,
best-validation macro-F1, 224 px) is used for all three backbones. TEST once per run.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from scipy.fft import dctn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import AutoModelForImageClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import OUT, ROOT, extended_metrics, utf8_stdout  # noqa: E402
import exp7_image_models as e7  # noqa: E402

utf8_stdout()
RDIR = OUT / "review" / "image_dedup"
RDIR.mkdir(parents=True, exist_ok=True)
SPLIT = RDIR / "split.csv"
LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash(p):
    with Image.open(p) as im:
        a = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    f = dctn(a, type=2)[:8, :8]
    return int.from_bytes(np.packbits(f.flatten() > np.median(f)).tobytes(), "big")


def hamming_rows(block, allh):
    d = block[:, None] ^ allh[None, :]
    return LUT[d.view(np.uint8).reshape(d.shape + (8,))].sum(axis=2)


def make_split():
    df = pd.read_csv(e7.MANIFEST).reset_index(drop=True)
    cache = RDIR / "phash.npy"
    if cache.exists():
        hs = np.load(cache)
    else:
        with ThreadPoolExecutor(8) as pool:
            hs = np.array(list(pool.map(phash, df.filepath)), dtype=np.uint64)
        np.save(cache, hs)
    rows, cols = [], []
    for start in range(0, len(hs), 256):
        dist = hamming_rows(hs[start:start + 256], hs)
        r, c = np.nonzero(dist <= 4)
        rows.append(r + start); cols.append(c)
    r, c = np.concatenate(rows), np.concatenate(cols)
    n_comp, group = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(len(hs),) * 2))
    df["group"] = group
    folds = list(StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
                 .split(df, df["class_label"], df["group"]))
    part = np.empty(len(df), dtype=object)
    for k, (_, idx) in enumerate(folds):
        part[idx] = "test" if k < 3 else "val" if k < 6 else "train"
    df["split"] = part
    # verify: no test/val image within distance 4 of a training image
    trh = hs[df.split.values == "train"]
    check = {}
    for name in ("test", "val"):
        h = hs[df.split.values == name]
        mins = np.concatenate([hamming_rows(h[i:i + 256], trh).min(axis=1) for i in range(0, len(h), 256)])
        check[name] = dict(n=int(len(h)), min_dist_to_train=int(mins.min()))
    info = dict(n_images=len(df), n_groups=int(n_comp), images_in_multi_groups=int((df.group.map(df.group.value_counts()) > 1).sum()),
                sizes=df.split.value_counts().to_dict(), check=check,
                classes_missing={s: sorted(set(df.class_label) - set(df[df.split == s].class_label)) for s in ("train", "val", "test")})
    df[["filepath", "class_label", "group", "split"]].to_csv(SPLIT, index=False, encoding="utf-8")
    json.dump(info, open(RDIR / "split_info.json", "w"), indent=1)
    print(json.dumps(info, indent=1), flush=True)


ARCHS = {"ResNet-50": "hf:" + str(ROOT / "models" / "backbones" / "resnet-50"),   # public microsoft/resnet-50
         "EfficientNet-B0": "efficientnet_b0.ra_in1k",
         "MobileNetV3-Large": "mobilenetv3_large_100.ra_in1k"}


def build(arch, n):
    if arch.startswith("hf:"):
        m = AutoModelForImageClassification.from_pretrained(arch[3:], num_labels=n, ignore_mismatched_sizes=True)
        return m, True
    return timm.create_model(arch, pretrained=True, num_classes=n), False


def train():
    df = pd.read_csv(SPLIT)
    classes = sorted(df.class_label.unique()); label2id = {c: i for i, c in enumerate(classes)}
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    summ_path = RDIR / "summary.json"
    summary = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    tl_te = DataLoader(e7.ImgDS(te, label2id), batch_size=64, num_workers=2)
    for seed in (42, 1, 2):
        for name, arch in ARCHS.items():
            key = f"{name}|{seed}"
            if key in summary:
                continue
            torch.manual_seed(seed); np.random.seed(seed)
            model, hf = build(arch, len(classes)); model = model.to(e7.DEVICE)
            fwd = (lambda x: model(pixel_values=x).logits) if hf else model
            g = torch.Generator(); g.manual_seed(seed)
            tl = DataLoader(e7.ImgDS(tr, label2id), batch_size=e7.BS, shuffle=True, num_workers=2,
                            pin_memory=True, generator=g)
            vl = DataLoader(e7.ImgDS(va, label2id), batch_size=64, num_workers=2)
            opt = torch.optim.AdamW(model.parameters(), lr=e7.LR)
            scaler = torch.amp.GradScaler("cuda"); lossf = nn.CrossEntropyLoss()
            best, best_state, best_ep = -1.0, None, 0
            for ep in range(1, e7.EPOCHS + 1):
                model.train(); t0 = time.time()
                for x, y in tl:
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = lossf(fwd(x.to(e7.DEVICE)), y.to(e7.DEVICE))
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                vp, vg = e7.probs_of(model, vl, hf=hf)
                f1 = extended_metrics(vg, vp, classes)["macro_f1"]
                if f1 > best:
                    best, best_ep = f1, ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [{key} ep{ep}] val_f1={f1:.4f} ({time.time()-t0:.0f}s)", flush=True)
            model.load_state_dict(best_state)
            p, gold = e7.probs_of(model, tl_te, hf=hf)                     # TEST, once
            np.save(RDIR / f"probs_{name}_{seed}.npy", p); np.save(RDIR / "gold.npy", gold)
            m = extended_metrics(gold, p, classes); m["best_epoch"] = best_ep; m["val_macro_f1"] = best
            summary[key] = m
            print(f"  {key} TEST acc={m['accuracy']:.4f} mF1={m['macro_f1']:.4f}", flush=True)
            json.dump(summary, open(summ_path, "w"), indent=1, default=float)
            del model, opt, best_state; torch.cuda.empty_cache()


if __name__ == "__main__":
    {"split": make_split, "train": train}[sys.argv[1]]()
