"""
Experiment 7 - two additional crop-disease backbones (EfficientNet-B0 and
MobileNetV3-Large, ImageNet-pretrained via timm) trained with exactly the
ResNet-50 recipe of the thesis (same stratified 70/15/15 split, seed 42,
AdamW 3e-5, batch 32, 6 epochs, best-val-macro-F1 checkpoint, 224 px), then
all three models are evaluated once on the untouched test split with the
extended metric suite. Test probabilities are saved for calibration / ROC /
lift curves and for the McNemar tests.

  python exp7_image_models.py train    # trains efficientnet_b0 + mobilenetv3_large_100
  python exp7_image_models.py eval     # evaluates resnet50 (thesis) + the two above
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoModelForImageClassification

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ocr_multicrop"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_classifier import MANIFEST, SEED, make_splits  # noqa: E402
from common_dialect import OUT, extended_metrics, utf8_stdout  # noqa: E402

DEVICE = torch.device("cuda")
IMG_OUT = OUT / "image"
IMG_OUT.mkdir(parents=True, exist_ok=True)
MODELS_DIR = ROOT / "models"
TIMM = {"EfficientNet-B0": "efficientnet_b0.ra_in1k",
        "MobileNetV3-Large": "mobilenetv3_large_100.ra_in1k"}
BS, EPOCHS, LR = 32, 6, 3e-5
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize(MEAN, STD)])


class ImgDS(Dataset):
    def __init__(self, df, label2id):
        self.paths = df["filepath"].tolist()
        self.y = [label2id[c] for c in df["class_label"]]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return TF(Image.open(self.paths[i]).convert("RGB")), self.y[i]


def splits():
    df = pd.read_csv(MANIFEST)
    classes = sorted(df["class_label"].unique())
    label2id = {c: i for i, c in enumerate(classes)}
    tr, va, te = make_splits(df)
    return classes, label2id, tr, va, te


def probs_of(model, loader, hf=False):
    model.eval(); ps, gs = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in loader:
            lg = model(pixel_values=x.to(DEVICE)).logits if hf else model(x.to(DEVICE))
            ps.append(torch.softmax(lg.float(), -1).cpu()); gs.extend(y.tolist())
    return torch.cat(ps).numpy(), np.array(gs)


def train_one(name, arch, classes, label2id, tr, va):
    torch.manual_seed(SEED)
    model = timm.create_model(arch, pretrained=True, num_classes=len(classes)).to(DEVICE)
    tl = DataLoader(ImgDS(tr, label2id), batch_size=BS, shuffle=True, num_workers=4, pin_memory=True)
    vl = DataLoader(ImgDS(va, label2id), batch_size=64, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler("cuda")
    lossf = nn.CrossEntropyLoss()
    best, hist = -1.0, []
    out_dir = MODELS_DIR / f"fine_tuned_multicrop_{arch.split('.')[0]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ep in range(1, EPOCHS + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in tl:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(x.to(DEVICE)), y.to(DEVICE))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item()
        vp, vg = probs_of(model, vl)
        m = extended_metrics(vg, vp, classes)
        hist.append(dict(epoch=ep, train_loss=tot / len(tl), val_accuracy=m["accuracy"],
                         val_macro_f1=m["macro_f1"], val_loss=m["log_loss"], secs=time.time() - t0))
        star = ""
        if m["macro_f1"] > best:
            best = m["macro_f1"]; torch.save(model.state_dict(), out_dir / "model.pt"); star = " *"
        print(f"  [{name} ep{ep}] loss={tot/len(tl):.4f} val_acc={m['accuracy']:.4f} "
              f"val_f1={m['macro_f1']:.4f} ({time.time()-t0:.0f}s){star}", flush=True)
        json.dump(hist, open(IMG_OUT / f"history_{name}.json", "w"), indent=1)
    json.dump({"arch": arch, "classes": classes, "recipe": dict(bs=BS, epochs=EPOCHS, lr=LR,
               optimizer="AdamW", size=224)}, open(out_dir / "meta.json", "w"), indent=1)
    del model; torch.cuda.empty_cache()


def main():
    utf8_stdout()
    classes, label2id, tr, va, te = splits()
    print(f"train={len(tr)} val={len(va)} test={len(te)} classes={len(classes)}", flush=True)
    if sys.argv[1] == "train":
        for name, arch in TIMM.items():
            print(f"\n=== training {name} ({arch})", flush=True)
            train_one(name, arch, classes, label2id, tr, va)
        return
    # ── eval: thesis ResNet-50 + the two new models, TEST once each ──
    tl = DataLoader(ImgDS(te, label2id), batch_size=64, num_workers=4)
    summary = {}
    hf = AutoModelForImageClassification.from_pretrained(MODELS_DIR / "fine_tuned_multicrop_resnet50").to(DEVICE)
    assert [hf.config.id2label[i] for i in range(len(classes))] == classes
    p, g = probs_of(hf, tl, hf=True); del hf; torch.cuda.empty_cache()
    np.save(IMG_OUT / "probs_ResNet-50.npy", p); np.save(IMG_OUT / "gold.npy", g)
    summary["ResNet-50"] = extended_metrics(g, p, classes)
    summary["ResNet-50"]["params_M"] = 25.6
    print(f"ResNet-50 test acc={summary['ResNet-50']['accuracy']:.4f}", flush=True)
    for name, arch in TIMM.items():
        d = MODELS_DIR / f"fine_tuned_multicrop_{arch.split('.')[0]}"
        model = timm.create_model(arch, pretrained=False, num_classes=len(classes)).to(DEVICE)
        model.load_state_dict(torch.load(d / "model.pt", map_location=DEVICE))
        p, g2 = probs_of(model, tl); assert (g2 == g).all()
        np.save(IMG_OUT / f"probs_{name}.npy", p)
        summary[name] = extended_metrics(g, p, classes)
        summary[name]["params_M"] = sum(x.numel() for x in model.parameters()) / 1e6
        # throughput on the target GPU (batch 64, fp16)
        x = torch.randn(64, 3, 224, 224, device=DEVICE)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(3): model(x)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(10): model(x)
            torch.cuda.synchronize()
        summary[name]["img_per_s"] = 640 / (time.time() - t0)
        print(f"{name} test acc={summary[name]['accuracy']:.4f} mF1={summary[name]['macro_f1']:.4f}", flush=True)
        del model; torch.cuda.empty_cache()
    hf = AutoModelForImageClassification.from_pretrained(MODELS_DIR / "fine_tuned_multicrop_resnet50").to(DEVICE)
    x = torch.randn(64, 3, 224, 224, device=DEVICE)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(3): hf(pixel_values=x)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(10): hf(pixel_values=x)
        torch.cuda.synchronize()
    summary["ResNet-50"]["img_per_s"] = 640 / (time.time() - t0)
    json.dump({"classes": classes, "n_test": int(len(g)), "models": summary},
              open(IMG_OUT / "image_models_summary.json", "w"), indent=1, default=float)
    print("saved ->", IMG_OUT / "image_models_summary.json")


if __name__ == "__main__":
    main()
