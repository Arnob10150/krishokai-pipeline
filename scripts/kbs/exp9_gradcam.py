"""
Experiment 9 - explainability of the crop-disease branch with Grad-CAM and
Grad-CAM++ on two models (ResNet-50 and EfficientNet-B0).

  local  : per-image saliency for a panel of held-out test images
           (original | ResNet Grad-CAM | ResNet Grad-CAM++ | EffNet Grad-CAM | EffNet Grad-CAM++)
  global : class-level mean saliency maps averaged over up to N_GLOBAL test
           images of each class, plus quantitative summaries: saliency
           concentration (mass inside the central 50 % crop), Grad-CAM vs
           Grad-CAM++ agreement and cross-model agreement (Pearson r).
All figures are written at 600 dpi.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from transformers import AutoModelForImageClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp7_image_models import TF, MODELS_DIR, IMG_OUT, splits, DEVICE  # noqa: E402

FIG = Path(__file__).resolve().parents[2] / "release" / "kbs_manuscript" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
N_GLOBAL = 24
GLOBAL_CLASSES = ["Rice__Leaf_Blast", "Tomato__Early_blight", "Corn__Common_Rust",
                  "Potato__Late_Blight", "Wheat__Yellow_Rust", "Eggplant__Eggplant_fresh_leaf"]


class HFWrap(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m(pixel_values=x).logits


def load_models(n_classes):
    hf = AutoModelForImageClassification.from_pretrained(MODELS_DIR / "fine_tuned_multicrop_resnet50")
    res = HFWrap(hf).to(DEVICE).eval()
    eff = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=n_classes)
    eff.load_state_dict(torch.load(MODELS_DIR / "fine_tuned_multicrop_efficientnet_b0" / "model.pt",
                                   map_location="cpu"))
    eff = eff.to(DEVICE).eval()
    return {"ResNet-50": (res, [hf.resnet.encoder.stages[-1]]),
            "EfficientNet-B0": (eff, [eff.blocks[-1]])}


def cam_maps(model, layers, x, target):
    out = {}
    for name, C in (("Grad-CAM", GradCAM), ("Grad-CAM++", GradCAMPlusPlus)):
        with C(model=model, target_layers=layers) as cam:
            out[name] = cam(input_tensor=x, targets=[ClassifierOutputTarget(target)])[0]
    return out


def to_rgb(path):
    return np.asarray(Image.open(path).convert("RGB").resize((224, 224))) / 255.0


def pick_local_panel(te, classes, label2id, models):
    """Pick test images spread over crops, incl. one misclassification per model."""
    rng = np.random.default_rng(7)
    chosen = []
    for cls in GLOBAL_CLASSES[:5]:
        sub = te[te["class_label"] == cls]
        if len(sub):
            chosen.append(sub.iloc[rng.integers(len(sub))])
    # find a misclassified image for ResNet-50
    probs = np.load(IMG_OUT / "probs_ResNet-50.npy"); gold = np.load(IMG_OUT / "gold.npy")
    wrong = np.where(probs.argmax(1) != gold)[0]
    if len(wrong):
        chosen.append(te.iloc[int(wrong[rng.integers(len(wrong))])])
    return chosen


def main():
    classes, label2id, tr, va, te = splits()
    te = te.reset_index(drop=True)
    models = load_models(len(classes))
    # ── local panel ──
    panel = pick_local_panel(te, classes, label2id, models)
    cols = ["Input"] + [f"{m}\n{c}" for m in models for c in ("Grad-CAM", "Grad-CAM++")]
    fig, axes = plt.subplots(len(panel), len(cols), figsize=(2.1 * len(cols), 2.15 * len(panel)))
    local_rows = []
    for r, row in enumerate(panel):
        rgb = to_rgb(row["filepath"]); x = TF(Image.open(row["filepath"]).convert("RGB"))[None].to(DEVICE)
        gt = label2id[row["class_label"]]
        axes[r, 0].imshow(rgb); axes[r, 0].set_ylabel(row["class_label"].replace("__", "\n"), fontsize=7)
        c = 1
        for mname, (model, layers) in models.items():
            with torch.no_grad():
                pred = int(model(x).argmax(1))
            maps = cam_maps(model, layers, x, pred)
            for cname, cm in maps.items():
                axes[r, c].imshow(show_cam_on_image(rgb.astype(np.float32), cm, use_rgb=True))
                ok = "correct" if pred == gt else f"pred: {classes[pred].split('__')[1]}"
                # label inside the panel: the top row carries the column headers
                axes[r, c].text(0.5, 0.045, ok, transform=axes[r, c].transAxes, ha="center",
                                fontsize=5.6, color="white",
                                bbox=dict(facecolor="#1b7a1b" if pred == gt else "#c0392b",
                                          edgecolor="none", pad=1.3, alpha=0.9))
                c += 1
            local_rows.append({"image": row["filepath"], "gold": row["class_label"], "model": mname,
                               "pred": classes[pred], "correct": pred == gt})
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    for j, t in enumerate(cols):
        axes[0, j].set_title(t, fontsize=7, pad=4)
    fig.tight_layout(); fig.savefig(FIG / "gradcam_local.png", dpi=600); plt.close(fig)
    pd.DataFrame(local_rows).to_csv(IMG_OUT / "gradcam_local_panel.csv", index=False)
    print("local panel saved", flush=True)

    # ── global (class-level) maps ──
    summary = {}
    fig, axes = plt.subplots(len(GLOBAL_CLASSES), 4, figsize=(8.4, 2.1 * len(GLOBAL_CLASSES)))
    for r, cls in enumerate(GLOBAL_CLASSES):
        sub = te[te["class_label"] == cls].head(N_GLOBAL)
        target = label2id[cls]
        means = {}
        for mname, (model, layers) in models.items():
            acc = {"Grad-CAM": np.zeros((224, 224)), "Grad-CAM++": np.zeros((224, 224))}
            for _, row in sub.iterrows():
                x = TF(Image.open(row["filepath"]).convert("RGB"))[None].to(DEVICE)
                for cname, cm in cam_maps(model, layers, x, target).items():
                    acc[cname] += cm
            for cname in acc:
                m = acc[cname] / len(sub); means[(mname, cname)] = m
        c = 0
        for mname in models:
            for cname in ("Grad-CAM", "Grad-CAM++"):
                m = means[(mname, cname)]
                axes[r, c].imshow(m, cmap="jet", vmin=0, vmax=m.max())
                if r == 0:
                    axes[r, c].set_title(f"{mname}\n{cname}", fontsize=7)
                c += 1
        axes[r, 0].set_ylabel(cls.replace("__", "\n"), fontsize=7)
        def conc(m):
            return float(m[56:168, 56:168].sum() / m.sum())
        summary[cls] = {"n_images": int(len(sub)),
                        "concentration": {f"{a}|{b}": conc(m) for (a, b), m in means.items()},
                        "gradcam_vs_gradcampp_r": {a: float(np.corrcoef(means[(a, "Grad-CAM")].ravel(),
                                                                       means[(a, "Grad-CAM++")].ravel())[0, 1])
                                                    for a in models},
                        "cross_model_r": {c: float(np.corrcoef(means[("ResNet-50", c)].ravel(),
                                                               means[("EfficientNet-B0", c)].ravel())[0, 1])
                                          for c in ("Grad-CAM", "Grad-CAM++")}}
        print(cls, summary[cls]["cross_model_r"], flush=True)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(FIG / "gradcam_global.png", dpi=600); plt.close(fig)
    json.dump(summary, open(IMG_OUT / "gradcam_global_summary.json", "w"), indent=1)
    print("saved ->", FIG / "gradcam_global.png")


if __name__ == "__main__":
    main()
