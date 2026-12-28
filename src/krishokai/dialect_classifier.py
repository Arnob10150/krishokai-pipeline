from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from .dialect_rules import canonicalize_dialect_name, dialect_hint_scores
from .model_paths import resolve_hf_snapshot


# Eight-class roster. ORDER IS LOAD-BEARING: it must match the class indices the
# checkpoint was trained with (scripts/training/pooled_8class_data.py CLASSES),
# otherwise every prediction is silently mislabelled.
DIALECT_LABELS = [
    "চিটাগং",      # Chittagong
    "বরিশাল",      # Barisal
    "ময়মনসিংহ",    # Mymensingh
    "রংপুর",       # Rangpur
    "রাজশাহী",     # Rajshahi
    "সিলেট",       # Sylhet
    "নোয়াখালী",    # Noakhali
    "খুলনা",       # Khulna
]


@dataclass(frozen=True)
class DialectPrediction:
    label: str
    confidence: float
    distribution: dict[str, float]


class AgriDialectClassifier(nn.Module):
    """
    BanglaBERT-Agri classifier promoted from the thesis notebook into a reusable module.

    Architecture:
        BanglaBERT -> [CLS + attention pooling] -> gated projector
        -> multi-sample dropout -> classifier
    """

    def __init__(
        self,
        base_model_name: str,
        num_labels: int = 7,
        dropout_rate: float = 0.3,
        num_dropout_samples: int = 5,
    ):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(base_model_name)
        hidden_size = self.backbone.config.hidden_size
        self.attn_query = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
        self.attn_proj = nn.Linear(hidden_size, hidden_size)
        self.domain_proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 2, 1),
            nn.Sigmoid(),
        )
        self.dropouts = nn.ModuleList(
            [nn.Dropout(dropout_rate) for _ in range(num_dropout_samples)]
        )
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        cls_output = hidden_states[:, 0]

        projected = self.attn_proj(hidden_states)
        query = self.attn_query.expand(hidden_states.size(0), -1, -1)
        attn_scores = torch.bmm(projected, query.transpose(1, 2)).squeeze(-1)
        if attention_mask is not None:
            attn_scores = attn_scores.masked_fill(~attention_mask.bool(), float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_pooled = torch.bmm(attn_weights.unsqueeze(1), hidden_states).squeeze(1)

        combined = torch.cat([cls_output, attn_pooled], dim=-1)
        projected_features = self.domain_proj(combined)
        gate = self.gate(combined)
        fused = gate * projected_features + (1 - gate) * cls_output

        logits = torch.mean(
            torch.stack([self.classifier(dropout(fused)) for dropout in self.dropouts]),
            dim=0,
        )
        return logits


class AgriDialectDetector:
    def __init__(
        self,
        model_dir: Path,
        hf_cache_root: Path,
        device: torch.device | None = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model: AgriDialectClassifier | None = None

        candidate_backbones = []
        if (model_dir / "config.json").exists():  # self-contained dir (e.g. the MuRIL ensemble) ships its own backbone
            candidate_backbones.append(model_dir)
        try:
            candidate_backbones.append(
                resolve_hf_snapshot(
                    cache_root=hf_cache_root,
                    repo_dir_name="models--csebuetnlp--banglabert",
                )
            )
        except FileNotFoundError:
            pass
        candidate_backbones.append(model_dir.parent / "fine_tuned_banglabert_model")
        candidate_backbones.append(model_dir)

        # The deployed classifier may be a single checkpoint (agri_classifier.pt)
        # or the validation-selected ensemble (ckpt_*.pt). Load whatever is
        # present; predictions average the members' softmax, matching how the
        # reported accuracy was obtained.
        ckpt_paths = sorted(model_dir.glob("ckpt_*.pt"))
        single = model_dir / "agri_classifier.pt"
        if not ckpt_paths and single.exists():
            ckpt_paths = [single]

        self.models: list[AgriDialectClassifier] = []
        for backbone_path in candidate_backbones:
            if not backbone_path.exists():
                continue
            try:
                loaded = []
                for ckpt in ckpt_paths:
                    state_dict = torch.load(ckpt, map_location=self.device)
                    model = AgriDialectClassifier(str(backbone_path), num_labels=len(DIALECT_LABELS))
                    model.load_state_dict(state_dict, strict=False)
                    model.to(self.device).eval()
                    if self.device.type == "cuda":
                        model.half()  # FP16 halves the 3x238M MuRIL ensemble; FP32 + NLLB overruns this 16 GB box
                    loaded.append(model)
                if loaded:
                    self.models = loaded
                    self.model = loaded[0]      # kept for backward compatibility
                    break
            except Exception:
                continue

    def _heuristic_distribution(self, text: str) -> DialectPrediction:
        scores = dialect_hint_scores(text)
        best_label = "রাজশাহী"
        best_score = 0.0
        for label, score in scores.items():
            if score > best_score:
                best_score = score
                best_label = canonicalize_dialect_name(label)

        confidence = 0.58 if best_score <= 0 else min(0.94, 0.58 + best_score * 0.08)
        other_total = sum(score for label, score in scores.items() if label != best_label)
        remaining_mass = max(0.0, 1 - confidence)

        distribution = {
            label: (
                confidence
                if label == best_label
                else (
                    remaining_mass * (scores.get(label, 0.0) / other_total)
                    if other_total > 0
                    else remaining_mass / max(len(DIALECT_LABELS) - 1, 1)
                )
            )
            for label in DIALECT_LABELS
        }
        return DialectPrediction(
            label=best_label,
            confidence=confidence,
            distribution=distribution,
        )

    @torch.inference_mode()
    def predict(self, text: str) -> DialectPrediction:
        cleaned = str(text).strip()
        if not cleaned or self.model is None:
            return self._heuristic_distribution(cleaned)

        encoded = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        try:
            # Average the softmax over every loaded checkpoint. With a single
            # checkpoint this is identical to plain inference; with the
            # validation-selected ensemble it reproduces the reported accuracy.
            members = self.models or ([self.model] if self.model else [])
            summed = None
            for member in members:
                p = torch.softmax(member(encoded["input_ids"], encoded.get("attention_mask")), dim=-1)  # BERT tokenizers add token_type_ids, which forward() rejects
                summed = p if summed is None else summed + p
            probs = (summed / len(members))[0].float().detach().cpu().tolist()
            distribution = {
                label: float(prob)
                for label, prob in zip(DIALECT_LABELS, probs, strict=True)
            }

            hint_scores = dialect_hint_scores(cleaned)
            hint_total = sum(hint_scores.values())
            if hint_total > 0:
                hint_strength = max(hint_scores.values())
                heuristic_weight = 0.28 if hint_strength < 2.5 else 0.45
                for label in DIALECT_LABELS:
                    heuristic_prob = hint_scores.get(label, 0.0) / hint_total
                    distribution[label] = (
                        (1 - heuristic_weight) * distribution[label]
                        + heuristic_weight * heuristic_prob
                    )

            best_label = max(distribution.items(), key=lambda item: item[1])[0]
            return DialectPrediction(
                label=canonicalize_dialect_name(best_label),
                confidence=float(distribution[best_label]),
                distribution=distribution,
            )
        except Exception:
            return self._heuristic_distribution(cleaned)
