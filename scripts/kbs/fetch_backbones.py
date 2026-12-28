"""Pre-fetch the alternative encoders for the backbone study (safetensors only)."""
import os
import sys
from huggingface_hub import snapshot_download

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "models", "hf_cache")
REPOS = ["csebuetnlp/banglabert", "csebuetnlp/banglishbert", "sagorsarker/bangla-bert-base",
         "bert-base-multilingual-cased", "xlm-roberta-base", "google/muril-base-cased",
         "distilbert-base-multilingual-cased"]
for repo in REPOS:
    try:
        p = snapshot_download(repo, cache_dir=CACHE,
                              allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.spm", "*.vocab"],
                              ignore_patterns=["*onnx*", "*tf_model*", "*flax*", "*rust*", "*.h5", "*.msgpack", "*.ot"])
        has_w = any(f.endswith(".safetensors") for f in os.listdir(p))
        if not has_w:   # repo only ships pytorch_model.bin
            p = snapshot_download(repo, cache_dir=CACHE, allow_patterns=["pytorch_model.bin"])
        sz = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs) / 1e6
        print(f"OK {repo}: {sz:.0f} MB", flush=True)
    except Exception as e:
        print(f"FAIL {repo}: {e}", flush=True)
