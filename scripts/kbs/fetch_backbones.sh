#!/usr/bin/env bash
# Resumable curl download of the alternative encoders into models/backbones/<name>/
# (the huggingface_hub client stalls on this network; curl does not).
cd "$(dirname "$0")/../.."
mkdir -p models/backbones
declare -A REPOS=(
  [banglabert]="csebuetnlp/banglabert"
  [banglishbert]="csebuetnlp/banglishbert"
  [bangla-bert-base]="sagorsarker/bangla-bert-base"
  [mbert]="google-bert/bert-base-multilingual-cased"
  [xlm-roberta-base]="FacebookAI/xlm-roberta-base"
  [muril]="google/muril-base-cased"
  [distilmbert]="distilbert/distilbert-base-multilingual-cased"
)
for name in ${NAMES:-banglabert banglishbert bangla-bert-base mbert xlm-roberta-base muril distilmbert}; do
  repo=${REPOS[$name]}; dir=models/backbones/$name; mkdir -p "$dir"
  files=$(curl -sS "https://huggingface.co/api/models/$repo" | python -c "
import json,sys
d=json.load(sys.stdin); names=[s['rfilename'] for s in d['siblings']]
keep=[n for n in names if n in ('config.json','tokenizer.json','tokenizer_config.json','vocab.txt','special_tokens_map.json','sentencepiece.bpe.model','spiece.model','spm.model')]
w='model.safetensors' if 'model.safetensors' in names else 'pytorch_model.bin'
print(' '.join(keep+[w]))")
  for f in $files; do
    for attempt in 1 2 3 4 5; do
      curl -sS -L -C - --retry 5 --retry-delay 5 -o "$dir/$f" "https://huggingface.co/$repo/resolve/main/$f" && break
      sleep 5
    done
  done
  echo "DONE $name: $(du -sh "$dir" | cut -f1)  files: $files"
done
echo "ALL DONE"
