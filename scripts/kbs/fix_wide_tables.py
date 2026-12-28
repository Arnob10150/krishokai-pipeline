"""
Rewrites the two hand-written wide tables in main.tex (architectural
specification and final hyper-parameters) so they fit the CAS double-column
page: fewer columns, \small type, and \tabular* with @{\extracolsep{\fill}}.
"""
import re
from pathlib import Path

M = Path(__file__).resolve().parents[2] / "release" / "kbs_manuscript" / "main.tex"
s = M.read_text(encoding="utf-8")

SPEC = r"""\begin{table*}[width=\textwidth,pos=h]
\caption{Architectural specification of every model used in the system and in the experiments. ``Role'' gives the pipeline stage (Fig.~\ref{fig:pipeline}) or the study the model appears in.}\label{tab:spec}
\small
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}llrlll@{}}
\toprule
Model & Family / pre-training objective & Params & Precision & Input & Role \\
\midrule
BanglaBERT-Agri & ELECTRA discriminator + attention-pooled gated head & 110\,M & FP16 AMP & 64 wp & Stage 1; main study \\
BanglaBERT (stock) & ELECTRA discriminator & 110\,M & FP16 AMP & 64 wp & backbone study \\
BanglishBERT & ELECTRA, Bangla + English & 110\,M & FP16 AMP & 64 wp & backbone study \\
Bangla-BERT-Base & BERT, masked LM & 165\,M & FP16 AMP & 64 wp & backbone study \\
mBERT & BERT, masked LM, 104 languages & 178\,M & FP16 AMP & 64 wp & backbone study \\
XLM-R-Base & RoBERTa, masked LM, 100 languages & 278\,M & FP16 AMP & 64 wp & backbone study \\
MuRIL & BERT, masked LM + translation LM, 17 Indian languages & 238\,M & FP16 AMP & 64 wp & backbone study \\
DistilmBERT & distilled BERT, 6 layers & 135\,M & FP16 AMP & 64 wp & backbone study \\
\midrule
BanglaT5 & T5 encoder--decoder, span corruption & 247\,M & FP32 & 48 / 48 wp & Stage 5 \\
MPNet (multilingual) & sentence transformer, permuted LM & 278\,M & FP32 & 128 wp & Stage 3 \\
NLLB-200 distilled & seq2seq MT, 200 languages & 600\,M & FP32 & 256 wp & Stage 4 \\
Candidate LLMs & decoder-only, 4-bit NF4 quantised & 1.5--7\,B & NF4 / FP16 & 512 tok & optional Stage 4 \\
\midrule
ResNet-50 & residual CNN & 25.6\,M & FP16 AMP & $224^2$ px & vision branch \\
EfficientNet-B0 & compound-scaled CNN & 5.3\,M & FP16 AMP & $224^2$ px & vision branch \\
MobileNetV3-Large & NAS mobile CNN & 5.5\,M & FP16 AMP & $224^2$ px & vision branch \\
\bottomrule
\end{tabular*}
\end{table*}"""

HPAR = r"""\begin{table*}[width=\textwidth,pos=h]
\caption{Final training and decoding settings. The dialect-identifier row is the manual-grid configuration used in the deployed ensemble; the Optuna and PSO winners are reported in Section~\ref{sec:hpo_res}. Optimizer-study learning rates: AdamW, Adam, RAdam and NAdam $5\times10^{-5}$; SGD-Nesterov $2\times10^{-3}$; RMSprop $10^{-5}$; Adagrad $5\times10^{-4}$; Lion $10^{-5}$.}\label{tab:hparams}
\small
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lllll@{}}
\toprule
Component & Optimizer and schedule & Batch & Epochs (best) & Regularisation and decoding \\
\midrule
BanglaBERT-Agri & AdamW, $5\times10^{-5}$, 10\,\% warm-up, linear decay & 32 & 12 (12) & label smoothing 0.1, dropout 0.3, class weights, max\_len 64, top-3 ensemble \\
BanglaT5 & AdamW, $3\times10^{-4}$, 6\,\% warm-up & 32 & 50 cap, patience 5 (\TFiveBestEp) & weight decay 0.01, grad-clip 1.0, max\_len 48, beams 8, length penalty 0.6 \\
Retrieval & --- & --- & --- & $k=5$, MMR $\lambda = 0.7$, cosine over the cached matrix \\
Vision (all three) & AdamW, $3\times10^{-5}$ & 32 & 6 (best val.\ macro-F1) & no augmentation, $224^2$ px, ImageNet initialisation \\
Candidate LLMs & --- & --- & --- & 4-bit NF4 double quantisation, $T = 0.7$, 512 new tokens \\
\bottomrule
\end{tabular*}
\end{table*}"""

for label, repl in (("tab:spec", SPEC), ("tab:hparams", HPAR)):
    pat = re.compile(r"\\begin\{table\*\}(?:(?!\\begin\{table\*\}).)*?" + re.escape(label) +
                     r".*?\\end\{table\*\}", re.S)
    s, n = pat.subn(lambda m: repl, s, count=1)
    print(f"{label}: replaced={n}")

M.write_text(s, encoding="utf-8")
