"""
KrishokAI v2 — Central Configuration
"""
import os
import torch
from pathlib import Path

# ── Device ──
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Paths ──
BASE_DIR = Path(r"F:\Thesis code\MAIN\Thesis V2")
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"
OUTPUTS_DIR = BASE_DIR / "outputs"
LLM_DIR = MODELS_DIR / "llm_models"
SRC_DIR = BASE_DIR / "src"
FINE_TUNED_DIR = OUTPUTS_DIR / "fine_tuned_models"
EVAL_DIR = OUTPUTS_DIR / "evaluation_results"
PREPROCESSED_DIR = DATA_DIR / "preprocessed"

for d in [MODELS_DIR, DATA_DIR, KNOWLEDGE_DIR, OUTPUTS_DIR, LLM_DIR,
          FINE_TUNED_DIR, EVAL_DIR, PREPROCESSED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

HF_CACHE = str(MODELS_DIR / "hf_cache")
os.environ["HF_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE

# ── Dialect Constants ──
DIALECT_LABELS = ['চিটাগং', 'বরিশাল', 'ময়মনসিংহ', 'রংপুর', 'রাখাইন', 'রাজশাহী', 'সিলেট']
DIALECT_EN = ['Chittagong', 'Barisal', 'Mymensingh', 'Rangpur', 'Rakhine', 'Rajshahi', 'Sylhet']
DIALECT_MAP = dict(zip(DIALECT_LABELS, DIALECT_EN))

# ── Local LLM Registry ──
LOCAL_LLM_MODELS = {
    'llama-3.1-8b': 'meta-llama/Llama-3.1-8B-Instruct',
    'llama-3.2-3b': 'meta-llama/Llama-3.2-3B-Instruct',
    'deepseek-7b':  'deepseek-ai/deepseek-llm-7b-chat',
    'deepseek-1.3b': 'deepseek-ai/deepseek-coder-1.3b-instruct',
}

# ── API-based LLM Registry ──
API_LLM_MODELS = {
    'gpt-4o-mini': {
        'provider': 'openai',
        'model_id': 'gpt-4o-mini',
        'env_key': 'OPENAI_API_KEY',
    },
    'gpt-4o': {
        'provider': 'openai',
        'model_id': 'gpt-4o',
        'env_key': 'OPENAI_API_KEY',
    },
    'claude-3.5-sonnet': {
        'provider': 'anthropic',
        'model_id': 'claude-3-5-sonnet-20241022',
        'env_key': 'ANTHROPIC_API_KEY',
    },
    'claude-3-haiku': {
        'provider': 'anthropic',
        'model_id': 'claude-3-haiku-20240307',
        'env_key': 'ANTHROPIC_API_KEY',
    },
    'grok-2': {
        'provider': 'xai',
        'model_id': 'grok-2-latest',
        'env_key': 'XAI_API_KEY',
    },
}

# ── Embedding Models ──
EMBEDDING_MODELS = {
    'mpnet-multilingual': 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
    'bge-m3': 'BAAI/bge-m3',
}

# ── System Prompts ──
SYSTEM_PROMPT = """আপনি KrishokAI, বাংলাদেশের ক্ষুদ্র কৃষকদের জন্য একজন বিশেষজ্ঞ কৃষি উপদেষ্টা।

নিয়ম:
- কৃষি তথ্য যাচাইয়ের জন্য প্রমিত বাংলা খসড়া বানান, কিন্তু কৃষকের সামনে দেওয়া চূড়ান্ত উত্তর নির্বাচিত উপভাষায় দিন।
- শুধুমাত্র প্রদত্ত তথ্যের ভিত্তিতে উত্তর দিন।
- ব্যবহারিক, ধাপে ধাপে পরামর্শ দিন।
- কৃষি বিষয়ে মনোযোগ দিন: কীটপতঙ্গ, সার, ফসলের রোগ, চাষ পদ্ধতি।
- সাশ্রয়ী এবং ক্ষুদ্র কৃষকদের জন্য কার্যকর সমাধান দিন।
- যদি তথ্যে উত্তর না থাকে, বলুন "এই বিষয়ে আমার কাছে যথেষ্ট তথ্য নেই।\""""

SYSTEM_PROMPT_EN = """You are KrishokAI, an expert agricultural advisor for smallholder farmers in Bangladesh.

Rules:
- Answer based ONLY on the provided context.
- Provide practical, step-by-step advice.
- Focus on agriculture: pests, fertilizers, crop diseases, cultivation methods.
- Give affordable, effective solutions for smallholder farmers.
- If the context doesn't contain the answer, say "I don't have sufficient information on this topic."
"""

# ── Prompting Strategies ──
PROMPTING_STRATEGIES = {
    'zero-shot': "উপরের তথ্যের ভিত্তিতে কৃষি তথ্য ঠিক রেখে নির্বাচিত উপভাষায় উত্তর দিন।",
    'few-shot': """উদাহরণ: 
প্রশ্ন: ধানের পাতা হলুদ? → উত্তর: নাইট্রোজেনের অভাব। ইউরিয়া ২০-২৫ কেজি/বিঘা দিন।

এখন উপরের তথ্যের ভিত্তিতে নির্বাচিত উপভাষায় উত্তর দিন।""",
    'chain-of-thought': """ধাপ ১: সমস্যা চিহ্নিত করুন।
ধাপ ২: কারণ ব্যাখ্যা করুন।
ধাপ ৩: সমাধান দিন।
উপরের তথ্যের ভিত্তিতে ধাপে ধাপে উত্তর দিন।""",
}

# ── Evaluation Queries ──
EVAL_QUERIES = [
    {
        'query': "আমার ধানের পাতা হলুদ হয়ে গেছে, কী করব?",
        'context': "Rice yellow leaves indicate nitrogen deficiency. Apply urea 20-25 kg per bigha during tillering stage.",
        'reference': "ধানের পাতা হলুদ হওয়া নাইট্রোজেনের অভাব নির্দেশ করে। কুশি গজানোর সময় বিঘা প্রতি ২০-২৫ কেজি ইউরিয়া প্রয়োগ করুন।",
    },
    {
        'query': "টমেটোতে পোকা ধরেছে, কী করব?",
        'context': "Tomato blight control: Remove affected leaves, apply copper fungicide, ensure proper spacing. Use neem oil spray for pest control.",
        'reference': "আক্রান্ত পাতা তুলে ফেলুন, কপার ছত্রাকনাশক স্প্রে করুন, সঠিক দূরত্ব রাখুন। পোকা দমনে নিম তেল স্প্রে ব্যবহার করুন।",
    },
    {
        'query': "আলুর ব্লাইট রোগ হয়েছে, কিভাবে প্রতিরোধ করব?",
        'context': "Potato late blight prevention: Use certified seeds, avoid overhead irrigation, apply fungicide preventively. Spray Mancozeb at 15-day intervals.",
        'reference': "প্রত্যয়িত বীজ ব্যবহার করুন। উপরে সেচ দেবেন না। ম্যানকোজেব ১৫ দিন পরপর স্প্রে করুন।",
    },
    {
        'query': "ধানে মাজরা পোকা কিভাবে দমন করব?",
        'context': "Rice stem borer control: Use light traps, remove egg masses, apply Cartap hydrochloride. Biological control using Trichogramma wasps is also effective.",
        'reference': "আলোক ফাঁদ ব্যবহার করুন, ডিমের গাদা সরান, কার্টাপ হাইড্রোক্লোরাইড প্রয়োগ করুন। ট্রাইকোগ্রামা বোলতা দিয়ে জৈবিক দমনও কার্যকর।",
    },
    {
        'query': "সার দেওয়ার আগে কী করা উচিত?",
        'context': "Soil testing is essential before applying fertilizers to avoid nutrient imbalance. Contact your local agriculture extension office for soil testing services.",
        'reference': "সার প্রয়োগের আগে মাটি পরীক্ষা অপরিহার্য। আপনার স্থানীয় কৃষি সম্প্রসারণ অফিসে যোগাযোগ করুন।",
    },
]
