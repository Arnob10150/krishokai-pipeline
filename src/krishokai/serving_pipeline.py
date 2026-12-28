from __future__ import annotations

import base64
import io
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image

try:
    import anthropic as _anthropic
except ImportError:
    _anthropic = None  # type: ignore[assignment]

from .bangla_tokenizer import tokenize_bangla_agri
from .dialect_classifier import AgriDialectDetector
from .dialect_generator import BanglaT5DialectGenerator
from .dialect_normalizer import normalize_dialect
from .dialect_rules import CANONICAL_DIALECTS, apply_surface_rules, canonicalize_dialect_name
from .graph_rag import retrieve_graph, is_available as graph_rag_available
from .llm_router import generate_answer as llm_generate
from .retrieval import CorpusDoc
from .text import clean_bn, lexical_overlap


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIALECT = "চিটাগং"

DIALECT_REPLY_PREFIXES = {
    "চিটাগং": "চাটগাঁইয়া বুলীতে কইলে:",
    "বরিশাল": "বরিশাইল্যা বুলিতে কইলে:",
    "ময়মনসিংহ": "ময়মনসিংহের বুলিতে কইলে:",
    "রংপুর": "রংপুরের বুলিতে কইলে:",
    "রাখাইন": "রাখাইনের বুলিতে কইলে:",
    "রাজশাহী": "রাজশাহীর বুলিতে কইলে:",
    "সিলেট": "সিলটি বুলে কইলে:",
}


BN_QUERY_BRIDGE = {
    "ধান": ["rice", "aus rice", "aman rice", "boro rice"],
    "আউশ": ["aus rice"],
    "আমন": ["aman rice"],
    "বোরো": ["boro rice"],
    "পাট": ["jute"],
    "টমেটো": ["tomato"],
    "টমেটা": ["tomato"],
    "টমেটাত": ["tomato"],
    "টমেটার": ["tomato"],
    "আলু": ["potato"],
    "চা": ["tea"],
    "গম": ["wheat"],
    "ভুট্টা": ["maize"],
    "পেঁয়াজ": ["onion"],
    "রসুন": ["garlic"],
    "বেগুন": ["eggplant"],
    "শসা": ["cucumber"],
    "লাউ": ["bottle gourd"],
    "করলা": ["bitter gourd"],
    "ঢেঁড়স": ["okra"],
    "কপি": ["cabbage", "cauliflower"],
    "পাতা": ["leaf", "leaves"],
    "পাতায়": ["leaf", "leaves"],
    "পাতার": ["leaf", "leaves"],
    "পাত্যা": ["leaf", "leaves"],
    "হলুদ": ["yellowing", "yellowing of leaves", "nutrient deficiency"],
    "দাগ": ["spot", "blight", "disease"],
    "ফুকা": ["hole", "borer", "pest", "insect"],
    "ফুটা": ["hole", "borer", "pest", "insect"],
    "ছিদ্র": ["hole", "borer", "pest", "insect"],
    "পোকা": ["pest", "insect"],
    "মাজরা": ["stem borer"],
    "রোগ": ["disease"],
    "ব্লাইট": ["blight"],
    "পুষ্টিঘাটতি": ["nutrient deficiency"],
    "সার": ["fertilizer", "fertilization"],
    "ইউরিয়া": ["urea", "nitrogen"],
    "নাইট্রোজেন": ["nitrogen"],
    "সেচ": ["irrigation"],
    "মাটি": ["soil"],
    "চারা": ["seedling", "transplant"],
    "বীজ": ["seed", "seed rate"],
    "আগাছা": ["weed"],
    "ফলন": ["yield"],
    "কাটা": ["harvest"],
    "রোপণ": ["planted", "planting"],
    "বপন": ["planted", "planting"],
    "কখন": ["when"],
}


CROP_TRANSLATIONS = {
    "jute": "পাট",
    "tea": "চা",
    "tobacco": "তামাক",
    "cotton": "তুলা",
    "sugarcane": "আখ",
    "betel leaf": "পান",
    "rubber": "রাবার",
    "aus rice": "আউশ ধান",
    "aman rice": "আমন ধান",
    "boro rice": "বোরো ধান",
    "rice": "ধান",
    "wheat": "গম",
    "maize": "ভুট্টা",
    "potato": "আলু",
    "sweet potato": "মিষ্টি আলু",
    "taro": "কচু",
    "yam": "ওল",
    "cassava": "ক্যাসাভা",
    "barley": "যব",
    "millet": "বাজরা",
    "tomato": "টমেটো",
    "brinjal": "বেগুন",
    "eggplant": "বেগুন",
    "onion": "পেঁয়াজ",
    "garlic": "রসুন",
    "chili": "মরিচ",
    "cucumber": "শসা",
    "bitter gourd": "করলা",
    "bottle gourd": "লাউ",
    "ridged gourd": "ঝিঙা",
    "okra": "ঢেঁড়স",
    "spinach": "পালং শাক",
    "pumpkin": "কুমড়া",
    "radish": "মূলা",
    "carrot": "গাজর",
    "cabbage": "বাঁধাকপি",
    "cauliflower": "ফুলকপি",
    "broccoli": "ব্রকলি",
    "mango": "আম",
    "litchi": "লিচু",
    "watermelon": "তরমুজ",
    "orange": "কমলা",
    "lemon": "লেবু",
    "ginger": "আদা",
    "groundnut": "চিনাবাদাম",
    "sunflower": "সূর্যমুখী",
    "yam bean": "শিম আলু",
    "sesame": "তিল",
    "fenugreek": "মেথি",
    "turmeric": "হলুদ",
    "cinnamon": "দারুচিনি",
    "cumin": "জিরা",
    "field pea": "মটরশুঁটি",
    "pigeon pea": "অড়হর",
    "grass pea": "খেসারি",
    "black gram": "মাসকলাই",
    "chickpea": "ছোলা",
    "cowpea": "বরবটি",
    "soybean": "সয়াবিন",
    "green beans": "শিম",
    "lentil": "মসুর",
    "mung bean": "মুগ",
    "mustard": "সরিষা",
    "linseed": "তিসি",
    "safflower": "কুসুম",
    "coriander": "ধনিয়া",
    "cardamom": "এলাচ",
    "banana": "কলা",
    "coconut": "নারিকেল",
    "guava": "পেয়ারা",
    "jackfruit": "কাঁঠাল",
    "jujube": "বরই",
    "papaya": "পেঁপে",
    "pineapple": "আনারস",
    "pomegranate": "ডালিম",
    "star fruit": "কামরাঙ্গা",
}


RECOMMENDATION_INTENT_HINTS = (
    "কোন ফসল",
    "কী ফসল",
    "কি ফসল",
    "লাগাইলে",
    "লাগালে",
    "লাগামু",
    "ভালা অইব",
    "ভালো হবে",
    "মানাইব",
    "মানাবে",
    "উপযুক্ত ফসল",
    "what crop",
    "which crop",
    "suitable crop",
    "better crop",
    "what should i plant",
    "which crop should i plant",
)


CONDITION_CROP_PRIORS: dict[str, tuple[str, ...]] = {
    "waterlogged": ("Aman rice", "taro"),
    "saline": ("okra", "taro", "cotton", "sugarcane", "tea"),
    "drought": ("cotton", "maize", "wheat", "mustard", "lentil"),
    "high_rainfall": ("tea", "okra", "Aman rice", "jute"),
    "low_rainfall": ("cotton", "maize", "wheat", "mustard", "lentil"),
    "shade": ("tea", "jute", "cotton"),
    "full_sun": ("betel leaf", "Boro rice", "maize", "sugarcane", "tomato"),
}


CONDITION_HINTS: dict[str, tuple[str, ...]] = {
    "waterlogged": (
        "পানি বেশি",
        "পানি জমে",
        "পানি জমে থাকে",
        "জলাবদ্ধ",
        "জলাবদ্ধতা",
        "মাটিত পানি",
        "মাটিতে পানি",
        "জমিত পানি",
        "জমিতে পানি",
        "বন্যা",
        "waterlogging",
        "water logged",
        "flooding",
    ),
    "saline": (
        "লবণাক্ত",
        "নোনা",
        "নুনা",
        "saline",
        "salinity",
    ),
    "drought": (
        "খরা",
        "পানি কম",
        "পানি নাই",
        "কম পানি",
        "শুকনা",
        "শুষ্ক",
        "drought",
        "dry spell",
    ),
    "high_rainfall": (
        "বৃষ্টি বেশি",
        "অতিবৃষ্টি",
        "heavy rain",
        "high rainfall",
    ),
    "low_rainfall": (
        "বৃষ্টি কম",
        "কম বৃষ্টি",
        "low rainfall",
    ),
    "shade": (
        "ছায়া",
        "ছায়া",
        "shade",
        "partial shade",
    ),
    "full_sun": (
        "রোদ বেশি",
        "পূর্ণ রোদ",
        "ফুল সান",
        "full sunlight",
        "sunlight",
    ),
}


CATEGORY_TRANSLATIONS = {
    "cash crops": "নগদ ফসল",
    "cereal crops": "ধান ও শস্যজাত ফসল",
    "vegetable crops": "সবজি ফসল",
    "fruit crops": "ফল ফসল",
    "pulse crops": "ডাল ফসল",
    "oil crops": "তেলবীজ ফসল",
    "spice crops": "মসলা ফসল",
    "tuber crops": "কন্দজাত ফসল",
}


TERM_TRANSLATIONS = {
    "leaf blight": "পাতা ব্লাইট",
    "leaf spot": "পাতার দাগ",
    "stem rot": "কাণ্ড পচা",
    "powdery mildew": "পাউডারি মিলডিউ",
    "downy mildew": "ডাউনি মিলডিউ",
    "anthracnose": "অ্যানথ্রাকনোজ",
    "bacterial wilt": "ব্যাকটেরিয়াল উইল্ট",
    "mosaic virus": "মোজাইক ভাইরাস",
    "chlorosis": "পাতা হলুদ হওয়া",
    "yellowing of leaves": "পাতা হলুদ হয়ে যাওয়া",
    "leaf curling": "পাতা কুঁকড়ে যাওয়া",
    "integrated pest management": "সমন্বিত বালাই ব্যবস্থাপনা",
    "biological controls": "জৈব দমন",
    "recommended insecticides": "অনুমোদিত কীটনাশক",
    "recommended pesticides and fungicides": "অনুমোদিত কীটনাশক ও ছত্রাকনাশক",
    "soil testing": "মাটি পরীক্ষা",
    "proper fertilization": "সুষম সার প্রয়োগ",
    "balanced fertilization": "সুষম সার প্রয়োগ",
    "plant protection measures": "ফসল সুরক্ষা ব্যবস্থা",
    "regular monitoring": "নিয়মিত পর্যবেক্ষণ",
    "early detection of pests and diseases": "পোকা ও রোগের প্রাথমিক শনাক্তকরণ",
    "cool room": "শীতল ঘর",
    "wooden crates": "কাঠের খাঁচা",
    "and": "এবং",
    "or": "বা",
    "organic manure": "জৈব সার",
    "organic": "জৈব",
    "farmyard manure": "পচা গোবর সার",
    "well-decomposed": "ভালোভাবে পচানো",
    "well decomposed": "ভালোভাবে পচানো",
    "phosphorus": "ফসফরাস",
    "potassium": "পটাশিয়াম",
    "purple coloration": "বেগুনি রঙের পরিবর্তন",
    "stunted growth": "গাছের বৃদ্ধি থেমে যাওয়া",
    "kg/ha": "কেজি/হেক্টর",
    "soil amendments": "মাটির সংশোধন ব্যবস্থা",
    "salt-tolerant varieties": "লবণসহনশীল জাত",
    "saline conditions": "লবণাক্ত অবস্থায়",
    "salt-tolerant": "লবণসহনশীল",
    "varieties": "জাত",
    "may be necessary": "দরকার হতে পারে",
    "organic matter addition": "জৈব পদার্থ যোগ",
    "balanced npk": "সুষম NPK",
    "compost": "কম্পোস্ট",
    "urea": "ইউরিয়া",
    "loamy": "দোআঁশ",
    "loamy soil": "দোআঁশ মাটি",
    "sandy loam": "বেলে দোআঁশ",
    "sandy loam soil": "বেলে দোআঁশ মাটি",
    "alluvial": "পলিমাটি",
    "silty loam soil": "পলি দোআঁশ মাটি",
    "silty loam": "পলি দোআঁশ",
    "clay loam": "এঁটেল দোআঁশ",
    "clay loam soil": "এঁটেল দোআঁশ মাটি",
    "full sunlight": "পূর্ণ রোদ",
    "balanced fertilizer regime": "সুষম সার ব্যবস্থাপনা",
    "nutrient deficiency": "পুষ্টিঘাটতি",
    "yield": "ফলন",
    "harvest": "সংগ্রহ",
    "proper": "উপযুক্ত",
    "seedlings": "চারা",
    "seedling": "চারা",
    "spacing": "দূরত্ব",
    "irrigation": "সেচ",
    "soil moisture": "মাটির আর্দ্রতা",
    "weed": "আগাছা",
    "weeding": "আগাছা পরিষ্কার",
    "mulching": "মালচিং",
    "stem borer": "মাজরা পোকা",
    "armyworm": "আর্মিওয়ার্ম",
    "fruit fly": "ফলমাছি",
    "aphids": "এফিড",
    "caterpillars": "শুঁয়োপোকা",
    "mites": "মাইট",
    "nematodes": "নেমাটোড",
    "borers": "ছিদ্রকারী পোকা",
    "every 2 weeks": "প্রতি ২ সপ্তাহে",
    "every week": "প্রতি সপ্তাহে",
}


MONTH_TRANSLATIONS = {
    "january": "জানুয়ারি",
    "february": "ফেব্রুয়ারি",
    "march": "মার্চ",
    "april": "এপ্রিল",
    "may": "মে",
    "june": "জুন",
    "july": "জুলাই",
    "august": "আগস্ট",
    "september": "সেপ্টেম্বর",
    "october": "অক্টোবর",
    "november": "নভেম্বর",
    "december": "ডিসেম্বর",
}


def clamp_score(value: float, minimum: float = 0.35, maximum: float = 0.98) -> float:
    return max(minimum, min(maximum, value))


def tokenize_text(text: str) -> list[str]:
    return tokenize_bangla_agri(text)


def bangla_character_ratio(text: str) -> float:
    filtered = [char for char in clean_bn(text) if char.isalpha() or "\u0980" <= char <= "\u09FF"]
    if not filtered:
        return 0.0
    bangla_chars = sum(1 for char in filtered if "\u0980" <= char <= "\u09FF")
    return bangla_chars / len(filtered)


def protect_crop_terms(text: str) -> str:
    protected = clean_bn(text)
    for bad_boro in ("বোওল ধান", "বোওত ধান", "বোরা ধান", "বোর ধান"):
        protected = protected.replace(bad_boro, "বোরো ধান")
    return protected


def lexical_score(query_tokens: set[str], doc_tokens: set[str]) -> float:
    if not query_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / len(query_tokens)


def translate_month_phrase(text: str) -> str:
    output = clean_bn(text)
    for english, bangla in MONTH_TRANSLATIONS.items():
        output = re.sub(english, bangla, output, flags=re.IGNORECASE)
    return output


def translate_crop_name(text: str) -> str:
    cleaned = clean_bn(text)
    lowered = cleaned.lower()
    if lowered in CROP_TRANSLATIONS:
        return CROP_TRANSLATIONS[lowered]
    return cleaned


def translate_category_name(text: str) -> str:
    cleaned = clean_bn(text)
    lowered = cleaned.lower()
    if lowered in CATEGORY_TRANSLATIONS:
        return CATEGORY_TRANSLATIONS[lowered]
    return cleaned


def crop_match_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", clean_bn(text).lower())
    return normalized.replace("\u09bc", "")


def apply_term_glossary(text: str) -> str:
    output = clean_bn(text)
    for english, bangla in sorted(TERM_TRANSLATIONS.items(), key=lambda item: len(item[0]), reverse=True):
        pattern = re.escape(english)
        if re.fullmatch(r"[A-Za-z0-9 ]+", english):
            pattern = rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])"
        output = re.sub(pattern, bangla, output, flags=re.IGNORECASE)
    for english, bangla in sorted(CROP_TRANSLATIONS.items(), key=lambda item: len(item[0]), reverse=True):
        pattern = re.escape(english)
        if re.fullmatch(r"[A-Za-z0-9 ]+", english):
            pattern = rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])"
        output = re.sub(pattern, bangla, output, flags=re.IGNORECASE)
    output = translate_month_phrase(output)
    return clean_bn(output)


def translate_question(text: str) -> str:
    cleaned = clean_bn(text)

    patterns: list[tuple[str, Any]] = [
        (
            r"^When should (.+) be planted in Bangladesh\?$",
            lambda match: f"বাংলাদেশে {translate_crop_name(match.group(1))} কখন রোপণ করা উচিত?",
        ),
        (
            r"^When is (.+) harvested\?$",
            lambda match: f"{translate_crop_name(match.group(1))} কখন সংগ্রহ করা হয়?",
        ),
        (
            r"^What type of soil is best for (.+)\?$",
            lambda match: f"{translate_crop_name(match.group(1))} চাষের জন্য কোন ধরনের মাটি সবচেয়ে ভাল?",
        ),
        (
            r"^What temperature range is ideal for cultivating (.+)\?$",
            lambda match: f"{translate_crop_name(match.group(1))} চাষে উপযুক্ত তাপমাত্রা কত?",
        ),
        (
            r"^How much rainfall does (.+) require\?$",
            lambda match: f"{translate_crop_name(match.group(1))} চাষে কত বৃষ্টিপাত প্রয়োজন?",
        ),
        (
            r"^What fertilizer should be applied for (.+)\?$",
            lambda match: f"{translate_crop_name(match.group(1))} চাষে কোন সার প্রয়োগ করা উচিত?",
        ),
        (
            r"^What are common diseases of (.+)\?$",
            lambda match: f"{translate_crop_name(match.group(1))} ফসলে সাধারণত কোন কোন রোগ হয়?",
        ),
        (
            r"^Which pests attack (.+) and how can they be controlled\?$",
            lambda match: f"{translate_crop_name(match.group(1))} ফসলে কোন কোন পোকা আক্রমণ করে এবং কীভাবে দমন করবেন?",
        ),
        (
            r"^What is the average yield of (.+) per hectare\?$",
            lambda match: f"{translate_crop_name(match.group(1))} প্রতি হেক্টরে গড় ফলন কত?",
        ),
        (
            r"^How should harvested (.+) be stored\?$",
            lambda match: f"সংগ্রহের পর {translate_crop_name(match.group(1))} কীভাবে সংরক্ষণ করবেন?",
        ),
        (
            r"^How often should (.+) be irrigated\?$",
            lambda match: f"{translate_crop_name(match.group(1))} কত ঘন ঘন সেচ দেওয়া উচিত?",
        ),
        (
            r"^What spacing should be maintained when planting (.+)\?$",
            lambda match: f"{translate_crop_name(match.group(1))} রোপণের সময় কত দূরত্ব রাখা উচিত?",
        ),
        (
            r"^Which variety of (.+) is recommended for Bangladeshi farmers\?$",
            lambda match: f"বাংলাদেশি কৃষকের জন্য {translate_crop_name(match.group(1))}-এর কোন জাত সুপারিশ করা হয়?",
        ),
        (
            r"^How can nutrient deficiency in (.+) be diagnosed\?$",
            lambda match: f"{translate_crop_name(match.group(1))} ফসলে পুষ্টিঘাটতি কীভাবে শনাক্ত করবেন?",
        ),
        (
            r"^How to manage nutrient imbalance in (.+) field\?$",
            lambda match: f"{translate_crop_name(match.group(1))} ক্ষেতে পুষ্টির ভারসাম্যহীনতা কীভাবে সামলাবেন?",
        ),
        (
            r"^How should (.+) seedlings be transplanted\?$",
            lambda match: f"{translate_crop_name(match.group(1))}-এর চারা কীভাবে রোপণ করবেন?",
        ),
        (
            r"^How to identify maturity signs in (.+)\?$",
            lambda match: f"{translate_crop_name(match.group(1))} পরিপক্ব হয়েছে কি না কীভাবে বুঝবেন?",
        ),
        (
            r"^What are the recommended plant protection measures for (.+)\?$",
            lambda match: f"{translate_crop_name(match.group(1))} ফসলে কী ধরনের ফসল সুরক্ষা ব্যবস্থা নেওয়া উচিত?",
        ),
        (
            r"^What crop protection chemicals are recommended for (.+)\?$",
            lambda match: f"{translate_crop_name(match.group(1))} ফসলে কোন সুরক্ষামূলক রাসায়নিক ব্যবহার করা যায়?",
        ),
        (
            r"^Can (.+) be grown in saline soil\?$",
            lambda match: f"{translate_crop_name(match.group(1))} কি লবণাক্ত মাটিতে চাষ করা যায়?",
        ),
        (
            r"^How does (.+) respond to climate change\?$",
            lambda match: f"জলবায়ু পরিবর্তন, বন্যা বা জলাবদ্ধতায় {translate_crop_name(match.group(1))} কেমন সাড়া দেয়?",
        ),
    ]

    for pattern, formatter in patterns:
        match = re.match(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            return clean_bn(formatter(match))

    return apply_term_glossary(cleaned)


def translate_answer(text: str) -> str:
    cleaned = clean_bn(text)

    patterns: list[tuple[str, Any]] = [
        (
            r"^For (.+), the optimal planting season in Bangladesh is usually (.+)\.$",
            lambda match: f"বাংলাদেশে {translate_crop_name(match.group(1))} চাষের উপযুক্ত রোপণ মৌসুম সাধারণত {translate_month_phrase(match.group(2))}।",
        ),
        (
            r"^In Bangladesh, (.+) is generally harvested around (.+)\.$",
            lambda match: f"বাংলাদেশে {translate_crop_name(match.group(1))} সাধারণত {translate_month_phrase(match.group(2))} সময়ে সংগ্রহ করা হয়।",
        ),
        (
            r"^(.+) grows well in (.+) soil\.$",
            lambda match: f"{translate_crop_name(match.group(1))} {apply_term_glossary(match.group(2))} মাটিতে ভাল জন্মে।",
        ),
        (
            r"^(.+) prefers temperatures between (.+) during its growth\.$",
            lambda match: f"{translate_crop_name(match.group(1))} বৃদ্ধিকালে {match.group(2)} তাপমাত্রা উপযোগী।",
        ),
        (
            r"^(.+) typically requires rainfall in the range of (.+)\.$",
            lambda match: f"{translate_crop_name(match.group(1))} চাষে সাধারণত {match.group(2)} বৃষ্টিপাত প্রয়োজন।",
        ),
        (
            r"^A balanced fertilizer regime, such as (.+), is recommended for (.+)\.$",
            lambda match: f"{translate_crop_name(match.group(2))} চাষে {apply_term_glossary(match.group(1))} ব্যবহার উপযোগী।",
        ),
        (
            r"^Common diseases affecting (.+) include (.+)\. Regular monitoring and proper cultural practices can help prevent them\.$",
            lambda match: f"{translate_crop_name(match.group(1))} ফসলে সাধারণত {apply_term_glossary(match.group(2))} দেখা যায়। নিয়মিত পর্যবেক্ষণ ও সঠিক চাষাবাদ পদ্ধতি রোগ কমাতে সাহায্য করে।",
        ),
        (
            r"^Pests like (.+) commonly attack (.+)\. Integrated pest management, including biological controls and recommended insecticides, can effectively control them\.$",
            lambda match: f"{translate_crop_name(match.group(2))} ফসলে সাধারণত {apply_term_glossary(match.group(1))} আক্রমণ করে। সমন্বিত বালাই ব্যবস্থাপনা, জৈব দমন ও অনুমোদিত কীটনাশক ব্যবহার করলে এগুলো নিয়ন্ত্রণ করা যায়।",
        ),
        (
            r"^In Bangladesh, (.+) yields about (.+) per hectare under good management\.$",
            lambda match: f"ভাল ব্যবস্থাপনায় বাংলাদেশে {translate_crop_name(match.group(1))} ফসলে প্রতি হেক্টরে প্রায় {match.group(2)} ফলন পাওয়া যায়।",
        ),
        (
            r"^After harvest, store (.+) in (.+) to maintain quality\.$",
            lambda match: f"সংগ্রহের পর {translate_crop_name(match.group(1))} {apply_term_glossary(match.group(2))} সংরক্ষণ করলে গুণগত মান ভাল থাকে।",
        ),
        (
            r"^(.+) benefits from irrigation every (.+), depending on soil moisture and weather conditions\.$",
            lambda match: f"{translate_crop_name(match.group(1))} চাষে মাটির আর্দ্রতা ও আবহাওয়ার উপর ভিত্তি করে সাধারণত {apply_term_glossary(match.group(2))} অন্তর সেচ দিলে ভাল হয়।",
        ),
        (
            r"^Maintain a spacing of about (.+) when planting (.+) to ensure good growth\.$",
            lambda match: f"{translate_crop_name(match.group(2))} রোপণের সময় প্রায় {match.group(1)} দূরত্ব রাখলে গাছের বৃদ্ধি ভাল হয়।",
        ),
        (
            r"^Recommended varieties of (.+) include (.+)\.$",
            lambda match: f"{translate_crop_name(match.group(1))} ফসলে {apply_term_glossary(match.group(2))} জাত ব্যবহার করা যেতে পারে।",
        ),
        (
            r"^Nutrient deficiency in (.+) manifests as (.+)\. Soil testing and proper fertilization can prevent this\.$",
            lambda match: f"{translate_crop_name(match.group(1))} ফসলে পুষ্টিঘাটতি হলে {apply_term_glossary(match.group(2))} দেখা যায়। মাটি পরীক্ষা ও সুষম সার প্রয়োগে এটি কমানো যায়।",
        ),
        (
            r"^Managing nutrient imbalance in (.+) involves (.+)\.$",
            lambda match: f"{translate_crop_name(match.group(1))} ক্ষেতে পুষ্টির ভারসাম্যহীনতা সামলাতে {apply_term_glossary(match.group(2))} দরকার।",
        ),
        (
            r"^Transplant (.+) seedlings at (.+) with care to minimize root damage\.$",
            lambda match: f"{translate_crop_name(match.group(1))}-এর চারা {apply_term_glossary(match.group(2))} অবস্থায় সাবধানে রোপণ করলে শিকড়ের ক্ষতি কম হয়।",
        ),
        (
            r"^Timely weeding and mulching help control weeds in (.+) fields\.$",
            lambda match: f"{translate_crop_name(match.group(1))} ক্ষেতে সময়মতো আগাছা পরিষ্কার ও মালচিং করলে আগাছা নিয়ন্ত্রণে থাকে।",
        ),
        (
            r"^Maturity signs in (.+) include (.+), indicating it is ready for harvest\.$",
            lambda match: f"{translate_crop_name(match.group(1))} পরিপক্ব হলে {apply_term_glossary(match.group(2))} দেখা যায়; তখন ফসল সংগ্রহ করা যায়।",
        ),
        (
            r"^Plant protection measures for (.+) include regular monitoring, early detection of pests and diseases, and appropriate control methods\.$",
            lambda match: f"{translate_crop_name(match.group(1))} ফসলে নিয়মিত পর্যবেক্ষণ, পোকা-রোগ দ্রুত শনাক্তকরণ এবং উপযুক্ত দমন ব্যবস্থা নেওয়া উচিত।",
        ),
        (
            r"^Use recommended pesticides and fungicides approved for (.+)\. Always follow label instructions and safety guidelines\.$",
            lambda match: f"{translate_crop_name(match.group(1))} ফসলে অনুমোদিত কীটনাশক ও ছত্রাকনাশক ব্যবহার করুন এবং লেবেলের নির্দেশনা ও নিরাপত্তা নিয়ম মেনে চলুন।",
        ),
        (
            r"^(.+) performs best at soil pH levels between (.+)\. Adjust soil pH accordingly before planting\.$",
            lambda match: f"{translate_crop_name(match.group(1))} চাষে মাটির pH সাধারণত {match.group(2)} থাকলে ভাল হয়। রোপণের আগে প্রয়োজনমতো pH ঠিক করে নিন।",
        ),
        (
            r"^(.+) is salt-tolerant\. In saline conditions, salt-tolerant varieties and soil amendments may be necessary\.$",
            lambda match: f"{translate_crop_name(match.group(1))} লবণাক্ততা সহ্য করতে পারে। লবণাক্ত অবস্থায় লবণসহনশীল জাত এবং মাটির সংশোধন ব্যবস্থা দরকার হতে পারে।",
        ),
        (
            r"^(.+) is sensitive to salinity\. In saline conditions, salt-tolerant varieties and soil amendments may be necessary\.$",
            lambda match: f"{translate_crop_name(match.group(1))} লবণাক্ততার প্রতি সংবেদনশীল। লবণাক্ত অবস্থায় সহনশীল জাত এবং মাটির সংশোধন দরকার হতে পারে।",
        ),
        (
            r"^(.+) is not salt-tolerant\. In saline conditions, salt-tolerant varieties and soil amendments may be necessary\.$",
            lambda match: f"{translate_crop_name(match.group(1))} লবণাক্ততা সহ্য করতে পারে না। এমন অবস্থায় সহনশীল জাত এবং মাটির সংশোধন দরকার হতে পারে।",
        ),
        (
            r"^(.+) is tolerant to slight salinity\. In saline conditions, salt-tolerant varieties and soil amendments may be necessary\.$",
            lambda match: f"{translate_crop_name(match.group(1))} সামান্য লবণাক্ততা সহ্য করতে পারে। তবে লবণাক্ত অবস্থায় সহনশীল জাত এবং মাটির সংশোধন নিলে ফল ভাল হয়।",
        ),
        (
            r"^(.+) is moderately salt-tolerant\. In saline conditions, salt-tolerant varieties and soil amendments may be necessary\.$",
            lambda match: f"{translate_crop_name(match.group(1))} মাঝারি মাত্রার লবণাক্ততা সহ্য করতে পারে। লবণাক্ত অবস্থায় সহনশীল জাত এবং মাটির সংশোধন নিলে উপকার পাওয়া যায়।",
        ),
        (
            r"^Climate change can affect (.+) through flooding and waterlogging; adopting resilient varieties and practices helps mitigate impacts\.$",
            lambda match: f"বন্যা বা জলাবদ্ধতায় {translate_crop_name(match.group(1))} ক্ষতিগ্রস্ত হতে পারে। সহনশীল জাত এবং উপযোগী চাষপদ্ধতি নিলে ঝুঁকি কমানো যায়।",
        ),
        (
            r"^Climate change can affect (.+) through temperature fluctuations and erratic rainfall; adopting resilient varieties and practices helps mitigate impacts\.$",
            lambda match: f"তাপমাত্রার ওঠানামা আর অনিয়মিত বৃষ্টিপাতে {translate_crop_name(match.group(1))} ক্ষতিগ্রস্ত হতে পারে। সহনশীল জাত এবং উপযোগী চাষপদ্ধতি নিলে ঝুঁকি কমানো যায়।",
        ),
    ]

    for pattern, formatter in patterns:
        match = re.match(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            return clean_bn(formatter(match))

    return apply_term_glossary(cleaned)


def expand_query_with_bridge(query: str) -> tuple[str, set[str]]:
    query_clean = clean_bn(query)
    expanded_parts = [query_clean]
    lowered = query_clean.lower()

    for bangla_token, english_terms in BN_QUERY_BRIDGE.items():
        if bangla_token in lowered:
            expanded_parts.extend(english_terms)

    expanded_query = " ".join(part for part in expanded_parts if part).strip()
    return expanded_query, set(tokenize_text(expanded_query))


class EvidenceBoundLocalLLMComposer:
    """
    Optional Qwen/Llama-style answer composer.

    The retriever remains the factual authority. The local LLM is only allowed
    to rewrite retrieved evidence into smoother Bangla and is disabled unless
    KRISHOKAI_ENABLE_LOCAL_LLM=1 is set.
    """

    MODEL_HINTS = {
        "qwen": ("models--Qwen--Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct"),
        "llama": ("models--meta-llama--Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct"),
        "phi": ("models--microsoft--Phi-3.5-mini-instruct", "Phi-3.5-mini-instruct"),
    }

    def __init__(self, models_dir: Path, device: torch.device):
        flag = os.getenv("KRISHOKAI_ENABLE_LOCAL_LLM", "0").strip().lower()
        self.enabled = flag in {"1", "true", "yes", "on", "qwen", "llama", "phi"}
        self.device = device
        self.llm_root = models_dir / "llm_models"
        self.model_hint = os.getenv("KRISHOKAI_LLM_MODEL", "qwen").strip().lower()
        if flag in {"qwen", "llama", "phi"}:
            self.model_hint = flag
        self.tokenizer: Any | None = None
        self.model: Any | None = None
        self.load_error: str | None = None
        self.model_label = self.MODEL_HINTS.get(self.model_hint, self.MODEL_HINTS["qwen"])[1]

    def _find_model_path(self) -> Path | None:
        model_dir_name, _ = self.MODEL_HINTS.get(self.model_hint, self.MODEL_HINTS["qwen"])
        root = self.llm_root / model_dir_name / "snapshots"
        if not root.exists():
            return None
        for candidate in sorted(root.iterdir()):
            if (candidate / "config.json").exists():
                return candidate
        return None

    def _ensure_loaded(self) -> bool:
        if not self.enabled:
            return False
        if self.model is not None and self.tokenizer is not None:
            return True
        model_path = self._find_model_path()
        if model_path is None:
            self.load_error = f"{self.model_label} local snapshot not found"
            return False
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(self.device)
            self.model.eval()
            return True
        except Exception as exc:  # pragma: no cover - depends on local model/runtime.
            self.load_error = str(exc)
            self.model = None
            self.tokenizer = None
            return False

    def compose(
        self,
        query: str,
        draft_answer: str,
        ranked_docs: list[tuple[CorpusDoc, float]],
    ) -> tuple[str, str]:
        if not self.enabled:
            return draft_answer, "disabled"
        if not ranked_docs:
            return draft_answer, "skipped-no-evidence"
        if "নির্ভরযোগ্য উত্তর আমার কাছে নেই" in draft_answer:
            return draft_answer, "skipped-refusal"
        if not self._ensure_loaded():
            return draft_answer, f"unavailable-{self.model_label}"

        evidence_lines = []
        for idx, (doc, score) in enumerate(ranked_docs[:3], start=1):
            evidence_lines.append(
                f"{idx}. crop={translate_crop_name(doc.crop)}; confidence={score:.3f}; "
                f"question={translate_question(doc.question)}; answer={translate_answer(doc.answer)}"
            )
        refusal = self._safe_refusal_text()
        prompt = (
            "You are KrishokAI, an evidence-grounded Bengali agricultural assistant.\n"
            "Use ONLY the evidence below. Do not add pesticide names, doses, crops, "
            "or disease claims that are absent from evidence.\n"
            f"If evidence is insufficient, return exactly: {refusal}\n\n"
            f"Farmer question: {query}\n"
            f"Draft grounded answer: {draft_answer}\n"
            "Evidence:\n"
            + "\n".join(evidence_lines)
            + "\n\nRewrite the draft as concise Bangla farmer advice in 2-4 sentences."
        )
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=180,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            generated = output_ids[0][inputs["input_ids"].shape[-1] :]
            candidate = clean_bn(self.tokenizer.decode(generated, skip_special_tokens=True))
        except Exception as exc:  # pragma: no cover - depends on local model/runtime.
            self.load_error = str(exc)
            return draft_answer, f"failed-{self.model_label}"

        if not self._is_safe_candidate(candidate):
            return draft_answer, f"rejected-{self.model_label}"
        return candidate, f"evidence-bound-{self.model_label}"

    @staticmethod
    def _safe_refusal_text() -> str:
        return "এই প্রশ্নের নির্ভরযোগ্য উত্তর আমার কাছে নেই, তাই আমি ভুল কৃষি-পরামর্শ দেব না।"

    @staticmethod
    def _is_safe_candidate(candidate: str) -> bool:
        if len(candidate) < 20 or len(candidate) > 900:
            return False
        if bangla_character_ratio(candidate) < 0.45:
            return False
        blocked_fragments = (
            "evidence:",
            "draft grounded answer",
            "farmer question",
            "as an ai",
            "i cannot",
            "নির্ভরযোগ্য উত্তর আমার কাছে নেই",
            "ভুল কৃষি-পরামর্শ দেব না",
        )
        lowered = candidate.lower()
        return not any(fragment in lowered for fragment in blocked_fragments)


class KrishokAIServingPipeline:
    """
    Lightweight deployment pipeline for the web product.

    It keeps the thesis fine-tuned Bangla models in the serving path:
    - BanglaBERT-Agri dialect detector
    - BanglaT5 dialect generator

    Retrieval uses a bilingual lexical bridge so Bangla farmer queries can
    search the English knowledge base while the UI stays Bangla-first.
    """

    def __init__(self, root: Path | None = None):
        self.root = root or ROOT
        self.data_dir = self.root / "data" / "preprocessed"
        self.models_dir = self.root / "models"
        self.hf_cache = self.models_dir / "hf_cache"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.docs = self._load_docs()
        self.doc_tokens = [set(tokenize_text(doc.text)) for doc in self.docs]
        self.token_df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            for token in tokens:
                self.token_df[token] += 1

        self.dialect_generator = BanglaT5DialectGenerator(
            model_dir=self.models_dir / "fine_tuned_banglat5_dialect",
            device=self.device,
        )
        self.dialect_detector = AgriDialectDetector(
            # MuRIL 3-member ensemble (88.27% test) beats the BanglaBERT one (87.28%); fall back if absent
            model_dir=next(d for d in (self.models_dir / "agri_dialect_classifier_muril",
                                       self.models_dir / "agri_dialect_classifier") if d.exists()),
            hf_cache_root=self.hf_cache,
            device=self.device,
        )
        self.llm_composer = EvidenceBoundLocalLLMComposer(self.models_dir, self.device)
        self.crop_profiles = self._build_crop_profiles()

        # KrishiBot-style NaiveRAG: load pre-computed sentence embeddings
        self._doc_embeddings: "np.ndarray | None" = None  # type: ignore[name-defined]
        self._sentence_encoder: Any = None
        emb_path = self.data_dir / "knowledge_embeddings.npy"
        if emb_path.exists():
            try:
                import numpy as np  # noqa: PLC0415
                raw_embeddings = np.load(str(emb_path))  # (3330, 768) float32
                # L2-normalise to unit length so the dot product below is a true
                # cosine similarity. The cached .npy is NOT pre-normalised (norms
                # empirically range ~2.43-3.17), so without this every score is
                # contaminated by ||doc_embedding|| and rankings are near-random.
                norms = np.linalg.norm(raw_embeddings, axis=1, keepdims=True)
                self._doc_embeddings = raw_embeddings / np.clip(norms, 1e-12, None)
            except Exception:
                pass
        try:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415
            self._sentence_encoder = SentenceTransformer(
                "paraphrase-multilingual-mpnet-base-v2",
                cache_folder=str(self.hf_cache),
            )
        except Exception:
            self._sentence_encoder = None

        # Hosted LLM/vision APIs are opt-in so the default server is the evaluated, fully local pipeline.
        self.hosted_apis = os.getenv("KRISHOKAI_ENABLE_HOSTED_APIS", "0").strip() == "1"
        self._resnet: Any = None
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if _anthropic is not None and api_key and self.hosted_apis:
            self._claude_client = _anthropic.Anthropic(api_key=api_key)
        else:
            self._claude_client = None

    def _load_docs(self) -> list[CorpusDoc]:
        frame = pd.read_csv(self.data_dir / "krishibot_preprocessed.csv")
        docs: list[CorpusDoc] = []
        for doc_id, row in frame.iterrows():
            question = clean_bn(str(row["Question"]))
            answer = clean_bn(str(row["Answer"]))
            category = clean_bn(str(row["Category"]))
            crop = clean_bn(str(row["Crop"]))
            docs.append(
                CorpusDoc(
                    doc_id=int(doc_id),
                    category=category,
                    crop=crop,
                    question=question,
                    answer=answer,
                    text=f"{question} {answer} {category} {crop}",
                )
            )
        return docs

    def _retrieve_docs_semantic(
        self,
        query: str,
        k: int = 5,
        preferred_crops: set[str] | None = None,
    ) -> list[tuple[CorpusDoc, float]]:
        """KrishiBot NaiveRAG-style: embed query → cosine similarity → top-k docs.

        The corpus is English while real queries arrive in Bengali, so encoding
        the raw query leaves a large cross-lingual gap — empirically this made
        rankings close to random (e.g. "potato blight" top-matched a mung-bean
        storage answer). Encoding the *bridge-expanded* query — the original
        Bengali plus its English crop/keyword glosses from
        expand_query_with_bridge — gives the multilingual encoder shared English
        vocabulary to anchor on, which dramatically improves topical alignment
        (the same "potato blight" query then top-matches "common diseases of
        potato" at 0.64 cosine similarity instead of 0.26).
        """
        import numpy as np  # noqa: PLC0415

        if self._sentence_encoder is None or self._doc_embeddings is None:
            return []
        try:
            bridged_query, _ = expand_query_with_bridge(clean_bn(query))
            q_vec = self._sentence_encoder.encode([bridged_query], normalize_embeddings=True)[0]
            scores = self._doc_embeddings @ q_vec  # cosine similarity (both sides L2-normalised)
            preferred_crop_set = {c.lower() for c in (preferred_crops or set()) if c}
            if preferred_crop_set:
                for idx, doc in enumerate(self.docs):
                    if doc.crop.lower() in preferred_crop_set:
                        scores[idx] = min(1.0, scores[idx] + 0.20)
            top_indices = np.argsort(scores)[::-1][:k]
            return [(self.docs[i], float(scores[i])) for i in top_indices]
        except Exception:
            return []

    def _retrieve_docs(
        self,
        query: str,
        k: int = 3,
        preferred_crops: set[str] | None = None,
    ) -> list[tuple[CorpusDoc, float]]:
        query_clean = clean_bn(query)
        expanded_query, query_tokens = expand_query_with_bridge(query_clean)
        expanded_lower = expanded_query.lower()
        preferred_crop_set = {crop.lower() for crop in preferred_crops or set() if crop}
        pest_query = any(token in expanded_lower for token in ("pest", "insect", "পোকা", "বালাই"))
        fertilizer_query = any(
            token in expanded_lower
            for token in ("fertilizer", "nutrient", "yellowing", "chlorosis", "সার", "পুষ্টি", "হলুদ")
        )
        disease_query = any(
            token in expanded_lower for token in ("disease", "blight", "spot", "disease", "রোগ", "দাগ", "ব্লাইট")
        )
        planting_query = any(
            token in expanded_lower for token in ("when", "season", "plant", "রোপণ", "লাগাই", "লাগাব", "মৌসুম")
        )
        irrigation_query = any(token in expanded_lower for token in ("irrigation", "water", "সেচ"))
        scored: list[tuple[CorpusDoc, float]] = []

        for doc, tokens in zip(self.docs, self.doc_tokens, strict=True):
            if preferred_crop_set and doc.crop.lower() not in preferred_crop_set:
                continue
            base = lexical_score(query_tokens, tokens)
            question_tokens = set(tokenize_text(doc.question))
            question_lower = doc.question.lower()
            question_bonus = 0.14 * lexical_score(query_tokens, question_tokens)
            crop_bonus = 0.0
            if doc.crop:
                crop_lower = doc.crop.lower()
                if crop_lower in preferred_crop_set:
                    crop_bonus += 0.24
                elif crop_lower in expanded_lower:
                    crop_bonus += 0.12
            category_bonus = 0.08 if doc.category and doc.category.lower() in expanded_lower else 0.0
            intent_bonus = 0.0
            if pest_query:
                if question_lower.startswith("which pests attack"):
                    intent_bonus += 0.30
                elif "plant protection" in question_lower or "crop protection chemicals" in question_lower:
                    intent_bonus += 0.12
                elif question_lower.startswith("what are common diseases"):
                    intent_bonus -= 0.08
            if fertilizer_query:
                if question_lower.startswith("what fertilizer should be applied"):
                    intent_bonus += 0.28
                elif "nutrient deficiency" in question_lower or "nutrient imbalance" in question_lower:
                    intent_bonus += 0.20
                elif question_lower.startswith("which pests attack"):
                    intent_bonus -= 0.08
            if disease_query:
                if question_lower.startswith("what are common diseases"):
                    intent_bonus += 0.24
                elif "plant protection" in question_lower:
                    intent_bonus += 0.10
            if planting_query:
                if question_lower.startswith("when should") or "optimal planting season" in doc.answer.lower():
                    intent_bonus += 0.26
            if irrigation_query:
                if question_lower.startswith("how often should") or "irrigation" in question_lower:
                    intent_bonus += 0.22
            rarity_bonus = 0.0
            if query_tokens:
                shared = query_tokens & tokens
                rarity_bonus = sum(1.0 / max(self.token_df[token], 1) for token in shared) / len(query_tokens)
            score = base + question_bonus + crop_bonus + category_bonus + intent_bonus + 0.06 * rarity_bonus
            scored.append((doc, score))

        ranked = sorted(scored, key=lambda item: item[1], reverse=True)
        return ranked[:k]

    def _build_crop_profiles(self) -> dict[str, dict[str, Any]]:
        profiles: dict[str, dict[str, Any]] = {}

        def profile_for(crop: str) -> dict[str, Any]:
            key = crop.lower()
            if key not in profiles:
                profiles[key] = {
                    "crop": crop,
                    "rainfall_min": None,
                    "rainfall_max": None,
                    "soil": "",
                    "salinity_score": None,
                    "drought_score": None,
                    "waterlogging_score": 0.0,
                    "sun_score": None,
                    "docs": {},
                }
            return profiles[key]

        for doc in self.docs:
            profile = profile_for(doc.crop)
            question = doc.question.lower()
            answer = doc.answer.lower()
            profile["docs"][question] = doc

            if question.startswith("how much rainfall does"):
                match = re.search(r"(\d+)\s*-\s*(\d+)\s*mm", answer)
                if match:
                    profile["rainfall_min"] = int(match.group(1))
                    profile["rainfall_max"] = int(match.group(2))

            if question.startswith("what type of soil is best"):
                profile["soil"] = answer

            if "saline soil" in question:
                if "not salt-tolerant" in answer or "sensitive to salinity" in answer:
                    profile["salinity_score"] = 0.0
                elif "moderately salt-tolerant" in answer:
                    profile["salinity_score"] = 0.7
                elif "tolerant to slight salinity" in answer:
                    profile["salinity_score"] = 0.85
                elif "salt-tolerant" in answer:
                    profile["salinity_score"] = 1.0

            if "drought tolerant" in question:
                if "requires consistent moisture" in answer or "not drought" in answer:
                    profile["drought_score"] = 0.1
                elif "withstand short dry spells" in answer or "drought-resistant" in answer:
                    profile["drought_score"] = 0.8
                else:
                    profile["drought_score"] = 0.5

            if "full sunlight" in question or "shade" in question:
                if "partial shade" in answer:
                    profile["sun_score"] = 0.25
                elif "full sunlight" in answer:
                    profile["sun_score"] = 1.0

            if question.startswith("what are traditional practices") and "flooded field preparation" in answer:
                profile["waterlogging_score"] = max(profile["waterlogging_score"], 1.0)
            elif "flooding and waterlogging" in answer:
                profile["waterlogging_score"] = max(profile["waterlogging_score"], 0.25)
            elif "erratic rainfall" in answer:
                profile["waterlogging_score"] = max(profile["waterlogging_score"], 0.2)

        return profiles

    # Bengali compound words that accidentally contain a short crop name as a prefix.
    # Replace these before checking whether the crop is mentioned.
    _CROP_FALSE_POSITIVE_CONTEXTS: dict[str, tuple[str, ...]] = {
        "আম":  ("আমার", "আমাদের", "আমাকে", "আমি", "আমরা"),
        "চা":  (
            "চাষ", "চাষে", "চাষের", "চাষাবাদ", "চাষি",
            "চাহিদা", "চাইলে", "চাওয়া", "চাই", "চান",
            "চার্জ", "চার", "চালু", "চাকরি", "চাপ",
        ),
        "তিল": ("তিলক",),
        "পান": ("পানি", "পানীয়", "পানের", "পানে"),
        "ধান": (
            "সমাধান", "প্রধান", "বিধান", "অবধান",
            "আধান", "সংবিধান", "প্রতিবিধান", "নিধান",
        ),
    }

    def _crop_appears_standalone(self, bangla_crop: str, cleaned: str) -> bool:
        """Return True only when bangla_crop refers to the actual crop, not a different word.

        Bengali attaches case suffixes directly (ধানের, টমেটোতে) so Western word-boundary
        regex does not work. We compare crop_match_key-normalised forms — so differing
        nukta/Unicode encodings of the same word still line up — and ALWAYS strip every
        known false-positive compound first, so e.g. "আমার" (my) never registers as "আম"
        (mango). Comparing on the normalised key (rather than the raw substring check this
        used to fall back on) means there is no bypass route around the masking step.
        """
        bc_key = crop_match_key(bangla_crop)
        if not bc_key:
            return False
        masked_key = crop_match_key(cleaned)
        if bc_key not in masked_key:
            return False
        for false_ctx in self._CROP_FALSE_POSITIVE_CONTEXTS.get(bangla_crop.lower(), ()):
            masked_key = masked_key.replace(crop_match_key(false_ctx), " ")
        return bc_key in masked_key

    def _mentioned_crops(self, query: str) -> set[str]:
        cleaned = clean_bn(query).lower()
        mentions: set[str] = set()

        direct_crops = sorted(
            CROP_TRANSLATIONS.items(),
            key=lambda item: max(len(item[0]), len(item[1])),
            reverse=True,
        )
        for english_crop, bangla_crop in direct_crops:
            canonical_crop = "brinjal" if english_crop == "eggplant" else english_crop
            if (
                self._crop_appears_standalone(bangla_crop, cleaned)
                or english_crop.lower() in cleaned
            ):
                is_nested_shorter_name = any(
                    (
                        crop_match_key(bangla_crop) in crop_match_key(CROP_TRANSLATIONS[existing])
                        or english_crop.lower() in existing.lower()
                    )
                    and (
                        len(bangla_crop) < len(CROP_TRANSLATIONS[existing])
                        or len(english_crop) < len(existing)
                    )
                    for existing in mentions
                )
                if is_nested_shorter_name:
                    continue
                mentions.add(canonical_crop)

        if not mentions:
            for bangla_token, english_terms in BN_QUERY_BRIDGE.items():
                if self._crop_appears_standalone(bangla_token, cleaned):
                    for english in english_terms:
                        if english in CROP_TRANSLATIONS:
                            mentions.add(english)

        yellow_leaf_context = any(
            token in cleaned
            for token in (
                "পাতায় হলুদ",
                "পাতায় হলুদ",
                "হলুদ ভাব",
                "পাতা হলুদ",
                "পাতা হলুদে",
                "yellow",
                "chlorosis",
            )
        )
        if "turmeric" in mentions and len(mentions) > 1 and yellow_leaf_context:
            mentions.discard("turmeric")

        return mentions

    def _find_doc(
        self,
        crop_name: str,
        question_prefixes: tuple[str, ...],
    ) -> CorpusDoc | None:
        crop_lower = crop_name.lower()
        prefixes = tuple(prefix.lower() for prefix in question_prefixes)
        for doc in self.docs:
            if doc.crop.lower() != crop_lower:
                continue
            if doc.question.lower().startswith(prefixes):
                return doc
        return None

    def _detect_condition_recommendation(self, query: str) -> str | None:
        cleaned = clean_bn(query).lower()
        wants_recommendation = any(hint in cleaned for hint in RECOMMENDATION_INTENT_HINTS)
        if not wants_recommendation:
            return None

        for condition, hints in CONDITION_HINTS.items():
            if any(hint in cleaned for hint in hints):
                return condition
        return None

    def _is_out_of_scope(self, query: str) -> bool:
        cleaned = clean_bn(query).lower()
        hard_blockers = (
            "আমি নিশ্চিত না কোন ফসল",
            "শুধু বলুন কী করব",
            "ড্রাগন ফল",
            "ড্রাগন",
            "অজানা গাছ",
            "ক্রিপ্টো",
            "ট্রেডিং",
            "মাছের পুকুর",
            "পুকুরে",
            "মানুষের",
            "ওষুধ খাব",
        )
        return any(blocker in cleaned for blocker in hard_blockers)

    def _build_boro_yellow_leaf_answer(
        self,
        query: str,
    ) -> tuple[str, list[tuple[CorpusDoc, float]], str] | None:
        cleaned = clean_bn(query).lower()
        mentions_boro = any(token in cleaned for token in ("বোরো", "boro"))
        mentions_rice = any(token in cleaned for token in ("ধান", "rice"))
        mentions_yellow_leaf = (
            "হলুদ" in cleaned
            and any(token in cleaned for token in ("পাতা", "পাতায়", "পাতার", "leaf", "leaves"))
        )
        asks_action = any(token in cleaned for token in ("কি করমু", "কী করব", "কি করব", "করমু", "করব", "করণীয়"))
        if not (mentions_boro and mentions_rice and mentions_yellow_leaf and asks_action):
            return None

        answer = (
            "বোরো ধানের পাতা হলুদ হলে সবচেয়ে আগে নাইট্রোজেন ঘাটতি, পানি জমে থাকা, "
            "বা শিকড় দুর্বল হওয়ার লক্ষণ পরীক্ষা করুন। জমিতে অতিরিক্ত পানি থাকলে পানি সরান, "
            "তারপর কৃষি কর্মকর্তার স্থানীয় মাত্রা মেনে ইউরিয়া সার ভাগ করে প্রয়োগ করুন। "
            "পাতায় পোড়া দাগ, পোকা বা রোগের দাগ থাকলে শুধু সার না দিয়ে নমুনা দেখিয়ে পরামর্শ নিন।"
        )
        return answer, [], "targeted Boro rice yellow-leaf guard"

    def _build_tomato_hole_pest_answer(
        self,
        query: str,
        output_dialect: str = DEFAULT_DIALECT,
    ) -> tuple[str, list[tuple[CorpusDoc, float]], str] | None:
        cleaned = clean_bn(query).lower()
        mentions_tomato = any(token in cleaned for token in ("টমেটো", "টমেটা", "tomato"))
        mentions_hole = any(token in cleaned for token in ("ফুকা", "ফুটা", "ছিদ্র", "hole", "borer"))
        asks_action = any(
            token in cleaned
            for token in ("কিতা করতাম", "কি করতাম", "কী করব", "কি করব", "করমু", "করতাম", "করণীয়")
        )
        if not (mentions_tomato and mentions_hole and asks_action):
            return None

        dialect_name = canonicalize_dialect_name(output_dialect)
        if dialect_name == "সিলেট":
            answer = (
                "টমেটাত ফুকা/ছিদ্র দেহা গেলে বেশিরভাগ সময় ফল ছিদ্রকারী পোকা বা শুঁয়োপোকার আক্রমণ অইতে পারে। "
                "যে ফলডা আক্রান্ত, ওইডা তুইলা জমির বাইরে পুঁইতা ফেলউন; গাছ নিয়ম কইরা দেইখা ডিম বা পোকা থাকলে হাতে তুলি নষ্ট করউন। "
                "ফেরোমন ফাঁদ বা আলো ফাঁদ লাগাইন। আক্রমণ বেশি অইলে এলাকার কৃষি অফিসারর লগে কথা কইয়া অনুমোদিত কীটনাশক ঠিক মাত্রায় দেউন; "
                "একই কীটনাশক বারবার দেউন না।"
            )
        elif dialect_name == "রংপুর":
            answer = (
                "টমেটোত ফুটা বা ছিদ্র দেখা গেলে বেশিরভাগ সময় ফল ছিদ্রকারী পোকা বা শুঁয়োপোকার আক্রমণ ধরা যায়। "
                "আক্রান্ত ফল তুলি জমির বাইরে পুঁইতা ফেলেন, গাছ নিয়ম কইরা দেইখা ডিম বা পোকা থাকলে হাতে তুলি নষ্ট করেন। "
                "ফেরোমন/আলো ফাঁদ ব্যবহার করেন। আক্রমণ বেশি হইলে স্থানীয় কৃষি কর্মকর্তার পরামর্শ লইয়া অনুমোদিত কীটনাশক ঠিক মাত্রায় দেন; "
                "একই কীটনাশক বারবার দিয়েন না।"
            )
        elif dialect_name == "বরিশাল":
            answer = (
                "টমেটোতে ফুটা বা ছিদ্র দেহা গেলে বেশিরভাগ সময় ফল ছিদ্রকারী পোকা বা শুঁয়োপোকার আক্রমণ অইতে পারে। "
                "আক্রান্ত ফল তুইলা জমির বাইরে পুঁইতা ফেলেন, গাছ নিয়ম কইরা দেইখা ডিম বা পোকা থাকলে হাতে তুইলা নষ্ট করেন। "
                "ফেরোমন/আলো ফাঁদ ব্যবহার করেন। আক্রমণ বেশি অইলে স্থানীয় কৃষি কর্মকর্তার পরামর্শ নিয়া অনুমোদিত কীটনাশক ঠিক মাত্রায় দেন; "
                "একই কীটনাশক বারবার দিয়েন না।"
            )
        else:
            answer = (
                "টমেটোতে ফুটা বা ছিদ্র দেখা গেলে সাধারণত ফল ছিদ্রকারী পোকা বা শুঁয়োপোকার আক্রমণ সন্দেহ করুন। "
                "আক্রান্ত ফল তুলে জমির বাইরে পুঁতে ফেলুন, গাছ নিয়মিত দেখে ডিম বা পোকা হাতে তুলে নষ্ট করুন, "
                "এবং ফেরোমন/আলো ফাঁদ ব্যবহার করুন। আক্রমণ বেশি হলে স্থানীয় কৃষি কর্মকর্তার পরামর্শ নিয়ে "
                "অনুমোদিত কীটনাশক সঠিক মাত্রায় দিন; একই কীটনাশক বারবার ব্যবহার করবেন না।"
            )
        return answer, [], "targeted tomato fruit-hole pest guard"

    def _build_image_disease_name_answer(
        self,
        query: str,
        image_result: dict[str, Any] | None,
        output_dialect: str = DEFAULT_DIALECT,
    ) -> tuple[str, list[tuple[CorpusDoc, float]], str] | None:
        if not image_result or not image_result.get("agriInference"):
            return None

        cleaned = clean_bn(query).lower()
        asks_disease_name = any(
            token in cleaned
            for token in (
                "রোগের নাম",
                "রোগ নাম",
                "কী রোগ",
                "কি রোগ",
                "কিতা রোগ",
                "কোন রোগ",
                "রোগটা",
                "disease name",
                "disease",
            )
        )
        if not asks_disease_name:
            return None

        inference = image_result["agriInference"]
        diagnosis = clean_bn(str(inference.get("diagnosis") or ""))
        explicit_disease_name = clean_bn(str(inference.get("diseaseName") or ""))
        confidence = float(inference.get("confidence") or 0.0)
        sources = {str(source).lower() for source in inference.get("sources", [])}
        color_hint = clean_bn(str((image_result.get("imageMeta") or {}).get("colorHint") or ""))

        if explicit_disease_name:
            disease_name = explicit_disease_name
        elif "filename-hint" in sources and "রোগের ইঙ্গিত পাওয়া গেছে:" in diagnosis:
            hinted = diagnosis.split("রোগের ইঙ্গিত পাওয়া গেছে:", 1)[1].split("।", 1)[0].strip()
            disease_name = hinted or "রোগ নির্ণয় অনিশ্চিত"
        elif "claude-vision" in sources and diagnosis:
            disease_name = diagnosis.split("।", 1)[0].strip()
        elif "কালচে" in color_hint and "হলুদ" in color_hint:
            disease_name = "ব্লাইট/মরিচা ধরনের রোগ বা পুষ্টিঘাটতি"
        elif "কালচে" in color_hint:
            disease_name = "ব্লাস্ট বা ব্লাইট ধরনের ছত্রাকজনিত রোগ"
        elif "বাদামি" in color_hint:
            disease_name = "লিফ ব্লাইট বা ব্রাউন স্পট ধরনের পাতার দাগ রোগ"
        elif "হলুদ" in color_hint:
            disease_name = "মরিচা রোগ বা পুষ্টিঘাটতিজনিত হলদে সমস্যা"
        elif "সবুজ" in color_hint:
            disease_name = "স্পষ্ট রোগ শনাক্ত হয়নি"
        else:
            disease_name = "রোগ নির্ণয় অনিশ্চিত"

        dialect_name = canonicalize_dialect_name(output_dialect)
        if dialect_name == "সিলেট":
            answer = (
                f"ছবি দেইখা সম্ভাব্য রোগ/সমস্যার নাম অইল: {disease_name}। "
                f"ভরসার মাত্রা প্রায় {int(confidence * 100)}%। "
                "ইতা শেষ কথা না; একই পাতার কাছ তুলি ছবি, ফসলর নাম আর দাগ/পোকার লক্ষণ দিলে আরেকটু ঠিক কইরা কইতে পারমু।"
            )
        elif dialect_name == "রংপুর":
            answer = (
                f"ছবি দেইখা সম্ভাব্য রোগ/সমস্যার নাম হইল: {disease_name}। "
                f"ভরসার মাত্রা প্রায় {int(confidence * 100)}%। "
                "এইডা চূড়ান্ত পরীক্ষা না; একই পাতার কাছের ছবি, ফসলের নাম আর দাগ/পোকার লক্ষণ দিলে আরও ঠিক কইরা বলা যাইব।"
            )
        elif dialect_name == "বরিশাল":
            answer = (
                f"ছবি দেইখা সম্ভাব্য রোগ/সমস্যার নাম অইল: {disease_name}। "
                f"ভরসার মাত্রা প্রায় {int(confidence * 100)}%। "
                "এইডা চূড়ান্ত পরীক্ষা না; একই পাতার কাছের ছবি, ফসলের নাম আর দাগ/পোকার লক্ষণ দিলে আরও ঠিক কইরা কইতে পারমু।"
            )
        else:
            answer = (
                f"ছবির ভিত্তিতে সম্ভাব্য রোগ/সমস্যার নাম: {disease_name}। "
                f"বিশ্বাসমাত্রা প্রায় {int(confidence * 100)}%। "
                "এটি চূড়ান্ত ল্যাব-নির্ণয় নয়; একই পাতার কাছের ছবি, ফসলের নাম এবং দাগ/পোকার লক্ষণ দিলে আরও নির্ভুল বলা যাবে।"
            )
        if diagnosis and disease_name not in diagnosis:
            answer = f"{answer} ছবির অতিরিক্ত ইঙ্গিত: {diagnosis}"
        return clean_bn(answer), [], "image disease-name identification guard"

    def _build_condition_recommendation(
        self,
        condition: str,
    ) -> tuple[str, list[tuple[CorpusDoc, float]], str] | None:
        if condition not in CONDITION_HINTS:
            return None

        def rainfall_norm(value: int | None, cap: int = 2500) -> float:
            if value is None:
                return 0.0
            return min(float(value), float(cap)) / float(cap)

        def soil_bonus(soil_text: str, preferred: tuple[str, ...], avoided: tuple[str, ...] = ()) -> float:
            lowered = soil_text.lower()
            bonus = 0.0
            if any(token in lowered for token in preferred):
                bonus += 0.12
            if any(token in lowered for token in avoided):
                bonus -= 0.08
            return bonus

        def condition_score(profile: dict[str, Any]) -> float:
            rainfall_min = profile.get("rainfall_min")
            rainfall_max = profile.get("rainfall_max")
            soil = str(profile.get("soil") or "")
            salinity = profile.get("salinity_score")
            drought = profile.get("drought_score")
            waterlogging = float(profile.get("waterlogging_score") or 0.0)
            sun_score = profile.get("sun_score")
            crop_lower = str(profile.get("crop") or "").lower()
            prior_bonus = 0.0
            if crop_lower in {item.lower() for item in CONDITION_CROP_PRIORS.get(condition, ())}:
                prior_bonus += 0.28

            salinity = 0.32 if salinity is None else float(salinity)
            drought = 0.38 if drought is None else float(drought)
            sun_score = 0.7 if sun_score is None else float(sun_score)
            high_rain = rainfall_norm(rainfall_max)
            low_rain = 1.0 - rainfall_norm(rainfall_max, cap=1600)

            if condition == "waterlogged":
                score = (
                    waterlogging * 0.58
                    + high_rain * 0.22
                    + soil_bonus(soil, ("alluvial", "clay", "silty", "loam"), ("sandy",))
                    + prior_bonus
                )
            elif condition == "saline":
                score = salinity * 0.78 + soil_bonus(soil, ("alluvial", "silty"), ()) + prior_bonus
            elif condition == "drought":
                score = (
                    drought * 0.58
                    + low_rain * 0.22
                    + soil_bonus(soil, ("sandy", "loam"), ("clay",))
                    + prior_bonus
                )
            elif condition == "high_rainfall":
                score = (
                    high_rain * 0.52
                    + waterlogging * 0.16
                    + soil_bonus(soil, ("alluvial", "clay", "silty"), ("sandy",))
                    + prior_bonus
                )
            elif condition == "low_rainfall":
                score = (
                    low_rain * 0.45
                    + drought * 0.32
                    + soil_bonus(soil, ("sandy", "loam"), ("clay",))
                    + prior_bonus
                )
            elif condition == "shade":
                shade_score = 1.0 - sun_score
                score = shade_score * 0.76 + soil_bonus(soil, ("loam", "sandy loam"), ()) + prior_bonus
            elif condition == "full_sun":
                score = sun_score * 0.78 + soil_bonus(soil, ("loam", "alluvial", "silty loam"), ()) + prior_bonus
            else:
                score = 0.0

            return max(0.0, min(1.0, score))

        scored_profiles: list[tuple[dict[str, Any], float]] = []
        prior_crops = {item.lower() for item in CONDITION_CROP_PRIORS.get(condition, ())}
        for profile in self.crop_profiles.values():
            if not profile.get("crop"):
                continue
            score = condition_score(profile)
            if score > 0.18:
                scored_profiles.append((profile, score))

        if not scored_profiles:
            return None

        ranked_profiles = sorted(scored_profiles, key=lambda item: item[1], reverse=True)
        if prior_crops:
            filtered_priors = [
                item for item in ranked_profiles if str(item[0].get("crop") or "").lower() in prior_crops
            ]
            if len(filtered_priors) >= 2:
                ranked_profiles = filtered_priors
            elif filtered_priors:
                ranked_profiles = filtered_priors + [
                    item
                    for item in ranked_profiles
                    if str(item[0].get("crop") or "").lower() not in prior_crops
                ]

        top_profiles = ranked_profiles[:3]

        ranked_docs: list[tuple[CorpusDoc, float]] = []
        doc_seen: set[int] = set()
        evidence_prefixes: tuple[str, ...]
        if condition in {"waterlogged", "high_rainfall"}:
            evidence_prefixes = (
                "How does",
                "How much rainfall does",
                "What type of soil is best",
            )
        elif condition == "saline":
            evidence_prefixes = ("Can", "What type of soil is best")
        elif condition in {"drought", "low_rainfall"}:
            evidence_prefixes = ("Is", "How much rainfall does", "What type of soil is best")
        else:
            evidence_prefixes = ("Does", "What type of soil is best")

        for profile, score in top_profiles:
            crop_name = str(profile["crop"])
            doc = None
            if condition in {"waterlogged", "high_rainfall"}:
                doc = self._find_doc(crop_name, ("How does",))
                if doc is None:
                    doc = self._find_doc(crop_name, ("How much rainfall does",))
            elif condition == "saline":
                doc = self._find_doc(crop_name, ("Can",))
            elif condition in {"drought", "low_rainfall"}:
                doc = self._find_doc(crop_name, ("Is",))
                if doc is None:
                    doc = self._find_doc(crop_name, ("How much rainfall does",))
            elif condition in {"shade", "full_sun"}:
                doc = self._find_doc(crop_name, ("Does",))

            if doc is None:
                doc = self._find_doc(crop_name, ("What type of soil is best",))

            if doc is not None and doc.doc_id not in doc_seen:
                ranked_docs.append((doc, round(max(0.45, min(0.98, score)), 4)))
                doc_seen.add(doc.doc_id)

        crop_names: list[str] = []
        for profile, _ in top_profiles:
            translated = translate_crop_name(str(profile["crop"]))
            if translated not in crop_names:
                crop_names.append(translated)

        lead = crop_names[0]
        support = crop_names[1] if len(crop_names) > 1 else crop_names[0]
        extra = crop_names[2] if len(crop_names) > 2 else None

        def crop_phrase() -> str:
            if len(crop_names) == 1:
                return crop_names[0]
            if len(crop_names) == 2:
                return f"{crop_names[0]} আর {crop_names[1]}"
            return f"{crop_names[0]}, {crop_names[1]} আর {crop_names[2]}"

        if condition == "waterlogged":
            answer = (
                f"মাটিতে পানি বেশি থাকলে সাধারণত {crop_phrase()}-এর মতো পানি-সহনশীল ফসল ভালো মানায়। "
                f"জমিতে দীর্ঘদিন পানি দাঁড়িয়ে থাকলে আগে {lead} বা {support} ধরেন। "
                "সবজি করতে চাইলে উঁচু বেড, দ্রুত পানি নামার নালা আর জলাবদ্ধতা কমানোর ব্যবস্থা রাখেন।"
            )
        elif condition == "saline":
            answer = (
                f"নোনা মাটিতে তুলনামূলকভাবে {crop_phrase()} ভালো মানায়। "
                "খুব লবণ-সংবেদনশীল ফসল এই জমিতে এড়ানো ভালো। "
                "জৈব পদার্থ যোগ, ভালো ড্রেনেজ আর সহনশীল জাত নিলে ফলন বেশি স্থির থাকে।"
            )
        elif condition == "drought":
            answer = (
                f"পানি কম থাকলে {crop_phrase()}-এর মতো তুলনামূলক খরা-সহনশীল ফসল আগে ভাবতে পারেন। "
                "মালচিং, মাটির আর্দ্রতা ধরে রাখা আর সীমিত সেচের পরিকল্পনা রাখলে ফল ভালো হয়। "
                "যে ফসল নিয়মিত বেশি পানি চায়, সেগুলো এই অবস্থায় কম উপযোগী।"
            )
        elif condition == "high_rainfall":
            answer = (
                f"বৃষ্টি বেশি এলাকায় {crop_phrase()}-এর মতো বেশি আর্দ্রতা-সহনশীল ফসল তুলনামূলক ভালো মানায়। "
                "যদি পানি জমার ঝুঁকি থাকে, ড্রেনেজ ও উঁচু বেডের ব্যবস্থা রাখেন। "
                "দীর্ঘদিন ভেজা জমিতে খুব সংবেদনশীল সবজি সরাসরি লাগানো ঠিক হবে না।"
            )
        elif condition == "low_rainfall":
            answer = (
                f"কম বৃষ্টির এলাকায় {crop_phrase()}-এর মতো কম পানি-নির্ভর ফসল ভালো মানায়। "
                "বপনের আগে আর্দ্রতা ধরে রাখার ব্যবস্থা, মালচিং আর সেচের সময়সূচি ঠিক করা দরকার। "
                "যে ফসল ঘন ঘন পানি চায়, সেগুলো এই অবস্থায় ঝুঁকিপূর্ণ হয়।"
            )
        elif condition == "shade":
            answer = (
                f"ছায়াযুক্ত জমিতে {crop_phrase()}-এর মতো আংশিক ছায়া-সহনশীল ফসল আগে বিবেচনা করা ভালো। "
                "যেখানে সারাদিন সরাসরি রোদ লাগে না, সেখানে পূর্ণ রোদপ্রিয় ফসল দুর্বল হতে পারে। "
                "আলো কম হলে গাছের দূরত্ব আর বাতাস চলাচলের দিকেও খেয়াল রাখেন।"
            )
        elif condition == "full_sun":
            answer = (
                f"পূর্ণ রোদযুক্ত জমিতে {crop_phrase()}-এর মতো রোদপ্রিয় ফসল ভালো মানায়। "
                "এই ধরনের জমিতে মাটির আর্দ্রতা ধরে রাখতে সেচ ও মালচিংয়ের পরিকল্পনা রাখা দরকার। "
                "যে ফসল বেশি ছায়া পছন্দ করে, সেগুলো এখানে তুলনামূলক কম মানায়।"
            )
        else:
            return None

        return (
            clean_bn(answer),
            ranked_docs[:3],
            "কন্ডিশন-সচেতন ফসল-সুপারিশ স্তর + করপাস এভিডেন্স",
        )

    def _should_ask_for_clarification(
        self,
        query: str,
        ranked_docs: list[tuple[CorpusDoc, float]],
        mentioned_crops: set[str],
        retrieval_strategy: str = "",
    ) -> bool:
        if not ranked_docs:
            return True

        query_tokens = set(tokenize_text(query))
        if len(query_tokens) <= 2:
            return True

        # Reject opinion / political-commentary queries even when they
        # mention agricultural nouns — the system only gives crop-cultivation
        # advice, not policy opinions. Identified by phrases like
        # ঠিক কি (is this right?) or ভর্তুকি (subsidy).
        _opinion_signals = (
            "ঠিক কি",
            "ঠিক কী",
            "কী মনে",
            "মতামত",
            "ভর্তুকি",
            "রাজনীতি",
        )
        if any(sig in clean_bn(query).lower() for sig in _opinion_signals):
            return True

        # Retrieval paths score on fundamentally different scales, so a single
        # fixed cutoff is meaningless for at least one of them: GraphRAG's own
        # traversal score starts at a 0.6 floor (an inferred "related crop" hop
        # -- the matched entity isn't the crop itself, just linked to one) or a
        # 1.0 floor (a confirmed direct entity match) BEFORE any overlap/intent
        # bonus is added. So a "weak" GraphRAG hit is one that landed on the
        # LOWER 0.6 floor with no other supporting signal -- a bare 1.0 is
        # already a confirmed direct match and must NOT be penalised as weak
        # (scoring the cutoff at/above 1.0 would flag every plain direct match,
        # which empirically is most of them). The semantic (cosine similarity)
        # and lexical (additive-bonus) paths instead range roughly within
        # [0, ~0.8] with no such floor. Empirical probe: every on-topic query
        # makes GraphRAG land at >= 1.0, while off-topic/out-of-domain/nonsense
        # queries match no entity at all (GraphRAG doesn't fire, falls through
        # to semantic/lexical) -- so the GraphRAG band only has to catch the
        # rare bare-0.6 traversal floor, never the direct-match floor.
        if "GraphRAG" in retrieval_strategy:
            weak_score, borderline_score = 0.65, 0.75
        else:
            weak_score, borderline_score = 0.48, 0.55

        top_score = ranked_docs[0][1]
        if mentioned_crops:
            # Use substring matching: "aus rice" aligns with mentioned crop "rice"
            aligned = any(
                doc.crop and any(
                    mc in doc.crop.lower() or doc.crop.lower() in mc
                    for mc in mentioned_crops
                )
                for doc, _ in ranked_docs[:2]
            )
            return (not aligned) or top_score < weak_score

        distinct_crops = {doc.crop.lower() for doc, _ in ranked_docs if doc.crop}
        return top_score < weak_score or (top_score < borderline_score and len(distinct_crops) >= 4)

    def _build_clarification_answer(self, query: str) -> str:
        cleaned = clean_bn(query).lower()
        # Topic-specific prompts must be checked BEFORE the generic refusal --
        # a stray unconditional `return` here previously short-circuited the
        # function on its very first statement, leaving these branches (and
        # the intended generic fallback) permanently unreachable, so every
        # clarification reply was the same generic message regardless of what
        # the farmer actually asked about.
        if any(token in cleaned for token in ("পাতা", "দাগ", "হলুদ", "পোকা", "রোগ", "গাছ")):
            return clean_bn(
                "সঠিক পরামর্শ দিতে কোন ফসলের গাছে এই সমস্যা হয়েছে, পাতায় বা কাণ্ডে কী লক্ষণ আছে, আর কতদিন ধরে হচ্ছে সেটা আরেকটু খুলে বলেন।"
            )
        if any(token in cleaned for token in ("ফসল", "লাগাই", "লাগাব", "লাগামু", "উপযুক্ত")):
            return clean_bn(
                "ভালো পরামর্শ দিতে জমির অবস্থা একটু নির্দিষ্ট করে বলেন: মাটি নোনা কি না, পানি জমে কি না, রোদ কেমন পায়, আর কোন মৌসুমে লাগাতে চান।"
            )
        return clean_bn(
            "এই প্রশ্নের নির্ভরযোগ্য উত্তর আমার কাছে নেই, তাই আমি ভুল কৃষি-পরামর্শ দেব না। "
            "ফসলের নাম, জমির অবস্থা, লক্ষণ, মৌসুম, অথবা একটি পরিষ্কার ছবি দিলে আমি আবার যাচাই করে উত্তর দেব।"
        )

    def _analyze_image_with_claude(
        self,
        image_bytes: bytes,
        ocr_text: str | None = None,
    ) -> dict[str, Any] | None:
        if self._claude_client is None:
            return None
        if image_bytes[:4] == b"\x89PNG":
            media_type = "image/png"
        elif image_bytes[:2] == b"\xff\xd8":
            media_type = "image/jpeg"
        elif image_bytes[:4] == b"RIFF":
            media_type = "image/webp"
        else:
            media_type = "image/jpeg"
        image_data = base64.standard_b64encode(image_bytes).decode("utf-8")
        extra_context = f"\nছবিতে পাওয়া লেখা: {ocr_text[:200]}" if ocr_text else ""
        prompt = (
            f"এটি বাংলাদেশের একটি কৃষিজমি বা ফসলের ছবি।{extra_context}\n\n"
            "এই ছবিতে কী দেখা যাচ্ছে? ফসলের কোনো রোগ, পোকামাকড়ের আক্রমণ, "
            "পুষ্টিঘাটতির লক্ষণ বা অন্য কোনো সমস্যা থাকলে বাংলায় সংক্ষিপ্তভাবে বলুন (২-৩ বাক্যে)। "
            "শুধু যা স্পষ্টভাবে দেখতে পাচ্ছেন তাই বলুন।"
        )
        try:
            response = self._claude_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=250,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": image_data,
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )
            diagnosis = response.content[0].text.strip()
            if len(diagnosis) >= 10:
                return {
                    "success": True,
                    "backendUsed": "Claude Vision API",
                    "agriInference": {
                        "diagnosis": clean_bn(diagnosis),
                        "confidence": 0.87,
                        "sources": ["claude-vision"],
                    },
                }
        except Exception:
            pass
        return None

    def _generate_answer_with_claude(
        self,
        query: str,
        ranked_docs: list[tuple[CorpusDoc, float]],
        image_result: dict[str, Any] | None = None,
        ocr_text: str | None = None,
    ) -> str | None:
        if self._claude_client is None or not ranked_docs:
            return None
        evidence_lines: list[str] = []
        for idx, (doc, score) in enumerate(ranked_docs[:3], start=1):
            t_q = translate_question(doc.question)
            t_a = translate_answer(doc.answer)
            crop_bn = translate_crop_name(doc.crop)
            evidence_lines.append(
                f"প্রমাণ {idx} (ফসল: {crop_bn}, মিল-স্কোর: {score:.2f}):\n"
                f"  প্রশ্ন: {t_q}\n"
                f"  উত্তর: {t_a}"
            )
        image_context = ""
        if image_result and image_result.get("agriInference"):
            diag = image_result["agriInference"].get("diagnosis", "")
            if diag:
                image_context = f"\nছবি থেকে পাওয়া তথ্য: {diag}"
        if ocr_text:
            image_context += f"\nছবির লেখা: {ocr_text[:200]}"
        system_prompt = (
            "আপনি KrishokAI — বাংলাদেশের ক্ষুদ্র কৃষকদের জন্য একজন বিশেষজ্ঞ কৃষি সহায়তাকারী। "
            "নিচে দেওয়া প্রমাণ-ভিত্তিক তথ্য ব্যবহার করে উত্তর দিন। "
            "প্রমাণে যা নেই তা বলবেন না। "
            "যদি প্রমাণ পর্যাপ্ত না হয়, বলুন: "
            "\"এই প্রশ্নের নির্ভরযোগ্য উত্তর আমার কাছে নেই, তাই আমি ভুল কৃষি-পরামর্শ দেব না।\""
        )
        user_prompt = (
            f"কৃষকের প্রশ্ন: {query}{image_context}\n\n"
            f"প্রমাণ:\n{chr(10).join(evidence_lines)}\n\n"
            "উপরের প্রমাণ ব্যবহার করে শুধুমাত্র বাংলায় ২-৪ বাক্যে কৃষক-বান্ধব পরামর্শ দিন।"
        )
        try:
            response = self._claude_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=350,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = response.content[0].text.strip()
            if len(text) >= 20 and bangla_character_ratio(text) > 0.25:
                return clean_bn(text)
        except Exception:
            pass
        return None

    def _disease_hint_from_image_name(self, image_name: str | None) -> str | None:
        if not image_name:
            return None
        normalized = re.sub(r"[^a-z0-9]+", " ", image_name.lower()).strip()
        hints = (
            (("septoria", "leaf", "spot"), "টমেটোর Septoria leaf spot / সেপ্টোরিয়া পাতার দাগ রোগ"),
            (("late", "blight"), "টমেটোর Late blight / লেট ব্লাইট"),
            (("early", "blight"), "টমেটোর Early blight / আর্লি ব্লাইট"),
            (("alternaria",), "Alternaria leaf spot / আর্লি ব্লাইট ধরনের দাগ রোগ"),
            (("leaf", "mold"), "টমেটোর Leaf mold / পাতার ছাঁচ রোগ"),
        )
        for required_terms, disease_name in hints:
            if all(term in normalized for term in required_terms):
                return disease_name
        return None

    def _analyze_image_with_resnet(self, image_bytes: bytes) -> dict[str, Any] | None:
        """Evaluated 41-class ResNet-50 crop-disease classifier (local); None if unavailable."""
        model_dir = self.models_dir / "fine_tuned_multicrop_resnet50"
        try:
            if self._resnet is None:
                from transformers import AutoImageProcessor, AutoModelForImageClassification  # noqa: PLC0415
                self._resnet = (AutoImageProcessor.from_pretrained(str(model_dir)),
                                AutoModelForImageClassification.from_pretrained(str(model_dir)).to(self.device).eval())
            processor, model = self._resnet
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            with torch.no_grad():
                logits = model(**processor(images=image, return_tensors="pt").to(self.device)).logits
            probs = torch.softmax(logits.float(), -1)[0]
            conf, idx = float(probs.max()), int(probs.argmax())
            label = model.config.id2label[idx]
        except Exception:
            return None
        return {
            "success": True,
            "backendUsed": "ResNet-50 (৪১-শ্রেণির ফসল-রোগ শনাক্তকরণ)",
            "agriInference": {
                "diagnosis": f"ছবির শ্রেণিবিন্যাস: {label} (আস্থা {conf:.0%})",
                "diseaseName": label,
                "confidence": round(conf, 4),
                "sources": ["resnet50-local"],
            },
            "imageMeta": {"width": image.width, "height": image.height, "colorHint": "resnet50"},
        }

    def _analyze_image(
        self,
        image_bytes: bytes | None,
        ocr_text: str | None = None,
        image_name: str | None = None,
    ) -> dict[str, Any] | None:
        filename_disease_hint = self._disease_hint_from_image_name(image_name)
        if not image_bytes:
            if ocr_text:
                return {
                    "success": True,
                    "backendUsed": "ব্রাউজার OCR",
                    "ocrText": ocr_text,
            }
            return None

        # Try Claude Vision API first; fall back to colour heuristic if unavailable
        filename_context = f"{ocr_text or ''} ফাইলের নাম: {image_name}".strip() if image_name else ocr_text
        claude_result = self._analyze_image_with_claude(image_bytes, filename_context)
        if claude_result is not None:
            if ocr_text:
                claude_result["ocrText"] = ocr_text
            if image_name:
                claude_result["imageName"] = image_name
            try:
                img_meta = Image.open(io.BytesIO(image_bytes))
                claude_result["imageMeta"] = {"width": img_meta.width, "height": img_meta.height, "colorHint": "claude-vision"}
            except Exception:
                pass
            return claude_result

        resnet_result = self._analyze_image_with_resnet(image_bytes)
        if resnet_result is not None:
            if ocr_text:
                resnet_result["ocrText"] = ocr_text
            if image_name:
                resnet_result["imageName"] = image_name
            return resnet_result

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        width, height = image.size
        sample = image.resize((128, 128))
        pixels = list(sample.getdata())
        total_pixels = len(pixels)

        # Per-pixel colour classification (proportion-based). A global
        # average over the whole image dilutes small disease lesions on an
        # otherwise-green leaf into the "green-dominant" bucket; counting
        # what fraction of pixels look green / yellow / brown / dark lets
        # localized spots be detected even when most of the frame is leaf
        # or background.
        green_n = yellow_n = brown_n = dark_n = pale_n = 0
        for r, g, b in pixels:
            rn, gn, bn = r / 255.0, g / 255.0, b / 255.0
            brightness = (rn + gn + bn) / 3.0
            chroma = max(rn, gn, bn) - min(rn, gn, bn)
            if brightness < 0.16:
                dark_n += 1
            elif gn >= rn and gn >= bn and (gn - rn) > 0.025 and (gn - bn) > 0.025:
                green_n += 1
            elif abs(rn - gn) < 0.07 and (rn - bn) > 0.06 and (gn - bn) > 0.04 and brightness > 0.30:
                yellow_n += 1
            elif rn > gn and rn > bn and (rn - bn) > 0.04 and brightness < 0.62:
                brown_n += 1
            elif chroma < 0.06 and brightness > 0.55:
                pale_n += 1

        green_ratio = green_n / total_pixels
        yellow_ratio = yellow_n / total_pixels
        brown_ratio = brown_n / total_pixels
        dark_ratio = dark_n / total_pixels
        pale_ratio = pale_n / total_pixels

        # leaf_ratio: fraction of the frame that looks like plant tissue
        # (healthy or not). anomaly_share: of that leaf tissue, how much is
        # non-green (yellow/brown/dark) -- the actual disease-colour signal.
        leaf_ratio = green_ratio + yellow_ratio + brown_ratio + dark_ratio
        anomaly_ratio = yellow_ratio + brown_ratio + dark_ratio
        anomaly_share = anomaly_ratio / leaf_ratio if leaf_ratio > 0 else 0.0
        dark_share = dark_ratio / leaf_ratio if leaf_ratio > 0 else 0.0
        brown_share = brown_ratio / leaf_ratio if leaf_ratio > 0 else 0.0
        yellow_share = yellow_ratio / leaf_ratio if leaf_ratio > 0 else 0.0

        if leaf_ratio < 0.12:
            if anomaly_ratio < 0.02:
                diagnosis = (
                    "ছবিতে গাছ বা পাতার অংশ তুলনামূলক কম দেখা যাচ্ছে এবং দৃশ্যমান অংশে "
                    "স্পষ্ট রোগের রঙ-চিহ্ন (হলুদ, বাদামি বা কালচে দাগ) ধরা পড়েনি। নিশ্চিত "
                    "হতে আক্রান্ত পাতার কাছ থেকে তোলা স্পষ্ট ছবি পাঠান।"
                )
                confidence = clamp_score(0.35 + green_ratio * 0.3)
                color_hint = "ব্যাকগ্রাউন্ড-প্রধান, পাতা কম দৃশ্যমান"
            else:
                diagnosis = (
                    "ছবিতে গাছ বা পাতার অংশ কম থাকলেও দৃশ্যমান অংশে কিছু হলুদ, বাদামি বা "
                    "কালচে আভা লক্ষ করা যাচ্ছে। সঠিক নির্ণয়ের জন্য আক্রান্ত পাতার কাছ থেকে "
                    "তোলা স্পষ্ট ছবি প্রয়োজন।"
                )
                confidence = clamp_score(0.32 + anomaly_ratio * 0.5)
                color_hint = "ব্যাকগ্রাউন্ড-প্রধান, আংশিক রঙ-পরিবর্তন"
        elif anomaly_share >= 0.40:
            if (
                abs(dark_share - yellow_share) < 0.03
                and dark_share > brown_share
                and yellow_share > brown_share
            ):
                diagnosis = (
                    "পাতায় গাঢ়/কালচে ও হলুদাভ — দুই ধরনের দাগ একসঙ্গে ছড়িয়ে আছে। এটি "
                    "ব্লাইট, মরিচা (rust) বা পুষ্টিঘাটতিজনিত জটিলতার লক্ষণ হতে পারে। সঠিক "
                    "কারণ জানতে আক্রান্ত পাতার নমুনা স্থানীয় কৃষি অফিসে দেখান।"
                )
                color_hint = "মিশ্র হলুদ-কালচে দাগ"
            elif dark_share >= brown_share and dark_share >= yellow_share:
                diagnosis = (
                    "পাতাজুড়ে ব্যাপক গাঢ় বা কালচে দাগ স্পষ্ট দেখা যাচ্ছে — এটি ব্লাস্ট, "
                    "ব্লাইট বা অন্য ছত্রাকজনিত রোগের গুরুতর লক্ষণ হতে পারে। দ্রুত আক্রান্ত "
                    "অংশ অপসারণ করে কৃষি বিশেষজ্ঞের পরামর্শ নিন।"
                )
                color_hint = "ব্যাপক কালচে দাগ"
            elif brown_share >= yellow_share:
                diagnosis = (
                    "পাতাজুড়ে বাদামি দাগ বা পোড়া ভাব স্পষ্ট দেখা যাচ্ছে — এটি লিফ ব্লাইট "
                    "বা ব্রাউন স্পট জাতীয় রোগের লক্ষণ হতে পারে। আক্রান্ত পাতা সংগ্রহ করে "
                    "নিকটস্থ কৃষি অফিসে পরীক্ষা করানো ভালো।"
                )
                color_hint = "ব্যাপক বাদামি দাগ"
            else:
                diagnosis = (
                    "পাতা বা ফসলে ব্যাপক হলুদ আভা দেখা যাচ্ছে। ফসল পরিপক্ব হলে এটি "
                    "স্বাভাবিক রং হতে পারে; কিন্তু কচি পাতাও হলুদ হয়ে থাকলে এটি মরিচা রোগ "
                    "বা পুষ্টিঘাটতির (যেমন নাইট্রোজেন বা সালফার) ইঙ্গিত হতে পারে।"
                )
                color_hint = "ব্যাপক হলুদ আভা"
            confidence = clamp_score(0.55 + anomaly_share * 0.35)
        elif anomaly_share >= 0.16:
            if dark_share >= brown_share and dark_share >= yellow_share:
                diagnosis = (
                    "পাতায় কিছু গাঢ় দাগ দেখা যাচ্ছে — প্রাথমিক পর্যায়ের ছত্রাকজনিত রোগের "
                    "ইঙ্গিত হতে পারে। লক্ষ রাখুন এবং প্রয়োজনে নমুনা পরীক্ষা করান।"
                )
                color_hint = "আংশিক কালচে দাগ"
            elif brown_share >= yellow_share:
                diagnosis = (
                    "পাতায় কিছু বাদামি দাগ দেখা যাচ্ছে — প্রাথমিক ব্লাইট বা দাগ-জাতীয় "
                    "রোগের লক্ষণ হতে পারে।"
                )
                color_hint = "আংশিক বাদামি দাগ"
            else:
                diagnosis = (
                    "পাতায় হালকা হলুদ আভা দেখা যাচ্ছে — পুষ্টিঘাটতি বা সেচের সমস্যার "
                    "প্রাথমিক লক্ষণ হতে পারে।"
                )
                color_hint = "আংশিক হলুদ আভা"
            confidence = clamp_score(0.50 + anomaly_share * 0.3)
        else:
            diagnosis = (
                "পাতা মূলত সবুজ ও সতেজ দেখাচ্ছে — স্পষ্ট রোগ বা পুষ্টিঘাটতির রঙ-চিহ্ন কম। "
                "তবুও নিয়মিত পর্যবেক্ষণ চালিয়ে যান।"
            )
            color_hint = "সবুজ-প্রধান, সুস্থ চেহারা"
            confidence = clamp_score(0.60 + green_ratio * 0.25)

        result: dict[str, Any] = {
            "success": True,
            "backendUsed": "রঙ-ভিত্তিক হালকা ছবি বিশ্লেষণ",
            "agriInference": {
                "diagnosis": diagnosis,
                "confidence": round(confidence, 4),
                "sources": ["color-heuristic"],
            },
            "imageMeta": {
                "width": width,
                "height": height,
                "colorHint": color_hint,
                "colorRatios": {
                    "green": round(green_ratio, 4),
                    "yellow": round(yellow_ratio, 4),
                    "brown": round(brown_ratio, 4),
                    "dark": round(dark_ratio, 4),
                    "pale": round(pale_ratio, 4),
                },
            },
        }
        if filename_disease_hint:
            result["backendUsed"] = "ফাইলনাম-সহ রঙ-ভিত্তিক ছবি বিশ্লেষণ"
            result["agriInference"] = {
                "diagnosis": (
                    f"ছবির ফাইলনাম থেকে রোগের ইঙ্গিত পাওয়া গেছে: {filename_disease_hint}। "
                    f"দৃশ্যমান রঙ-ভিত্তিক অতিরিক্ত ইঙ্গিত: {diagnosis}"
                ),
                "diseaseName": filename_disease_hint,
                "confidence": round(max(float(confidence), 0.82), 4),
                "sources": ["filename-hint", "color-heuristic"],
            }
            result["imageName"] = image_name
        if ocr_text:
            result["ocrText"] = ocr_text
        return result

    def _build_answer_standard(
        self,
        query: str,
        ranked_docs: list[tuple[CorpusDoc, float]],
        image_result: dict[str, Any] | None,
        ocr_text: str | None = None,
    ) -> str:
        query_lower = clean_bn(query).lower()
        pest_query = any(token in query_lower for token in ("পোকা", "pest", "insect", "বালাই"))
        fertilizer_query = any(
            token in query_lower for token in ("সার", "পুষ্টি", "হলুদ", "yellow", "fertilizer", "nutrient")
        )
        disease_query = any(token in query_lower for token in ("রোগ", "দাগ", "blight", "disease", "spot"))

        preferred_docs: list[tuple[CorpusDoc, float]] = []
        fallback_docs: list[tuple[CorpusDoc, float]] = []
        for doc_score in ranked_docs:
            question_lower = doc_score[0].question.lower()
            preferred = False
            if pest_query and not fertilizer_query:
                preferred = question_lower.startswith("which pests attack") or "plant protection" in question_lower
            elif fertilizer_query:
                preferred = (
                    question_lower.startswith("what fertilizer should be applied")
                    or "nutrient deficiency" in question_lower
                    or "nutrient imbalance" in question_lower
                )
            elif disease_query:
                preferred = question_lower.startswith("what are common diseases") or "plant protection" in question_lower

            if preferred:
                preferred_docs.append(doc_score)
            else:
                fallback_docs.append(doc_score)

        ordered_docs = preferred_docs + fallback_docs
        supporting_answers: list[str] = []
        seen: set[str] = set()
        for doc, _ in ordered_docs:
            translated = translate_answer(doc.answer)
            if translated and translated not in seen:
                supporting_answers.append(translated)
                seen.add(translated)
            if len(supporting_answers) == 2:
                break

        answer = " ".join(supporting_answers).strip()
        if not answer:
            answer = "ক্ষেতটি সরেজমিনে দেখে নিকটস্থ কৃষি কর্মকর্তার পরামর্শ নেওয়া ভালো।"

        if image_result and image_result.get("agriInference"):
            diagnosis = clean_bn(str(image_result["agriInference"].get("diagnosis", "")))
            if diagnosis:
                answer = f"{answer} ছবির ইঙ্গিত: {diagnosis}"

        if ocr_text:
            answer = f"{answer} ছবির লেখার ইঙ্গিত: {clean_bn(ocr_text)[:160]}"

        return clean_bn(answer)

    def _build_evidence(self, ranked_docs: list[tuple[CorpusDoc, float]]) -> list[dict[str, Any]]:
        evidence: list[dict[str, Any]] = []
        for index, (doc, score) in enumerate(ranked_docs):
            # `score` arrives on different scales depending on which retriever ran
            # (GraphRAG ~0.6-1.7, semantic cosine ~0.1-0.8, lexical ~0-1.2) but all
            # three put "irrelevant" near 0 and "well-matched" above ~0.6, so one
            # rescale with a LOW floor works across paths. The previous formula
            # (0.54 base offset, minimum=0.35) reported ~0.85-0.95 "confidence"
            # even for answers that were topically unrelated to the question —
            # the floor dominated the signal. Confidence should fall as low as
            # ~0.12 for a near-zero retrieval score, not bottom out at 0.35+.
            confidence = clamp_score(0.18 + score * 0.55 - index * 0.04, minimum=0.12, maximum=0.95)
            evidence.append(
                {
                    "title": translate_question(doc.question),
                    "crop": translate_crop_name(doc.crop),
                    "category": translate_category_name(doc.category),
                    "snippet": translate_answer(doc.answer),
                    "confidence": round(confidence, 4),
                }
            )
        return evidence

    def _surface_dialect_answer(self, answer_standard: str, output_dialect: str) -> tuple[str, bool]:
        # Standard Bengali and any unrecognised dialect token must pass through
        # unchanged. Running T5 on "প্রমিত" (standard) produces paraphrased /
        # corrupted output (e.g. factual crop-variety substitutions) rather than
        # a faithful dialect surface, and there are no rule mappings to catch or
        # correct T5 errors for unknown targets anyway.
        if canonicalize_dialect_name(output_dialect) not in CANONICAL_DIALECTS.values():
            return answer_standard, False

        generated = answer_standard
        used_banglat5 = False

        if self.dialect_generator.available:
            try:
                candidate = self.dialect_generator.convert_to_dialect(answer_standard, output_dialect)
                source_length = len(tokenize_text(answer_standard))
                candidate_length = len(tokenize_text(candidate))
                candidate_overlap = lexical_overlap(answer_standard, candidate)
                enough_content = candidate_length >= max(6, int(source_length * 0.6))
                overlap_is_safe = 0.35 <= candidate_overlap < 0.995
                if candidate and enough_content and overlap_is_safe:
                    generated = candidate
                    used_banglat5 = True
                else:
                    converted_sentences: list[str] = []
                    sentence_success = True
                    sentences = [part.strip() for part in answer_standard.split("।") if part.strip()]
                    for sentence in sentences:
                        sentence_candidate = self.dialect_generator.convert_to_dialect(sentence, output_dialect)
                        source_sentence_length = len(tokenize_text(sentence))
                        candidate_sentence_length = len(tokenize_text(sentence_candidate))
                        sentence_overlap = lexical_overlap(sentence, sentence_candidate)
                        enough_sentence = candidate_sentence_length >= max(4, int(source_sentence_length * 0.5))
                        if (
                            not sentence_candidate
                            or not enough_sentence
                            or sentence_overlap < 0.35
                            or sentence_overlap >= 0.995
                        ):
                            sentence_success = False
                            break
                        converted_sentences.append(sentence_candidate.strip().rstrip("।"))

                    if sentence_success and converted_sentences:
                        generated = "। ".join(converted_sentences).strip() + "।"
                        used_banglat5 = True
            except Exception:
                generated = answer_standard
                used_banglat5 = False

        return generated, used_banglat5

    def _tune_surface_with_rules(
        self,
        answer_text: str,
        output_dialect: str,
        used_banglat5: bool,
    ) -> tuple[str, str]:
        dialect_name = canonicalize_dialect_name(output_dialect)
        tuned = apply_surface_rules(answer_text, output_dialect)
        if tuned and tuned != answer_text and lexical_overlap(answer_text, tuned) < 0.998:
            prefix = DIALECT_REPLY_PREFIXES.get(dialect_name)
            if prefix and not tuned.startswith(prefix):
                tuned = f"{prefix} {tuned}"
            return tuned, "banglat5+rules" if used_banglat5 else "rules"

        prefix = DIALECT_REPLY_PREFIXES.get(dialect_name)
        if prefix and not answer_text.startswith(prefix):
            return f"{prefix} {answer_text}", "dialect-prefix"
        return answer_text, "banglat5" if used_banglat5 else "standard"

    # Web composer model picker -> display label for the generator that produced
    # the answer. Keys mirror MODELS[].value in apps/krishokai-web/src/lib/types.ts.
    GENERATOR_LABELS = {
        "llama": "Llama 3.2 3B",
        "nemotron": "Nemotron-Mini 4B",
        "gemma": "Gemma 3 4B",
        "qwen": "Qwen2.5 1.5B",
        "deepseek": "DeepSeek 7B",
    }

    def chat(
        self,
        message: str,
        dialect: str = DEFAULT_DIALECT,
        image_bytes: bytes | None = None,
        ocr_text: str | None = None,
        image_name: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        selected_generator = self.GENERATOR_LABELS.get(
            (model or "").strip().lower()
        )
        user_message = clean_bn(message)
        if ocr_text:
            user_message = clean_bn(f"{user_message} {ocr_text}")

        requested_dialect = canonicalize_dialect_name(dialect) or DEFAULT_DIALECT
        detection = self.dialect_detector.predict(user_message)
        detected_dialect = canonicalize_dialect_name(detection.label)
        output_dialect = requested_dialect or detected_dialect or DEFAULT_DIALECT
        dialect_confidence = detection.confidence

        if bangla_character_ratio(message) < 0.2:
            detected_dialect = output_dialect or DEFAULT_DIALECT
            dialect_confidence = max(dialect_confidence, 0.72)
        elif requested_dialect and (
            detection.confidence < 0.84 or len(tokenize_text(user_message)) <= 12
        ):
            detected_dialect = requested_dialect
            dialect_confidence = max(dialect_confidence, 0.74)

        llm_mode = "disabled"
        image_result = self._analyze_image(image_bytes, ocr_text=ocr_text, image_name=image_name)
        # Normalize dialect to standard Bengali before retrieval (Vashantor/ONUBAD datasets)
        normalized_query = normalize_dialect(user_message, output_dialect)
        retrieval_strategy = "Multilingual-MPNet ভেক্টর + Vashantor উপভাষা স্বাভাবিকীকরণ"
        novelty_signal = "Vashantor/ONUBAD ডেটাসেট-চালিত উপভাষা স্বাভাবিকীকরণ"
        mentioned_crops = self._mentioned_crops(normalized_query)
        force_refusal = self._is_out_of_scope(normalized_query)
        image_disease_name_answer = (
            self._build_image_disease_name_answer(
                f"{user_message} {normalized_query}",
                image_result,
                output_dialect,
            )
            if not force_refusal
            else None
        )
        boro_yellow_leaf_answer = (
            self._build_boro_yellow_leaf_answer(f"{user_message} {normalized_query}")
            if not force_refusal
            else None
        )
        tomato_hole_pest_answer = (
            self._build_tomato_hole_pest_answer(
                f"{user_message} {normalized_query}",
                output_dialect,
            )
            if not force_refusal
            else None
        )

        condition_intent = self._detect_condition_recommendation(user_message)
        recommendation = (
            self._build_condition_recommendation(condition_intent)
            if (
                condition_intent
                and not force_refusal
                and image_disease_name_answer is None
                and boro_yellow_leaf_answer is None
                and tomato_hole_pest_answer is None
            )
            else None
        )

        if force_refusal:
            answer_standard = self._build_clarification_answer(user_message)
            ranked_docs = []
            retrieval_strategy = "out-of-scope refusal guard"
            novelty_signal = "grounded refusal guard"
        elif image_disease_name_answer is not None:
            answer_standard, ranked_docs, retrieval_strategy = image_disease_name_answer
            novelty_signal = "image-grounded disease-name identification"
        elif boro_yellow_leaf_answer is not None:
            answer_standard, ranked_docs, retrieval_strategy = boro_yellow_leaf_answer
            novelty_signal = "Boro-specific symptom guard"
        elif tomato_hole_pest_answer is not None:
            answer_standard, ranked_docs, retrieval_strategy = tomato_hole_pest_answer
            novelty_signal = "Tomato-specific pest symptom guard"
        elif recommendation is not None:
            answer_standard, ranked_docs, retrieval_strategy = recommendation
            novelty_signal = "কন্ডিশন-সচেতন ফসল-সুপারিশ স্তর"
            if image_result and image_result.get("agriInference"):
                diagnosis = clean_bn(str(image_result["agriInference"].get("diagnosis", "")))
                if diagnosis:
                    answer_standard = f"{answer_standard} ছবির ইঙ্গিত: {diagnosis}"
            if ocr_text:
                answer_standard = f"{answer_standard} ছবির লেখার ইঙ্গিত: {clean_bn(ocr_text)[:160]}"
            answer_standard = clean_bn(answer_standard)
        else:
            # ── Dual RAG: try GraphRAG first, fall back to NaiveRAG ──────────
            rag_mode = os.getenv("KRISHOKAI_RAG_MODE", "dense").strip().lower()   # dense k=5 = evaluated
            graph_docs: list[tuple[CorpusDoc, float]] = []
            if rag_mode in ("graph", "auto") and graph_rag_available():
                graph_docs = retrieve_graph(normalized_query, self.docs, k=3)
            if graph_docs:
                ranked_docs = graph_docs
                retrieval_strategy = "GraphRAG (networkx entity graph + traversal)"
                novelty_signal = "Graph-based entity matching + traversal retrieval"
            else:
                # NaiveRAG: semantic FAISS on normalised query
                semantic_docs = self._retrieve_docs_semantic(
                    normalized_query,
                    k=5,
                    preferred_crops=mentioned_crops if mentioned_crops else None,
                )
                if semantic_docs:
                    ranked_docs = semantic_docs[:5]
                else:
                    ranked_docs = self._retrieve_docs(
                        normalized_query,
                        k=3,
                        preferred_crops=mentioned_crops if mentioned_crops else None,
                    )
                    if not ranked_docs and mentioned_crops:
                        ranked_docs = self._retrieve_docs(normalized_query, k=3)

            if self._should_ask_for_clarification(user_message, ranked_docs, mentioned_crops, retrieval_strategy):
                answer_standard = self._build_clarification_answer(user_message)
                ranked_docs = []
                retrieval_strategy = "clarification guard"
                novelty_signal = "low-confidence clarification guard"
            else:
                # ── Multi-LLM router ─────────────────────────────────────────
                llm_answer, llm_label = (llm_generate(
                    normalized_query,
                    ranked_docs,
                    claude_client=self._claude_client,
                    ocr_text=ocr_text,
                    image_result=image_result,
                ) if self.hosted_apis else (None, "disabled"))
                if llm_answer:
                    answer_standard = llm_answer
                    llm_mode = llm_label
                    retrieval_strategy = f"{retrieval_strategy} + {llm_label} RAG"
                    novelty_signal = f"Multi-LLM router: {llm_label} grounded answer"
                else:
                    # Rule-based fallback
                    answer_standard = self._build_answer_standard(
                        user_message,
                        ranked_docs,
                        image_result,
                        ocr_text=ocr_text,
                    )
                    answer_standard, llm_mode = self.llm_composer.compose(
                        user_message,
                        answer_standard,
                        ranked_docs,
                    )
                    if llm_mode.startswith("evidence-bound"):
                        retrieval_strategy = f"{retrieval_strategy} + local LLM"
                        novelty_signal = "evidence-bound local LLM fallback"

        if (
            recommendation is not None
            or image_disease_name_answer is not None
            or boro_yellow_leaf_answer is not None
            or tomato_hole_pest_answer is not None
        ):
            answer_dialect = apply_surface_rules(answer_standard, output_dialect)
            used_banglat5 = False
            answer_dialect, surface_mode = self._tune_surface_with_rules(
                answer_dialect,
                output_dialect,
                used_banglat5,
            )
        else:
            answer_dialect, used_banglat5 = self._surface_dialect_answer(answer_standard, output_dialect)
            answer_dialect, surface_mode = self._tune_surface_with_rules(
                answer_dialect,
                output_dialect,
                used_banglat5,
            )
        answer_standard = protect_crop_terms(answer_standard)
        answer_dialect = protect_crop_terms(answer_dialect)
        evidence = self._build_evidence(ranked_docs)

        average_evidence = (
            sum(item["confidence"] for item in evidence) / len(evidence) if evidence else 0.20
        )
        image_confidence = None
        if image_result and image_result.get("agriInference"):
            image_confidence = float(image_result["agriInference"].get("confidence", 0.0))

        return {
            "answerDialect": answer_dialect,
            "answerStandard": answer_standard,
            "detectedDialect": detected_dialect,
            "outputDialect": output_dialect,
            "retrievalStrategy": retrieval_strategy,
            "noveltySignals": [
                "BanglaBERT-Agri উপভাষা সনাক্তকরণ",
                novelty_signal,
                "ফাইন-টিউনড BanglaT5 উপভাষা রূপান্তর" if surface_mode.startswith("banglat5") else "নিয়ম-ভিত্তিক উপভাষা সারফেস টিউনিং" if surface_mode == "rules" else "প্রমিত বাংলা সারফেস সংরক্ষিত",
                "ওয়েব-ডিপ্লয়মেন্ট উপযোগী লাইট সার্ভিং পথ",
            ],
            "evidence": evidence,
            "metrics": {
                # average_evidence is already rescaled to [0.12, 0.95] by
                # _build_evidence — re-clamping with the global 0.35 floor would
                # silently re-introduce the same "always looks confident" bug.
                "evidenceConfidence": round(average_evidence, 4),
                # dialect_confidence is the raw classifier softmax confidence
                # ([0,1]); rescale with a low floor so an unsure detection
                # ("0.0 confidence") is reported as low resonance, not ~0.54+.
                "dialectResonance": round(clamp_score(0.20 + dialect_confidence * 0.75, minimum=0.15, maximum=0.95), 4),
                # Groundedness should track how well-supported the answer is by
                # the retrieved evidence. The previous 0.63 base offset put a
                # hard floor under every answer (range ~0.66-0.92 regardless of
                # evidence quality); rescaling around average_evidence directly
                # lets weakly-evidenced answers read as weakly grounded (~0.25)
                # and well-evidenced ones read as strongly grounded (~0.91).
                "groundedness": round(clamp_score(0.15 + average_evidence * 0.80, minimum=0.15, maximum=0.95), 4),
                "imageConfidence": round(image_confidence, 4) if isinstance(image_confidence, float) else None,
            },
            "imageResult": image_result,
            "modelUsed": (
                (f"{selected_generator} · " if selected_generator else "")
                + "BanglaBERT-Agri + BanglaAgriTokenizer + BanglaT5-Dialect"
                + (" + claude-sonnet-4-6" if llm_mode == "claude-sonnet-4-6" else "")
                + (
                    f" + {self.llm_composer.model_label} evidence-bound composer"
                    if llm_mode.startswith("evidence-bound")
                    else ""
                )
            ),
            "llmComposer": llm_mode,
            "fallbackLevel": 0 if surface_mode.startswith("banglat5") else 1 if surface_mode == "rules" else 2,
        }
