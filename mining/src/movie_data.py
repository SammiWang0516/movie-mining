"""Shared loading code for the mining notebooks.

Every notebook loads movies through load_movies(), so derived columns such as
period, overview length, and the outlier flags are defined in one place.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
MINING_DIR = REPO_ROOT / "mining"
DOCUMENTS_PATH = REPO_ROOT / "data" / "processed" / "documents.jsonl"
FLAGS_PATH = MINING_DIR / "data" / "movie_flags.csv"
FIGURES_DIR = MINING_DIR / "outputs" / "figures"
TABLES_DIR = MINING_DIR / "outputs" / "tables"

# Overviews shorter than this are treated as outliers: too little text to
# place a movie in a theme. See notebook 01 for the justification.
SHORT_OVERVIEW_WORDS = 15

# Release periods: one per decade, plus the collection's two recent blocks.
PERIOD_ORDER = ["1970s", "1980s", "1990s", "2000s", "2010s", "2020-2023", "2024-2026"]

# TMDB uses "cn" for Cantonese and "zh" for Mandarin.
LANGUAGE_NAMES = {
    "en": "English",
    "ja": "Japanese",
    "fr": "French",
    "zh": "Mandarin",
    "cn": "Cantonese",
    "ko": "Korean",
    "es": "Spanish",
    "it": "Italian",
    "hi": "Hindi",
    "de": "German",
    "tl": "Tagalog",
}


def period_of(year: int) -> str:
    """Map a release year to its analysis period."""
    if year < 2020:
        return f"{year // 10 * 10}s"
    if year <= 2023:
        return "2020-2023"
    return "2024-2026"


def zh_variant(translations: dict) -> str:
    """Describe which Chinese translations a movie has."""
    has_cn = "zh-CN" in translations
    has_tw = "zh-TW" in translations
    if has_cn and has_tw:
        return "Both"
    return "zh-CN only" if has_cn else "zh-TW only"


def chinese_overview(translations: dict) -> str:
    """Return the Chinese overview, preferring Simplified (zh-CN)."""
    for key in ("zh-CN", "zh-TW"):
        overview = translations.get(key, {}).get("overview") or ""
        if overview.strip():
            return overview.strip()
    return ""


def load_documents(path: Path = DOCUMENTS_PATH) -> pd.DataFrame:
    """Load processed documents and add the derived analysis columns."""
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    df = pd.DataFrame.from_records(records)

    df["period"] = pd.Categorical(
        df["release_year"].map(period_of), categories=PERIOD_ORDER, ordered=True
    )
    df["language_name"] = df["original_language"].map(LANGUAGE_NAMES).fillna("Other")
    df["overview_words"] = df["overview_en"].str.split().str.len()
    df["is_short_overview"] = df["overview_words"] < SHORT_OVERVIEW_WORDS
    df["zh_variant"] = df["translations_zh"].map(zh_variant)
    df["overview_zh"] = df["translations_zh"].map(chinese_overview)
    df["overview_zh_chars"] = df["overview_zh"].str.len()
    df["n_genres"] = df["genres"].str.len()
    df["n_keywords"] = df["keywords"].str.len()
    df["n_cast"] = df["cast"].str.len()
    return df


def load_movies() -> pd.DataFrame:
    """Load documents plus the flags saved by notebook 01, if present."""
    df = load_documents()
    if FLAGS_PATH.exists():
        flags = pd.read_csv(FLAGS_PATH)
        flag_columns = [c for c in flags.columns if c != "doc_id" and c not in df.columns]
        df = df.merge(flags[["doc_id", *flag_columns]], on="doc_id", how="left")
    return df
