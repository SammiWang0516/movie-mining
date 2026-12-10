"""Automatic Chinese known-item queries and full-collection retrieval runs.

For every movie, a short Chinese query is built from its stored Chinese
overview, machine-translated to English, and run through the retrieval
project's methods. Only the rank of the correct movie is kept, which gives a
large, label-free evaluation set for the failure analysis.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from movie_data import MINING_DIR, REPO_ROOT

QUERIES_PATH = MINING_DIR / "data" / "auto_queries.csv"
CACHE_DIR = MINING_DIR / "data" / "cache"
E5_MODEL = "intfloat/multilingual-e5-base"
MT_MODEL = "Helsinki-NLP/opus-mt-zh-en"

# Sentences about the film rather than its plot: adaptation, cast, release, praise.
META_PATTERN = re.compile(
    r"改编|改編|原著|导演|導演|主演|执导|執導|上映|票房|获奖|獲獎|奖项|獎項|提名|"
    r"杰作|傑作|续集|續集|前传|前傳|轰动|轟動|定义|定義|影评|影評|口碑|全球|首部|系列第"
)
SENTENCE_END = re.compile(r"(?<=[。！？!?；;])")
PARENTHESES = re.compile(r"（[^）]*）|\([^)]*\)")          # e.g. "（Lloyd Bridges 饰）"
BOOK_TITLES = re.compile(r"《[^》]*》")                    # titles of films or source works
EMPTY_QUOTES = re.compile(r"“\s*”|「\s*」|『\s*』|\"\s*\"")
MIN_QUERY_CHARS = 15
MAX_QUERY_CHARS = 80


def _chinese_title(translations: dict) -> str:
    """Return the Chinese title belonging to the overview used for the query."""
    for key in ("zh-CN", "zh-TW"):
        entry = translations.get(key, {})
        if (entry.get("overview") or "").strip():
            return (entry.get("title") or "").strip()
    return ""


def build_query(overview_zh: str, translations: dict, title_en: str,
                min_chars: int = MIN_QUERY_CHARS, max_chars: int = MAX_QUERY_CHARS) -> dict:
    """Build one short Chinese plot query from a Chinese overview.

    1. Split into sentences and skip leading sentences about the film itself
       (adaptation, cast, release, praise). If every sentence is like that,
       fall back to the first sentence and flag it.
    2. Join sentences until the query has at least min_chars characters.
    3. Remove parenthetical notes (actor names), titles in 《》, and the movie's
       own Chinese and English titles, so the query describes the plot only.
    4. Shorten to at most max_chars characters at a comma.

    The defaults give one short plot sentence; larger values simulate a user
    who gives more detail.
    """
    sentences = [s.strip() for s in SENTENCE_END.split(overview_zh) if s.strip()]
    plot = [s for s in sentences if not META_PATTERN.search(s)]
    fallback = not plot
    candidates = sentences if fallback else sentences[sentences.index(plot[0]):]

    query = ""
    for sentence in candidates:
        query += sentence
        if len(PARENTHESES.sub("", query)) >= min_chars:
            break

    query = PARENTHESES.sub("", query)
    query = BOOK_TITLES.sub("", query)
    title_removed = False
    for title in {_chinese_title(translations), title_en}:
        if title and len(title) >= 2 and title.lower() in query.lower():
            query = re.sub(re.escape(title), "", query, flags=re.IGNORECASE)
            title_removed = True
    query = EMPTY_QUOTES.sub("", query)

    if len(query) > max_chars:
        cut = max(query.rfind(mark, 0, max_chars) for mark in "，、,；")
        query = query[:cut] if cut >= 20 else query[:max_chars]
    query = query.strip(" ，、,。.；;：:")

    return {
        "query_zh": query,
        "query_chars": len(query),
        "skipped_meta_sentences": len(sentences) - len(candidates) if not fallback else 0,
        "meta_fallback": fallback,
        "title_removed": title_removed,
    }


def translate(texts: list[str], batch_size: int = 32) -> list[str]:
    """Translate Chinese texts to English with the retrieval pipeline's MarianMT model."""
    import torch
    from transformers import MarianMTModel, MarianTokenizer
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()   # silence a per-batch generation-length notice

    tokenizer = MarianTokenizer.from_pretrained(MT_MODEL)
    model = MarianMTModel.from_pretrained(MT_MODEL).eval()
    order = np.argsort([len(t) for t in texts])          # similar lengths batch faster
    output = [""] * len(texts)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            index = order[start:start + batch_size]
            batch = tokenizer([texts[i] for i in index], return_tensors="pt",
                              padding=True, truncation=True, max_length=256)
            generated = model.generate(**batch, num_beams=4, max_new_tokens=128)
            for i, english in zip(index, tokenizer.batch_decode(generated, skip_special_tokens=True)):
                output[i] = english.strip()
            if (start // batch_size) % 25 == 0:
                print(f"  translated {min(start + batch_size, len(texts)):,}/{len(texts):,}", flush=True)
    return output


def load_or_build_queries(movies: pd.DataFrame) -> pd.DataFrame:
    """Build the Chinese queries and their English translations, cached as CSV."""
    if QUERIES_PATH.is_file():
        cached = pd.read_csv(QUERIES_PATH, keep_default_na=False)
        if cached["doc_id"].tolist() == movies["doc_id"].tolist():
            return cached

    built = pd.DataFrame([
        build_query(o, t, title)
        for o, t, title in zip(movies["overview_zh"], movies["translations_zh"], movies["title_en"])
    ])
    queries = pd.concat([movies[["doc_id"]].reset_index(drop=True), built], axis=1)
    queries["zh_script"] = movies["translations_zh"].map(
        lambda t: "zh-CN" if (t.get("zh-CN", {}).get("overview") or "").strip() else "zh-TW"
    ).to_numpy()
    print(f"Translating {len(queries):,} queries with {MT_MODEL} (one-time, cached) ...")
    queries["query_en_mt"] = translate(queries["query_zh"].tolist())
    QUERIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    queries.to_csv(QUERIES_PATH, index=False)
    return queries


def encode_queries(texts: list[str], name: str, batch_size: int = 64) -> np.ndarray:
    """Encode queries with e5 ('query: ' prefix), cached under mining/data/cache/."""
    path = CACHE_DIR / f"e5_query_{name}.npy"
    if path.is_file():
        vectors = np.load(path)
        if len(vectors) == len(texts):
            return vectors
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(E5_MODEL)
    vectors = model.encode(["query: " + t for t in texts], batch_size=batch_size,
                           normalize_embeddings=True, show_progress_bar=False,
                           convert_to_numpy=True).astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def load_plot_index(doc_ids: list[str]) -> np.ndarray:
    """Load the retrieval pipeline's cached e5 'plot' document vectors in doc_ids order."""
    folder = REPO_ROOT / "data" / "indexes"
    name = f"dense_{E5_MODEL.replace('/', '__')}_plot"
    cached_ids = json.loads((folder / f"{name}_ids.json").read_text(encoding="utf-8"))
    vectors = np.load(folder / f"{name}.npy")
    position = {doc_id: i for i, doc_id in enumerate(cached_ids)}
    return vectors[[position[d] for d in doc_ids]]


def tokenize(text: str) -> list[str]:
    """Same tokenizer as baseline_retrieval.py."""
    return re.findall(r"\b\w+\b", text.lower())


class BM25Matrix:
    """BM25 with the retrieval pipeline's settings, as one sparse matrix.

    baseline_retrieval.BM25 scores a document as the sum, over the query's
    distinct terms, of idf * saturated tf. Precomputing that weight for every
    (document, term) pair turns scoring into a sparse matrix product, which
    ranks the whole collection for thousands of queries quickly.
    """

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.vocabulary: dict[str, int] = {}
        rows, cols, counts = [], [], []
        lengths = np.zeros(len(texts))
        for d, text in enumerate(texts):
            tokens = tokenize(text)
            lengths[d] = len(tokens)
            for term, tf in pd.Series(tokens, dtype=object).value_counts().items():
                rows.append(d)
                cols.append(self.vocabulary.setdefault(term, len(self.vocabulary)))
                counts.append(tf)
        tf = sparse.csr_matrix((counts, (rows, cols)), shape=(len(texts), len(self.vocabulary)), dtype=np.float64)
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (len(texts) - df + 0.5) / (df + 0.5))
        norm = 1 - b + b * lengths / lengths.mean()
        tf = tf.tocoo()
        weight = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + k1 * norm[tf.row])
        self.weights = sparse.csr_matrix((weight, (tf.row, tf.col)), shape=tf.shape)

    def query_matrix(self, queries: list[str]) -> sparse.csr_matrix:
        """Binary term-presence matrix (terms x queries) for a batch of queries."""
        rows, cols = [], []
        for q, text in enumerate(queries):
            for term in set(tokenize(text)):
                if term in self.vocabulary:
                    rows.append(self.vocabulary[term])
                    cols.append(q)
        return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                 shape=(len(self.vocabulary), len(queries)))

    def scores(self, queries: list[str]) -> np.ndarray:
        """Score matrix (queries x documents)."""
        return (self.weights @ self.query_matrix(queries)).T.toarray()


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Rank of every document per query (1 = best); ties broken by document order, as in the project."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)
    return ranks
