# Mining Multilingual Movie Data

This folder holds the data-mining analysis built on top of the multilingual movie retrieval project in the repository root. The retrieval project asks *how well* each method ranks movies for English and Chinese queries. This analysis asks *why*: what structure exists in the collection, and which movie and query characteristics explain when retrieval succeeds or fails.

## Relationship to the Retrieval Project

The root of this repository started as a snapshot of the retrieval project. The analysis here treats its outputs as inputs and does not modify them.

| Input (from the root) | Used for |
|---|---|
| `data/processed/documents.jsonl` | 5,000 English movie documents with genres, keywords, cast, languages, and Chinese translations |
| `data/evaluation/checkpoint/` | 40 hand-written bilingual queries and their graded relevance labels |
| `data/evaluation/results/method_comparison.csv` | Per-query scores for BM25, translated BM25, dense retrieval, and Random |
| `baseline_retrieval.py`, `dense_retrieval.py` | Called to produce new rankings, not copied |
| `data/indexes/` | Cached e5 document embeddings, reused for clustering |

All new code and outputs live in `mining/`.

## Objectives

1. Document the collection, filtering, deduplication, and text-cleaning process.
2. Compare lexical and multilingual semantic retrieval on English and Chinese queries.
3. Discover thematic groups of movies from plot descriptions and compare them with official genres.
4. Identify movie and query characteristics associated with successful or failed retrieval.
5. Turn the findings into recommendations for multilingual movie search.

Objective 2 is largely covered by the retrieval project. The work below focuses on objectives 1, 3, 4, and 5.

## Plan

| Step | Notebook | Methods | Objective | Status |
|---|---|---|---|---|
| 0 | — | Environment, folder layout, embedding cache | — | In progress |
| 1 | — | Decide whether to add pre-2024 movies | 4 | Open |
| 2 | `01_eda_dedup.ipynb` | Collection profile, genre co-occurrence, MinHash + LSH near-duplicates | 1 | Planned |
| 3 | `02_clustering_topics.ipynb` | k-means on embeddings and TF-IDF, NMF/LDA topics, silhouette, NMI/ARI vs. genres, UMAP map | 3 | Planned |
| 4 | `03_pseudo_queries.ipynb` | About 5,000 automatic Chinese known-item queries from stored translations; rank of the target per method | 4 | Planned |
| 5 | `04_failure_analysis.ipynb` | Logistic regression, random forest, chi-square test of language bias | 4 | Planned |
| 6 | `05_findings.ipynb` | Summary tables, figures, recommendations | 5 | Planned |

### Known data limitation

All 5,000 movies were released between 2024 and 2026. The collector searches newest years first and reached its target before older years. Performance by release period therefore cannot be analyzed with the current collection. Step 1 decides whether to collect older films with a per-year cap or to drop release period from the analysis.

### Note on automatic queries

Step 4 uses each movie's stored Chinese tagline or first overview sentence as a query. These are translations of the English text, so they are easier than real vague descriptions. They provide enough data points to model failure; the 40 hand-written queries remain the realistic test.

## Folder Layout

```text
mining/
├── README.md
├── requirements.txt        # mining libraries + the root requirements
├── notebooks/              # numbered analysis notebooks, run in order
├── src/                    # shared helpers (loading documents, embeddings, results)
├── data/                   # derived data (features, cluster labels, rankings)
│   └── cache/              # large regenerable files, gitignored
└── outputs/
    ├── figures/            # PNG figures for the report
    └── tables/             # CSV summary tables
```

## Setup

Run these commands from the repository root (`movie-mining/`), not from `mining/`.

1. Create and activate the virtual environment. The `.venv` folder is already gitignored.

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. On a machine without a GPU, install the CPU build of PyTorch first:

   ```powershell
   python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

3. Install the retrieval and mining dependencies with one command:

   ```powershell
   python -m pip install -r mining\requirements.txt
   ```

4. Rebuild the cached document embeddings. They are gitignored, so a fresh clone does not include them. The model downloads from Hugging Face on first use and needs several GB of memory.

   ```powershell
   python dense_retrieval.py --query "a robot stranded on an island" --text_mode plot
   ```

5. Register the environment as a notebook kernel, then choose **movie-mining** as the kernel in VS Code or JupyterLab:

   ```powershell
   python -m ipykernel install --user --name movie-mining --display-name "movie-mining"
   ```

A TMDB token in `.env` is needed only if movies are re-collected.

## Libraries

| Library | Used for |
|---|---|
| pandas, NumPy | Loading documents and building feature tables |
| scikit-learn | TF-IDF, k-means, NMF/LDA, silhouette, NMI/ARI, logistic regression, random forest |
| statsmodels | Logistic regression with coefficients and p-values |
| SciPy | Chi-square tests |
| datasketch | MinHash signatures and LSH for near-duplicate detection |
| umap-learn | 2-D maps of document embeddings |
| matplotlib | Figures |
| sentence-transformers, torch | Multilingual e5 embeddings (from the retrieval project) |
