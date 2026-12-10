# Mining Multilingual Movie Data

This folder holds the data-mining analysis built on top of the multilingual movie retrieval code in the repository root. The retrieval code measures *how well* each method ranks movies for English and Chinese queries. This analysis asks *why*: what structure exists in the collection, and which movie and query characteristics explain when retrieval succeeds or fails.

## Relationship to the Retrieval Code

The root of this repository holds the data collection and retrieval scripts. The analysis here treats their outputs as inputs and does not modify them.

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

Objective 2 is largely covered by the retrieval scripts in the repository root. The work below focuses on objectives 1, 3, 4, and 5.

## Plan

| Step | Notebook | Methods | Objective | Status |
|---|---|---|---|---|
| 0 | — | Environment, folder layout, embedding cache | — | Done |
| 1 | — | Add 100 movies per year for 1970-2023 | 4 | Done |
| 2 | `01_eda_dedup.ipynb` | Collection profile, genre co-occurrence lift, outliers, MinHash + LSH near-duplicates | 1 | Done |
| 3 | `02_clustering_topics.ipynb` | k-means on overview embeddings and TF-IDF, silhouette + stability to choose k, NMI/ARI and lift vs. genres, UMAP map, NMF topic trends by period | 3 | Done |
| 4 | `03_auto_queries.ipynb` | 10,374 automatic Chinese known-item queries; 5 methods rank the full collection; Recall@10, MRR@10, overlap and confounding checks, language bias | 2, 4 | Done |
| 5 | `04_failure_analysis.ipynb` | Step A (what makes descriptions diverge, OLS), Step B (what predicts a miss, logistic regression with adjusted recall), cross-validated AUC and random-forest importance, crowding and same-cluster confusion, name and per-method language tests, chi-square test of language bias | 4 | Done |
| 6 | `05_recommendations.ipynb` | Six recommendations, four tested on the data: fusion variants, search-time confidence signals, a simulation of longer queries, help for East Asian films; plus limitations | 5 | Done |

### Recommendations from notebook 05

| # | Recommendation | Measured effect |
|---|---|---|
| R1 | Translate the query, then fuse word and meaning matching | Recall@10 0.709 vs. 0.378 untranslated |
| R2 | Detect low-confidence searches and ask a follow-up question | When BM25 and dense agree on the top result (39% of searches), 97% are correct |
| R3 | Ask users for more detail | +12 points on the same movies (69% to 81%), an upper bound |
| R4 | Give East Asian films extra help | A low-weight untranslated vote adds about 2 points; name and term matching is the next step |
| R5 | Do not rely on an untranslated multilingual model alone | 7x over-representation of Chinese-language films |
| R6 | Use plot clusters for filters and grouping | Design proposal |

The longer queries for R3 are saved in `mining/data/detail_simulation.csv`.

### Collection

The original collection held 5,000 movies released 2024-2026, because the collector searched newest years first and reached its target before older years. To make release period analyzable, it was extended with the 100 most popular qualifying movies per year for 1970-2023:

```powershell
python collect_tmdb_movies.py --append --per-year-cap 100 --start-year 2023 --end-year 1970 --target 10400
```

The collection now holds 10,400 movies: 1,000 per decade from the 1970s to the 2010s, 400 for 2020-2023, and 5,000 for 2024-2026. Period sizes are set by the sampling, so periods are compared with rates rather than counts. Period, original language, and popularity are confounded (see notebook 01), so models include all three.

### Automatic queries from notebook 03

`src/auto_queries.py` cuts a short Chinese plot query from each movie's Chinese overview, which is not indexed. It skips sentences about the film rather than its plot, removes the movie's title and parenthetical actor names, and caps the query at 80 characters. Queries are machine-translated once with `opus-mt-zh-en` (about 35 minutes on CPU) and saved in `mining/data/auto_queries.csv`.

English automatic queries are not built, because every English TMDB field, the tagline included, is part of the indexed document.

Each query ranks all 10,400 movies under five methods: BM25 + MT, Dense (Chinese), Dense (MT English), and two reciprocal-rank-fusion hybrids. BM25 runs as a sparse matrix product and was verified to return the same top 10 and scores as `baseline_retrieval.py`. `mining/data/auto_query_ranks.csv` stores the rank of the correct movie per method. The best method, Hybrid (MT), reaches Recall@10 0.709 and MRR@10 0.580.

Word overlap between the translated query and the English overview separates easy from hard queries largely by construction, so later analyses treat it as a control rather than a finding.

### Failure analysis from notebook 04

`mining/data/failure_table.csv` holds one row per usable query: the outcome (missed by Hybrid (MT)) and every query, movie, and plot feature, including two added here: plot crowding (similarity to the nearest other overview) and unmatched names. Main results:

- Cantonese, Mandarin, and Japanese films are 3.5x, 2.5x, and 1.9x more likely to be missed than English films with all other features held fixed. The gap appears with every translated method and mostly disappears without translation; unmatched names do not explain it.
- Popularity and period reverse once confounding is removed (Simpson's paradox): popular films are easier, and the 2010s are hardest.
- Query features alone predict misses with AUC 0.896; all features reach 0.901 (logistic) and 0.903 (random forest).
- Two plot-related failure modes: confusion with look-alike films in tight premises, and generic premises (romance, cop stories) whose wording matches films everywhere.

### Flags from notebook 01

`mining/data/movie_flags.csv` records two decisions that later notebooks load through `load_movies()`:

- `is_short_overview` / `exclude_from_clustering`: 107 overviews under 15 words, excluded from clustering but kept as a feature in the failure analysis.
- `ambiguous_known_item`: 32 different films in 15 groups that share a near-identical synopsis (remakes, a stage recording, multi-part releases). A description cannot tell them apart.

### Clusters from notebook 02

Clustering uses e5 embeddings of the **overview alone**, cached in `mining/data/cache/e5_overview.npy` by `src/embeddings.py`. The retrieval pipeline's "plot" embeddings include the genre names in the embedded text, so comparing clusters built from them with genres would be circular.

`mining/data/clusters.csv` gives each movie one of 12 plot clusters (chosen by stability across random starts) and its dominant NMF topic. The 107 short-overview movies have blank clusters. Notebook 04 uses both as features.

## Folder Layout

```text
mining/
├── README.md
├── requirements.txt        # mining libraries + the root requirements
├── notebooks/              # numbered analysis notebooks, run in order
├── src/
│   ├── movie_data.py       # load_movies(): documents + derived columns + saved flags
│   ├── embeddings.py       # overview-only e5 embeddings, cached
│   ├── auto_queries.py     # query builder, translation, matrix BM25, full-collection ranking
│   └── plot_style.py       # shared figure style and colorblind-safe palette
├── data/                   # derived data (movie_flags.csv, clusters.csv, rankings)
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

5. Register the environment as a notebook kernel, then choose **Python (movie-mining)** as the kernel in VS Code or JupyterLab:

   ```powershell
   python -m ipykernel install --user --name movie-mining --display-name "Python (movie-mining)"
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
| sentence-transformers, torch | Multilingual e5 embeddings (for retrieval) |
