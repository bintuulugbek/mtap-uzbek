# Multi-Task Learning for Uzbek News Text Classification

Multi-task transformer models that jointly predict topic, author gender, and publication year from Uzbek news articles — the first systematic MTL study for Uzbek news text.

**Status:** accepted at ICECCO 2026 (18th International Conference on Electronics, Computer, and Computation), Kaskelen, Kazakhstan. Authors: Bahor Eshmirzayeva (Tashkent State University of Economics), Shirali Kadyrov (New Uzbekistan University). [Full paper](research.pdf).

## Dataset

16,154 news articles (~8M words) scraped from [Kun.uz](https://kun.uz), written by 63 authors. Topic (17 → 7 merged categories), gender (inferred from surname endings, heavily imbalanced), and publication year (2021–2025) are derived from metadata. 85/15 split, stratified by gender.

<img src="images/label_distribution.png" alt="Label distribution across gender, year, and topic" width="65%">

The dataset itself isn't public yet (a cleaned/extended release is planned); `kunuz_scraping.py` in this repo is a private placeholder, not the actual scraper.

## Methods

**Baselines:** SVM, Logistic Regression (TF-IDF, uni+bigrams), and a bidirectional LSTM — each trained per task independently.

**Multitask models**, all on a shared **BERTbek-News-Big** encoder (512-token input) with heads for gender / year / topic:

- **Standard MTL** — shared encoder, summed task losses
- **Cross-Attention MTL (CA-MTL)** — task losses combined via learned uncertainty weighting
- **Layer-wise MTL** — aggregates the last 4 encoder layers before prediction
- **Year-Topic MTL** — drops gender, to test whether it helps or hurts the other two tasks

## Results

<img src="images/results_table.png" alt="Accuracy and F1 for all baselines and MTL variants" width="65%">

Transformer variants beat classical and LSTM baselines on every task. Gender hits high accuracy but a capped macro-F1 (~0.77) from class imbalance. Dropping gender from the multitask mix gives the best year score — its imbalance seems to introduce interference rather than useful shared signal. Cross-attention gives a small, consistent edge on topic; layer-wise aggregation doesn't help.

<img src="images/confusion_matrices.png" alt="Confusion matrices for gender, year, and topic" width="65%">

Year mistakes cluster tightly around the true year — 77.3% are within ±1 year — so the model captures a continuous temporal signal despite the categorical objective. Topic and gender errors both track class imbalance.

<img src="images/umap_projections.png" alt="UMAP projection of shared encoder representations, colored by gender, year, and topic" width="65%">

**Headline finding:** across the same shared UMAP projection, task difficulty tracks how well a label aligns with the encoder's underlying semantic structure — not how architecturally complex the MTL variant is.

## Repo

- [`research.pdf`](research.pdf) — full paper
- [`dataset_preprocessing.ipynb`](dataset_preprocessing.ipynb) — cleaning, label derivation, topic merging
- [`mtap_standard.ipynb`](mtap_standard.ipynb) — standard MTL model
- [`mtap_layer-wise.ipynb`](mtap_layer-wise.ipynb) — layer-wise aggregation variant
- [`mtap_cross_attention.ipynb`](mtap_cross_attention.ipynb) — cross-attention / uncertainty-weighted variant
- [`error_analysis.ipynb`](error_analysis.ipynb) — confusion matrices, temporal-drift analysis, UMAP visualization
- `kunuz_scraping.py` — placeholder; the actual scraping code is kept private
