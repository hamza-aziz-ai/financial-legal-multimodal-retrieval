# Financial & Legal Multimodal Retrieval

A page-level enterprise search engine for financial reports and legal documents. It combines classical IR, dense retrieval, two-stage re-ranking and text + image fusion, evaluated on the [MMDocIR](https://huggingface.co/datasets/MMDocIR/MMDocIR_Train_Dataset) training corpus.

Built for Assignment 1 of *Multimodal Information Retrieval* (S1-26_AIMLCZG543), M.Tech. AIML, BITS Pilani WILP, by Group 25.

## Contents

| File | What it is |
|---|---|
| `MIR_Assignment1_Group25.ipynb` | Executed notebook: theory, worked examples, code, results and analysis |
| `MIR_Assignment1_Group25.pdf` | PDF of the executed notebook (submission format, A4) |
| `MIR_Assignment1_Group25.html` | Static HTML export of the executed notebook |
| `build_notebook.py` | Script that generates the notebook (Markdown and code cells) with `nbformat` |
| `results/*.csv` | Metric tables written by the notebook |
| `requirements.txt` | Pinned Python dependencies |

## Pipeline

| Phase | Implementation |
|---|---|
| Corpus | 30 TAT-DQA annual reports + 100 DUDE legal/regulatory documents = 1,715 pages. The dataset ships page images only, so text comes from docTR OCR on the GPU. |
| 1. Classical IR | From scratch: normalization, possessive stripping, stopwords, Porter stemming; inverted index; positional index (exact phrase search); Boolean AND/OR/NOT with linear postings merges; TF-IDF cosine; BM25 (checked against `rank_bm25`) |
| 2. Dense | BGE-small-en-v1.5 bi-encoder with cosine vs dot product on raw vectors; overlapping chunks max-pooled per page; RRF hybrid; ColBERTv2 late interaction (MaxSim) |
| 3. Re-ranking | Stage 1 top-50 (BM25 / dense / hybrid), then stage 2 `ms-marco-MiniLM-L-6-v2` cross-encoder |
| 4. Evaluation | P@k, Recall@k, MAP, MRR and nDCG@10 from scratch; document-clustered paired bootstrap; per-domain and vocabulary-mismatch analysis |
| 5. Multimodal | CLIP ViT-B/32 on whole pages and on layout-box region crops; late fusion with BGE text scores, weight tuned on a development split |

## Results (300 queries, nDCG@10)

| System | nDCG@10 | MRR | P@1 | ms/query |
|---|---|---|---|---|
| TF-IDF | 0.387 | 0.342 | 0.223 | 0.8 |
| BM25 | 0.535 | 0.488 | 0.360 | 0.2 |
| Dense BGE (cosine) | 0.377 | 0.330 | 0.223 | 0.6 |
| Hybrid RRF | 0.508 | 0.458 | 0.337 | 0.9 |
| **BM25 → Cross-encoder** | **0.581** | **0.533** | 0.413 | 1,041 |
| Hybrid → Cross-encoder | 0.575 | 0.532 | **0.417** | 1,073 |
| BM25 → ColBERTv2 | 0.553 | 0.511 | 0.383 | 39 |

Key findings:

- BM25 beats an off-the-shelf dense retriever on this lexically aligned corpus. Cross-encoder re-ranking adds a significant +0.046.
- Dense retrieval recovers specific paraphrase queries that BM25 misses.
- For the query "year-over-year net income trends with supporting financial chart evidence", region-level CLIP embeddings lift the true chart page from rank 344 to 35. The same fusion hurts plain text questions, so multimodal fusion should be applied according to query intent.

Each query has a single labelled gold page, so MAP equals MRR. Details are in §8 and §10 of the notebook.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate        # Python 3.12
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
# Optional: reuse an existing download of the dataset (otherwise ~9.4 GB is fetched into ./data)
set MMDOCIR_DIR=C:\path\to\mmdocir
jupyter nbconvert --to notebook --execute --inplace MIR_Assignment1_Group25.ipynb
```

The first run OCRs 1,715 pages (about 26 minutes on an RTX 4050 laptop GPU) and caches the results in `cache/`. Reruns take about 30 minutes, mostly cross-encoder re-ranking.

## Data

MMDocIR (Dong et al., 2025, arXiv:2501.08828), Apache-2.0. The TAT-DQA and DUDE sub-collections are used.
