"""Build the Assignment-1 notebook from Markdown/code cell strings (nbformat)."""
import sys
import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text.strip("\n")))


# =====================================================================
# 0. Title and metadata
# =====================================================================
md(r"""
# Enterprise Knowledge Retrieval for Financial & Legal Intelligence

**Course:** Multimodal Information Retrieval (S1-26_AIMLCZG543), BITS Pilani WILP, M.Tech. AIML

**Assignment:** Assignment 1: Hybrid multimodal retrieval over financial and legal documents

**Group 25**

| # | Name | BITS ID |
|---|------|---------|
| 1 | HAMZA AZIZ | 2024AC05133 |
| 2 | G SHRUTI | 2024AC05668 |
| 3 | HAMDAAN AZIZ | 2025AA05440 |
| 4 | ARYAN BHATNAGAR | 2025AA05743 |
| 5 | VANSHITA THAKUR | 2025AA05744 |

**Problem statement (summary).** A financial and legal advisory firm holds annual reports, SEC-style filings, regulatory disclosures, contracts, court filings and scanned pages with tables and charts. Analysts need the most relevant *evidence pages* for a natural-language query. We build a search engine over the MMDocIR training corpus that covers five phases: classical IR, dense retrieval, two-stage re-ranking, evaluation, and a multimodal (text + page image) extension.

**Objective.** Implement every required component, measure it on labelled queries with Precision@k, Recall, MAP, MRR and nDCG, and explain *why* each model wins or loses (vocabulary mismatch, semantic matching, visual evidence).
""")

md(r"""
## 1. Problem Understanding and Specification Map

The table maps every requirement of the problem statement to the notebook section that implements it, together with the rubric weight.

| Spec item | Where | Rubric |
|---|---|---|
| Tokenization, normalization, stopword removal, stemming/lemmatization | §5.1 | Preprocessing + indexing (2) |
| Inverted index, positional index | §5.2, §5.3 | Preprocessing + indexing (2) |
| Boolean retrieval, phrase query "consolidated statements of cash flows" | §5.4, §5.5 | Boolean + BM25 (2) |
| TF-IDF vector retrieval, BM25 ranking, own example queries | §5.6 – §5.8 | Boolean + BM25 (2) |
| Sparse (BM25) vs dense (Sentence-BERT), cosine, dot product, top-k | §6.1 – §6.4 | Dense retrieval (2) |
| ColBERT-style late interaction (concept + implementation) | §6.5 | Dense retrieval (2) |
| Stage 1 top-50 (BM25 / dense) + Stage 2 cross-encoder, before vs after | §7 | Re-ranking (1) |
| Precision@k, Recall, MAP, MRR, nDCG; best model; vocabulary mismatch; why dense helps | §8 | Evaluation (2) |
| Text + image modalities, modality-specific embeddings, early/late fusion, chart query | §9 | (spec Phase 5) |
| Observations, conclusion, limitations | §10 – §12 | Analysis/report (1) |

**Retrieval unit.** MMDocIR labels relevance at **page** level: each query has one gold `(document, page)` pair. Therefore every "document" in our index is one page of a report or filing. This is also the practical choice for analysts, who need the evidence page, not a 200-page PDF.
""")

# =====================================================================
# 2. Dataset and assumptions
# =====================================================================
md(r"""
## 2. Dataset, Corpus Design and Assumptions

**Source:** `MMDocIR/MMDocIR_Train_Dataset` on Hugging Face (Dong et al., 2025, *MMDocIR: Benchmarking Multi-Modal Retrieval for Long Documents*, arXiv:2501.08828).

Facts we verified by reading the files before designing the pipeline:

| Item | Value |
|---|---|
| Parquet columns | `file_name`, `page`, `domain`, `image` (page render bytes), `page_size`, `layouts` (bounding box + type: text, title, table, image, equation) |
| Page text in the dataset | **None.** Only page images are provided, so text must be extracted by OCR. |
| Annotation files | `annotations_top1_negative/<domain>_train.jsonl`: `query`, one positive `(doc_name, page_id)`, one hard negative |
| TAT-DQA (financial) | 163 annual reports, 6,102 pages, 14,249 queries |
| DUDE (legal / regulatory / administrative) | 767 documents (court filings, contracts, government and corporate forms), 3,906 pages, 2,715 queries |
| File layout | One Parquet row group per file (5.2 GB and 4.2 GB), so we download each file once and stream it in small batches |

The full training set has seven sub-collections. We use the two that match the brief: **TAT-DQA** (financial annual reports with tables and charts) and **DUDE** (legal and regulatory documents, many of them scanned).

**Corpus design (decisions and reasons).**

1. **Document sampling.** We draw a seeded random sample of complete documents: 30 TAT-DQA reports and 100 DUDE documents, about 1,500 pages in total. We keep *all* pages of each sampled document. Pages from the same report are the hardest distractors, because they share vocabulary, company names and years.
2. **OCR.** We use docTR on the GPU, chosen by a speed and quality pilot (§4.4). It runs once, and its output is cached page by page, so an interrupted run resumes where it stopped.
3. **Queries and relevance judgments (qrels).** We keep only queries whose gold page lies in the sampled corpus. TAT-DQA contains templated near-duplicate questions, for example four variants of "proportion of cost of revenue ... 2017/2018" on one page. We therefore keep **at most 2 queries per gold page**, then sample 200 TAT-DQA and 100 DUDE queries (seed 42).
4. **Development/test split by document.** One third of the sampled documents (and all their queries) form a *development* split, used only to tune the multimodal fusion weight. Every other result is reported on all queries, because those models have no tuned parameters. Fusion results are reported on the *test* split only.

**Assumptions and caveats.**

- Relevance is binary, with one labelled page per query. Another page may also answer a query, for example a summary table that repeats a figure. Such pages count as non-relevant, so all scores measure *recovery of the annotated page* and are lower bounds on true precision.
- OCR errors (merged table cells, misread digits, scanned noise) affect every text-based method equally.
- The spec's demonstration queries have no gold labels. We judge their top results manually and label those judgments clearly.
""")

# =====================================================================
# 3. Imports
# =====================================================================
md(r"""
## 3. Imports and Environment Setup

Role of each library:

| Library | Role |
|---|---|
| `numpy`, `pandas` | Score vectors, result tables |
| `pyarrow` | Streaming the large Parquet files in small batches |
| `PIL`, `matplotlib` | Page images, thumbnails, plots |
| `nltk` | English stopword list, Porter stemmer, WordNet lemmatizer (classical preprocessing) |
| `python-doctr` | Text extraction (OCR) from page images (§4) |
| `sentence-transformers` | Bi-encoder (BGE-small) and cross-encoder models (§6, §7) |
| `transformers`, `safetensors` | Loading ColBERTv2 weights for late interaction (§6.5) |
| `open_clip` | CLIP image and text encoders for the multimodal extension (§9) |
| `rank_bm25` | Independent reference implementation, used only to cross-check our BM25 |

The inverted index, positional index, Boolean engine, TF-IDF, BM25, fusion and all metrics are implemented from scratch. Libraries are used only for model inference and data access.
""")

code(r'''
import io
import math
import os
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from PIL import Image

# Reproducibility: fix every random number generator used in the notebook.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Paths. MMDOCIR_DIR lets a reader reuse an existing download; otherwise the
# files are downloaded next to the notebook on first run.
SOLUTION_DIR = Path.cwd()
DATA_DIR = Path(os.environ.get("MMDOCIR_DIR", SOLUTION_DIR / "data" / "mmdocir"))
CACHE_DIR = SOLUTION_DIR / "cache"
THUMB_DIR = CACHE_DIR / "thumbs"
THUMB_DIR.mkdir(parents=True, exist_ok=True)

# NLTK resources: stopword list and WordNet for the lemmatization demo.
for resource in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

pd.set_option("display.max_colwidth", 120)
print("torch", torch.__version__, "| device:", DEVICE,
      "|", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU")
print("data dir:", DATA_DIR)
''')

# =====================================================================
# 4. Data loading
# =====================================================================
md(r"""
## 4. Data Loading and Corpus Construction

### 4.1 Fetching dataset files

**Purpose.** Download a file from the Hugging Face dataset repository only if it is not already on disk.

**Input/output.** A repository-relative path such as `parquet/TAT-DQA_filter.parquet` goes in; the local `Path` comes out.

**Role.** `load_dataset('MMDocIR/MMDocIR_Train_Dataset')` would download and decode all seven sub-collections (about 48 GB). Fetching two specific files is the same source, at about one fifth of the cost.
""")

code(r'''
HF_REPO = "MMDocIR/MMDocIR_Train_Dataset"
DOMAINS = {  # dataset sub-collection -> human-readable domain used in reports
    "TAT-DQA": "financial",
    "DUDE": "legal/regulatory",
}


def fetch_dataset_file(rel_path: str) -> Path:
    """Return the local path of a dataset file, downloading it if missing.

    Why: the Parquet files are several GB; downloading once and reusing the
    local copy keeps reruns fast and offline-capable.

    Args:
        rel_path (str): Path inside the HF dataset repo,
            e.g. "parquet/TAT-DQA_filter.parquet".

    Returns:
        Path: Local file path.

    Edge cases: an interrupted download is resumed by huggingface_hub.
    """
    local_path = DATA_DIR / rel_path
    if not local_path.exists():
        hf_hub_download(HF_REPO, rel_path, repo_type="dataset", local_dir=DATA_DIR)
    return local_path


PARQUET = {d: fetch_dataset_file(f"parquet/{d}_filter.parquet") for d in DOMAINS}
ANNOT = {d: fetch_dataset_file(f"annotations_top1_negative/{d}_train.jsonl") for d in DOMAINS}
for d in DOMAINS:
    print(f"{d:8s} parquet {PARQUET[d].stat().st_size / 1e9:.2f} GB | annotations {ANNOT[d].name}")
''')

md(r"""
### 4.2 Loading annotations

Each line of the JSONL file is one query with exactly one positive page. We flatten it to one row per query: `query`, `gold_doc`, `gold_page`, `domain`.

Example line (TAT-DQA): `{"query": "What are the respective proportion of cost of revenue as a percentage of revenue in 2017 and 2018?", "positive_passages": [{"doc_name": "quicklogic-corporation_2019", "page_id": 40}], ...}` becomes the row `(query, gold_doc="quicklogic-corporation_2019", gold_page=40, domain="TAT-DQA")`.
""")

code(r'''
def load_annotations(domain: str) -> pd.DataFrame:
    """Load one domain's query annotations as a flat DataFrame.

    Why: the evaluation needs a (query -> gold page) mapping, i.e. the qrels.

    Args:
        domain (str): "TAT-DQA" or "DUDE".

    Returns:
        pd.DataFrame: columns query, gold_doc, gold_page, domain.

    Assumption: every query has exactly one positive passage (verified below).
    """
    raw = pd.read_json(ANNOT[domain], lines=True)
    # Every query in this dataset has exactly one positive page; fail loudly otherwise.
    assert raw["positive_passages"].map(len).eq(1).all()
    positives = raw["positive_passages"].map(lambda p: p[0])  # list -> its only dict
    return pd.DataFrame({
        "query": raw["query"].str.strip(),
        "gold_doc": positives.map(lambda p: p["doc_name"]),
        "gold_page": positives.map(lambda p: int(p["page_id"])),
        "domain": domain,
    })


annotations = pd.concat([load_annotations(d) for d in DOMAINS], ignore_index=True)
annotations.groupby("domain").agg(queries=("query", "size"), documents=("gold_doc", "nunique"))
''')

md(r"""
### 4.3 Seeded document sampling

**Purpose.** Choose which complete documents enter the corpus.

**Method.** Sort the document names so the result does not depend on file order. Then draw $n$ names without replacement using a NumPy generator seeded with 42.

**Example.** From the documents `[a, b, c, d, e]`, a fixed seed might always return `[b, e]`. Rerunning the notebook rebuilds exactly the same corpus.
""")

code(r'''
N_DOCS = {"TAT-DQA": 30, "DUDE": 100}


def sample_documents(doc_names, n: int, seed: int = SEED) -> list:
    """Draw a reproducible random sample of document names.

    Args:
        doc_names (iterable[str]): Candidate document names.
        n (int): Number of documents to draw (without replacement).
        seed (int): RNG seed.

    Returns:
        list[str]: Sorted sample of document names.
    """
    rng = np.random.default_rng(seed)
    candidates = sorted(set(doc_names))  # sort: independent of file order
    return sorted(rng.choice(candidates, size=n, replace=False).tolist())


page_catalog = {}   # domain -> DataFrame(file_name, page) of every page in the Parquet file
selected_docs = {}  # domain -> list of sampled document names
for d in DOMAINS:
    # Reading only two small columns is cheap; the image column is not touched here.
    page_catalog[d] = pq.read_table(PARQUET[d], columns=["file_name", "page"]).to_pandas()
    selected_docs[d] = sample_documents(page_catalog[d]["file_name"], N_DOCS[d])
    n_pages = page_catalog[d]["file_name"].isin(selected_docs[d]).sum()
    print(f"{d:8s}: {len(selected_docs[d])} documents sampled -> {n_pages} pages")
''')

md(r"""
### 4.4 OCR of page images

**Theory.** We use docTR (Mindee), a two-stage deep OCR system:

1. **Detection:** DBNet with a ResNet-50 backbone predicts a per-pixel text probability map and a learned threshold map. *Differentiable binarisation*, $\hat B = 1/(1 + e^{-k(P - T)})$, turns them into word boxes. For example, with $k = 50$, a pixel with probability $P = 0.62$ and threshold $T = 0.55$ gives $\hat B = 1/(1 + e^{-3.5}) = 0.97$, so it counts as text.
2. **Recognition:** a CRNN (VGG16-BN features, BiLSTM sequence model, CTC decoding) reads each word crop. Words are grouped into lines and blocks in reading order.

OCR is the bridge from the image modality to the text modality that all lexical and dense text retrievers need.

**Engine choice (pilot on 6–16 TAT-DQA pages, RTX 4050):**

| Engine | Seconds/page | Notes |
|---|---|---|
| EasyOCR (CRAFT + CRNN), GPU | 4.4 | Detector post-processing is CPU-bound; GPU utilisation ≈ 10% |
| RapidOCR (PP-OCR, ONNX CPU) | 14.5 | Merges words ("aswe transition", "alsowork") |
| **docTR fp32, GPU, batched** | **1.06** | Clean text, line-level reading order |
| docTR fp16 | 0.69 | Recognition output corrupted ("that li ajory f o mnvnne"), rejected |

docTR in fp32 is about 4× faster than EasyOCR at equal or better quality, so the ≈1,500-page corpus takes ≈27 minutes once.

**Input/output.** A list of PIL page images goes in (one GPU batch); a list of strings comes out, one per page, with one OCR line per text line.
""")

code(r'''
def ocr_pages(predictor, images: list) -> list:
    """Extract text from a batch of page images with docTR.

    Why: the dataset ships page images only; every text retriever needs text.

    Args:
        predictor (doctr OCRPredictor): detection + recognition model (GPU if available).
        images (list[PIL.Image.Image]): page renders (one batch).

    Returns:
        list[str]: OCR text per page; lines joined by "\n" ("" if no text found).

    Edge cases: docTR resizes pages internally for detection, so very large
    renders do not exhaust GPU memory; batches are kept small (8 pages).
    """
    arrays = [np.asarray(im.convert("RGB")) for im in images]   # HWC uint8 arrays
    result = predictor(arrays)
    texts = []
    for page in result.pages:
        # page -> blocks -> lines -> words (reading order preserved by docTR)
        lines = [" ".join(w.value for w in line.words) for block in page.blocks for line in block.lines]
        texts.append("\n".join(lines))
    return texts
''')

md(r"""
### 4.5 Building the page corpus (resumable)

**Purpose.** Make one streaming pass over a Parquet file. For every page of a sampled document, the pass:

1. runs OCR (batched), which produces the text modality;
2. saves a 640-pixel-wide JPEG thumbnail, which serves the image modality (CLIP) and the result displays;
3. counts layout types (`table`, `image`) from the provided layout annotations. These give a heuristic signal for visual evidence.

**Why streaming.** Each file is a single 4–5 GB row group. `iter_batches` with a read buffer decodes 8 rows at a time, so memory stays bounded (the pilot peaked at about 2.4 GB of RAM).

**Resumability.** After each batch, new rows are written to a Parquet cache. Pages already in the cache are skipped, so an interrupted OCR run continues where it stopped.

**Output.** A DataFrame with one row per page: `key`, `doc`, `page`, `domain`, `text`, `n_table`, `n_image`, `thumb`.
""")

code(r'''
def build_page_corpus(domain: str, docs: list, cache_file: Path, predictor_factory) -> pd.DataFrame:
    """OCR + thumbnail + layout statistics for every page of the selected documents.

    Args:
        domain (str): Dataset sub-collection ("TAT-DQA" or "DUDE").
        docs (list[str]): Document names to include.
        cache_file (Path): Parquet file used as a resumable cache.
        predictor_factory (callable): Zero-argument function returning a docTR
            predictor; called only if at least one page still needs OCR.

    Returns:
        pd.DataFrame: one row per page (key, doc, page, domain, text,
        n_table, n_image, thumb).
    """
    wanted = set(docs)
    cached = pd.read_parquet(cache_file) if cache_file.exists() else pd.DataFrame()
    done_keys = set(cached["key"]) if len(cached) else set()
    expected = page_catalog[domain]["file_name"].isin(wanted).sum()
    if len(done_keys) >= expected:  # cache complete -> no OCR, no model load
        return cached

    predictor = predictor_factory()
    new_rows = []
    parquet_file = pq.ParquetFile(PARQUET[domain], buffer_size=1 << 26, pre_buffer=False)
    batches = parquet_file.iter_batches(batch_size=8, columns=["file_name", "page", "image", "layouts"])
    start = time.time()
    for batch in batches:
        names = batch.column("file_name").to_pylist()
        if not wanted.intersection(names):  # skip batch without decoding images
            continue
        # Keep only rows of sampled documents that are not cached yet.
        todo = [r for r in batch.to_pylist()
                if r["file_name"] in wanted and f"{r['file_name']}#{r['page']}" not in done_keys]
        if not todo:
            continue
        images = [Image.open(io.BytesIO(r["image"])) for r in todo]
        texts = ocr_pages(predictor, images)  # one GPU batch
        for row, image, text in zip(todo, images, texts):
            key = f"{row['file_name']}#{row['page']}"
            # Thumbnail: keeps aspect ratio, width <= 640 px; used for CLIP and display.
            thumb = image.convert("RGB")
            thumb.thumbnail((640, 2000))
            thumb_path = THUMB_DIR / f"{domain}__{row['file_name']}__{row['page']}.jpg"
            thumb.save(thumb_path, quality=85)
            # Count layout element types provided by the dataset (no extra model needed).
            layout_types = Counter(item["type"] for item in (row["layouts"] or []))
            new_rows.append({
                "key": key, "doc": row["file_name"], "page": int(row["page"]),
                "domain": domain, "text": text,
                "n_table": layout_types.get("table", 0), "n_image": layout_types.get("image", 0),
                "thumb": thumb_path.relative_to(SOLUTION_DIR).as_posix(),
            })
            done_keys.add(key)
        # Checkpoint after every batch: persist progress (resumable).
        pd.concat([cached, pd.DataFrame(new_rows)]).to_parquet(cache_file, index=False)
        if len(new_rows) % 200 < len(todo):
            print(f"  {domain}: {len(done_keys)}/{expected} pages, {time.time() - start:.0f}s")
    result = pd.concat([cached, pd.DataFrame(new_rows)], ignore_index=True)
    result.to_parquet(cache_file, index=False)
    return result
''')

code(r'''
def make_predictor():
    """Create the docTR predictor lazily (only if some page still needs OCR).

    fp32 on purpose: the fp16 pilot corrupted recognition output.
    """
    from doctr.models import ocr_predictor
    predictor = ocr_predictor(det_arch="db_resnet50", reco_arch="crnn_vgg16_bn", pretrained=True)
    return predictor.cuda() if DEVICE == "cuda" else predictor


t0 = time.time()
corpus_parts = [build_page_corpus(d, selected_docs[d], CACHE_DIR / f"ocr_{d}.parquet", make_predictor) for d in DOMAINS]
pages = (pd.concat(corpus_parts, ignore_index=True)
           .sort_values(["domain", "doc", "page"]).reset_index(drop=True))
pages["pid"] = np.arange(len(pages))  # integer page id used by every index below
N_PAGES = len(pages)
KEY_TO_PID = dict(zip(pages["key"], pages["pid"]))
print(f"corpus ready: {N_PAGES} pages in {time.time() - t0:.0f}s")
''')

md(r"""
### 4.6 Corpus statistics and OCR sanity check

We check page counts, text length, empty OCR pages, and pages that contain tables or images. We also print one OCR sample, so a reader can judge text quality and reading order directly.
""")

code(r'''
pages["n_words"] = pages["text"].str.split().str.len()
stats = pages.groupby("domain").agg(
    documents=("doc", "nunique"), pages=("pid", "size"),
    mean_words=("n_words", "mean"), median_words=("n_words", "median"),
    empty_ocr_pages=("n_words", lambda s: int((s < 5).sum())),
    pages_with_table=("n_table", lambda s: int((s > 0).sum())),
    pages_with_image=("n_image", lambda s: int((s > 0).sum())),
).round(1)
stats
''')

code(r'''
sample = pages[(pages["domain"] == "TAT-DQA") & (pages["n_table"] > 0)].iloc[3]
print(sample["key"], "| tables:", sample["n_table"])
print(sample["text"][:900])
''')

md(r"""
### 4.7 Query sampling and development/test split

**Steps** (all seeded):

1. Keep only queries whose gold page is in the corpus.
2. Shuffle the queries, then keep at most 2 per gold page (de-duplication of templated questions).
3. Sample 200 TAT-DQA and 100 DUDE queries.
4. Assign each sampled *document* to `dev` (1/3) or `test` (2/3); each query inherits the split of its gold document. Splitting by document stops near-duplicate questions about the same report from leaking between tuning and testing.

**Example.** Suppose `quicklogic-corporation_2019` page 40 has 6 queries. After step 2 only 2 remain. If the document falls in `dev`, both remaining queries are used only for tuning the fusion weight.
""")

code(r'''
N_QUERIES = {"TAT-DQA": 200, "DUDE": 100}
MAX_PER_GOLD_PAGE = 2


def sample_queries(annotations: pd.DataFrame) -> pd.DataFrame:
    """Select evaluation queries with de-duplication and a document-level split.

    Args:
        annotations (pd.DataFrame): Output of load_annotations for all domains.

    Returns:
        pd.DataFrame: columns qid, query, domain, gold_doc, gold_page, gold_pid, split.
    """
    rng = np.random.default_rng(SEED)
    ann = annotations.copy()
    ann["gold_key"] = ann["gold_doc"] + "#" + ann["gold_page"].astype(str)
    ann = ann[ann["gold_key"].isin(KEY_TO_PID)]                  # 1. gold page must be indexed
    ann = ann.sample(frac=1.0, random_state=SEED)                # shuffle before capping
    ann = ann.groupby("gold_key", group_keys=False).head(MAX_PER_GOLD_PAGE)  # 2. cap duplicates
    parts = [ann[ann["domain"] == d].head(N_QUERIES[d]) for d in DOMAINS]   # 3. per-domain sample
    queries = pd.concat(parts, ignore_index=True)
    # 4. document-level dev/test split: permute documents, first third -> dev.
    docs = sorted(pages["doc"].unique())
    dev_docs = set(rng.permutation(docs)[: len(docs) // 3])
    queries["split"] = np.where(queries["gold_doc"].isin(dev_docs), "dev", "test")
    queries["gold_pid"] = queries["gold_key"].map(KEY_TO_PID)
    queries["qid"] = np.arange(len(queries))
    return queries[["qid", "query", "domain", "gold_doc", "gold_page", "gold_pid", "split"]]


queries = sample_queries(annotations)
print(queries.groupby(["domain", "split"]).size().unstack())
queries.sample(6, random_state=1)[["domain", "query", "gold_doc", "gold_page"]]
''')

# =====================================================================
# 5. Phase 1
# =====================================================================
md(r"""
## 5. Phase 1: Classical Information Retrieval

### 5.1 Text preprocessing

**Theory.** Lexical retrieval matches *terms*, so text must first be mapped to a canonical term sequence. Each step below gives a concrete before-and-after example.

| Step | What | Example |
|---|---|---|
| Unicode normalization (NFKC) + lowercasing | Unify character variants and case | `"Revenue"`, `"REVENUE"` → `"revenue"`; `"ﬁ"` ligature → `"fi"` |
| Number normalization | Remove thousands separators, so the number is one token | `"1,234.5"` → `"1234.5"` |
| Possessive stripping | Remove `'s`, so the possessive matches the base word | `"SECRETARY'S NAME"` → `"secretary name"` |
| Tokenization (regex) | Alphabetic words and numbers | `"company's revenue grew 12.5%"` → `[company, revenue, grew, 12.5]` |
| Stopword removal (NLTK English list, 198 words) | Drop high-frequency function words with little topical content | `[the, statements, of, cash]` → `[statements, cash]` |
| Porter stemming | Strip suffixes, so inflections share a term | `indemnification, indemnify` → `indemnif`; `obligations` → `oblig` |
| Lemmatization (demo) | Dictionary-based base form; slower, more precise | `"liabilities"` → `"liability"` |

We use Porter stemming in the pipeline because it merges more morphological variants, which helps recall on short queries. A small table compares it with WordNet lemmatization.
""")

code(r'''
STOPWORDS = frozenset(stopwords.words("english"))
STEMMER = PorterStemmer()
TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?")  # words | integers/decimals


def normalize_text(text: str) -> str:
    """Unicode-normalise, lowercase, strip possessives and thousands separators.

    Args:
        text (str): Raw (OCR) text.

    Returns:
        str: Normalised text, e.g. "Company's Net Income 1,234" -> "company net income 1234".

    Edge case: without possessive stripping, "secretary's" would never match
    "secretary" (a vocabulary mismatch created by preprocessing itself).
    """
    text = unicodedata.normalize("NFKC", text).lower().replace("\u2019", "'")
    text = re.sub(r"'s\b", "", text)  # possessive 's -> removed
    # (?<=\d),(?=\d{3}\b): a comma between a digit and exactly three digits.
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def tokenize(text: str) -> list:
    """Split normalised text into word and number tokens (regex tokenizer)."""
    return TOKEN_RE.findall(normalize_text(text))


@lru_cache(maxsize=200_000)
def stem(token: str) -> str:
    """Porter-stem one token (memoised: the vocabulary repeats heavily)."""
    return STEMMER.stem(token)


def preprocess(text: str, remove_stopwords: bool = True) -> list:
    """Full pipeline: normalise -> tokenize -> [stopword removal] -> stem.

    Args:
        text (str): Raw text.
        remove_stopwords (bool): False keeps every token (used by the
            positional index so phrase offsets stay exact).

    Returns:
        list[str]: Processed terms in original order.
    """
    tokens = tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]


demo = "The Company's indemnification obligations, and breach of contract remedies, totalled $1,234.5 million."
print("tokens        :", tokenize(demo))
print("preprocessed  :", preprocess(demo))
print("keep stopwords:", preprocess(demo, remove_stopwords=False))
''')

code(r'''
# Stemming vs lemmatization on domain vocabulary (demo only; the pipeline uses stemming).
lemmatizer = WordNetLemmatizer()
words = ["liabilities", "indemnification", "obligations", "remedies", "consolidated", "flows", "guidance", "operating"]
pd.DataFrame({"word": words, "porter_stem": [stem(w) for w in words],
              "wordnet_lemma": [lemmatizer.lemmatize(w) for w in words]})
''')

code(r'''
# Preprocess the corpus once and keep both variants.
t0 = time.time()
doc_terms = [preprocess(t) for t in pages["text"]]                              # ranked retrieval
doc_tokens_all = [preprocess(t, remove_stopwords=False) for t in pages["text"]]  # positional index
print(f"preprocessed {N_PAGES} pages in {time.time() - t0:.1f}s; "
      f"mean terms/page = {np.mean([len(t) for t in doc_terms]):.0f}")
''')

md(r"""
### 5.2 Inverted index

**Theory.** An inverted index maps each term to its *postings list*: the documents that contain the term, each with its term frequency $tf_{t,d}$. A query is then answered by visiting only the postings of its terms. Documents that share no term with the query are never touched.

Statistics stored for ranking:

- $df_t$ = number of documents containing $t$; $N$ = number of documents;
- $|d|$ = document length in terms; $\text{avgdl}$ = mean document length.

**Example.** Take three pages: $d_0$ = "revenue grew, revenue margin", $d_1$ = "margin guidance", $d_2$ = "cash flows".

Then `revenu → {0: 2}` and `margin → {0: 1, 1: 1}`. So $df_{\text{margin}} = 2$, $|d_0| = 4$ (`revenu, grew, revenu, margin`), and $\text{avgdl} = (4 + 2 + 2)/3 = 2.67$.
""")

code(r'''
class InvertedIndex:
    """Term -> {doc_id: term frequency} index with BM25/TF-IDF statistics.

    Role: the core data structure for Boolean, TF-IDF and BM25 retrieval.

    Attributes:
        postings (dict[str, dict[int, int]]): term -> {doc_id: tf}.
        df (dict[str, int]): document frequency per term.
        doc_len (np.ndarray): number of terms per document, shape (N,).
        N (int): number of documents; avgdl (float): mean document length.

    Methods:
        docs_with(term) -> sorted list of doc ids (postings list for Boolean ops).
    """

    def __init__(self, docs_terms: list):
        self.postings = defaultdict(dict)
        for doc_id, terms in enumerate(docs_terms):
            for term, tf in Counter(terms).items():  # Counter: term -> tf in this doc
                self.postings[term][doc_id] = tf
        self.df = {t: len(p) for t, p in self.postings.items()}
        self.doc_len = np.array([len(t) for t in docs_terms], dtype=np.float64)
        self.N = len(docs_terms)
        self.avgdl = float(self.doc_len.mean())

    def docs_with(self, term: str) -> list:
        """Sorted postings list (doc ids) of a processed term; [] if unseen."""
        return sorted(self.postings.get(term, {}))


toy = InvertedIndex([preprocess("revenue grew, revenue margin"), preprocess("margin guidance"), preprocess("cash flows")])
print(dict(toy.postings), "| df(margin) =", toy.df["margin"], "| avgdl =", round(toy.avgdl, 2))

index = InvertedIndex(doc_terms)
print(f"corpus index: {len(index.postings):,} terms, N = {index.N}, avgdl = {index.avgdl:.1f}")
''')

md(r"""
### 5.3 Positional index

**Theory.** A positional index stores, for each term and document, the list of token *positions*. This supports phrase and proximity queries, which a plain inverted index cannot answer.

**Design decision.** The positional index is built over *all* tokens, stopwords included (stemmed consistently with the query). Suppose we deleted "of" but kept the position gaps. Then the phrase "consolidated statements **of** cash flows" would also match "consolidated statements **in** cash flows", because any word could fill the gap. Keeping every token makes phrase matching exact.

**Example.** "statements of cash flows" → stems `[statement, of, cash, flow]` at positions 0–3. The index entry for `cash` in this document is `{doc: [2]}`.
""")

code(r'''
class PositionalIndex:
    """Term -> {doc_id: [positions]} over the full token stream (stopwords kept).

    Role: answers exact phrase queries (Phase 1 phrase-query requirement).

    Attributes:
        positions (dict[str, dict[int, list[int]]]).
    """

    def __init__(self, docs_tokens: list):
        self.positions = defaultdict(lambda: defaultdict(list))
        for doc_id, tokens in enumerate(docs_tokens):
            for pos, term in enumerate(tokens):  # enumerate gives (offset, token)
                self.positions[term][doc_id].append(pos)


pos_index = PositionalIndex(doc_tokens_all)
print(f"positional index: {len(pos_index.positions):,} terms")
''')

md(r"""
### 5.4 Boolean retrieval

**Theory.** Boolean retrieval treats a query as a logical formula over term sets. It returns the *unranked* set of matching documents. We implement the classic linear-time merges of sorted postings lists (two pointers):

- $A \text{ AND } B$: advance the pointer with the smaller doc id; output the ids present in both lists.
- $A \text{ OR } B$: merge the lists, output every id once.
- $A \text{ AND NOT } B$: output the ids of $A$ that are absent from $B$.

Each merge costs $O(|A| + |B|)$.

**Example.** `revenu` = [2, 5, 9, 14] and `margin` = [5, 7, 14, 20]. Then AND = [5, 14], OR = [2, 5, 7, 9, 14, 20], and `revenu AND NOT margin` = [2, 9].

**Query parsing.** Operator precedence is NOT > AND > OR, and parentheses are supported. The shunting-yard algorithm converts the infix query to postfix notation, which is then evaluated with a stack.
""")

code(r'''
def intersect(a: list, b: list) -> list:
    """AND: two-pointer merge of sorted postings lists, O(|a|+|b|)."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i]); i += 1; j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def union(a: list, b: list) -> list:
    """OR: two-pointer merge keeping each doc id once."""
    i = j = 0
    out = []
    while i < len(a) or j < len(b):
        if j == len(b) or (i < len(a) and a[i] < b[j]):
            out.append(a[i]); i += 1
        elif i == len(a) or b[j] < a[i]:
            out.append(b[j]); j += 1
        else:  # equal ids
            out.append(a[i]); i += 1; j += 1
    return out


def difference(a: list, b: list) -> list:
    """AND NOT: ids in a that are not in b (two-pointer)."""
    j = 0
    out = []
    for doc in a:
        while j < len(b) and b[j] < doc:
            j += 1
        if j == len(b) or b[j] != doc:
            out.append(doc)
    return out


assert intersect([2, 5, 9, 14], [5, 7, 14, 20]) == [5, 14]
assert union([2, 5, 9, 14], [5, 7, 14, 20]) == [2, 5, 7, 9, 14, 20]
assert difference([2, 5, 9, 14], [5, 7, 14, 20]) == [2, 9]
''')

code(r'''
PRECEDENCE = {"NOT": 3, "AND": 2, "OR": 1}


def boolean_search(query: str, index: InvertedIndex) -> list:
    """Evaluate a Boolean query with AND / OR / NOT and parentheses.

    Operands are preprocessed with the same pipeline as documents; a
    stopword operand is ignored (treated as "all documents" for AND).
    Adjacent operands without an operator are joined with AND.

    Args:
        query (str): e.g. "(revenue OR sales) AND growth AND NOT tax".
        index (InvertedIndex): Corpus index.

    Returns:
        list[int]: Sorted matching doc ids (unranked set).
    """
    all_docs = list(range(index.N))
    raw = re.findall(r"\(|\)|[^\s()]+", query)
    # Insert implicit AND between two consecutive operands / ")" "(".
    tokens = []
    for tok in raw:
        if tokens and tokens[-1] not in ("AND", "OR", "NOT", "(") and tok not in ("AND", "OR", ")"):
            tokens.append("AND")
        tokens.append(tok)
    # Shunting-yard: infix -> postfix.
    output, ops = [], []
    for tok in tokens:
        if tok in PRECEDENCE:
            while ops and ops[-1] != "(" and (
                PRECEDENCE[ops[-1]] > PRECEDENCE[tok]
                or (PRECEDENCE[ops[-1]] == PRECEDENCE[tok] and tok != "NOT")):  # NOT is right-assoc
                output.append(ops.pop())
            ops.append(tok)
        elif tok == "(":
            ops.append(tok)
        elif tok == ")":
            while ops[-1] != "(":
                output.append(ops.pop())
            ops.pop()
        else:
            output.append(tok)
    output.extend(reversed(ops))
    # Evaluate postfix with a stack of postings lists.
    stack = []
    for tok in output:
        if tok == "NOT":
            stack.append(difference(all_docs, stack.pop()))
        elif tok in ("AND", "OR"):
            right, left = stack.pop(), stack.pop()
            stack.append(intersect(left, right) if tok == "AND" else union(left, right))
        else:
            terms = preprocess(tok)
            stack.append(index.docs_with(terms[0]) if terms else all_docs)
    return stack.pop()


def snippet(pid: int, terms=None, width: int = 160) -> str:
    """Short OCR excerpt of a page, centred on the first matching query term."""
    text = " ".join(pages.at[pid, "text"].split())
    start = 0
    for t in terms or []:
        m = re.search(re.escape(t[:5]), text, flags=re.I)
        if m:
            start = max(0, m.start() - 40)
            break
    return text[start:start + width]


boolean_queries = [
    "revenue AND growth AND margin",
    "(indemnification OR indemnify) AND contract",
    "breach AND contract AND NOT employment",
    "net AND income AND (chart OR graph)",
]
for q in boolean_queries:
    hits = boolean_search(q, index)
    print(f"{q!r:50s} -> {len(hits):4d} pages", "| e.g.", [pages.at[h, 'key'] for h in hits[:3]])
''')

md(r"""
### 5.5 Phrase query with the positional index

**Algorithm.** Let the phrase terms be $t_0, t_1, \dots, t_{m-1}$. A document matches at start offset $p$ if $p + i \in \text{pos}(t_i, d)$ for every $i$. We first intersect the document sets of all terms (cheap). Only the documents that survive have their position lists checked.

**Example.** "cash flow": `cash` → {d4: [10, 57]}, `flow` → {d4: [11, 90]}. Offset 10 matches, because 10 + 1 = 11 is a position of `flow`. Offset 57 fails, because 58 is not.
""")

code(r'''
def phrase_search(phrase: str, pos_index: PositionalIndex) -> dict:
    """Exact phrase search (stopwords kept, stems compared).

    Args:
        phrase (str): e.g. "consolidated statements of cash flows".
        pos_index (PositionalIndex): positional index over full token streams.

    Returns:
        dict[int, list[int]]: doc id -> list of start offsets of the phrase.
    """
    terms = preprocess(phrase, remove_stopwords=False)
    # Candidate docs: contain every term (set intersection of postings keys).
    candidates = set(pos_index.positions[terms[0]])
    for t in terms[1:]:
        candidates &= set(pos_index.positions[t])
    matches = {}
    for doc in sorted(candidates):
        later = [set(pos_index.positions[t][doc]) for t in terms[1:]]
        starts = [p for p in pos_index.positions[terms[0]][doc]
                  if all(p + i + 1 in later[i] for i in range(len(later)))]
        if starts:
            matches[doc] = starts
    return matches


PHRASE = "consolidated statements of cash flows"
phrase_hits = phrase_search(PHRASE, pos_index)
print(f"{PHRASE!r}: {len(phrase_hits)} pages")
for pid, starts in list(phrase_hits.items())[:5]:
    tokens = tokenize(pages.at[pid, "text"])
    print(f"  {pages.at[pid, 'key']:45s} offsets {starts[:3]} | ...{' '.join(tokens[starts[0]:starts[0] + 8])}...")

# Exactness check: the gap-filling variant must NOT match where only "in" occurs.
assert all(tokenize(pages.at[p, "text"])[s + 2] == "of" for p, ss in phrase_hits.items() for s in ss)
''')

md(r"""
### 5.6 TF-IDF vector-space retrieval

**Theory.** Documents and queries become vectors of term weights, and ranking uses cosine similarity:

$$w_{t,d} = \big(1 + \log_{10} tf_{t,d}\big)\cdot \log_{10}\frac{N}{df_t}, \qquad \cos(\vec q,\vec d) = \frac{\vec q\cdot\vec d}{\lVert\vec q\rVert\,\lVert\vec d\rVert}$$

Sublinear $tf$ keeps a term that appears 30 times from counting 30 times as much. The $idf$ factor down-weights terms that occur on most pages, such as "million" in annual reports.

**Numerical example.** $tf = 3$, $N = 1500$, $df = 15$ gives $w = (1 + \log_{10} 3)\cdot\log_{10}(100) = 1.477 \times 2 = 2.954$.

Cosine example: $\vec q = (1,1,0)$ and $\vec d = (2,1,1)$. Then $\vec q\cdot\vec d = 3$, $\lVert\vec q\rVert = 1.414$ and $\lVert\vec d\rVert = 2.449$, so $\cos = 3/3.464 = 0.866$.

**Implementation.** Document norms are precomputed once. At query time we iterate only over the postings of the query terms, accumulating $w_{t,q}\,w_{t,d}$ into a score array.
""")

code(r'''
class TfIdfRetriever:
    """Cosine TF-IDF ranking over the inverted index.

    Attributes:
        index (InvertedIndex); idf (dict[str, float]); doc_norm (np.ndarray, shape (N,)).
    Methods:
        score(query) -> np.ndarray of cosine scores, shape (N,).
    """

    def __init__(self, index: InvertedIndex):
        self.index = index
        self.idf = {t: math.log10(index.N / df) for t, df in index.df.items()}
        sq = np.zeros(index.N)
        for term, plist in index.postings.items():  # accumulate squared weights per doc
            for doc, tf in plist.items():
                sq[doc] += ((1 + math.log10(tf)) * self.idf[term]) ** 2
        self.doc_norm = np.sqrt(sq) + 1e-12  # epsilon: empty OCR pages

    def score(self, query: str) -> np.ndarray:
        """Cosine similarity between the query and every document."""
        scores = np.zeros(self.index.N)
        q_tf = Counter(t for t in preprocess(query) if t in self.idf)
        q_w = {t: (1 + math.log10(tf)) * self.idf[t] for t, tf in q_tf.items()}
        q_norm = math.sqrt(sum(w * w for w in q_w.values())) + 1e-12
        for term, wq in q_w.items():
            for doc, tf in self.index.postings[term].items():
                scores[doc] += wq * (1 + math.log10(tf)) * self.idf[term]
        return scores / (self.doc_norm * q_norm)


tfidf = TfIdfRetriever(index)
''')

md(r"""
### 5.7 BM25 ranking

**Theory.** BM25 (Okapi) is a probabilistic ranking function. It has saturating term frequency and document-length normalization:

$$\text{BM25}(q,d) = \sum_{t\in q} \text{idf}(t)\cdot\frac{tf_{t,d}\,(k_1+1)}{tf_{t,d} + k_1\big(1 - b + b\,\frac{|d|}{\text{avgdl}}\big)},\qquad \text{idf}(t) = \ln\!\Big(1 + \frac{N - df_t + 0.5}{df_t + 0.5}\Big)$$

- $k_1 = 1.5$ controls saturation: extra occurrences of a term add less and less.
- $b = 0.75$ controls length normalization: long pages, such as dense financial notes, are penalised.
- The $\ln(1+\cdot)$ form of idf (as in Lucene) is always positive, even for terms present on more than half the pages.

**Numerical example.** Take $N = 1500$, $df = 15$, $tf = 3$, $|d| = 400$, $\text{avgdl} = 320$:

- $\text{idf} = \ln(1 + 1485.5/15.5) = \ln(96.84) = 4.573$;
- length factor $= 1 - 0.75 + 0.75 \times 400/320 = 1.1875$;
- tf part $= 3 \times 2.5 / (3 + 1.5 \times 1.1875) = 7.5/4.781 = 1.569$;
- contribution $= 4.573 \times 1.569 = 7.17$.

**Example of saturation.** With $|d| = \text{avgdl}$, $tf = 1, 3, 30$ give tf parts $1.0, 1.67, 2.38$. A term repeated 30 times scores only 2.4× a single mention.
""")

code(r'''
class BM25Retriever:
    """Okapi BM25 with Lucene-style positive idf.

    Attributes:
        index (InvertedIndex); k1 (float); b (float); idf (dict[str, float]).
    Methods:
        score(query) -> np.ndarray of BM25 scores, shape (N,).
    """

    def __init__(self, index: InvertedIndex, k1: float = 1.5, b: float = 0.75):
        self.index, self.k1, self.b = index, k1, b
        n = index.N
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in index.df.items()}
        # Per-document length normaliser k1 * (1 - b + b * |d| / avgdl), shape (N,).
        self.len_norm = k1 * (1 - b + b * index.doc_len / index.avgdl)

    def score(self, query: str) -> np.ndarray:
        """BM25 score of every document; repeated query terms count once each time they repeat."""
        scores = np.zeros(self.index.N)
        for term in preprocess(query):
            plist = self.index.postings.get(term)
            if not plist:
                continue
            docs = np.fromiter(plist.keys(), dtype=np.int64)
            tf = np.fromiter(plist.values(), dtype=np.float64)
            # Vectorised over this term's postings: idf * tf(k1+1) / (tf + norm_d).
            scores[docs] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.len_norm[docs])
        return scores


bm25 = BM25Retriever(index)
# Unit check against the worked example: tf=3, |d|=400, avgdl=320, N=1500, df=15.
idf_ex = math.log(1 + (1500 - 15 + 0.5) / (15 + 0.5))
part_ex = 3 * 2.5 / (3 + 1.5 * (1 - 0.75 + 0.75 * 400 / 320))
print(f"worked example: idf={idf_ex:.3f}, tf-part={part_ex:.3f}, contribution={idf_ex * part_ex:.2f}")
''')

md(r"""
**Cross-check with an independent implementation.** `rank_bm25.BM25Okapi` uses the classic idf $\ln\frac{N-df+0.5}{df+0.5}$, with an $\epsilon$ floor for negative values. Its scores are therefore not numerically identical to ours. For a fair check, we patch its idf table with our formula and compare the full score vectors.
""")

code(r'''
from rank_bm25 import BM25Okapi

reference = BM25Okapi(doc_terms, k1=1.5, b=0.75)
reference.idf = {t: bm25.idf[t] for t in reference.idf}  # same idf formula as ours
for q in ["quarterly revenue growth and operating margin guidance", "net income 2019"]:
    ours, theirs = bm25.score(q), reference.get_scores(preprocess(q))
    print(f"{q!r}: max |difference| = {np.abs(ours - theirs).max():.2e}")
    assert np.allclose(ours, theirs)
''')

md(r"""
### 5.8 Ranked retrieval on the specification queries

`top_k` turns a score vector into a ranked list using `np.argpartition` (linear-time selection) followed by a sort of only the selected $k$ entries. Example: scores `[0.1, 0.9, 0.4]` with $k = 2$ give `[1, 2]`.

We run the two spec queries plus our own financial and legal queries. For each query we print the BM25 top 3 with OCR snippets, so the results can be inspected by eye.
""")

code(r'''
def top_k(scores: np.ndarray, k: int = 10) -> np.ndarray:
    """Indices of the k highest scores, best first (ties broken by lower doc id)."""
    k = min(k, len(scores))
    part = np.argpartition(-scores, k - 1)[:k]           # unordered top-k, O(N)
    return part[np.lexsort((part, -scores[part]))]       # sort the k by score desc, then id


DEMO_QUERIES = [
    "quarterly revenue growth and operating margin guidance",      # spec (financial)
    "indemnification obligations and breach of contract remedies",  # spec (legal)
    "goodwill impairment testing assumptions and discount rate",    # own (financial)
    "court order judgment filed by the plaintiff against the defendant",  # own (legal)
    "lease liabilities maturity analysis",                         # own (financial)
]
for q in DEMO_QUERIES:
    print(f"\nQ: {q}")
    for rank, pid in enumerate(top_k(bm25.score(q), 3), 1):
        print(f"  {rank}. {pages.at[pid, 'key']:45s} bm25={bm25.score(q)[pid]:.2f} | {snippet(pid, preprocess(q))[:110]}")
''')

# =====================================================================
# 6. Phase 2
# =====================================================================
md(r"""
## 6. Phase 2: Dense Retrieval

### 6.1 Passage chunking

**Why.** Transformer encoders have a token limit (512 for BGE). A dense financial page with OCR'd tables can exceed it, and one vector for a whole page blurs several topics together. We split each page into overlapping windows of 200 words with stride 150 (50 words of overlap). A page is then scored by its **best chunk** (max-pooling):

$$s(q, \text{page}) = \max_{c\,\in\,\text{chunks(page)}} s(q, c)$$

**Example.** A 420-word page gives chunks covering words 0–199, 150–349 and 300–419. If the chunk scores are 0.41, 0.77 and 0.52, the page score is 0.77.
""")

code(r'''
CHUNK_WORDS, CHUNK_STRIDE = 200, 150


def chunk_pages(texts) -> tuple:
    """Split page texts into overlapping word windows.

    Args:
        texts (iterable[str]): page texts in pid order.

    Returns:
        tuple[list[str], np.ndarray]: chunk texts and the pid of each chunk
        (every page yields >= 1 chunk, even if empty).
    """
    chunk_texts, chunk_pid = [], []
    for pid, text in enumerate(texts):
        words = text.split()
        starts = range(0, max(len(words) - CHUNK_WORDS, 0) + 1, CHUNK_STRIDE)
        last_end = 0
        for s in starts:
            chunk_texts.append(" ".join(words[s:s + CHUNK_WORDS])); chunk_pid.append(pid)
            last_end = s + CHUNK_WORDS
        if last_end < len(words):  # tail not covered by the regular stride
            chunk_texts.append(" ".join(words[-CHUNK_WORDS:])); chunk_pid.append(pid)
    return chunk_texts, np.array(chunk_pid)


chunk_texts, chunk_pid = chunk_pages(pages["text"])
assert set(chunk_pid) == set(range(N_PAGES))
print(f"{len(chunk_texts)} chunks for {N_PAGES} pages ({len(chunk_texts) / N_PAGES:.2f} per page)")


def max_per_page(chunk_scores: np.ndarray) -> np.ndarray:
    """Max-pool chunk scores into page scores (np.maximum.at = scatter-max)."""
    page_scores = np.full(N_PAGES, -np.inf)
    np.maximum.at(page_scores, chunk_pid, chunk_scores)
    return page_scores
''')

md(r"""
### 6.2 Sentence-BERT bi-encoder (BGE-small-en-v1.5)

**Theory.** A bi-encoder (Sentence-BERT / DPR family) maps the query and the passage *independently* to vectors $E(q), E(p)\in\mathbb R^{384}$. Relevance is a vector similarity. Passage vectors are computed offline, so search becomes a nearest-neighbour lookup. The encoder is trained contrastively (InfoNCE) to pull question–answer pairs together and push other passages apart. That is why "net profit" and "net income" end up close even though they share only one token.

**Model.** `BAAI/bge-small-en-v1.5` (33 M parameters, 384 dimensions). This is a strong small retriever that fits a 6 GB laptop GPU. Queries get BGE's retrieval instruction prefix; passages do not.

**Cosine vs dot product.** The packaged model ends with a `Normalize` layer, which makes the two similarities identical. We drop that layer to keep **raw** vectors, so the comparison is meaningful:

$$\text{dot}(q,p) = q\cdot p, \qquad \cos(q,p) = \frac{q\cdot p}{\lVert q\rVert\,\lVert p\rVert}$$

**Example.** $q = (1,0)$, $p_1 = (0.9,0.1)$, $p_2 = (3,3)$. By dot product $p_2$ wins (3.0 vs 0.9). By cosine $p_1$ wins (0.993 vs 0.707). Dot product rewards vector magnitude; cosine compares direction only. On normalized vectors the two rankings coincide.
""")

code(r'''
from sentence_transformers import SentenceTransformer

BGE_NAME = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
bge_full = SentenceTransformer(BGE_NAME, device=DEVICE)
print("packaged modules:", [type(m).__name__ for m in bge_full])
# Keep Transformer + Pooling only -> un-normalised embeddings.
bge_raw = SentenceTransformer(modules=[bge_full[0], bge_full[1]], device=DEVICE)


def encode_chunks_cached(texts: list, cache_file: Path) -> np.ndarray:
    """Encode passages with the raw (un-normalised) BGE encoder, cached to .npy.

    Returns:
        np.ndarray: shape (n_chunks, 384), float32.
    """
    if cache_file.exists():
        cached = np.load(cache_file)
        if len(cached) == len(texts):
            return cached
    emb = bge_raw.encode(texts, batch_size=64, convert_to_numpy=True, show_progress_bar=False)
    np.save(cache_file, emb)
    return emb


t0 = time.time()
chunk_emb_raw = encode_chunks_cached(chunk_texts, CACHE_DIR / "bge_chunks_raw.npy")   # (C, 384)
chunk_emb_unit = chunk_emb_raw / np.linalg.norm(chunk_emb_raw, axis=1, keepdims=True)  # (C, 384)
norms = np.linalg.norm(chunk_emb_raw, axis=1)
print(f"chunk embeddings {chunk_emb_raw.shape} in {time.time() - t0:.0f}s; "
      f"raw norms min/mean/max = {norms.min():.2f}/{norms.mean():.2f}/{norms.max():.2f}")
''')

md(r"""
### 6.3 Dense scoring: cosine and dot product, top-k

`DenseRetriever.score` encodes the query once: a $(1, 384)$ vector. It multiplies that by the chunk matrix $(C, 384)^\top$ to get $C$ chunk scores in one matrix product. Max-pooling then gives page scores.

All query embeddings are pre-encoded in one batch, which is much faster than encoding one query at a time.
""")

code(r'''
class DenseRetriever:
    """Bi-encoder retrieval with a choice of similarity.

    Attributes:
        metric (str): "cosine" or "dot".
        chunk_matrix (np.ndarray): (C, 384) chunk embeddings (unit or raw).
    Methods:
        score(query) -> page scores (N,); score_vec(qvec) -> same from a vector.
    """

    def __init__(self, metric: str):
        self.metric = metric
        self.chunk_matrix = chunk_emb_unit if metric == "cosine" else chunk_emb_raw
        self._cache = {}

    def encode_query(self, query: str) -> np.ndarray:
        """Raw query embedding (384,), memoised."""
        if query not in self._cache:
            self._cache[query] = bge_raw.encode([BGE_QUERY_PREFIX + query], convert_to_numpy=True)[0]
        return self._cache[query]

    def score_vec(self, qvec: np.ndarray) -> np.ndarray:
        """(C,384) @ (384,) -> (C,) chunk scores -> (N,) page scores."""
        if self.metric == "cosine":
            qvec = qvec / np.linalg.norm(qvec)
        return max_per_page(self.chunk_matrix @ qvec)

    def score(self, query: str) -> np.ndarray:
        return self.score_vec(self.encode_query(query))


dense_cos, dense_dot = DenseRetriever("cosine"), DenseRetriever("dot")
# Batch-encode all evaluation + demo queries once (fills both retrievers' caches).
all_q = list(queries["query"]) + DEMO_QUERIES
q_emb = bge_raw.encode([BGE_QUERY_PREFIX + q for q in all_q], batch_size=64, convert_to_numpy=True)
for q, v in zip(all_q, q_emb):
    dense_cos._cache[q] = dense_dot._cache[q] = v

for q in DEMO_QUERIES[:2]:
    print(f"\nQ: {q}")
    for name, r in [("BM25", bm25), ("dense-cos", dense_cos), ("dense-dot", dense_dot)]:
        print(f"  {name:9s} top-3:", [pages.at[p, "key"] for p in top_k(r.score(q), 3)])
''')

md(r"""
### 6.4 Hybrid sparse + dense: Reciprocal Rank Fusion

**Theory.** BM25 and dense scores live on different scales, so we fuse *ranks* instead of scores. Reciprocal Rank Fusion (Cormack et al., 2009) uses

$$\text{RRF}(d) = \sum_{r\in\text{runs}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60.$$

**Example.** A page ranked 1st by BM25 and 3rd by dense gets $1/61 + 1/63 = 0.03227$. A page ranked 2nd by both gets $2/62 = 0.03226$, almost the same. Agreement between two runs counts as much as one first place.
""")

code(r'''
def rrf_scores(score_vectors: list, k: int = 60, depth: int = 100) -> np.ndarray:
    """Reciprocal Rank Fusion of several score vectors (only top-`depth` ranks count).

    Args:
        score_vectors (list[np.ndarray]): one (N,) score vector per run.
        k (int): RRF damping constant.
        depth (int): ranks beyond this depth contribute 0.

    Returns:
        np.ndarray: fused scores (N,).
    """
    fused = np.zeros(N_PAGES)
    for s in score_vectors:
        ranked = top_k(s, depth)
        fused[ranked] += 1.0 / (k + np.arange(1, len(ranked) + 1))  # rank r -> 1/(k+r)
    return fused


print(f"rank (1,3): {1/61 + 1/63:.5f} | rank (2,2): {2/62:.5f}")
''')

md(r"""
### 6.5 ColBERT-style late interaction

**Concept.** Bi-encoders compress a passage into *one* vector, which loses detail. Cross-encoders read query and passage jointly and are accurate but slow. ColBERT (Khattab & Zaharia, 2020) keeps **one vector per token** and interacts *late*, through MaxSim:

$$s(q,d) = \sum_{i=1}^{|q|} \max_{j=1}^{|d|} \; \mathbf{E}_{q_i}\cdot\mathbf{E}_{d_j}$$

Each query token finds its best-matching document token, and these maxima are summed. Document token vectors are still precomputed offline, as with a bi-encoder, but matching is token-level, as with lexical retrieval. That makes ColBERT strong for exact figures and entity names.

**Numerical example.** Two query tokens and three document tokens, with similarity matrix
$\begin{pmatrix}0.2 & 0.9 & 0.1\\ 0.4 & 0.3 & 0.8\end{pmatrix}$. The row maxima are 0.9 and 0.8, so $s = 1.7$.
""")

code(r'''
def maxsim(q_tok: torch.Tensor, d_tok: torch.Tensor) -> float:
    """ColBERT MaxSim: sum over query tokens of the max similarity to any doc token.

    Args:
        q_tok (torch.Tensor): (|q|, dim) L2-normalised query token embeddings.
        d_tok (torch.Tensor): (|d|, dim) L2-normalised document token embeddings.

    Returns:
        float: late-interaction score.
    """
    sim = q_tok @ d_tok.T              # (|q|, |d|) token-to-token similarities
    return sim.max(dim=1).values.sum().item()  # max over doc tokens, sum over query tokens


toy_sim = torch.tensor([[0.2, 0.9, 0.1], [0.4, 0.3, 0.8]])
print("worked example:", toy_sim.max(dim=1).values.sum().item())  # 0.9 + 0.8 = 1.7
''')

md(r"""
**Implementation with the real ColBERTv2 checkpoint** (`colbert-ir/colbertv2.0`, trained on MS MARCO). The checkpoint is a BERT-base encoder followed by a 768→128 linear projection. We reproduce its encoding conventions:

- **query:** `[CLS] [Q] tokens [SEP]`, padded to 32 tokens with `[MASK]`. This is query augmentation: the mask tokens act as learned soft expansion terms. They produce embeddings, but other tokens do not attend to them.
- **document:** `[CLS] [D] tokens [SEP]`, up to 256 tokens. Punctuation tokens are dropped from the document embeddings.
- `[Q]` and `[D]` are the vocabulary slots `[unused0]` and `[unused1]`. All vectors are L2-normalised.

A full ColBERT engine needs a compressed index (PLAID). Here we use ColBERT as a **re-ranker of the BM25 top-50**, which needs only the token embeddings of the chunks.
""")

code(r'''
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer


class ColBERTv2Scorer:
    """Late-interaction scorer with the official ColBERTv2 weights.

    Attributes:
        tok: BERT tokenizer; bert: BERT-base encoder (fp16 on GPU);
        linear: 768 -> 128 projection; doc_vecs: list of (tokens, 128) chunk tensors.
    Methods:
        encode_query(q) -> (32, 128); encode_docs(texts) -> list of (n_i, 128);
        score_pages(q, pids) -> page scores for candidate pids.
    """

    REPO, Q_LEN, D_LEN = "colbert-ir/colbertv2.0", 32, 256

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(self.REPO)
        self.bert = AutoModel.from_pretrained(self.REPO).to(DEVICE).eval()
        weights = load_file(hf_hub_download(self.REPO, "model.safetensors"))
        self.linear = torch.nn.Linear(768, 128, bias=False).to(DEVICE)
        self.linear.weight.data = weights["linear.weight"].to(DEVICE)
        if DEVICE == "cuda":
            self.bert.half(); self.linear.half()
        ids = self.tok.convert_tokens_to_ids
        self.q_marker, self.d_marker = ids("[unused0]"), ids("[unused1]")
        self.punct_ids = {ids(c) for c in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"}

    @torch.no_grad()
    def _embed(self, input_ids: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        hidden = self.bert(input_ids=input_ids, attention_mask=attention).last_hidden_state  # (B, L, 768)
        return torch.nn.functional.normalize(self.linear(hidden), dim=-1)                   # (B, L, 128)

    def encode_query(self, query: str) -> torch.Tensor:
        body = self.tok(query, add_special_tokens=False)["input_ids"][: self.Q_LEN - 3]
        ids = [self.tok.cls_token_id, self.q_marker] + body + [self.tok.sep_token_id]
        attention = [1] * len(ids) + [0] * (self.Q_LEN - len(ids))     # masks are not attended to
        ids = ids + [self.tok.mask_token_id] * (self.Q_LEN - len(ids))  # query augmentation
        t = lambda x: torch.tensor([x], device=DEVICE)
        return self._embed(t(ids), t(attention))[0]                      # (32, 128)

    def encode_docs(self, texts: list, batch_size: int = 32) -> list:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [[self.tok.cls_token_id, self.d_marker]
                     + self.tok(t, add_special_tokens=False)["input_ids"][: self.D_LEN - 3]
                     + [self.tok.sep_token_id] for t in texts[i:i + batch_size]]
            width = max(map(len, batch))
            ids = torch.tensor([b + [0] * (width - len(b)) for b in batch], device=DEVICE)
            attention = (ids != 0).long()
            emb = self._embed(ids, attention)
            for row, b in zip(emb, batch):  # keep real, non-punctuation tokens only
                keep = torch.tensor([tid not in self.punct_ids for tid in b], device=DEVICE)
                out.append(row[: len(b)][keep].cpu())
        return out

    def score_pages(self, query: str, pids) -> np.ndarray:
        q = self.encode_query(query)
        scores = []
        for pid in pids:
            chunk_ids = chunk_index[pid]
            scores.append(max(maxsim(q, self.doc_vecs[c].to(DEVICE)) for c in chunk_ids))
        return np.array(scores)


chunk_index = defaultdict(list)  # pid -> list of chunk ids
for c, pid in enumerate(chunk_pid):
    chunk_index[pid].append(c)

t0 = time.time()
colbert = ColBERTv2Scorer()
colbert.doc_vecs = colbert.encode_docs(chunk_texts)
print(f"ColBERTv2 token embeddings for {len(chunk_texts)} chunks in {time.time() - t0:.0f}s; "
      f"mean tokens/chunk = {np.mean([len(v) for v in colbert.doc_vecs]):.0f}")
''')

# =====================================================================
# 7. Phase 3
# =====================================================================
md(r"""
## 7. Phase 3: Two-Stage Retrieval with Cross-Encoder Re-ranking

**Theory.** A cross-encoder feeds the pair `[CLS] query [SEP] passage [SEP]` through one transformer, so every query token attends to every passage token. A linear head on `[CLS]` outputs a relevance logit:

$$s(q,p) = \mathbf w^\top \text{BERT}([q; p])_{\text{[CLS]}} + b$$

This joint reading is far more accurate than comparing two independent vectors. However, it cannot be precomputed, and it costs one forward pass per (query, passage) pair. Hence the two-stage design:

1. **Stage 1 (recall):** a cheap retriever (BM25, dense, or hybrid) selects the top 50 pages out of about 1,500.
2. **Stage 2 (precision):** the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` scores every chunk of those 50 pages. Each page takes its best chunk's score.

**Illustration.** A query paired with 50 candidate pages of about 3 chunks each needs ≈150 cross-encoder passes, instead of ≈4,500 for the full corpus. The re-ranker can only reorder what stage 1 found, so **stage-1 Recall@50 is the ceiling** of the two-stage system. We report it explicitly in §8.
""")

code(r'''
from sentence_transformers import CrossEncoder

STAGE1_K = 50
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=DEVICE, max_length=512)


def rerank_cross_encoder(query: str, candidates: np.ndarray) -> np.ndarray:
    """Re-order stage-1 candidate pages by their best chunk's cross-encoder logit.

    Args:
        query (str): user query.
        candidates (np.ndarray): stage-1 pids, best first (length <= 50).

    Returns:
        np.ndarray: the same pids re-ordered by cross-encoder score.
    """
    pairs, owners = [], []
    for pid in candidates:
        for c in chunk_index[pid]:
            pairs.append((query, chunk_texts[c])); owners.append(pid)
    logits = cross_encoder.predict(pairs, batch_size=64, show_progress_bar=False)
    best = defaultdict(lambda: -np.inf)
    for pid, s in zip(owners, logits):  # max-pool chunk logits per page
        best[pid] = max(best[pid], float(s))
    page_scores = np.array([best[p] for p in candidates])
    return candidates[np.argsort(-page_scores, kind="stable")]


def rerank_colbert(query: str, candidates: np.ndarray) -> np.ndarray:
    """Re-order stage-1 candidates by ColBERTv2 MaxSim (best chunk per page)."""
    return candidates[np.argsort(-colbert.score_pages(query, candidates), kind="stable")]
''')

md(r"""
### 7.1 Running every system on all evaluation queries

Every system returns, for each query, a ranked list of pids, cut off at depth 100. Each re-ranked system uses the **same** stage-1 top-50 list as its "before" counterpart. Below the top 50, the original stage-1 order is kept, so before/after comparisons differ only in the re-ranking.
""")

code(r'''
DEPTH = 100
SCORE_FNS = {
    "TF-IDF": tfidf.score,
    "BM25": bm25.score,
    "Dense (cosine)": dense_cos.score,
    "Dense (dot)": dense_dot.score,
    "Hybrid RRF (BM25+Dense)": lambda q: rrf_scores([bm25.score(q), dense_cos.score(q)]),
}
RERANKS = {  # name -> (stage-1 system, re-ranker)
    "BM25 → Cross-encoder": ("BM25", rerank_cross_encoder),
    "Dense → Cross-encoder": ("Dense (cosine)", rerank_cross_encoder),
    "Hybrid → Cross-encoder": ("Hybrid RRF (BM25+Dense)", rerank_cross_encoder),
    "BM25 → ColBERTv2": ("BM25", rerank_colbert),
}

runs, timings = {}, {}
for name, fn in SCORE_FNS.items():
    t0 = time.time()
    runs[name] = {qid: top_k(fn(q), DEPTH) for qid, q in zip(queries["qid"], queries["query"])}
    timings[name] = (time.time() - t0) / len(queries) * 1000
for name, (base, reranker) in RERANKS.items():
    t0 = time.time()
    runs[name] = {}
    for qid, q in zip(queries["qid"], queries["query"]):
        ranked = runs[base][qid]
        runs[name][qid] = np.concatenate([reranker(q, ranked[:STAGE1_K]), ranked[STAGE1_K:]])
    timings[name] = (time.time() - t0) / len(queries) * 1000 + timings[base]
print(pd.Series(timings, name="ms/query").round(1).to_string())
''')

# =====================================================================
# 8. Phase 4
# =====================================================================
md(r"""
## 8. Phase 4: Evaluation

### 8.1 Metrics (implemented from scratch)

Let $R$ be the set of relevant pages for a query (here $|R| = 1$) and $d_1, d_2, \dots$ the ranked list.

| Metric | Formula | Measures |
|---|---|---|
| Precision@k | $P@k = \frac{1}{k}\sum_{i\le k}\mathbb 1[d_i\in R]$ | Fraction of the first $k$ results that are relevant |
| Recall@k | $R@k = \frac{1}{|R|}\sum_{i\le k}\mathbb 1[d_i\in R]$ | Fraction of relevant pages found in the top $k$ |
| Average Precision | $AP = \frac{1}{|R|}\sum_{i:\,d_i\in R} P@i$; MAP = mean over queries | Precision at every relevant hit, i.e. the whole ranking |
| Reciprocal Rank | $RR = 1/\text{rank of first relevant}$; MRR = mean | How soon the first good answer appears |
| nDCG@k | $\frac{DCG@k}{IDCG@k}$, $DCG@k = \sum_{i\le k}\frac{rel_i}{\log_2(i+1)}$ | Position-discounted gain, normalised to [0, 1] |

**Worked example.** Ranking $[d_7, d_3, d_9, d_1, d_5]$ with $R = \{d_3\}$:

- $P@5 = 1/5 = 0.2$ and $R@5 = 1/1 = 1$;
- $RR = 1/2 = 0.5$ and $AP = P@2 / 1 = 0.5$;
- $DCG@5 = 1/\log_2 3 = 0.631$ and $IDCG = 1/\log_2 2 = 1$, so $nDCG@5 = 0.631$.

**Important consequence of single-label qrels.** With $|R| = 1$, $AP = P@\text{rank} = 1/\text{rank} = RR$, so **MAP equals MRR**. In addition, Recall@k equals the hit rate@k, i.e. whether the gold page appears in the top $k$. Identical MAP and MRR columns below are therefore expected, not a bug. All metrics are computed on rankings truncated at depth 100. A query whose gold page is not in the top 100 scores 0.
""")

code(r'''
def precision_at_k(ranked, relevant: set, k: int) -> float:
    return sum(1 for d in ranked[:k] if d in relevant) / k


def recall_at_k(ranked, relevant: set, k: int) -> float:
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant)


def average_precision(ranked, relevant: set) -> float:
    hits, total = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            hits += 1
            total += hits / i          # precision at this relevant position
    return total / len(relevant)


def reciprocal_rank(ranked, relevant: set) -> float:
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, relevant: set, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg


# Unit test = the worked example above.
ex, rel = ["d7", "d3", "d9", "d1", "d5"], {"d3"}
assert (precision_at_k(ex, rel, 5), recall_at_k(ex, rel, 5), reciprocal_rank(ex, rel),
        average_precision(ex, rel)) == (0.2, 1.0, 0.5, 0.5)
assert round(ndcg_at_k(ex, rel, 5), 3) == 0.631
''')

md(r"""
`evaluate_run` applies every metric to each query of a run and returns a per-query table. Per-query values (not just means) are needed for the significance test and for the vocabulary-mismatch analysis.
""")

code(r'''
METRIC_COLS = ["P@1", "P@5", "P@10", "R@10", "R@50", "MAP", "MRR", "nDCG@10"]


def evaluate_run(run: dict, qset: pd.DataFrame) -> pd.DataFrame:
    """Per-query metrics for one system.

    Args:
        run (dict[int, np.ndarray]): qid -> ranked pids.
        qset (pd.DataFrame): queries with qid, gold_pid, domain, gold_doc, split.

    Returns:
        pd.DataFrame: one row per query, METRIC_COLS + identifiers.
    """
    rows = []
    for qid, gold, domain, doc, split in qset[["qid", "gold_pid", "domain", "gold_doc", "split"]].itertuples(index=False):
        ranked, rel = list(run[qid]), {gold}
        rows.append({"qid": qid, "domain": domain, "gold_doc": doc, "split": split,
                     "P@1": precision_at_k(ranked, rel, 1), "P@5": precision_at_k(ranked, rel, 5),
                     "P@10": precision_at_k(ranked, rel, 10), "R@10": recall_at_k(ranked, rel, 10),
                     "R@50": recall_at_k(ranked, rel, 50), "MAP": average_precision(ranked, rel),
                     "MRR": reciprocal_rank(ranked, rel), "nDCG@10": ndcg_at_k(ranked, rel, 10)})
    return pd.DataFrame(rows)


per_query = {name: evaluate_run(run, queries) for name, run in runs.items()}
summary = pd.DataFrame({name: pq_df[METRIC_COLS].mean() for name, pq_df in per_query.items()}).T
summary["ms/query"] = pd.Series(timings)
summary.round(4).to_csv(CACHE_DIR / "summary_metrics.csv")  # persisted for the report
summary.style.format("{:.3f}").background_gradient(subset=METRIC_COLS, cmap="Greens")
''')

md(r"""
### 8.2 Before vs after re-ranking

Each row pairs a stage-1 run with its re-ranked version. "Ceiling" is the stage-1 Recall@50: the best Recall@50 any re-ranker of that list can reach.
""")

code(r'''
rows = []
for name, (base, _) in RERANKS.items():
    before, after = summary.loc[base], summary.loc[name]
    rows.append({"pipeline": name, "stage-1 R@50 (ceiling)": before["R@50"],
                 "MRR before": before["MRR"], "MRR after": after["MRR"],
                 "nDCG@10 before": before["nDCG@10"], "nDCG@10 after": after["nDCG@10"],
                 "P@1 before": before["P@1"], "P@1 after": after["P@1"],
                 "Δ nDCG@10": after["nDCG@10"] - before["nDCG@10"]})
rerank_table = pd.DataFrame(rows).set_index("pipeline")
rerank_table.round(4).to_csv(CACHE_DIR / "rerank_before_after.csv")
rerank_table.style.format("{:+.3f}", subset=["Δ nDCG@10"]).format("{:.3f}", subset=rerank_table.columns[:-1])
''')

md(r"""
### 8.3 Per-domain results

The financial (TAT-DQA) and legal/regulatory (DUDE) query sets differ in nature. TAT-DQA questions name specific line items and years over clean, born-digital pages. DUDE questions are often short and generic ("what is the date?"), over scanned pages. The table below shows nDCG@10 and MRR separately for each domain.
""")

code(r'''
by_domain = pd.concat({name: df.groupby("domain")[["nDCG@10", "MRR", "R@50"]].mean()
                       for name, df in per_query.items()}).unstack("domain")
by_domain.round(3)
''')

md(r"""
### 8.4 Statistical significance: document-clustered paired bootstrap

**Why clustered.** Several queries come from the same report and share its vocabulary and OCR quality, so they are not independent. Resampling *queries* would understate uncertainty. Instead we resample **documents** with replacement, carry all their queries along, and recompute the mean per-query difference $\Delta = \text{nDCG@10}(A) - \text{nDCG@10}(B)$. We repeat this 2,000 times and take the 2.5th and 97.5th percentiles as a 95% confidence interval.

**Example.** Suppose there are three documents with per-document mean differences of +0.10, +0.30 and −0.05, from 4, 2 and 1 queries. One bootstrap draw might pick documents {2, 2, 3}, giving $\Delta = (2\cdot0.30 + 2\cdot0.30 + 1\cdot(-0.05))/5 = 0.23$. The spread of many such draws gives the interval.
""")

code(r'''
def clustered_bootstrap(a: pd.DataFrame, b: pd.DataFrame, metric: str = "nDCG@10", n_boot: int = 2000) -> dict:
    """Paired bootstrap CI of mean(metric_a - metric_b), resampling gold documents.

    Args:
        a, b (pd.DataFrame): per-query tables of two systems (same qids, same order).
        metric (str): metric column.
        n_boot (int): bootstrap replicates.

    Returns:
        dict: mean difference, 95% CI bounds, number of documents (clusters).
    """
    rng = np.random.default_rng(SEED)
    diff = (a[metric].values - b[metric].values)
    docs = a["gold_doc"].values
    unique_docs = np.unique(docs)
    sums = pd.Series(diff).groupby(docs).sum().reindex(unique_docs).values    # per-doc sum of diffs
    counts = pd.Series(diff).groupby(docs).size().reindex(unique_docs).values  # per-doc #queries
    draws = rng.integers(0, len(unique_docs), size=(n_boot, len(unique_docs)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)  # vectorised replicate means
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"Δ mean": diff.mean(), "CI low": lo, "CI high": hi, "documents": len(unique_docs),
            "significant": not (lo <= 0 <= hi)}


comparisons = [("Dense (cosine)", "BM25"), ("Hybrid RRF (BM25+Dense)", "BM25"),
               ("Hybrid RRF (BM25+Dense)", "Dense (cosine)"), ("Hybrid → Cross-encoder", "Hybrid RRF (BM25+Dense)"),
               ("BM25 → Cross-encoder", "BM25"), ("BM25 → ColBERTv2", "BM25"), ("Dense (cosine)", "Dense (dot)")]
pd.DataFrame({f"{a}  vs  {b}": clustered_bootstrap(per_query[a], per_query[b]) for a, b in comparisons}).T
''')

md(r"""
### 8.5 Vocabulary mismatch analysis

**Definition.** The *term overlap* of a query with its gold page is the fraction of the query's processed content terms that appear on that page:

$$\text{overlap}(q) = \frac{|\,T(q)\cap T(d_{\text{gold}})\,|}{|\,T(q)\,|}$$

**Example.** The query stems are {revenu, growth, margin}, and the gold page contains `revenu` and `margin`, so overlap = 2/3 = 0.67.

BM25 can only score pages through shared terms. When overlap is low (the analyst says "profit" while the report says "net income", or OCR garbles a word), BM25 has nothing to match. We bucket queries by overlap and compare BM25 against dense retrieval in each bucket.
""")

code(r'''
def term_overlap(query: str, pid: int) -> float:
    """Fraction of query content terms present in the page (after preprocessing)."""
    q_terms = set(preprocess(query))
    return len(q_terms & set(doc_terms[pid])) / len(q_terms) if q_terms else 0.0


queries["overlap"] = [term_overlap(q, g) for q, g in zip(queries["query"], queries["gold_pid"])]
queries["overlap_bucket"] = pd.cut(queries["overlap"], [-0.01, 0.5, 0.8, 1.0],
                                   labels=["low (≤0.5)", "mid (0.5–0.8]", "high (>0.8)"])
mismatch = pd.DataFrame({name: per_query[name]["nDCG@10"].groupby(queries["overlap_bucket"].values, observed=False).mean()
                         for name in ["BM25", "Dense (cosine)", "Hybrid RRF (BM25+Dense)", "Hybrid → Cross-encoder"]})
mismatch.insert(0, "queries", queries["overlap_bucket"].value_counts().reindex(mismatch.index))
mismatch.round(3)
''')

code(r'''
fig, ax = plt.subplots(figsize=(8, 3.6))
mismatch.drop(columns="queries").plot.bar(ax=ax, rot=0)
ax.set_ylabel("nDCG@10"); ax.set_xlabel("query–gold-page term overlap")
ax.set_title("Vocabulary mismatch: lexical vs semantic retrieval by term overlap")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
''')

md(r"""
The plot shows whether BM25's disadvantage grows as term overlap falls. Next we list concrete queries where dense retrieval finds the gold page and BM25 does not (and the reverse), with the overlap of each, to explain the numbers.
""")

code(r'''
def gold_rank(run: dict, qid: int, gold: int) -> int:
    """1-based rank of the gold page in a run (DEPTH+1 if not retrieved)."""
    hits = np.where(run[qid] == gold)[0]
    return int(hits[0]) + 1 if len(hits) else DEPTH + 1


cmp = queries[["qid", "domain", "query", "gold_pid", "overlap"]].copy()
cmp["BM25 rank"] = [gold_rank(runs["BM25"], q, g) for q, g in zip(cmp["qid"], cmp["gold_pid"])]
cmp["Dense rank"] = [gold_rank(runs["Dense (cosine)"], q, g) for q, g in zip(cmp["qid"], cmp["gold_pid"])]
print("Dense wins (dense top-3, BM25 > 10):")
display(cmp[(cmp["Dense rank"] <= 3) & (cmp["BM25 rank"] > 10)].sort_values("overlap").head(6))
print("BM25 wins (BM25 top-3, dense > 10):")
display(cmp[(cmp["BM25 rank"] <= 3) & (cmp["Dense rank"] > 10)].sort_values("overlap", ascending=False).head(6))
''')

md(r"""
### 8.6 Boolean retrieval as a set-based baseline

Boolean retrieval returns an unranked set, so rank metrics do not apply. Instead we AND all content terms of each evaluation query. We then measure how often the result set is empty, how large it is, and its set recall (is the gold page inside?) and set precision ($1/|\text{set}|$ when the gold page is inside). This quantifies why ranked retrieval is needed.
""")

code(r'''
bool_rows = []
for q, gold in zip(queries["query"], queries["gold_pid"]):
    terms = sorted(set(preprocess(q)))
    hits = boolean_search(" AND ".join(terms), index) if terms else []
    bool_rows.append({"size": len(hits), "empty": len(hits) == 0, "recall": float(gold in hits),
                      "precision": (1 / len(hits)) if gold in hits else 0.0})
bool_df = pd.DataFrame(bool_rows)
print(f"conjunctive Boolean: empty result for {bool_df['empty'].mean():.0%} of queries; "
      f"median set size {bool_df['size'].median():.0f}; set recall {bool_df['recall'].mean():.3f}; "
      f"set precision {bool_df['precision'].mean():.3f}")
''')

# =====================================================================
# 9. Phase 5 multimodal
# =====================================================================
md(r"""
## 9. Phase 5: Multimodal Extension (Text + Page Image)

### 9.1 Design

| Modality | Content | Encoder (modality-specific) | Space |
|---|---|---|---|
| Text | OCR text of report, filing and legal pages | BGE-small bi-encoder (§6) | 384-d text space |
| Image | Page render: tables, earnings charts, scans | CLIP ViT-B/32 image encoder (OpenCLIP, LAION-2B) | 512-d CLIP space |
| Image regions | Charts and figures cropped with the dataset's layout boxes (§9.3b) | CLIP image encoder on each crop | 512-d CLIP space |
| Query → image | Query text | CLIP text encoder (same joint space as CLIP images) | 512-d CLIP space |

CLIP is trained contrastively on 2 billion image–caption pairs, so a text vector and an image vector of the same concept are close. At 224×224 resolution it captures **visual layout and chart/table cues** and some large text, but it cannot read small table digits. Its job here is to complement OCR text with visual evidence, not to replace it.

**Late fusion (chosen).** Each modality ranks pages independently, and the scores are combined. Min-max normalization per query brings both onto [0, 1]:

$$s_{\text{fused}}(q,d) = w\cdot\widetilde{s}_{\text{text}}(q,d) + (1-w)\cdot\widetilde{s}_{\text{img}}(q,d), \qquad \widetilde s = \frac{s - \min s}{\max s - \min s}$$

**Example.** Take text scores $[0.80, 0.60, 0.70]$, which normalise to $[1, 0, 0.5]$, and image scores $[0.20, 0.30, 0.25]$, which normalise to $[0, 1, 0.5]$. With $w = 0.7$ the fused scores are $[0.70, 0.30, 0.50]$. The weight $w$ is tuned on the **dev** split and reported on the **test** split.

**Note on early fusion.** Suppose we concatenate weighted, normalised vectors, $[\sqrt w\,a;\ \sqrt{1-w}\,b]$ for the document and $[\sqrt w\,c;\ \sqrt{1-w}\,e]$ for the query. Their dot product is $w\,a\cdot c + (1-w)\,b\cdot e$, which is exactly a weighted late fusion of raw cosines. For example, $w = 0.7$, $a\cdot c = 0.8$ and $b\cdot e = 0.3$ give $0.56 + 0.09 = 0.65$. Concatenation-style early fusion therefore adds nothing beyond late fusion unless a model is trained on the fused vector. This is why we implement late fusion.
""")

code(r'''
import open_clip

clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=DEVICE)
clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
clip_model.eval()


@torch.no_grad()
def clip_image_embeddings(paths: list, cache_file: Path, batch_size: int = 64) -> np.ndarray:
    """L2-normalised CLIP image embeddings of page thumbnails, cached to .npy.

    Args:
        paths (list[str]): thumbnail paths relative to the notebook folder.
        cache_file (Path): .npy cache.
        batch_size (int): images per forward pass.

    Returns:
        np.ndarray: (N, 512) float32.
    """
    if cache_file.exists() and len(np.load(cache_file)) == len(paths):
        return np.load(cache_file)
    out = []
    for i in range(0, len(paths), batch_size):
        batch = torch.stack([clip_preprocess(Image.open(SOLUTION_DIR / p).convert("RGB")) for p in paths[i:i + batch_size]])
        emb = clip_model.encode_image(batch.to(DEVICE))           # (B, 512)
        out.append(torch.nn.functional.normalize(emb, dim=-1).float().cpu().numpy())
    emb = np.concatenate(out)
    np.save(cache_file, emb)
    return emb


@torch.no_grad()
def clip_text_embeddings(texts: list) -> np.ndarray:
    """L2-normalised CLIP text embeddings (77-token context, truncated)."""
    emb = clip_model.encode_text(clip_tokenizer(texts).to(DEVICE))
    return torch.nn.functional.normalize(emb, dim=-1).float().cpu().numpy()


t0 = time.time()
page_img_emb = clip_image_embeddings(list(pages["thumb"]), CACHE_DIR / "clip_pages.npy")  # (N, 512)
print(f"CLIP page embeddings {page_img_emb.shape} in {time.time() - t0:.0f}s")
''')

md(r"""
### 9.2 Score matrices, fusion and dev-split tuning

We precompute a $(Q \times N)$ text-score matrix (BGE cosine) and a $(Q \times N)$ image-score matrix (CLIP text→image cosine). Each fusion weight is evaluated with one vectorised pass. We then choose $w$ on dev queries from the grid $\{0, 0.1, \dots, 1\}$ by nDCG@10. $w = 1$ is text only and $w = 0$ is image only.
""")

code(r'''
def minmax_rows(m: np.ndarray) -> np.ndarray:
    """Min-max normalise each row (query) of a score matrix to [0, 1]."""
    lo, hi = m.min(axis=1, keepdims=True), m.max(axis=1, keepdims=True)
    return (m - lo) / (hi - lo + 1e-12)


def fused_runs(text_m: np.ndarray, img_m: np.ndarray, w: float, qids) -> dict:
    """Late fusion w*text + (1-w)*image -> ranked runs (top DEPTH per query)."""
    fused = w * minmax_rows(text_m) + (1 - w) * minmax_rows(img_m)
    return {qid: top_k(row, DEPTH) for qid, row in zip(qids, fused)}


TEXT_M = np.stack([dense_cos.score(q) for q in queries["query"]])          # (Q, N)
IMG_M = clip_text_embeddings(list(queries["query"])) @ page_img_emb.T       # (Q, N)

dev, test = queries[queries["split"] == "dev"], queries[queries["split"] == "test"]
dev_idx, test_idx = dev.index.values, test.index.values
grid = []
for w in np.round(np.linspace(0, 1, 11), 1):
    run = fused_runs(TEXT_M[dev_idx], IMG_M[dev_idx], w, dev["qid"])
    grid.append({"w (text weight)": w, "dev nDCG@10": evaluate_run(run, dev)["nDCG@10"].mean()})
grid = pd.DataFrame(grid)
BEST_W = float(grid.loc[grid["dev nDCG@10"].idxmax(), "w (text weight)"])
print("selected text weight w =", BEST_W)
grid.T.round(3)
''')

code(r'''
mm_runs = {
    "Image only (CLIP)": fused_runs(TEXT_M[test_idx], IMG_M[test_idx], 0.0, test["qid"]),
    "Text only (BGE)": fused_runs(TEXT_M[test_idx], IMG_M[test_idx], 1.0, test["qid"]),
    f"Late fusion (w={BEST_W})": fused_runs(TEXT_M[test_idx], IMG_M[test_idx], BEST_W, test["qid"]),
    "RRF text+image": {qid: top_k(rrf_scores([TEXT_M[i], IMG_M[i]]), DEPTH) for qid, i in zip(test["qid"], test_idx)},
}
mm_table = pd.DataFrame({n: evaluate_run(r, test)[METRIC_COLS].mean() for n, r in mm_runs.items()}).T
mm_table.round(3)
''')

md(r"""
### 9.3 Multimodal query with chart evidence

Query: *"Find documents showing year-over-year net income trends with supporting financial chart evidence."*

The question has two parts. The **text** part (net income, year over year) is best served by OCR text. The **visual** part (chart evidence) is best served by the image encoder. The dataset's layout annotations add a structured signal: the number of `image` regions on a page, which is where charts are drawn. We show:

1. the late-fusion top 5 (tuned $w$);
2. a **visual-evidence filter**: the same fused ranking restricted to pages with at least one image region. This heuristic requires a chart-like region, but it cannot prove that the region is a net-income chart.

We judge each thumbnail manually.
""")

code(r'''
MM_QUERY = "Find documents showing year-over-year net income trends with supporting financial chart evidence."
text_s = dense_cos.score(MM_QUERY)[None, :]                            # (1, N)
img_s = clip_text_embeddings([MM_QUERY]) @ page_img_emb.T              # (1, N)
fused_s = (BEST_W * minmax_rows(text_s) + (1 - BEST_W) * minmax_rows(img_s))[0]
fused_top = top_k(fused_s, 5)
order = top_k(fused_s, N_PAGES)
chart_top = np.array([p for p in order if pages.at[p, "n_image"] > 0][:5])


def show_pages(pids, title: str, scores=None):
    """Plot page thumbnails in a row with key, layout counts and score."""
    fig, axes = plt.subplots(1, len(pids), figsize=(3.2 * len(pids), 4.6))
    for ax, pid in zip(np.atleast_1d(axes), pids):
        ax.imshow(Image.open(SOLUTION_DIR / pages.at[pid, "thumb"]))
        label = f"{pages.at[pid, 'doc'][:22]} p{pages.at[pid, 'page']}\ntables={pages.at[pid, 'n_table']} images={pages.at[pid, 'n_image']}"
        if scores is not None:
            label += f"\nfused={scores[pid]:.3f}"
        ax.set_title(label, fontsize=8); ax.axis("off")
    fig.suptitle(title, fontsize=11); plt.tight_layout(); plt.show()


show_pages(fused_top, f"Late fusion top-5 (w={BEST_W})", fused_s)
show_pages(chart_top, "Late fusion + visual-evidence filter (≥1 image region)", fused_s)
''')

code(r'''
for name, pids in [("fusion", fused_top), ("fusion+filter", chart_top)]:
    print(f"\n{name}:")
    for p in pids:
        print(f"  {pages.at[p, 'key']:45s} | {snippet(p, ['net income', 'income', 'profit'])[:120]}")
''')

md(r"""
**Reference page found by manual inspection.** We also searched the corpus directly: pages with an image region whose OCR mentions "net income/profit/earnings" (9 pages), inspected by eye. One page matches the query exactly. `lm-ericsson-telephone-company_2019#36` contains a **"Net income and EPS diluted" bar/line chart for 2017–2019**, next to text on the net income change. The cell below reports where each modality ranks this page. That shows what each modality contributes for a genuinely visual information need.
""")

code(r'''
REFERENCE_PAGE = "lm-ericsson-telephone-company_2019#36"  # manual inspection: net income chart, 2017-2019
ref_pid = KEY_TO_PID[REFERENCE_PAGE]


def rank_of(scores: np.ndarray, pid: int) -> int:
    """1-based rank of a page under a score vector (number of strictly better pages + 1)."""
    return int((scores > scores[pid]).sum()) + 1


chart_order = [p for p in order if pages.at[p, "n_image"] > 0]  # fused ranking, image pages only
print(pd.Series({
    "BM25": rank_of(bm25.score(MM_QUERY), ref_pid),
    "Text only (BGE)": rank_of(text_s[0], ref_pid),
    "Image only (CLIP)": rank_of(img_s[0], ref_pid),
    f"Late fusion (w={BEST_W})": rank_of(fused_s, ref_pid),
    "Late fusion + visual-evidence filter": chart_order.index(ref_pid) + 1,
}, name=f"rank of {REFERENCE_PAGE} (of {N_PAGES})").to_string())
show_pages([ref_pid], "Reference page (manual)", fused_s)
''')

md(r"""
### 9.3b Region-level image embeddings from layout crops

**Diagnosis.** CLIP sees a page resized to 224×224 pixels. On a dense annual-report page, the net-income chart occupies a small fraction of that input, so whole-page embeddings mostly encode "a page of text and tables". This is why the reference chart page ranked so low above.

**Fix (a second, finer image representation).** The dataset's layout annotations mark every `image` region (charts, logos, photos) with a bounding box in PDF points. We crop each region from the thumbnail and embed the crop with CLIP. A page's *region score* is its best crop:

$$s_{\text{region}}(q,d) = \max_{r\,\in\,\text{image regions}(d)} \cos\big(E_{\text{text}}(q),\,E_{\text{img}}(r)\big)$$

Pages without image regions get the lowest region score observed, i.e. 0 after min-max normalization. This is correct: a page with no figure cannot supply chart evidence.

**Coordinate example.** Take a page of $612 \times 792$ points, rendered as a thumbnail 640 px wide, so the scale is $640/612 = 1.046$ px per point. A chart box $[100, 200, 300, 350]$ maps to the pixel box $[104.6, 209.2, 313.7, 366.0]$. Crops smaller than 60×60 px (icons, logos) are skipped.
""")

code(r'''
MIN_CROP_PX = 60


def region_crops() -> tuple:
    """Crop every 'image' layout region of every corpus page from its thumbnail.

    Returns:
        tuple[list[PIL.Image.Image], np.ndarray]: crops and the pid owning each crop.

    Why: chart regions are too small to survive whole-page 224x224 resizing;
    embedding them separately gives the image modality a chart-level view.
    """
    layout_tables = []
    for d in DOMAINS:  # only metadata columns -> cheap, no image bytes decoded
        t = pq.read_table(PARQUET[d], columns=["file_name", "page", "page_size", "layouts"]).to_pandas()
        t["key"] = t["file_name"] + "#" + t["page"].astype(str)
        layout_tables.append(t[t["key"].isin(KEY_TO_PID)])
    layouts = pd.concat(layout_tables).set_index("key")
    crops, owners = [], []
    for key, row in layouts.iterrows():
        pid = KEY_TO_PID[key]
        thumb = Image.open(SOLUTION_DIR / pages.at[pid, "thumb"]).convert("RGB")
        sx, sy = thumb.width / row["page_size"][0], thumb.height / row["page_size"][1]  # px per PDF point
        for item in row["layouts"]:
            x0, y0, x1, y1 = item["bbox"]
            if item["type"] == "image" and (x1 - x0) * sx >= MIN_CROP_PX and (y1 - y0) * sy >= MIN_CROP_PX:
                crops.append(thumb.crop((x0 * sx, y0 * sy, x1 * sx, y1 * sy))); owners.append(pid)
    return crops, np.array(owners)


@torch.no_grad()
def embed_crops(crops: list, cache_file: Path, batch_size: int = 64) -> np.ndarray:
    """L2-normalised CLIP embeddings of region crops, (R, 512), cached to .npy."""
    if cache_file.exists() and len(np.load(cache_file)) == len(crops):
        return np.load(cache_file)
    out = []
    for i in range(0, len(crops), batch_size):
        batch = torch.stack([clip_preprocess(c) for c in crops[i:i + batch_size]]).to(DEVICE)
        out.append(torch.nn.functional.normalize(clip_model.encode_image(batch), dim=-1).float().cpu().numpy())
    emb = np.concatenate(out)
    np.save(cache_file, emb)
    return emb


def region_scores(query_vecs: np.ndarray) -> np.ndarray:
    """(Q, 512) CLIP query vectors -> (Q, N) page region scores (best crop per page)."""
    crop_sim = query_vecs @ region_emb.T                         # (Q, R)
    out = np.full((len(query_vecs), N_PAGES), np.nan)
    for q in range(len(query_vecs)):
        row = np.full(N_PAGES, -np.inf)
        np.maximum.at(row, region_owner, crop_sim[q])            # scatter-max crops -> pages
        row[np.isinf(row)] = crop_sim[q].min()                   # no image region -> lowest score
        out[q] = row
    return out


crops, region_owner = region_crops()
region_emb = embed_crops(crops, CACHE_DIR / "clip_regions.npy")
print(f"{len(crops)} image-region crops on {len(set(region_owner))} pages -> embeddings {region_emb.shape}")
''')

code(r'''
# Chart query: text + region-level image fusion with the dev-tuned weight.
reg_s = region_scores(clip_text_embeddings([MM_QUERY]))                     # (1, N)
fused_region = (BEST_W * minmax_rows(text_s) + (1 - BEST_W) * minmax_rows(reg_s))[0]
print(pd.Series({
    "Image only, whole page (CLIP)": rank_of(img_s[0], ref_pid),
    "Image only, regions (CLIP crops)": rank_of(reg_s[0], ref_pid),
    f"Late fusion text + whole page (w={BEST_W})": rank_of(fused_s, ref_pid),
    f"Late fusion text + regions (w={BEST_W})": rank_of(fused_region, ref_pid),
}, name=f"rank of {REFERENCE_PAGE} (of {N_PAGES})").to_string())
show_pages(top_k(fused_region, 5), f"Late fusion text + region-level image, top-5 (w={BEST_W})", fused_region)
''')

code(r'''
# Same fusion on the labelled test queries (does region evidence hurt text QA?).
REG_M = region_scores(clip_text_embeddings(list(queries["query"])))        # (Q, N)
mm_runs[f"Late fusion text + regions (w={BEST_W})"] = fused_runs(TEXT_M[test_idx], REG_M[test_idx], BEST_W, test["qid"])
mm_table = pd.DataFrame({n: evaluate_run(r, test)[METRIC_COLS].mean() for n, r in mm_runs.items()}).T
mm_table.round(4).to_csv(CACHE_DIR / "multimodal_test.csv")
mm_table.round(3)
''')

md(r"""
### 9.4 Manual judgments for the specification queries

The spec's example queries have no gold labels. We run them through the strongest text pipeline (Hybrid → Cross-encoder) and judge the top 5 by reading each page's OCR text and thumbnail. These judgments are made by the authors, not taken from the dataset.
""")

code(r'''
def hybrid_ce_top(query: str, k: int = 5) -> np.ndarray:
    """Best text pipeline for ad-hoc queries: hybrid RRF top-50 -> cross-encoder."""
    stage1 = top_k(rrf_scores([bm25.score(query), dense_cos.score(query)]), STAGE1_K)
    return rerank_cross_encoder(query, stage1)[:k]


for q in DEMO_QUERIES[:2]:
    print(f"\nQ: {q}")
    for rank, pid in enumerate(hybrid_ce_top(q), 1):
        print(f"  {rank}. {pages.at[pid, 'key']:45s} | {snippet(pid, preprocess(q))[:120]}")
''')

md(r"""
**Author judgments (R = relevant, P = partially relevant, N = not relevant), based on each page's OCR text and thumbnail:**

| Query | Rank | Page | Evidence on the page | Judgment |
|---|---|---|---|---|
| Revenue growth & operating margin guidance | 1 | spirax-sarco-engineering-plc_2019 p3 | "Reported revenue growth of 8%... Adjusted operating margin of 22.8%" (annual, no guidance) | P |
| | 2 | nortonlifelock-inc_2019 p130 | Segment revenue increases and operating margin by segment | P |
| | 3 | international-business-machines-corp_2019 p48 | Fourth-quarter 2019 revenue, gross margin and margin expansion | R |
| | 4 | international-business-machines-corp_2019 p28 | Quarter-by-quarter improvement, pre-tax margin by segment | P |
| | 5 | spirax-sarco-engineering-plc_2019 p30 | Chart "Revenue and adjusted operating profit margin" | P |
| Indemnification obligations & breach remedies | 1 | rogers-communications-inc_2019 p144 | Indemnifications for "breaches of representations and warranties" | R |
| | 2 | opentext-corporation_2019 p154 | "Guarantees and Indemnifications": customer contracts indemnifying against third-party claims | R |
| | 3 | international-business-machines-corp_2019 p113 | Covenants, events of default, indemnification provisions | R |
| | 4 | opentext-corporation_2019 p70 | Same indemnification text repeated in the MD&A (near-duplicate of rank 2) | R |
| | 5 | DUDE 1d9bea4e... p0 (court filing) | Breach of a settlement agreement and its "Default Remedies" | R |
| Net income trend with chart evidence (§9.3) | whole-page fusion top-5 | adtran p13, opentext p39, cal-maine p24, quotient p44, IBM p139 | Multi-year "Selected Financial Data" tables with net-income rows; no charts | P ×5 |
| | region fusion top-5 (§9.3b) | adtran p13 / tencent p256 / tencent p186 / adtran p12 / cal-maine p56 | Net-income table / Tencent logo only / Tencent logo only / stock-performance chart / debt note | P / N / N / P / N |

The legal query is served well: 5/5 relevant, including a DUDE court filing that BM25 alone did not rank in the top 3. For the financial query, 1/5 is fully relevant and 4/5 partly. The pages contain revenue growth and margins, but annual reports (10-K / annual report filings) rarely contain forward-looking *quarterly guidance*. This is a gap in the corpus, not a failure of ranking.
""")

# =====================================================================
# 10-12 Observations, conclusion, limitations
# =====================================================================
md(r"""
## 10. Observations and Interpretation

### 10.1 Which retrieval model performs best?

All 300 queries, depth-100 rankings (§8.1). MAP equals MRR because each query has a single relevant page.

| System | P@1 | R@10 | R@50 | MAP = MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|---|
| TF-IDF (cosine) | 0.223 | 0.570 | 0.793 | 0.342 | 0.387 | 0.8 |
| **BM25** | 0.360 | 0.710 | **0.873** | 0.488 | 0.535 | **0.2** |
| Dense BGE (cosine) | 0.223 | 0.553 | 0.733 | 0.330 | 0.377 | 0.6 |
| Dense BGE (dot) | 0.227 | 0.550 | 0.717 | 0.333 | 0.378 | 0.6 |
| Hybrid RRF (BM25 + dense) | 0.337 | 0.693 | 0.847 | 0.458 | 0.508 | 0.9 |
| **BM25 → Cross-encoder** | 0.413 | **0.757** | 0.873 | **0.533** | **0.581** | 1,041 |
| Dense → Cross-encoder | 0.403 | 0.677 | 0.733 | 0.503 | 0.542 | 1,097 |
| Hybrid → Cross-encoder | **0.417** | 0.733 | 0.847 | 0.532 | 0.575 | 1,073 |
| BM25 → ColBERTv2 | 0.383 | 0.713 | 0.873 | 0.511 | 0.553 | 39 |

1. **Best overall: two-stage BM25 → cross-encoder** (nDCG@10 0.581, MRR 0.533). Hybrid → cross-encoder is statistically tied (0.575). **Best single-stage model: BM25.** Best accuracy per millisecond: BM25 alone (0.2 ms) or BM25 → ColBERTv2 (39 ms, +0.018, not significant).
2. **BM25 beats TF-IDF by +0.148 nDCG@10.** OCR pages vary from near-empty cover pages to dense notes of several hundred words (TAT-DQA mean 487 words, DUDE 292). BM25's length normalization ($b$) and tf saturation ($k_1$) handle that; cosine TF-IDF over-rewards short pages that happen to contain a query term.
3. **BM25 beats dense retrieval by 0.159 nDCG@10** (document-clustered 95% CI [−0.204, −0.113], significant). The reasons are specific to this collection:
    - *Query construction:* TAT-DQA questions were written by annotators looking at the gold page, so 168 of 300 queries share more than 80% of their content terms with it (§8.5). Exact matching is rewarded.
    - *Discrimination inside one report:* pages of the same annual report are about the same topics. Telling "goodwill 2018 → 2019" from the neighbouring goodwill page requires exact years and line items, which rare-term idf captures and a 384-d sentence vector blurs.
    - *Domain shift:* BGE-small was trained on clean web text, not on linearised OCR tables of numbers. Word-piece tokenization of "1,234.5" also loses numeric meaning.
4. **Cosine vs dot product made no difference** (Δ = −0.002, CI includes 0). The raw BGE vectors have nearly constant length (norm 8.94–9.43, about 1% variation). With constant norms, $q\cdot p \approx \lVert q\rVert\,\lVert p\rVert\cos\theta$ is a constant multiple of the cosine. The model was trained with a normalized contrastive loss, so magnitude carries almost no signal. Example: with a query norm of 9.1 and page norms between 8.94 and 9.43, dot product equals cosine × 81.4–85.8. That is a ±3% band, too narrow to reorder pages whose cosines differ meaningfully.
5. **Hybrid RRF did not beat BM25** (−0.027, not significant). RRF weights both runs equally, so a weaker dense run dilutes a stronger lexical one. Hybrid fusion pays off when both runs are comparably strong; here it still raises recall over dense alone (R@50 0.847 vs 0.733).
6. **Re-ranking:** the cross-encoder adds +0.046 nDCG@10 over BM25 and +0.067 over hybrid (both significant), and raises P@1 from 0.36 to 0.41. Dense → cross-encoder gains the most (+0.166) but finishes lowest, because a re-ranker is capped by stage-1 recall (R@50: dense 0.733 vs BM25 0.873, §8.2). ColBERTv2 late interaction gives a smaller, non-significant gain (+0.018) at 1/26 of the cross-encoder's latency.
7. **Domain differences** (§8.3): financial queries benefit more from re-ranking (BM25 0.554 → 0.612) than legal/regulatory ones (0.496 → 0.519). Many DUDE questions are generic ("What is the date?", "What is the name of the organization?"). They are under-specified across a 1,715-page corpus, and scanned pages carry more OCR noise.

### 10.2 Vocabulary mismatch and why dense retrieval helps

- **Mismatch is the main failure mode for every model.** On low-overlap queries (≤ 50% of query terms on the gold page, 52 queries), nDCG@10 falls to 0.24 for BM25 and 0.16 for dense, against 0.67 and 0.46 on high-overlap queries. Conjunctive Boolean retrieval shows the extreme case: 54% of queries return an empty set, and the gold page is in the result for only 25.7% of queries (§8.6).
- **Where dense retrieval helps.** Dense retrieval wins on queries whose words differ from the page's wording. Examples: "business relations to related companies listed in the table" (BM25 rank > 100 → dense rank 3); "2019 year-end total non-current deferred revenue" (24 → 1); "Contingent liabilities in FY2019" (12 → 3). A contrastively trained encoder maps paraphrases ("FY2019" ↔ "year ended 31 December 2019", "related companies" ↔ "related parties") to nearby vectors, and it degrades gracefully with OCR typos because it works on sub-words, not exact tokens.
- **Why it did not win on average here.** The mismatch benefit is real but concentrated in a minority of queries, while most queries reward exact matching. So the best design is **lexical recall plus a semantic reader**. Hybrid → cross-encoder has the highest score on the low-overlap bucket (0.273 vs 0.239 for BM25): the cross-encoder resolves paraphrase *within* a candidate set that lexical matching found.

### 10.3 Multimodal retrieval

- **On the labelled questions, text dominates.** Test-split nDCG@10: text only 0.367; whole-page CLIP only 0.038 (about 15× the random baseline of ≈0.0026 nDCG@10 for one relevant page among 1,715, but far below text); late fusion with dev-tuned $w = 0.8$: 0.356; text + region fusion: 0.240. These are factoid questions about numbers in text and tables, so visual similarity adds noise. On the dev split the tuned weight gained only +0.007 over text only, and that gain did not transfer to test.
- **On the visual-intent query, region-level image evidence is the lever.** Rank of the manually identified net-income chart page (`lm-ericsson-telephone-company_2019#36`) among 1,715 pages:

| Representation | Rank |
|---|---|
| BGE text only | 430 |
| CLIP whole page | 431 |
| Late fusion, text + whole page | 344 |
| BM25 | 47 |
| Fusion + layout filter (≥ 1 image region) | 44 |
| CLIP on layout crops (region level) | 43 |
| **Late fusion, text + regions** | **35** |

- **Interpretation.** The embedding must match the *granularity* of the evidence. A chart that occupies a small part of a page disappears in a 224×224 whole-page embedding, but fills the whole crop. Region crops also bring false positives: Tencent's penguin logo is an "image" region and scores high for "chart". A production system would use a layout detector that separates *chart* from *logo/photo*, plus a document-native visual retriever (ColPali/ColQwen-style).
- **Design conclusion: route by query intent.** Visual evidence helps queries that ask for it ("chart evidence") and hurts plain factoid questions. A query classifier that switches between text-only and text + region fusion would get the best of both.

### 10.4 Engineering relevance

The cost and accuracy profile maps directly onto a production RAG or enterprise-search stack:

- BM25 (sub-millisecond, an inverted index in Elasticsearch/OpenSearch) as high-recall stage 1;
- a cross-encoder on GPU for the top 50 (≈1 s on a laptop GPU; batching and distillation make it production-viable);
- dense or hybrid retrieval where users paraphrase heavily;
- multimodal evidence only for visual-intent queries.

Measuring stage-1 Recall@50 separately is the key operational metric: it is the ceiling for everything downstream, including the LLM in a RAG system.
""")

md(r"""
## 11. Conclusion

We built a financial and legal page-level search engine over 1,715 OCR'd pages (30 annual reports from TAT-DQA, 100 legal/regulatory documents from DUDE) and evaluated it on 300 labelled queries.

- **Classical IR:** a from-scratch pipeline (normalization, possessive stripping, stopwords, Porter stemming) with inverted and positional indexes. It supports Boolean AND/OR/NOT with linear postings merges, exact phrase search (54 pages contain "consolidated statements of cash flows"), TF-IDF and BM25. Our BM25 matches `rank_bm25` to $10^{-15}$.
- **Best model:** BM25 → cross-encoder (nDCG@10 0.581, MRR 0.533, P@1 0.413). BM25 is the strongest and fastest single-stage model on this lexically rich corpus. Cross-encoder re-ranking gives a significant +0.046, bounded by stage-1 Recall@50 = 0.873.
- **Dense retrieval:** an off-the-shelf BGE-small bi-encoder underperforms BM25 here (−0.159, significant) because queries are lexically aligned with their pages and pages within a report are topically near-identical. Yet it recovers specific paraphrase queries that BM25 misses. Cosine and dot product are equivalent for this model because its vector norms are nearly constant.
- **Multimodal:** whole-page CLIP adds little for text questions. Region-level CLIP embeddings from layout crops, late-fused with text, lift the true net-income chart page from rank 344 to 35 for the visual-evidence query. Multimodal fusion should therefore be applied according to query intent.
""")

md(r"""
## 12. Limitations and Possible Improvements

**Limitations**

1. **Single, incomplete relevance labels.** Each query has one gold page. Other pages that also answer it count as non-relevant, so all metrics are lower bounds and MAP equals MRR.
2. **Scale.** 1,715 pages, 130 documents and 300 queries (103 independent source documents for the bootstrap). Fusion weights were tuned on only 73 development queries, and the confidence intervals reflect this.
3. **OCR.** Table structure is linearised and digits can be misread, especially on scanned DUDE pages (7 pages yielded almost no text). Every text model inherits these errors.
4. **No domain adaptation.** BGE, the cross-encoder and ColBERTv2 are used off the shelf (trained on MS MARCO-style web data), not on financial or legal text.
5. **Image modality.** CLIP at 224 px cannot read small text. The region crops rely on the dataset's layout boxes, which do not distinguish charts from logos. Only one visual-intent query has a manually verified reference page.
6. **ColBERT** is used only as a re-ranker of the BM25 top 50, without a full compressed (PLAID) index.

**Possible improvements (in priority order)**

1. **Fine-tune the bi-encoder and cross-encoder on MMDocIR training pairs.** The annotation files already provide (query, positive page, hard negative) triples, which suits contrastive fine-tuning directly. This attacks the domain-shift cause of the dense gap.
2. **Table-aware chunking and number normalization.** Keep each table row together with its header ("Net income | 2019 | 2018"), and index numbers in canonical form, so that year and line-item matching survives chunking.
3. **Query-intent routing** between text-only and text + visual fusion, plus a learned fusion or learning-to-rank layer instead of a single global weight.
4. **Document-native visual retrieval** (ColPali/ColQwen2 late interaction over page patches) on a larger GPU, and a layout detector that labels *chart* vs *logo*.
5. **Scale-out:** an ANN index (FAISS HNSW/IVF-PQ) for dense vectors, an inverted index in OpenSearch, and cross-encoder distillation to meet sub-200 ms latency.
""")

md(r"""
## References

1. K. Dong et al., *MMDocIR: Benchmarking Multi-Modal Retrieval for Long Documents*, arXiv:2501.08828, 2025.
2. S. Robertson and H. Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, Foundations and Trends in IR, 2009.
3. C. Manning, P. Raghavan and H. Schütze, *Introduction to Information Retrieval*, Cambridge University Press, 2008 (Boolean retrieval, inverted/positional indexes, tf-idf, evaluation).
4. N. Reimers and I. Gurevych, *Sentence-BERT*, EMNLP 2019; S. Xiao et al., *C-Pack: Packaged Resources to Advance General Chinese Embedding* (BGE), 2023.
5. V. Karpukhin et al., *Dense Passage Retrieval for Open-Domain QA*, EMNLP 2020.
6. O. Khattab and M. Zaharia, *ColBERT*, SIGIR 2020; K. Santhanam et al., *ColBERTv2*, NAACL 2022.
7. R. Nogueira and K. Cho, *Passage Re-ranking with BERT*, 2019.
8. G. Cormack, C. Clarke and S. Büttcher, *Reciprocal Rank Fusion*, SIGIR 2009.
9. A. Radford et al., *CLIP*, ICML 2021; M. Cherti et al., *Reproducible Scaling Laws for Contrastive Language-Image Learning* (OpenCLIP), CVPR 2023.
10. M. Faysse et al., *ColPali: Efficient Document Retrieval with Vision Language Models*, 2024.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = CELLS
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, sys.argv[1])
print(f"wrote {len(CELLS)} cells -> {sys.argv[1]}")
