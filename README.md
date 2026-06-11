# Biomedical Disease NER — Tokenization & Embedding Comparison

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.35-yellow)](https://huggingface.co/transformers/)
[![Dataset](https://img.shields.io/badge/Dataset-BC5CDR-green)](https://biocreative.bioinformatics.udel.edu/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

A systematic study of **15 tokenizer × embedding combinations** for Disease Named Entity Recognition (NER) on the BC5CDR biomedical corpus, using a BiLSTM-CRF sequence tagger.

> **Course:** CSC4182 — Natural Language Processing | Semester II, 2024/25
> **Assignment:** Programming Assignment 01

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
  - [Tokenizers](#tokenizers)
  - [Embeddings](#embeddings)
  - [Model Architecture](#model-architecture--bilstm-crf)
  - [Training Protocol](#training-protocol)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [License](#license)

---

## Overview

This project benchmarks how different **tokenization strategies** and **word embedding methods** affect performance on biomedical disease NER, using BIO-tagged data from the **BC5CDR** corpus (1,500 annotated PubMed abstracts). Each of the 3 tokenizers is paired with each of the 5 embedding types, giving **15 pipeline combinations**, all trained with an identical BiLSTM-CRF architecture for a fair comparison.

## Dataset

The BC5CDR corpus uses a 3-column tab-separated BIO format:

```
<index>\t<token>\t<tag>
```

with blank lines separating sentences. Tags follow the BIO scheme: `O`, `B-Disease`, `I-Disease`.

![Dataset exploration: tag distribution, sentence length, top disease tokens](Results/image.png)

## Methodology

### Tokenizers

| Tokenizer | Granularity | Key property |
|---|---|---|
| **Whitespace** | Word-level | Baseline; no linguistic processing |
| **NLTK** | Word-level | Handles punctuation and contractions |
| **BPE / WordPiece** | Subword-level | BERT vocabulary; OOV-free |

When a tokenizer splits a token into sub-pieces, BIO tags are propagated — `B-Disease` on the first sub-piece, `I-Disease` on subsequent sub-pieces.

### Embeddings

| Embedding | Type | Dimension | Training |
|---|---|---|---|
| **Word2Vec** | Static | 100 | Trained on BC5CDR corpus (domain-adapted) |
| **GloVe** | Static | 100 | Pretrained on Wikipedia + Gigaword (via gensim) |
| **FastText** | Static + subword | 100 | Trained on BC5CDR corpus |
| **ELMo** | Contextual | 1024 | Pretrained bidirectional LM |
| **BERT** | Contextual | 768 | Pretrained Transformer (feature extraction) |

BERT and ELMo embeddings are pre-computed (frozen) for every token before training, so the BiLSTM-CRF receives a fixed-size vector regardless of embedding type — keeping the comparison fair.

### Model Architecture — BiLSTM-CRF

```
Input tokens
    │
    ▼
Embedding layer  (static: nn.Embedding | contextual: pre-computed tensor)
    │
    ▼
Dropout (p = 0.3)
    │
    ▼
BiLSTM  (2 layers, hidden = 256, bidirectional → 512)
    │
    ▼
Dropout (p = 0.3)
    │
    ▼
Linear  (512 → n_tags)   ← emission scores
    │
    ▼
CRF / Softmax            ← tag sequence
```

A CRF output layer models inter-label dependencies (e.g. `I-Disease` can only follow `B-Disease` or `I-Disease`), reducing structurally invalid predictions compared to per-token Softmax.

### Training Protocol

Each of the 15 combinations follows the same protocol:

1. Re-tokenize train/val/test splits with the chosen tokenizer
2. Build or load embeddings on the training vocabulary
3. Train BiLSTM-CRF for up to 20 epochs with early stopping (patience = 4)
4. Report test-set Precision, Recall, and F1

## Results

| | Pipeline | Precision | Recall | F1 |
|---|---|---|---|---|
| 🏆 Best | BERT + NLTK | 0.8013 | 0.7950 | **0.7981** |
| ⚠️ Worst | Word2Vec + Whitespace | 0.4645 | 0.7570 | 0.5757 |

**Mean F1 across all 15 combinations:** 0.7392 ± 0.0643

**Embedding ranking (mean F1):**

| Rank | Embedding | Mean F1 |
|---|---|---|
| 1 | ELMo | 0.7735 |
| 2 | BERT | 0.7717 |
| 3 | GloVe | 0.7657 |
| 4 | FastText | 0.7412 |
| 5 | Word2Vec | 0.6442 |

**Tokenizer ranking (mean F1):**

| Rank | Tokenizer | Mean F1 |
|---|---|---|
| 1 | BPE / WordPiece | 0.7433 |
| 2 | NLTK | 0.7421 |
| 3 | Whitespace | 0.7323 |

**Key takeaway:** Contextual embeddings (ELMo, BERT) consistently outperform static embeddings, with Word2Vec lagging significantly behind. Tokenization choice has a smaller but consistent effect, with subword (BPE/WordPiece) tokenization performing best overall.

![Training curves and validation F1 for the top-5 pipelines](Results/image1.png)

For full per-combination results and discussion, see [`NLP_Report.pdf`](NLP_Report.pdf).

## Repository Structure

```
.
├── NLP-Pipeline.ipynb   # Full pipeline: data loading, tokenization, embeddings, training, evaluation
├── NLP_Report.pdf       # Written report and analysis of results
├── data/                # BC5CDR train/val/test splits (BIO tagged)
├── Results/             # Output figures (EDA plots, training curves)
└── requirements.txt     # Python dependencies
```

## Setup

```bash
git clone https://github.com/sanujiweerasinghe/NLP-NER-pipeline.git
cd NLP-NER-pipeline
pip install -r requirements.txt
```

Then open `NLP-Pipeline.ipynb` in Jupyter and run the cells sequentially.

> **Note:** ELMo support (via AllenNLP) is optional and commented out in `requirements.txt` due to its heavy install footprint.

## License

This project is licensed under the terms of the [MIT License](LICENSE).
