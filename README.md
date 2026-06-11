# NLP NER Pipeline — Biomedical Disease NER on BC5CDR

**Course:** CSC4182 — Natural Language Processing | Semester II, 2024/25
**Assignment:** Programming Assignment 01
**Task:** Disease Named Entity Recognition using BIO tagging
**Dataset:** [BC5CDR](https://biocreative.bioinformatics.udel.edu/) — 1,500 annotated PubMed abstracts

## Overview

This project compares different **tokenization** and **embedding** strategies for biomedical disease NER, using a BiLSTM-CRF sequence tagger. A total of **15 pipeline combinations** are trained and evaluated.

### Experimental Design

| Pipeline Stage | Methods Compared |
|---|---|
| **Tokenization** | Whitespace · NLTK `word_tokenize` · HuggingFace BPE/WordPiece |
| **Embeddings** | Word2Vec · GloVe · FastText · ELMo · BERT |
| **Sequence Model** | BiLSTM-CRF |

### Tokenizers

| Tokenizer | Granularity | Key property |
|---|---|---|
| **Whitespace** | Word-level | Baseline; no linguistic processing |
| **NLTK** | Word-level | Handles punctuation and contractions |
| **BPE / WordPiece** | Subword-level | BERT vocabulary; OOV-free |

When a tokenizer splits a token into sub-pieces, BIO tags are propagated (`B-Disease` on the first sub-piece, `I-Disease` on subsequent sub-pieces).

### Embeddings

| Embedding | Type | Dimension | Training |
|---|---|---|---|
| **Word2Vec** | Static | 100 | Trained on BC5CDR corpus (domain-adapted) |
| **GloVe** | Static | 100 | Pretrained on Wikipedia + Gigaword (via gensim) |
| **FastText** | Static + subword | 100 | Trained on BC5CDR corpus |
| **ELMo** | Contextual | 1024 | Pretrained bidirectional LM |
| **BERT** | Contextual | 768 | Pretrained Transformer (feature extraction) |

BERT and ELMo embeddings are pre-computed (frozen) for all tokens before training, keeping the comparison fair.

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
1. Re-tokenize train/val/test with the chosen tokenizer
2. Build or load embeddings on the training vocabulary
3. Train BiLSTM-CRF for up to 20 epochs with early stopping (patience = 4)
4. Report test-set Precision, Recall, and F1

## Repository Structure

```
.
├── NLP-Pipeline.ipynb   # Full pipeline: data loading, tokenization, embeddings, training, evaluation
├── NLP_Report.pdf       # Written report and analysis of results
├── data/                # BC5CDR train/val/test splits (BIO tagged)
├── Results/             # Output plots/figures
└── requirements.txt     # Python dependencies
```

## Setup

```bash
pip install -r requirements.txt
```

ELMo support (via AllenNLP) is optional and commented out in `requirements.txt` due to its heavy install footprint.

## Dataset Format

The BC5CDR corpus uses a 3-column tab-separated BIO format:

```
<index>\t<token>\t<tag>
```

with blank lines separating sentences.
