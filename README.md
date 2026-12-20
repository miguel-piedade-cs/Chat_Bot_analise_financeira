# DocMind: RAG Assistant for the Brazilian Stock Market

🇧🇷 [Leia em português](README.pt-BR.md)

[![Tests](https://github.com/miguel-piedade-cs/Chat_Bot_analise_financeira/actions/workflows/tests.yml/badge.svg)](https://github.com/miguel-piedade-cs/Chat_Bot_analise_financeira/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/miguel-piedade-cs/Chat_Bot_analise_financeira/blob/main/notebooks/CKP02_DocMind_RAG.ipynb)

An educational chatbot that answers questions about **stock analysis and the Brazilian capital markets**, grounding every answer in official documents from the Brazilian securities regulator (CVM) and citing the exact passages it used.

Built with Python, LangChain, ChromaDB, Ollama, RAGAS and Gradio.

> **Disclaimer:** this project is for educational purposes only. It does not provide real-time quotes, personalized investment recommendations or any guarantee of returns.

---

## Overview

DocMind (the assistant persona inside the app is called **AnalistaBot**) is aimed at students and beginner investors who want to understand financial instruments, risks and investor-protection mechanisms. It uses Retrieval-Augmented Generation (RAG): instead of answering from the model's memory alone, it retrieves relevant passages from a curated document base and generates an answer based only on them.

Beyond the chatbot itself, the project is a small **measurement exercise**: two chunking strategies are compared with an automated evaluation framework (RAGAS), every run's raw scores are versioned in `resultados/`, and the variation between runs is reported instead of hidden.

The pipeline is split into reusable modules. The function `app.rag.buscar(consulta)` exposes retrieval so it can be plugged into an agent as a tool.

## Features

- **Grounded answers with citations**: every response cites chunk IDs (e.g. `[512_000191]`) that map to file, page and official URL. Answers citing a chunk that was not retrieved are rejected.
- **Metadata filtering**: restrict retrieval by document category using ChromaDB `where` filters.
- **Optional reranking**: reorders retrieved passages with the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Gradio interface**: a RAG tab (answers with sources), a conversational tab with session memory (about 1,200 tokens) and a structured-output tab.
- **Structured outputs**: Pydantic schemas for validation and provenance tracking.
- **Evaluated with RAGAS**: chunking strategies compared on faithfulness and answer relevancy.
- **Offline test suite**: 15 pytest tests that run without API keys or paid calls (see [Tests](#tests)).

## Knowledge base

Five public CVM publications, stored in `data/documentos/`:

| Document | Topic |
|---|---|
| Day Trade | Short-term trading and its risks |
| BDR | Brazilian Depositary Receipts |
| MRP | Loss compensation mechanism (Mecanismo de Ressarcimento de Prejuízos) |
| Suitability | Matching products to the investor's profile |
| Investidor 60+ | Education and protection for senior investors |

Together they total **160 pages (152 with extractable text)**. Titles, categories and official source links are listed in `data/fontes.json`; SHA-256 hashes of the PDFs are recorded in `resultados/verificacao_entrega.json`.

## Architecture

```text
PDF / TXT / MD documents
        ↓ load
Text extraction + metadata
        ↓ split
RecursiveCharacterTextSplitter
        ↓ embed
nomic-embed-text (Ollama, local)
        ↓ store
ChromaDB (persistent, local)
        ↓ retrieve
Semantic search + optional metadata filter (+ optional reranking)
        ↓ generate
Gemma 4 via Ollama Cloud (temperature = 0)
        ↓
Grounded answer with source citations
```

- **Ingestion and preparation:** `app/documentos.py`
- **Indexing, retrieval and generation:** `app/rag.py`
- **Evaluation:** `app/evaluation.py`
- **Splitter separators:** `["\n\n", "\n", ". ", " ", ""]`
- **Vector store:** `chromadb.PersistentClient`, with one collection per chunking setup (`analise_de_acoes_chunk_256`, `analise_de_acoes_chunk_512`)
- **Embeddings:** `nomic-embed-text` (768 dimensions), run locally through Ollama
- **Generation:** Gemma 4 through Ollama Cloud. The model is configured as `gemma4:cloud`; when the app calls the cloud API directly it uses the remote identifier `gemma4:31b` (this is the name printed in the notebook).

## Chunking experiment and evaluation

Two chunking configurations were compared, both with 12.5% overlap, using the same six test questions (`data/perguntas_teste.json`). Answers were scored with [RAGAS](https://docs.ragas.io/) on:

- **Faithfulness**: how well the answer is supported by the retrieved context
- **Answer relevancy**: how well the answer addresses the question

| Config | `chunk_size` | `chunk_overlap` | Chunks |
|---|---:|---:|---:|
| A | 256 | 32 | 835 |
| **B (selected)** | **512** | **64** | **448** |

Selection rule: highest mean faithfulness, with answer relevancy as the tiebreaker. All runs were done **without reranking** to isolate the effect of chunk size.

### Results across runs

RAGAS uses an LLM as the judge, so scores change from one execution to the next even with `temperature = 0`. Three independent runs are kept in the repository:

| Run | Where the raw data lives | Faithfulness 256 | Faithfulness 512 | Relevancy 256 | Relevancy 512 |
|---|---|---:|---:|---:|---:|
| Reference run (2026-10-09) | `resultados/` | 0.8958 | **0.9237** | 0.8486 | **0.8964** |
| Notebook run (Colab) | outputs of `notebooks/CKP02_DocMind_RAG.ipynb` | 0.8427 | **0.9220** | 0.8705 | **0.8976** |
| Initial run | `resultados/experimento_inicial/` | 0.7952 | **0.8913** | **0.8606** | 0.7288 |

**Takeaways**

- Config B (512/64) had the higher mean faithfulness in all three runs, so the selection is stable.
- Answer relevancy is noisier: in the initial run one 512 answer received a relevancy score of 0.0, which pulled that mean down and made 256 win on this metric in that run.
- With only six questions, differences of a few hundredths are within run-to-run variation and should be read as indicative.

Files in `resultados/` (reference run):

- `ragas_comparacao.csv`: per-question metrics for each configuration (12 rows)
- `ragas_medias.csv`: mean metrics per configuration
- `resumo_avaliacao.md`: summary of the experiment
- `evidencias_respostas.json`: answers, retrieved contexts and sources
- `configuracao_vencedora.json`: selected configuration
- `verificacao_entrega.json`: automated consistency checks (document count, pages, RAGAS rows, citation validity)

## Getting started

**Requirements:** Python 3.11 or 3.12, [Ollama](https://ollama.com/) installed, internet access for the cloud model, and a valid `OLLAMA_API_KEY`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OLLAMA_API_KEY` in `.env` (never commit this file), then pull the embedding model:

```powershell
ollama pull nomic-embed-text
```

Run the pipeline:

```powershell
python -m scripts.baixar_fontes   # optional: download the source PDFs
python -m scripts.indexar         # build the vector index
python -m scripts.avaliar         # run the RAGAS evaluation
python -m app.main                # launch the Gradio app
```

The interface is served at http://127.0.0.1:7860. The PDFs in `data/documentos/` can be reused without downloading them again.

To enable reranking (installs PyTorch, a large download):

```powershell
pip install -r requirements-rerank.txt
```

Then set `RAG_RERANK=1` in `.env` or tick the checkbox in the interface.

## Tests

```powershell
python -m pytest -q
```

The suite needs no API key and makes no network calls to the model. It covers:

- project structure: Python syntax, chunking parameters (overlap between 10% and 15%), source manifest with official URLs, test questions, valid notebook
- Pydantic validators (empty fields, missing source URLs)
- indexing, caching and metadata filtering in ChromaDB, using deterministic fake embeddings
- citation checking: answers that cite non-retrieved chunks, or no chunk at all, are rejected
- the Gradio interface builds and the RAGAS module imports

The same suite runs on every push through GitHub Actions (`.github/workflows/tests.yml`).

## Notebook

`notebooks/CKP02_DocMind_RAG.ipynb` reproduces the full pipeline, from indexing to the RAGAS comparison. Click the **Open in Colab** badge at the top, add `OLLAMA_API_KEY` under Colab **Secrets**, and run all cells; the first cell clones this repository. It can also be executed locally from the project root with `python -m scripts.executar_notebook`.

The notebook, code comments and the chatbot's answers are in Portuguese, since the source documents are Brazilian.

## Adding your own documents

1. Put a text-based PDF, TXT or Markdown (UTF-8) file in `data/documentos/`.
2. Register it in `data/fontes.json` with `arquivo`, `titulo`, `url`, `tipo`, `data`, `categoria` and `instituicao`.
3. Run `python -m scripts.indexar` to update the index.
4. If the knowledge base changed, review the test questions and re-run `python -m scripts.avaliar`.

Scanned-only PDFs need OCR before ingestion.

## Limitations

- Answers are limited to the five indexed documents and may not cover other topics.
- The evaluation uses only six questions, so the metrics are indicative, not definitive.
- The same model family (Gemma 4) generates the answers and acts as the RAGAS judge, which can bias scores upward.
- Some publications describe rules in force at their publication date; current regulation should be checked.
- In the RAG tab, each query should be self-contained, since context comes from the documents rather than from chat history.

## Roadmap

- Expose `app.rag.buscar` as a tool in an agent workflow
- Expand the document base and the evaluation question set
- Use a different model as the RAGAS judge and report averages over several runs

## About

Developed by **Miguel Piedade** ([@miguel-piedade-cs](https://github.com/miguel-piedade-cs)) as part of the Computer Science program at FIAP (São Paulo, Brazil).
