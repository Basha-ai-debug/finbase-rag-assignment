# FinBase Customer Support Assistant

A small Retrieval-Augmented Generation (RAG) application for answering questions from the six supplied FinBase policy PDFs. It displays source citations, abstains when retrieval does not find relevant policy text, and includes a repeatable evaluation script.

## Features

- Extracts and cleans PDF text, retaining document, page, and section metadata.
- Splits sections into chunks of at most 1,800 characters with 200 characters of overlap.
- Embeds chunks with FastEmbed's ONNX Runtime implementation of `sentence-transformers/all-MiniLM-L6-v2` and persists vectors in ChromaDB.
- Combines cosine-similarity and TF-IDF retrieval using reciprocal-rank fusion; follow-up wording receives extra ranking weight.
- Shows source excerpts and page/section citations in a browser interface.
- Uses a conservative retrieval threshold to abstain instead of answering from unrelated sources.
- Runs without an LLM key using a local, extractive answer mode. An OpenAI-compatible chat-completions endpoint can be configured for concise generated answers.
- Includes an eight-question evaluation set covering all six PDFs and an unsupported question.

## Architecture

```text
data/sample_*.pdf
  -> PyMuPDF extraction and text cleanup
  -> section/page-aware overlapping chunks (chunks.json)
  -> MiniLM embeddings -> persistent ChromaDB
                                  \
Question -> MiniLM dense search + TF-IDF search -> reciprocal-rank fusion
                                                    -> relevance gate
                                                    -> extractive answer or configured LLM
                                                    -> answer + source/page citations
```

The persistent Chroma collection is rebuilt automatically when the chunk corpus or embedding backend changes. The first run downloads the ONNX embedding model if it is not already cached.

## Setup (Windows PowerShell)

Python 3.10 or newer is required. From the project directory:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python chunk_docs.py
Copy-Item .env.example .env
uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

On the first server start, the embedding model is loaded and the vector index is created. Keep the process running while using the app.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_API_KEY` | blank | Optional API key. Leave blank for local extractive answers. |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL for an OpenAI-compatible chat-completions API. |
| `LLM_MODEL` | `gpt-4o-mini` | Model name accepted by the configured endpoint. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | FastEmbed-compatible text embedding model. |
| `CHUNKS_PATH` | `chunks.json` | Path to the generated chunk JSON file. |
| `CHROMA_PATH` | `chroma_db` | Persistent local ChromaDB directory. |

Copy `.env.example` to `.env` and set `LLM_API_KEY` only if you want generated answers. Keep `.env` private; it is excluded from Git. When an LLM endpoint is configured, questions and retrieved document excerpts are sent to that endpoint. Provider/network/response errors are shown explicitly rather than silently switching answer modes.

## API

### `POST /api/chat`

Request:

```json
{
  "question": "What additional interest rate do senior citizens receive on fixed deposits?",
  "history": []
}
```

`history` is optional and accepts up to eight `{ "role": "user" | "assistant", "content": "..." }` messages.

Response:

```json
{
  "answer": "… [1]",
  "sources": [
    {
      "citation": 1,
      "source": "sample_1.pdf",
      "page": 1,
      "section": "Section 1: …",
      "excerpt": "…",
      "dense_similarity": 0.71,
      "lexical_score": 0.12
    }
  ],
  "mode": "extractive",
  "abstained": false
}
```

`mode` is `extractive`, `llm`, or `abstain`. Unsupported questions return an explicit answer with `abstained: true` and no source citations.

## Evaluation

Run:

```powershell
python evaluate.py
python -m unittest discover -s tests -v
```

The evaluation reports:

- **Retrieval hit@5** and **mean reciprocal rank** against the expected source PDF.
- **Answer fact-term coverage** against hand-selected answer terms in the evaluation set.
- **Answer/evidence token overlap** as a lightweight groundedness proxy.
- **Source citation accuracy@3** against the expected PDF.
- **Abstention accuracy** on the included unsupported question.

These are small-set automated checks, not a substitute for human grading. Token overlap and fact-term coverage are proxies; they do not establish factual correctness or entailment. Expand the evaluation set and manually review answer/citation pairs before production use.

Current local extractive-mode baseline on the included eight-question set: retrieval hit@5 **1.00**, MRR **1.00**, answer fact-term coverage **1.00**, answer/evidence token overlap **1.00**, source citation accuracy@3 **1.00**, and abstention accuracy **1.00**. These scores are specific to this tiny, curated set and should not be interpreted as production-quality guarantees.

## Deploy to Render

The repository includes a `render.yaml` Blueprint for a free demo deployment:

1. Push the project to GitHub.
2. In Render, choose **New → Blueprint**, connect this repository, and deploy the `render.yaml` configuration.
3. Wait for the first build and model/index initialization, then open the generated `onrender.com` URL.

The Blueprint uses FastEmbed with ONNX Runtime to avoid PyTorch's memory overhead on Render's free CPU service. The first startup downloads the embedding model and builds the Chroma index. Render's free service can sleep when idle and has ephemeral storage, so a restart may rebuild the index. This public demo has no authentication: do not enter personal, account, or other sensitive information.

## Design choices and limitations

- **Embeddings:** FastEmbed runs the compact MiniLM model through ONNX Runtime, avoiding PyTorch while keeping questions local.
- **Retrieval:** Dense search handles paraphrases; TF-IDF provides a lexical signal for policy terms, amounts, and identifiers. Reciprocal-rank fusion combines both rankings. For follow-ups, the current wording receives a 3x contribution so the previous question does not drown out the new intent.
- **Grounding:** The generator is instructed to answer only from retrieved excerpts and cite excerpt numbers. Retrieval below the configured relevance threshold is rejected before generation.
- **Abstention gate:** At least 60% of the query's non-generic terms must appear in a candidate chunk, alongside either a dense cosine similarity of 0.22 or a TF-IDF score of 0.08. These are initial, corpus-specific thresholds, not calibrated production values.
- **Fallback:** Without an API key, the app selects relevant sentences directly from the retrieved source chunks; it does not pretend to be a generative LLM.
- **Evaluation:** This sample set is intentionally small. Retrieval thresholds and automated metrics need broader, human-reviewed calibration for real financial support.
- **Deployment:** The Render Blueprint targets a free demo. Persistent storage improves startup after restarts; an LLM provider key is optional and is not configured by default.

## Five-minute walkthrough outline

1. **Problem and architecture (45 sec):** show the six policy PDFs and the ingestion-to-answer flow.
2. **Preprocessing and retrieval (75 sec):** explain symbol cleanup, page/section metadata, overlapping chunks, MiniLM vectors, TF-IDF, and reciprocal-rank fusion.
3. **Prompt and safety (60 sec):** show citations, the retrieval relevance gate, the unsupported-question abstention, and local extractive mode versus configured LLM mode.
4. **Evaluation (60 sec):** run `python evaluate.py`, describe hit@5/MRR, fact-term coverage, citation accuracy, and limitations of overlap proxies.
5. **Demo and trade-offs (60 sec):** ask one supported and one unsupported question, inspect citations, then mention persistent hosting, wider human-reviewed tests, and calibration as next steps.
