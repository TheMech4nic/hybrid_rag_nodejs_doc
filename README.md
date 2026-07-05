# Hybrid RAG — Chainlit chat over Node/Express docs

A self-contained **hybrid Retrieval-Augmented Generation** chat app. One file
(`app.py`) runs the whole pipeline: dense + sparse retrieval, cross-encoder
rerank, and token-streamed generation, wrapped in a [Chainlit](https://chainlit.io)
UI. No import from `main.py`, no HTTP hop to a separate service.

This is a **learning project** for understanding how hybrid RAG actually fits
together end to end.

---

## What it does

1. **Embed the query** two ways — a dense semantic vector (OpenAI
   `text-embedding-3-small`) and a sparse BM25 keyword vector (`Qdrant/bm25`).
2. **Retrieve** candidate chunks from Qdrant. In `hybrid` mode both vectors are
   searched and fused with **Reciprocal Rank Fusion (RRF)**; in `dense` mode
   only the semantic vector is used.
3. **Rerank** the overfetched candidates with a Cohere-compatible cross-encoder
   (`cohere/rerank-4-fast`) and keep the top-k best.
4. **Generate** an answer, streamed token-by-token, grounded strictly in the
   retrieved context with `[n]` citations.
5. **Show references** — a clean reference section under each answer with the
   source heading, retrieval latency, and relevance score.

---

## Architecture

```
query
  │
  ├─ dense embed  (text-embedding-3-small) ─┐
  ├─ sparse embed (Qdrant/bm25) ────────────┤
  │                                         ▼
  │                                   Qdrant search
  │                                   (RRF fusion in hybrid mode)
  │                                         │
  │                                overfetch N candidates
  │                                         ▼
  │                              cross-encoder rerank ─► top_k
  │                                         │
  └────────────► LLM (gpt-4o-mini) ◄────────┘  context + question
                        │
                  streamed answer + references
```

---

## Setup

Requires Python 3.12+, a running **Qdrant** instance, and an **OpenRouter** key.

```bash
uv sync                       # or: pip install -e .
cp .env.example .env          # then fill in OPENROUTER_API_KEY
```

### Hybrid mode: migrate the collection first

Hybrid retrieval needs **named** `dense`/`sparse` vectors. The original
collection has a single unnamed dense vector, so Qdrant `400`s on hybrid
prefetch against it. Run the migration once (no re-embedding — it copies the
existing dense vectors and adds BM25 sparse vectors):

```bash
python add_sparse.py
```

This produces `node_doc_collection_hybrid`.

### Run

```bash
chainlit run app.py -w
```

Open the UI, adjust **top_k** in the settings panel, and ask questions about the
indexed Node/Express docs.

---

## Configuration

Set via `.env` (loaded by `python-dotenv`). `RETRIEVAL_MODE` is set in code
(`app.py`) — flip it to `dense` there to skip sparse/BM25 entirely.

| Var | Default | Purpose |
|-----|---------|---------|
| `OPENROUTER_API_KEY` | — (required) | Embedding + generation + rerank key |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `QDRANT_COLLECTION` | mode-dependent¹ | Collection to query |
| `TOP_K` | `5` | Chunks kept after rerank |
| `RERANK` | `1` | `0`/`false` to disable rerank |
| `RERANK_MODEL` | `cohere/rerank-4-fast` | Cross-encoder model |
| `RERANK_CANDIDATES` | `20` | Candidates overfetched before rerank |
| `RERANK_URL` | `https://openrouter.ai/api/v1/rerank` | Rerank endpoint |

¹ `node_doc_collection_hybrid` in hybrid mode, `node_doc_collection` in dense.

---

## Files

| File | Role |
|------|------|
| `app.py` | The whole pipeline + Chainlit UI (self-contained) |
| `add_sparse.py` | One-time migration adding BM25 sparse vectors for hybrid mode |
| `main.py` | Separate FastAPI service (not used by `app.py`) |
| `.env.example` | Config template |

---

## Notes

- Retrieval is a **single batched vector search** — reported latency is the total
  retrieval time, shared across all references (there is no per-chunk latency).
- The system prompt forces answers to stay inside the retrieved context and to
  cite chunks; if the answer isn't there, the model says it doesn't know.
