import asyncio
import os
from typing import List, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import AsyncOpenAI
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient, models
from fastembed import SparseTextEmbedding

# --- config -----------------------------------------------------------------

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "node_doc_collection")
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "dense")
TOP_K = int(os.getenv("TOP_K", "5"))

EMBED_MODEL = "text-embedding-3-small"  
GEN_MODEL = "openai/gpt-4o-mini"
SPARSE_MODEL = "Qdrant/bm25"

RERANK_ENABLED = os.getenv("RERANK", "1").lower() not in ("0", "false", "no")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cohere/rerank-4-fast")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))
RERANK_URL = os.getenv("RERANK_URL", "https://openrouter.ai/api/v1/rerank")

_api_key = os.getenv("OPENROUTER_API_KEY")
if not _api_key:
    raise RuntimeError("OPENROUTER_API_KEY not set. Never hardcode it — export it.")

llm = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=_api_key)
qdrant = AsyncQdrantClient(url=QDRANT_URL)

_sparse_encoder = None


def _get_sparse_encoder():
    global _sparse_encoder
    if _sparse_encoder is None:
        _sparse_encoder = SparseTextEmbedding(model_name=SPARSE_MODEL)
    return _sparse_encoder


# --- embedding --------------------------------------------------------------

async def embed_dense(text: str) -> List[float]:
    resp = await llm.embeddings.create(input=text, model=EMBED_MODEL)
    return resp.data[0].embedding


def embed_sparse(text: str) -> models.SparseVector:
    emb = next(_get_sparse_encoder().embed([text]))
    return models.SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())


# --- retrieval --------------------------------------------------------------

async def retrieve(query: str, top_k: int) -> List[dict]:
    fetch_k = RERANK_CANDIDATES if RERANK_ENABLED else top_k

    points = (
        await qdrant.query_points(
            collection_name=COLLECTION,
            prefetch=[
                models.Prefetch(
                    query=await embed_dense(query), using="dense", limit=fetch_k * 4
                ),
                models.Prefetch(
                    query=embed_sparse(query), using="sparse", limit=fetch_k * 4
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fetch_k,
            with_payload=True,
        )
    ).points
    chunks = [
        {
            "score": p.score,
            "text": p.payload.get("page_content", ""),
            "source": p.payload.get("source", ""),
        }
        for p in points
    ]

    chunks = await rerank(query, chunks, top_k)
    return chunks[:top_k]


# --- rerank -----------------------------------------------------------------

async def rerank(query: str, chunks: List[dict], top_k: int) -> List[dict]:
    if not chunks:
        return chunks

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            RERANK_URL,
            headers={
                "Authorization": f"Bearer {_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": RERANK_MODEL,
                "query": query,
                "documents": [c["text"] for c in chunks],
                "top_n": top_k,
            },
        )
    resp.raise_for_status()

    ranked = []
    for r in resp.json()["results"]:
        chunk = dict(chunks[r["index"]])
        chunk["rerank_score"] = r["relevance_score"]
        ranked.append(chunk)
    return ranked


# --- generation -------------------------------------------------------------

SYSTEM_PROMPT = (
    "You answer strictly from the provided context. If the answer is not in "
    "the context, say you don't know. Cite the [n] of each chunk you use."
)


def build_context(chunks: List[dict]) -> str:
    return "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1))


async def generate(query: str, chunks: List[dict]) -> str:
    resp = await llm.chat.completions.create(
        model=GEN_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{build_context(chunks)}\n\nQuestion: {query}",
            },
        ],
        temperature=0,
    )
    return resp.choices[0].message.content


# --- API --------------------------------------------------------------------

app = FastAPI(title="Hybrid RAG")


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None


class QueryResponse(BaseModel):
    answer: str
    mode: str
    reranked: bool
    sources: List[dict]


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "collection": COLLECTION,
        "mode": RETRIEVAL_MODE,
        "rerank": RERANK_ENABLED,
    }


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(400, "question is empty")
    chunks = await retrieve(req.question, req.top_k or TOP_K)
    answer = await generate(req.question, chunks)
    return QueryResponse(
        answer=answer, mode=RETRIEVAL_MODE, reranked=RERANK_ENABLED, sources=chunks
    )


# --- CLI --------------------------------------------------------------------

async def _main(question: str) -> None:
    hits = await retrieve(question, TOP_K)
    print(await generate(question, hits))
    print("\n--- sources ---")
    for h in hits:
        score = h.get("rerank_score", h["score"])
        print(f"  {score:.3f}  {h['source']}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print('usage: python main.py "your question"')
        raise SystemExit(1)
    asyncio.run(_main(" ".join(sys.argv[1:])))
