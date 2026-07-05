import os
import time

import chainlit as cl
import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient, models
from fastembed import SparseTextEmbedding

# --- config -----------------------------------------------------------------

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
RETRIEVAL_MODE = "hybrid"
_DEFAULT_COLLECTION = (
    "node_doc_collection_hybrid" if RETRIEVAL_MODE == "hybrid" else "node_doc_collection"
)
COLLECTION = os.getenv("QDRANT_COLLECTION", _DEFAULT_COLLECTION)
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

SYSTEM_PROMPT = (
    "You answer strictly from the provided context. If the answer is not in "
    "the context, say you don't know. Cite the [n] of each chunk you use."
)

_sparse_encoder = None


def _get_sparse_encoder():
    global _sparse_encoder
    if _sparse_encoder is None:
        _sparse_encoder = SparseTextEmbedding(model_name=SPARSE_MODEL)
    return _sparse_encoder


# --- embedding --------------------------------------------------------------

async def embed_dense(text: str) -> list[float]:
    resp = await llm.embeddings.create(input=text, model=EMBED_MODEL)
    return resp.data[0].embedding


def embed_sparse(text: str) -> models.SparseVector:
    emb = next(_get_sparse_encoder().embed([text]))
    return models.SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())


# --- retrieval --------------------------------------------------------------

async def retrieve(query: str, top_k: int) -> list[dict]:
    fetch_k = RERANK_CANDIDATES if RERANK_ENABLED else top_k

    if RETRIEVAL_MODE == "hybrid":
        response = await qdrant.query_points(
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
    else:
        response = await qdrant.query_points(
            collection_name=COLLECTION,
            query=await embed_dense(query),
            limit=fetch_k,
            with_payload=True,
        )
    points = response.points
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

async def rerank(query: str, chunks: list[dict], top_k: int) -> list[dict]:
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

def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1))


async def generate_stream(query: str, chunks: list[dict], msg: cl.Message) -> None:
    """Stream the LLM answer token-by-token into an existing Chainlit message."""
    stream = await llm.chat.completions.create(
        model=GEN_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{build_context(chunks)}\n\nQuestion: {query}",
            },
        ],
        temperature=0,
        stream=True,
    )
    async for part in stream:
        token = part.choices[0].delta.content
        if token:
            await msg.stream_token(token)


# --- Chainlit UI ------------------------------------------------------------

def references_markdown(chunks: list[dict], latency_ms: float) -> str:
    """Render a clean reference section: big headings + retrieval latency only."""
    if not chunks:
        return ""

    lines = [
        "\n\n---\n",
        f"### 📚 References  ·  retrieved in `{latency_ms:.0f} ms`\n",
    ]
    for i, c in enumerate(chunks, 1):
        source = c["source"] or "unknown"
        if source.endswith(".md"):
            source = source[:-3]
        score = c.get("rerank_score", c["score"])
        lines.append(
            f"\n> ### Reference [{i}]: {source}\n"
            f"> `latency {latency_ms:.0f} ms`  ·  `relevance {score:.3f}`\n"
        )
    return "\n".join(lines)


@cl.on_chat_start
async def start():
    settings = await cl.ChatSettings(
        [
            cl.input_widget.Slider(
                id="top_k",
                label="Chunks to retrieve (top_k)",
                initial=TOP_K,
                min=1,
                max=10,
                step=1,
            )
        ]
    ).send()
    cl.user_session.set("top_k", int(settings["top_k"]))

    await cl.Message(
        content=(
            f"**Hybrid RAG** ready — mode `{RETRIEVAL_MODE}`, "
            f"rerank `{'on' if RERANK_ENABLED else 'off'}`.\n\n"
            "Ask a question about the indexed Node/Express docs."
        )
    ).send()


@cl.on_settings_update
async def update_settings(settings: dict):
    cl.user_session.set("top_k", int(settings["top_k"]))


@cl.on_message
async def on_message(message: cl.Message):
    query = message.content.strip()
    if not query:
        await cl.Message(content="Ask a non-empty question.").send()
        return

    top_k = cl.user_session.get("top_k") or TOP_K

    async with cl.Step(name="retrieve", type="retrieval") as step:
        step.input = query
        t0 = time.perf_counter()
        chunks = await retrieve(query, top_k)
        latency_ms = (time.perf_counter() - t0) * 1000
        step.output = f"{len(chunks)} chunks in {latency_ms:.0f} ms"

    answer = cl.Message(content="")
    await generate_stream(query, chunks, answer)
    answer.content += references_markdown(chunks, latency_ms)
    await answer.update()
