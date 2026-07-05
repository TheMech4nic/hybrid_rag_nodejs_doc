"""Add sparse (BM25) vectors to the RAG collection so hybrid retrieval works.

The original collection has a single UNNAMED dense vector, so Qdrant hybrid
prefetch (which needs NAMED 'dense'/'sparse' vectors) 400s against it. This
script migrates it to a hybrid-ready collection WITHOUT re-embedding:

  1. read every point from the source, keeping its existing dense vector
  2. compute a BM25 sparse vector locally from page_content (no API cost)
  3. write both into a new collection under named vectors 'dense' + 'sparse'

The dense vectors are reused as-is — no OpenAI re-embedding, no token spend.

Run:   python add_sparse.py
Then:  set RETRIEVAL_MODE=hybrid and QDRANT_COLLECTION=<dst> in .env

Env:
  QDRANT_URL                 default http://localhost:6333
  QDRANT_COLLECTION          source, default node_doc_collection
  QDRANT_HYBRID_COLLECTION   dest, default <source>_hybrid
"""

import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from fastembed import SparseTextEmbedding

load_dotenv()

URL = os.getenv("QDRANT_URL", "http://localhost:6333")
SRC = os.getenv("QDRANT_COLLECTION", "node_doc_collection")
DST = os.getenv("QDRANT_HYBRID_COLLECTION", f"{SRC}_hybrid")
DENSE_SIZE = 1536          # text-embedding-3-small, matches the source vectors
SPARSE_MODEL = "Qdrant/bm25"
BATCH = 128

client = QdrantClient(url=URL)
sparse_encoder = SparseTextEmbedding(model_name=SPARSE_MODEL)


def sparse_of(text: str) -> models.SparseVector:
    emb = next(sparse_encoder.embed([text]))
    return models.SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())


def main() -> None:
    if client.collection_exists(DST):
        raise SystemExit(
            f"Destination '{DST}' already exists. Delete it or set "
            "QDRANT_HYBRID_COLLECTION to a fresh name."
        )

    client.create_collection(
        collection_name=DST,
        vectors_config={
            "dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )

    migrated = 0
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=SRC,
            limit=BATCH,
            offset=offset,
            with_payload=True,
            with_vectors=True,   # pull the existing dense vectors to reuse
        )
        if not points:
            break

        client.upsert(
            collection_name=DST,
            points=[
                models.PointStruct(
                    id=p.id,
                    vector={
                        "dense": p.vector,   # unnamed source vector -> named 'dense'
                        "sparse": sparse_of(p.payload.get("page_content", "")),
                    },
                    payload=p.payload,
                )
                for p in points
            ],
        )
        migrated += len(points)
        print(f"  migrated {migrated} points...")

        if offset is None:
            break

    print(f"done: {migrated} points -> '{DST}' (named dense+sparse).")
    print(f"now set  QDRANT_COLLECTION={DST}  RETRIEVAL_MODE=hybrid  in .env")


if __name__ == "__main__":
    main()
