import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

texts = [
    "How do I handle backpressure in Node streams?",
    "Managing flow control when piping readable streams",
    "How do I install dependencies with npm?",
]

embs = model.encode(texts)

print(embs)

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("similar pair:  ", cosine(embs[0], embs[1]))
print("unrelated pair:", cosine(embs[0], embs[2]))