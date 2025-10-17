import numpy as np
from .config import TOP_K
from .ingest import model

def retrieve(query, index, chunks, top_k=TOP_K):
    q_emb = model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
    scores, ids = index.search(q_emb.astype("float32"), top_k)
    results = []
    for idx, score in zip(ids[0], scores[0]):
        if idx < 0: continue
        results.append({"text": chunks[idx], "score": float(score)})
    return results