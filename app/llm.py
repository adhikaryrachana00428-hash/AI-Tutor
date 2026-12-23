"""Wrappers over the local Ollama API."""
import httpx
import numpy as np
from . import config as C

def _post(path, body):
    r = httpx.post(C.OLLAMA_URL + path, json=body, timeout=180)
    r.raise_for_status()
    return r.json()

def embed(texts, kind="search_document"):
    """Normalised vectors, so a dot product equals cosine similarity."""
    out = []
    for i in range(0, len(texts), 16):
        batch = [f"{kind}: {t}" for t in texts[i:i + 16]]
        out += _post("/api/embed", {"model": C.EMBED_MODEL, "input": batch})["embeddings"]
    m = np.array(out, dtype="float32")
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)

def chat(system, user):
    body = {"model": C.CHAT_MODEL, "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    return _post("/api/chat", body)["message"]["content"].strip()
