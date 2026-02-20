import json
import os
from typing import List

from sentence_transformers import SentenceTransformer
import chromadb

CHROMA_DB_DIR = "./chroma_db"
CHROMA_COLLECTION_NAME = "esafety_parental_controls"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNKS_PATH = "data/chunks.jsonl"


def load_chunks(path: str) -> List[dict]:
    docs = []
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run scraper first.")
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            docs.append(json.loads(line.strip()))
    return docs


def embed_texts(texts: List[str], model_name: str = MODEL_NAME):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return embeddings


def persist_to_chroma(docs: List[dict], embeddings):
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    col = client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
    ids = [d["id"] for d in docs]
    texts = [d["text"] for d in docs]
    metadatas = [d.get("meta", {}) for d in docs]
    col.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings)
    print(f"Persisted {len(ids)} documents to Chroma collection '{CHROMA_COLLECTION_NAME}' at {CHROMA_DB_DIR}")


def main():
    docs = load_chunks(CHUNKS_PATH)
    texts = [d["text"] for d in docs]
    embeddings = embed_texts(texts)
    persist_to_chroma(docs, embeddings)


if __name__ == "__main__":
    main()


