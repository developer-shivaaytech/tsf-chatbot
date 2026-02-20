import os
from typing import List
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()

from sentence_transformers import SentenceTransformer
import chromadb
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

CHROMA_DB_DIR = "./chroma_db"
CHROMA_COLLECTION_NAME = "esafety_parental_controls"
EMBED_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ── Prompt template ──────────────────────────────────────────────────────────

_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a helpful assistant answering questions about parental controls "
            "and online safety for parents. "
            "Use ONLY the context provided to answer. "
            "Do not mention chunk numbers or source IDs. "
            "If the context does not contain enough information, say so."
        ),
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}",
    ),
])

# ── Singletons (loaded once per process) ────────────────────────────────────

@lru_cache(maxsize=1)
def _get_embed_model() -> SentenceTransformer:
    """Load the embedding model once and cache it for the lifetime of the process."""
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _get_chroma_collection():
    """Open the ChromaDB persistent client once and cache it."""
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    return client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)


@lru_cache(maxsize=1)
def _get_llm() -> ChatGroq:
    """Instantiate the LangChain ChatGroq LLM once and cache it."""
    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0.0,
        max_tokens=512,
        api_key=os.getenv("GROQ_API_KEY"),
    )


# ── Core functions ───────────────────────────────────────────────────────────

def embed_query(query: str):
    model = _get_embed_model()
    return model.encode([query], convert_to_numpy=True)[0]


def semantic_search(query: str, top_k: int = 3) -> List[dict]:
    col = _get_chroma_collection()
    q_emb = embed_query(query)
    results = col.query(
        query_embeddings=[q_emb.tolist()],
        n_results=top_k,
        include=["documents", "metadatas"],
    )
    hits = []
    if results and "documents" in results:
        for doc, meta, doc_id in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["ids"][0],
        ):
            hits.append({"id": doc_id, "text": doc, "meta": meta})
    return hits


def answer_with_rag(question: str, top_k: int = 3) -> dict:
    hits = semantic_search(question, top_k=top_k)
    context = "\n\n---\n\n".join(h["text"] for h in hits)

    # Build the LangChain chain: prompt | LLM
    chain = _PROMPT | _get_llm()
    response = chain.invoke({"context": context, "question": question})

    return {"answer": response.content, "sources": hits}


if __name__ == "__main__":
    q = "What are parental controls and how can they help protect my child online?"
    out = answer_with_rag(q, top_k=3)
    print(out["answer"])
