import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# If the Chroma DB isn't present (first startup on Streamlit Cloud), run the ingest step.
# We import and call `ingest.main()` directly so the DB is built before we import `rag`.
CHROMA_DB_DIR = "./chroma_db"
if not os.path.exists(CHROMA_DB_DIR) or not os.listdir(CHROMA_DB_DIR):
    with st.spinner("Preparing knowledge base (one-time). This may take a minute..."):
        try:
            # Import here to avoid expensive imports unless needed
            import ingest

            ingest.main()
        except Exception as e:
            st.error(f"Failed to build knowledge base automatically: {e}")
            # Let user know and stop app
            st.stop()

from rag import answer_with_rag

TOP_K = 3  # number of context chunks retrieved — not exposed in UI

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="eSafety Parental Controls — RAG Demo",
    page_icon="🛡️",
    layout="centered",
)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("🛡️ eSafety Parental Controls")
st.subheader("RAG-powered Q&A Demo")
st.caption(
    "Ask anything about parental controls. Answers are grounded in content scraped from "
    "[esafety.gov.au](https://www.esafety.gov.au/parents/issues-and-advice/parental-controls)."
)
st.divider()

# ── Input ────────────────────────────────────────────────────────────────────
with st.form(key="query_form", clear_on_submit=False):
    query = st.text_input(
        "💬 Your question",
        placeholder="e.g. How do I set up parental controls on an iPhone?",
    )
    submitted = st.form_submit_button("Ask", use_container_width=True)

# ── History ──────────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

if submitted and query.strip():
    with st.spinner("Searching knowledge base and generating answer…"):
        try:
            result = answer_with_rag(query.strip(), top_k=TOP_K)
            st.session_state.history.append({
                "q": query.strip(),
                "a": result["answer"],
                "sources": result["sources"],
            })
        except Exception as e:
            st.error(f"❌ {e}")

# ── Display conversation ─────────────────────────────────────────────────────
for item in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(item["q"])
    with st.chat_message("assistant"):
        st.markdown(item["a"])
    st.divider()

# ── Clear history button ─────────────────────────────────────────────────────
if st.session_state.history:
    if st.button("🗑️ Clear conversation"):
        st.session_state.history = []
        st.rerun()
