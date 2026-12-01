"""Chat-style Streamlit interface for the local RAG assistant."""

import logging
from pathlib import Path
from typing import Any

import chromadb
import streamlit as st
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from dotenv import load_dotenv
from groq import GroqError
from langchain_chroma import Chroma

from src.ingestion import create_or_load_vector_store
from src.qa_log import append_qa_log
from src.rag_chain import (
    RAGPipeline,
    create_groq_chat_model,
    create_local_embeddings,
    groq_api_key_configured,
)
from src.uploads import list_local_documents, save_uploaded_files

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIRECTORY = PROJECT_ROOT / "user_documents"
INDEX_DIRECTORY = PROJECT_ROOT / "streamlit_chroma_db"
QA_LOG_PATH = PROJECT_ROOT / "qa_log.jsonl"
COLLECTION_NAME = "streamlit_rag"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
load_dotenv(PROJECT_ROOT / ".env")


@st.cache_resource(show_spinner=False)
def get_embeddings() -> Any:
    """Load the local sentence-transformer model once per app process."""
    return create_local_embeddings()


def get_indexed_chunk_count() -> int:
    """Read the app collection count without opening the embedding model."""
    if not INDEX_DIRECTORY.exists():
        return 0
    client = chromadb.PersistentClient(
        path=str(INDEX_DIRECTORY),
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        return client.get_collection(COLLECTION_NAME).count()
    except NotFoundError:
        return 0


def load_pipeline() -> RAGPipeline:
    """Open the persisted web-app collection and create its Groq answer chain."""
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(INDEX_DIRECTORY),
        embedding_function=get_embeddings(),
        client_settings=Settings(anonymized_telemetry=False),
    )
    return RAGPipeline(vector_store, create_groq_chat_model())


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    labels = [
        f"`{source['source']} | Page {source['page']}`" for source in sources
    ]
    st.caption("Sources: " + " · ".join(labels))


def render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))
            chunks = message.get("chunks", [])
            if chunks:
                with st.expander("View retrieved passages"):
                    for chunk in chunks:
                        st.markdown(
                            f"**{chunk['source']} · Page {chunk['page']}**"
                        )
                        st.write(chunk["text"])


def main() -> None:
    st.set_page_config(
        page_title="Local RAG Assistant",
        page_icon="📚",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container { max-width: 900px; padding-top: 2rem; }
        [data-testid="stChatMessage"] {
            border: 1px solid rgba(128, 128, 128, .18);
            border-radius: 18px;
            padding: 1rem 1.15rem;
            margin-bottom: .8rem;
        }
        [data-testid="stSidebar"] { border-right: 1px solid rgba(128, 128, 128, .15); }
        </style>
        """,
        unsafe_allow_html=True,
    )
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "documents_need_indexing" not in st.session_state:
        st.session_state.documents_need_indexing = False

    DOCUMENTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    local_documents = list_local_documents(DOCUMENTS_DIRECTORY)

    with st.sidebar:
        st.title("📚 Your documents")
        st.caption("Files stay on this computer and are embedded locally.")
        uploads = st.file_uploader(
            "Add PDFs, Markdown, or text files",
            type=["pdf", "md", "txt"],
            accept_multiple_files=True,
            help="Supported: PDF, .md, and .txt. Files are stored locally.",
        )
        if st.button("Save uploaded files", use_container_width=True):
            if not uploads:
                st.warning("Choose at least one file first.")
            else:
                saved, skipped = save_uploaded_files(
                    ((upload.name, upload.getvalue()) for upload in uploads),
                    DOCUMENTS_DIRECTORY,
                )
                if saved:
                    st.session_state.documents_need_indexing = True
                    st.success(f"Saved {len(saved)} file(s): {', '.join(saved)}")
                if skipped:
                    st.info(
                        "Skipped unsupported or unchanged files: "
                        + ", ".join(skipped)
                    )
                st.rerun()

        local_documents = list_local_documents(DOCUMENTS_DIRECTORY)
        st.markdown(f"**Saved files ({len(local_documents)})**")
        if local_documents:
            for document in local_documents:
                st.caption(f"• {document.name} · {document.stat().st_size:,} bytes")
        else:
            st.caption("Upload documents to get started.")

        if st.button(
            "Build / refresh knowledge base",
            type="primary",
            use_container_width=True,
            disabled=not local_documents,
        ):
            try:
                with st.spinner("Reading files and creating local embeddings…"):
                    vector_store = create_or_load_vector_store(
                        DOCUMENTS_DIRECTORY,
                        INDEX_DIRECTORY,
                        get_embeddings(),
                        rebuild=True,
                        collection_name=COLLECTION_NAME,
                    )
                    chunk_count = len(vector_store.get(include=[]).get("ids", []))
                st.session_state.documents_need_indexing = False
                st.success(f"Knowledge base ready · {chunk_count} chunks indexed.")
                st.rerun()
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
                st.error(f"Could not index these files: {exc}")

        try:
            indexed_count = get_indexed_chunk_count()
        except (OSError, RuntimeError, ValueError) as exc:
            indexed_count = 0
            st.error(f"Could not read the local index: {exc}")
        if st.session_state.documents_need_indexing:
            st.warning("New or changed files need indexing before you can chat.")
        elif indexed_count:
            st.success(f"Index ready · {indexed_count} chunks")
        else:
            st.info("Save files, then build your knowledge base.")

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        if not groq_api_key_configured():
            st.warning("Add your Groq API key to `.env` to ask questions.")

    st.title("Local RAG Assistant")
    st.caption(
        "Ask questions about your files. Answers use retrieved passages and include citations."
    )

    for message in st.session_state.messages:
        render_message(message)

    prompt = st.chat_input(
        "Ask a question about your documents…",
        disabled=(
            indexed_count == 0
            or st.session_state.documents_need_indexing
            or not groq_api_key_configured()
        ),
    )
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents…"):
                pipeline = load_pipeline()
                result = pipeline.answer_question(prompt)
            st.markdown(result.answer)
            source_data = [
                {"source": source.source, "page": source.page}
                for source in result.sources
            ]
            render_sources(source_data)
            chunk_data = [
                {
                    "source": str(document.metadata.get("source", "unknown")),
                    "page": int(document.metadata.get("page", 1)),
                    "text": document.page_content,
                }
                for document in result.retrieved_documents
            ]
            with st.expander("View retrieved passages"):
                for chunk in chunk_data:
                    st.markdown(f"**{chunk['source']} · Page {chunk['page']}**")
                    st.write(chunk["text"])
            append_qa_log(QA_LOG_PATH, prompt, result.retrieved_documents, result.answer)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "sources": source_data,
                    "chunks": chunk_data,
                }
            )
        except GroqError as exc:
            append_qa_log(
                QA_LOG_PATH,
                prompt,
                [],
                answer=None,
                status="error",
            )
            st.error(
                "Groq could not complete the request. Check the API key, network, "
                "and account limits."
            )
            logging.exception("Groq request failed in the Streamlit app: %s", exc)


if __name__ == "__main__":
    main()
