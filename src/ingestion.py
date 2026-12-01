"""Document splitting and persistent Chroma index creation/reuse."""

import hashlib
import logging
import sqlite3
import shutil
from pathlib import Path

from chromadb.errors import ChromaError
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.loaders import load_documents

logger = logging.getLogger(__name__)
COLLECTION_NAME = "session_05_rag"
SAFE_INDEX_DIRECTORY_NAMES = {"chroma_db", "streamlit_chroma_db"}
CHUNK_SIZE_CHARS = 2800
CHUNK_OVERLAP_CHARS = 350


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents into overlapping character chunks and retain metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_CHARS,
        chunk_overlap=CHUNK_OVERLAP_CHARS,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    return [chunk for chunk in chunks if chunk.page_content.strip()]


def _chunk_ids(chunks: list[Document]) -> list[str]:
    """Create stable IDs so repeated adds upsert instead of duplicating chunks."""
    ids: list[str] = []
    for position, chunk in enumerate(chunks):
        source = str(chunk.metadata.get("source", "unknown"))
        page = str(chunk.metadata.get("page", 1))
        start = str(chunk.metadata.get("start_index", position))
        identity = "\0".join((source, page, start, chunk.page_content))
        ids.append(hashlib.sha256(identity.encode("utf-8")).hexdigest())
    return ids


def _remove_index_directory(persist_directory: Path) -> None:
    """Remove only the specifically named Chroma directory for a full rebuild."""
    target = persist_directory.resolve()
    if target.name not in SAFE_INDEX_DIRECTORY_NAMES or target == target.parent:
        raise ValueError(
            f"Refusing to remove unexpected Chroma path: {persist_directory}"
        )
    if target.exists():
        shutil.rmtree(target)


def _new_vector_store(
    persist_directory: Path,
    embeddings: Embeddings,
    collection_name: str,
) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        persist_directory=str(persist_directory),
        embedding_function=embeddings,
        client_settings=Settings(anonymized_telemetry=False),
    )


def _load_chunks(documents_folder: Path) -> list[Document]:
    chunks = split_documents(load_documents(documents_folder))
    if not chunks:
        raise ValueError("The supported documents did not contain usable text.")
    return chunks


def create_or_load_vector_store(
    documents_folder: Path,
    persist_directory: Path,
    embeddings: Embeddings,
    *,
    rebuild: bool = False,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """Open an existing Chroma index, or create it from the document folder."""
    persist_directory = Path(persist_directory)
    if rebuild:
        chunks = _load_chunks(documents_folder)
        try:
            existing_store = _new_vector_store(
                persist_directory, embeddings, collection_name
            )
            existing_store.delete_collection()
        except (
            ChromaError,
            OSError,
            RuntimeError,
            sqlite3.DatabaseError,
            ValueError,
        ):
            _remove_index_directory(persist_directory)
        vector_store = _new_vector_store(persist_directory, embeddings, collection_name)
        vector_store.add_documents(chunks, ids=_chunk_ids(chunks))
        logger.info("Rebuilt the index with %d chunks in %s.", len(chunks), persist_directory)
        return vector_store

    try:
        vector_store = _new_vector_store(persist_directory, embeddings, collection_name)
        current_ids = vector_store.get(include=[]).get("ids", [])
    except (
        ChromaError,
        OSError,
        RuntimeError,
        sqlite3.DatabaseError,
        ValueError,
    ) as exc:
        raise RuntimeError(
            "The local Chroma index could not be opened. Try again with --rebuild "
            "to create a fresh index."
        ) from exc

    if current_ids and not rebuild:
        logger.info(
            "Reusing the existing Chroma index (%d chunks).", len(current_ids)
        )
        return vector_store

    chunks = _load_chunks(documents_folder)
    vector_store.add_documents(chunks, ids=_chunk_ids(chunks))
    logger.info("Indexed %d chunks in %s.", len(chunks), persist_directory)
    return vector_store
