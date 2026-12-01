"""Append one structured record per question to the QA JSONL file."""

import json
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document

from src.rag_chain import RetrievedSource


def append_qa_log(
    log_path: Path,
    question: str,
    documents: list[Document],
    answer: str | None,
    *,
    status: str = "success",
) -> None:
    """Append a question, retrieved evidence, and answer without overwriting."""
    sources: list[RetrievedSource] = []
    seen: set[tuple[str, int]] = set()
    chunks: list[dict[str, object]] = []
    for document in documents:
        source = str(document.metadata.get("source", "unknown"))
        try:
            page = int(document.metadata.get("page", 1))
        except (TypeError, ValueError):
            page = 1
        if (source, page) not in seen:
            sources.append(RetrievedSource(source=source, page=page))
            seen.add((source, page))
        chunks.append(
            {
                "source": source,
                "page": page,
                "text": document.page_content,
            }
        )

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "retrieved_sources": [
            {"source": source.source, "page": source.page} for source in sources
        ],
        "retrieved_chunks": chunks,
        "answer": answer,
        "status": status,
    }
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
