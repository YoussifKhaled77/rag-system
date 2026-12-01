"""Load supported local documents and attach citation-ready metadata."""

import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


def load_documents(folder: Path) -> list[Document]:
    """Load PDFs, Markdown, and text files under *folder*.

    PDF page numbers from PyPDFLoader are zero-based, so they are converted
    here to human-readable 1-based values. Plain text files use page 1.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder does not exist: {folder}")

    documents: list[Document] = []
    for file_path in sorted(path for path in folder.rglob("*") if path.is_file()):
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.warning("Skipping unsupported document type: %s", file_path)
            continue

        source = file_path.relative_to(folder).as_posix()
        try:
            if file_path.suffix.lower() == ".pdf":
                loaded = PyPDFLoader(str(file_path)).load()
                for zero_based_page, document in enumerate(loaded):
                    if not document.page_content.strip():
                        continue
                    raw_page = document.metadata.get("page", zero_based_page)
                    try:
                        page = int(raw_page) + 1
                    except (TypeError, ValueError):
                        page = zero_based_page + 1
                    document.metadata.update(source=source, page=page)
                    documents.append(document)
            else:
                loaded = TextLoader(
                    str(file_path),
                    encoding="utf-8",
                    autodetect_encoding=True,
                ).load()
                for document in loaded:
                    if not document.page_content.strip():
                        continue
                    document.metadata.update(source=source, page=1)
                    documents.append(document)
        except (OSError, ValueError, RuntimeError, PdfReadError) as exc:
            logger.warning("Could not load %s; skipping it: %s", source, exc)

    if not documents:
        raise ValueError(
            f"No readable PDF, Markdown, or TXT documents found in {folder}."
        )
    return documents
