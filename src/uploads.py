"""Safe local storage helpers for documents uploaded through the web app."""

import hashlib
from pathlib import Path, PurePosixPath
from typing import Iterable

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


def save_uploaded_files(
    uploads: Iterable[tuple[str, bytes]],
    documents_directory: Path,
) -> tuple[list[str], list[str]]:
    """Save supported uploads by basename and report saved/skipped files."""
    documents_directory = Path(documents_directory)
    documents_directory.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    skipped: list[str] = []

    for submitted_name, content in uploads:
        filename = PurePosixPath(submitted_name.replace("\\", "/")).name
        suffix = Path(filename).suffix.lower()
        if not filename or suffix not in SUPPORTED_EXTENSIONS or not content:
            skipped.append(submitted_name)
            continue

        destination = documents_directory / filename
        if destination.exists() and hashlib.sha256(destination.read_bytes()).digest() == (
            hashlib.sha256(content).digest()
        ):
            skipped.append(filename)
            continue

        destination.write_bytes(content)
        saved.append(filename)

    return saved, skipped


def list_local_documents(documents_directory: Path) -> list[Path]:
    """Return supported, non-empty local document files in name order."""
    documents_directory = Path(documents_directory)
    if not documents_directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in documents_directory.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
            and path.stat().st_size > 0
        ),
        key=lambda path: path.name.casefold(),
    )
