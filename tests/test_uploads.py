from pathlib import Path

from src.uploads import list_local_documents, save_uploaded_files


def test_uploads_keep_safe_filenames_and_skip_unchanged_files(tmp_path: Path) -> None:
    directory = tmp_path / "user_documents"

    saved, skipped = save_uploaded_files(
        [
            ("..\\outside\\notes.txt", b"First document."),
            ("unsupported.csv", b"not supported"),
            ("empty.md", b""),
        ],
        directory,
    )

    assert saved == ["notes.txt"]
    assert skipped == ["unsupported.csv", "empty.md"]
    assert (directory / "notes.txt").read_bytes() == b"First document."
    assert not (tmp_path / "outside" / "notes.txt").exists()

    saved_again, skipped_again = save_uploaded_files(
        [("notes.txt", b"First document.")],
        directory,
    )
    assert saved_again == []
    assert skipped_again == ["notes.txt"]
    assert [path.name for path in list_local_documents(directory)] == ["notes.txt"]


def test_upload_with_same_name_replaces_changed_content(tmp_path: Path) -> None:
    directory = tmp_path / "user_documents"
    save_uploaded_files([("paper.md", b"Old text.")], directory)

    saved, skipped = save_uploaded_files(
        [("paper.md", b"Updated text.")],
        directory,
    )

    assert saved == ["paper.md"]
    assert skipped == []
    assert (directory / "paper.md").read_bytes() == b"Updated text."
