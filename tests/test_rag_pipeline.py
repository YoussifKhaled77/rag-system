import gc
import json
import re
from datetime import datetime
from pathlib import Path

from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from reportlab.pdfgen import canvas

from src.ingestion import create_or_load_vector_store, split_documents
from src.loaders import load_documents
from src.qa_log import append_qa_log
from src.rag_chain import INSUFFICIENT_INFORMATION, RAGPipeline


class TinyEmbeddings(Embeddings):
    """Deterministic embeddings for tests; production uses HuggingFace locally."""

    @staticmethod
    def _embed(text: str) -> list[float]:
        lowered = text.lower()
        return [
            float("rag" in lowered or "retrieval" in lowered),
            float("citation" in lowered or "source" in lowered),
            float("mars" in lowered),
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _mock_model(prompt_value: object) -> AIMessage:
    prompt = prompt_value.to_string()
    if "capital of Mars" in prompt:
        return AIMessage(content=INSUFFICIENT_INFORMATION)
    context = prompt.split("Retrieved context:\n", 1)[-1]
    citations = re.findall(r"\[([^\[\]]+?:\d+)\]", context)
    if "retrieval and citation work together" in prompt.lower() and len(citations) > 1:
        return AIMessage(
            content=(
                f"Retrieval finds evidence {citations[0]} and a citation identifies "
                f"its source {citations[1]}."
            )
        )
    token = f"[{citations[0]}]" if citations else ""
    return AIMessage(content=f"RAG retrieves relevant context. {token}")


def _make_pdf(path: Path) -> None:
    pdf = canvas.Canvas(str(path))
    for number in (1, 2):
        pdf.drawString(72, 720, f"Text on actual page {number}.")
        pdf.showPage()
    pdf.save()


def test_loader_keeps_pdf_page_numbers_and_text_page(tmp_path: Path) -> None:
    corpus = tmp_path / "Docs"
    corpus.mkdir()
    _make_pdf(corpus / "pages.pdf")
    (corpus / "notes.md").write_text("# A note\nText for retrieval.", encoding="utf-8")

    documents = load_documents(corpus)

    pdf_pages = [doc for doc in documents if doc.metadata["source"] == "pages.pdf"]
    assert [doc.metadata["page"] for doc in pdf_pages] == [1, 2]
    assert all(doc.metadata["source"] == "notes.md" and doc.metadata["page"] == 1
               for doc in documents if doc.metadata["source"] == "notes.md")


def test_split_keeps_metadata_and_drops_empty_chunks() -> None:
    document = Document(
        page_content=("Retrieval augmented generation uses retrieved context. " * 120),
        metadata={"source": "paper.pdf", "page": 7},
    )

    chunks = split_documents([document])

    assert len(chunks) > 1
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all(chunk.metadata["source"] == "paper.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 7 for chunk in chunks)


def test_pipeline_retrieves_four_and_only_cites_retrieved_sources(
    tmp_path: Path,
) -> None:
    store = Chroma(
        collection_name="test_top_four",
        persist_directory=str(tmp_path / "chroma_db"),
        embedding_function=TinyEmbeddings(),
        client_settings=Settings(anonymized_telemetry=False),
    )
    store.add_documents(
        [
            Document(
                page_content=f"RAG retrieval evidence {number}",
                metadata={"source": f"paper-{number}.pdf", "page": number},
            )
            for number in range(1, 6)
        ],
        ids=[f"chunk-{number}" for number in range(1, 6)],
    )
    pipeline = RAGPipeline(store, RunnableLambda(_mock_model))

    retrieved = pipeline.retrieve("Explain RAG retrieval.")
    answer = pipeline.generate_answer("Explain RAG retrieval.", retrieved)

    assert len(retrieved) == 4
    allowed = {
        f"[{doc.metadata['source']}:{doc.metadata['page']}]" for doc in retrieved
    }
    citations = set(re.findall(r"\[[^\[\]]+?:\d+\]", answer))
    assert citations
    assert citations <= allowed

    fabricated_pipeline = RAGPipeline(
        store,
        RunnableLambda(
            lambda _: AIMessage(content="Unsupported claim [not-retrieved.pdf:99].")
        ),
    )
    sanitized = fabricated_pipeline.generate_answer(
        "Explain RAG retrieval.", retrieved
    )
    sanitized_citations = set(re.findall(r"\[[^\[\]]+?:\d+\]", sanitized))
    assert "[not-retrieved.pdf:99]" not in sanitized
    assert sanitized_citations
    assert sanitized_citations <= allowed


def test_pipeline_handles_unanswerable_questions_without_citing(
    tmp_path: Path,
) -> None:
    store = Chroma(
        collection_name="test_no_answer",
        persist_directory=str(tmp_path / "chroma_db"),
        embedding_function=TinyEmbeddings(),
        client_settings=Settings(anonymized_telemetry=False),
    )
    store.add_documents(
        [
            Document(
                page_content="The corpus describes retrieval-augmented generation.",
                metadata={"source": "rag.txt", "page": 1},
            )
        ],
        ids=["rag-chunk"],
    )
    pipeline = RAGPipeline(store, RunnableLambda(_mock_model))

    result = pipeline.answer_question("What is the capital of Mars?")

    assert result.answer == INSUFFICIENT_INFORMATION
    assert "[" not in result.answer
    assert len(result.retrieved_documents) == 1


def test_pipeline_can_use_and_cite_multiple_chunks(tmp_path: Path) -> None:
    store = Chroma(
        collection_name="test_multiple_chunks",
        persist_directory=str(tmp_path / "chroma_db"),
        embedding_function=TinyEmbeddings(),
        client_settings=Settings(anonymized_telemetry=False),
    )
    store.add_documents(
        [
            Document(
                page_content="Retrieval finds passages from a source.",
                metadata={"source": "retrieval.pdf", "page": 2},
            ),
            Document(
                page_content="A citation identifies the source for an answer.",
                metadata={"source": "citations.pdf", "page": 5},
            ),
        ],
        ids=["retrieval-chunk", "citation-chunk"],
    )
    pipeline = RAGPipeline(store, RunnableLambda(_mock_model))

    result = pipeline.answer_question(
        "How do retrieval and citation work together?"
    )

    citations = set(re.findall(r"\[[^\[\]]+?:\d+\]", result.answer))
    expected = {source.citation for source in result.sources}
    assert len(result.retrieved_documents) == 2
    assert citations == expected


def test_index_reuse_rebuild_and_append_only_qa_log(tmp_path: Path) -> None:
    corpus = tmp_path / "Docs"
    corpus.mkdir()
    source = corpus / "facts.txt"
    source.write_text("RAG retrieval stores useful context.", encoding="utf-8")
    index_path = tmp_path / "chroma_db"
    embeddings = TinyEmbeddings()

    first_store = create_or_load_vector_store(corpus, index_path, embeddings)
    first_count = len(first_store.get(include=[]).get("ids", []))
    del first_store
    gc.collect()

    reused_store = create_or_load_vector_store(corpus, index_path, embeddings)
    assert len(reused_store.get(include=[]).get("ids", [])) == first_count
    del reused_store
    gc.collect()

    source.write_text("RAG retrieval has a rebuilt index.", encoding="utf-8")
    rebuilt_store = create_or_load_vector_store(
        corpus, index_path, embeddings, rebuild=True
    )
    stored_text = rebuilt_store.get(include=["documents"])["documents"]
    assert len(rebuilt_store.get(include=[]).get("ids", [])) == 1
    assert any("rebuilt index" in text for text in stored_text)
    assert all("useful context" not in text for text in stored_text)

    web_store = create_or_load_vector_store(
        corpus,
        index_path,
        embeddings,
        collection_name="streamlit_rag",
    )
    assert len(web_store.get(include=[]).get("ids", [])) == 1
    assert len(rebuilt_store.get(include=[]).get("ids", [])) == 1

    log_path = tmp_path / "qa_log.jsonl"
    evidence = [
        Document(
            page_content="RAG retrieval evidence.",
            metadata={"source": "facts.txt", "page": 1},
        )
    ]
    append_qa_log(log_path, "Question one?", evidence, "Answer one.")
    append_qa_log(log_path, "Question two?", evidence, "Answer two.")
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert datetime.fromisoformat(records[0]["timestamp"]).tzinfo is not None
    assert records[0]["retrieved_sources"] == [{"source": "facts.txt", "page": 1}]
    assert records[0]["retrieved_chunks"][0]["text"] == evidence[0].page_content
    assert records[1]["answer"] == "Answer two."
