"""Generate the assignment's short PDF report from the local RAG index."""

import re
from pathlib import Path

from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
)

from src.rag_chain import RAGPipeline, create_local_embeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIRECTORY = PROJECT_ROOT / "chroma_db"
REPORT_PATH = PROJECT_ROOT / "submission_report.pdf"


def _sample_chat(prompt_value: object) -> AIMessage:
    prompt = prompt_value.to_string()
    context = prompt.split("Retrieved context:\n", 1)[-1]
    segments = context.split("\n\n")
    relevant_segment = next(
        (
            segment
            for segment in segments
            if "non-parametric (i.e., retrieval-based)" in segment.lower()
        ),
        next(
            (segment for segment in segments if "parametric" in segment.lower()),
            context,
        ),
    )
    match = re.search(r"\[([^\[\]]+?:\d+)\]", relevant_segment)
    citation = f" [{match.group(1)}]" if match else ""
    return AIMessage(
        content=(
            "RAG combines a parametric language model with non-parametric "
            f"retrieved documents.{citation}"
        )
    )


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=20,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#18324b"),
            spaceAfter=8,
        ),
        "heading": ParagraphStyle(
            "ReportHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            textColor=colors.HexColor("#18324b"),
            spaceBefore=6,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            spaceAfter=4,
        ),
        "note": ParagraphStyle(
            "ReportNote",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=7.5,
            leading=9,
            textColor=colors.HexColor("#444444"),
            spaceAfter=4,
        ),
    }


def main() -> None:
    if not CHROMA_DIRECTORY.is_dir():
        raise FileNotFoundError(
            "Build the local index first with: python -m src.main --rebuild"
        )

    vector_store = Chroma(
        collection_name="session_05_rag",
        persist_directory=str(CHROMA_DIRECTORY),
        embedding_function=create_local_embeddings(),
        client_settings=Settings(anonymized_telemetry=False),
    )
    if not vector_store.get(include=[]).get("ids", []):
        raise ValueError("The Chroma index is empty; rebuild it before the report.")

    pipeline = RAGPipeline(vector_store, RunnableLambda(_sample_chat))
    sample = pipeline.answer_question(
        "How does the RAG paper combine parametric and non-parametric memories?"
    )
    if not sample.retrieved_documents:
        raise ValueError("The indexed documents did not return a report sample.")

    styles = _build_styles()
    report = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=letter,
        rightMargin=0.58 * inch,
        leftMargin=0.58 * inch,
        topMargin=0.48 * inch,
        bottomMargin=0.48 * inch,
        title="Session 05 - Build Your Own RAG",
        author="",
    )
    story = [
        Paragraph("Session 05 - Build Your Own RAG", styles["title"]),
        Paragraph("Project overview", styles["heading"]),
        Paragraph(
            "This project is a terminal question-answering assistant over the four "
            "research PDFs provided in <b>Docs/</b>. It retrieves relevant passages "
            "from a local persistent index and asks a Groq chat model to answer using "
            "those passages, with citations and an explicit insufficient-evidence "
            "response.",
            styles["body"],
        ),
        Paragraph("Technology stack", styles["heading"]),
        Paragraph(
            "Python 3.11; LangChain document loaders and "
            "<i>RecursiveCharacterTextSplitter</i>; local "
            "<i>sentence-transformers/all-MiniLM-L6-v2</i> embeddings; persistent "
            "ChromaDB; PyPDF; and Groq chat completion via <i>ChatGroq</i>. No OpenAI "
            "API or remote vector store is used.",
            styles["body"],
        ),
        Paragraph("Pipeline", styles["heading"]),
        Paragraph(
            "1. Load PDF/Markdown/TXT files and attach source plus 1-based page "
            "metadata. 2. Split each page into overlapping 2,800-character chunks. "
            "3. Embed chunks locally and persist them in <b>chroma_db/</b>. "
            "4. Retrieve the top four chunks for a question. 5. Send the question "
            "and retrieved text to Groq for a grounded answer. 6. Display citations "
            "and append the question, evidence, and answer to <b>qa_log.jsonl</b>.",
            styles["body"],
        ),
        Paragraph("Example terminal output", styles["heading"]),
        Preformatted(
            "You: How does the RAG paper combine parametric and non-parametric memories?\n"
            f"Assistant: {sample.answer}\n\n"
            "Sources:\n"
            + "\n".join(
                f"- {source.source} | Page {source.page}" for source in sample.sources
            ),
            ParagraphStyle(
                "SampleOutput",
                fontName="Courier",
                fontSize=7.7,
                leading=9.5,
                backColor=colors.HexColor("#f2f5f8"),
                borderColor=colors.HexColor("#d5dde5"),
                borderWidth=0.5,
                borderPadding=6,
                spaceBefore=2,
                spaceAfter=5,
            ),
        ),
        Paragraph(
            "The sample above exercises the real local retrieval chain with a "
            "deterministic test chat stub so the report can be generated without "
            "an API key. Live answer generation uses Groq when the user's key is "
            "configured in the ignored local .env file.",
            styles["note"],
        ),
        Paragraph("Rebuild and run", styles["heading"]),
        Paragraph(
            "<font name='Courier'>python -m src.main --rebuild</font> creates a fresh "
            "local index; <font name='Courier'>python -m src.main</font> starts the "
            "interactive assistant. Automated checks use a mock model and require "
            "no Groq key.",
            styles["body"],
        ),
        Spacer(1, 2),
    ]
    report.build(story)
    page_count = len(PdfReader(str(REPORT_PATH)).pages)
    if page_count > 2:
        REPORT_PATH.unlink()
        raise RuntimeError(f"Report must be at most 2 pages; generated {page_count}.")
    print(f"Created {REPORT_PATH.name} ({page_count} page(s)).")


if __name__ == "__main__":
    main()
