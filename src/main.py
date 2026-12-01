"""Interactive command-line entry point for the local RAG assistant."""

import argparse
import logging
from pathlib import Path

from dotenv import load_dotenv
from groq import GroqError

from src.ingestion import create_or_load_vector_store
from src.qa_log import append_qa_log
from src.rag_chain import (
    RAGPipeline,
    create_groq_chat_model,
    create_local_embeddings,
    groq_api_key_configured,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_FOLDER = PROJECT_ROOT / "Docs"
CHROMA_DIRECTORY = PROJECT_ROOT / "chroma_db"
QA_LOG_PATH = PROJECT_ROOT / "qa_log.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask questions about local documents.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild the local Chroma index from the documents.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.rebuild and not groq_api_key_configured():
        print(
            "GROQ_API_KEY is missing or still a placeholder. Set your key in .env "
            "and run again."
        )
        return 2

    try:
        embeddings = create_local_embeddings()
        vector_store = create_or_load_vector_store(
            DOCUMENTS_FOLDER,
            CHROMA_DIRECTORY,
            embeddings,
            rebuild=args.rebuild,
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"Could not prepare the document index: {exc}")
        return 1

    if args.rebuild:
        print("Chroma index rebuilt successfully. Run without --rebuild to ask questions.")
        return 0

    try:
        pipeline = RAGPipeline(vector_store, create_groq_chat_model())
    except ValueError as exc:
        print(exc)
        return 2

    print("=" * 32)
    print("       LOCAL RAG ASSISTANT")
    print("=" * 32)
    print("Ask a question (or type 'exit'):\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        documents = pipeline.retrieve(question)
        try:
            answer = pipeline.generate_answer(question, documents)
        except GroqError:
            append_qa_log(
                QA_LOG_PATH,
                question,
                documents,
                answer=None,
                status="error",
            )
            print(
                "\nAssistant:\nGroq could not complete this request. "
                "Check your API key, network connection, and account limits.\n"
            )
            continue

        append_qa_log(QA_LOG_PATH, question, documents, answer)
        print(f"\nAssistant:\n{answer}")
        sources = pipeline.sources_for(documents)
        if sources:
            print("\nSources:")
            for source in sources:
                print(f"- {source.source} | Page {source.page}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
