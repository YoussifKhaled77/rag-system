"""Local retrieval and Groq answer generation for the RAG application."""

import os
import re
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import VectorStore

RETRIEVAL_K = 4
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
INSUFFICIENT_INFORMATION = (
    "I don't have enough information in the provided documents to answer that."
)
PLACEHOLDER_API_KEYS = {
    "",
    "your_groq_api_key_here",
    "replace_with_your_groq_api_key",
}
_CITATION_PATTERN = re.compile(r"\[([^\[\]]+?:[^\[\]]+?)\]")


@dataclass(frozen=True)
class RetrievedSource:
    """A unique source/page pair returned from retrieval."""

    source: str
    page: int

    @property
    def citation(self) -> str:
        return f"[{self.source}:{self.page}]"


@dataclass
class RAGResult:
    """The answer and evidence returned for one question."""

    question: str
    answer: str
    retrieved_documents: list[Document]
    sources: list[RetrievedSource]


def create_local_embeddings() -> HuggingFaceEmbeddings:
    """Create local sentence-transformer embeddings (no remote embedding API)."""
    model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def groq_api_key_configured() -> bool:
    """Return whether a non-placeholder Groq key is present in the environment."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    return api_key.lower() not in PLACEHOLDER_API_KEYS


def create_groq_chat_model() -> ChatGroq:
    """Create the configurable Groq chat model, requiring a local API key."""
    if not groq_api_key_configured():
        raise ValueError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and add your key."
        )
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        temperature=0,
    )


class RAGPipeline:
    """Keep vector retrieval separate from answer generation."""

    def __init__(self, vector_store: VectorStore, chat_model: Runnable) -> None:
        self.vector_store = vector_store
        self.chat_model = chat_model
        self.answer_chain = (
            ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Answer the question using only the supplied document context. "
                        "If it does not contain enough evidence, say that you do not "
                        "have enough information in the provided documents. Do not "
                        "guess or use outside knowledge. Cite each factual claim with "
                        "the exact source/page token shown in context, for example "
                        "[paper.pdf:3]. Never invent or alter a citation.",
                    ),
                    (
                        "human",
                        "Question:\n{question}\n\n"
                        "Retrieved context:\n{context}\n\n"
                        "Write a concise, grounded answer.",
                    ),
                ]
            )
            | chat_model
            | StrOutputParser()
        )

    def retrieve(self, question: str) -> list[Document]:
        """Return at most the four nearest chunks from the local vector store."""
        return self.vector_store.similarity_search(question, k=RETRIEVAL_K)

    @staticmethod
    def sources_for(documents: list[Document]) -> list[RetrievedSource]:
        sources: list[RetrievedSource] = []
        seen: set[tuple[str, int]] = set()
        for document in documents:
            source = str(document.metadata.get("source", "unknown"))
            try:
                page = int(document.metadata.get("page", 1))
            except (TypeError, ValueError):
                page = 1
            identity = (source, page)
            if identity not in seen:
                sources.append(RetrievedSource(source=source, page=page))
                seen.add(identity)
        return sources

    def generate_answer(self, question: str, documents: list[Document]) -> str:
        """Generate a context-grounded answer and reject citations not retrieved."""
        if not documents:
            return INSUFFICIENT_INFORMATION

        sources = self.sources_for(documents)
        context_parts: list[str] = []
        for document in documents:
            source = self.sources_for([document])[0]
            context_parts.append(f"{source.citation}\n{document.page_content}")
        context = "\n\n".join(context_parts)
        answer = self.answer_chain.invoke(
            {"question": question, "context": context}
        ).strip()

        allowed_citations = {source.citation for source in sources}
        found_citations: set[str] = set()

        def keep_retrieved_citation(match: re.Match[str]) -> str:
            citation = match.group(0)
            if citation not in allowed_citations:
                return ""
            found_citations.add(citation)
            return citation

        answer = _CITATION_PATTERN.sub(keep_retrieved_citation, answer)
        no_answer = any(
            phrase in answer.lower()
            for phrase in (
                "don't have enough information",
                "do not have enough information",
                "not enough information",
                "cannot answer from the provided",
            )
        )
        if not found_citations and not no_answer:
            answer = f"{answer.rstrip()}\n\nSources: {' '.join(sorted(allowed_citations))}"
        return answer or INSUFFICIENT_INFORMATION

    def answer_question(self, question: str) -> RAGResult:
        """Retrieve evidence, generate an answer, and return source information."""
        documents = self.retrieve(question)
        answer = self.generate_answer(question, documents)
        return RAGResult(
            question=question,
            answer=answer,
            retrieved_documents=documents,
            sources=self.sources_for(documents),
        )
