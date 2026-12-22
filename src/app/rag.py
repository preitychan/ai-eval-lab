"""Reusable LangChain RAG pipeline over a single Markdown file.

Indexing:  Markdown file -> split by headers -> split to max chunk size
           -> embed -> persist in a local Chroma store.
Querying:  question -> top-k similarity search -> prompt | llm | parser.

The index lives in its own Chroma collection whose name includes a fingerprint of
the file content, chunk settings and embedding model. Change any of them and a
fresh index is built automatically; otherwise the stored index is reused, so
repeated test runs do not pay for embeddings again.
"""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.config import BASE_URL, CHAT_MODEL, EMBEDDING_MODEL

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PERSIST_DIR = PROJECT_ROOT / ".chroma"

SYSTEM_PROMPT = """You are a friendly support assistant for Acme Gadgets.
Answer the customer's question using ONLY the context provided. Be concise and polite.
If the context does not contain the answer, say you don't have that information and
direct the customer to the Acme support team. Do not use outside knowledge."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


@dataclass
class RagResult:
    answer: str
    retrieval_context: list[str]


def split_markdown(text: str, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split on Markdown headers first, then cap each piece at chunk_size."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,  # keep the heading text in the chunk for better retrieval
    )
    sections = header_splitter.split_text(text)
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return size_splitter.split_documents(sections)


def default_embeddings() -> Embeddings:
    kwargs = {"model": EMBEDDING_MODEL}
    if BASE_URL:
        # Local OpenAI-compatible servers (e.g. Ollama) need raw text input,
        # not the token arrays OpenAIEmbeddings sends by default.
        kwargs.update(base_url=BASE_URL, check_embedding_ctx_length=False)
    return OpenAIEmbeddings(**kwargs)


def default_llm() -> ChatOpenAI:
    kwargs = {"model": CHAT_MODEL, "temperature": 0}
    if BASE_URL:
        kwargs["base_url"] = BASE_URL
    return ChatOpenAI(**kwargs)


class RagPipeline:
    def __init__(
        self,
        doc_path: str | Path,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        top_k: int = 2,
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        embeddings: Embeddings | None = None,
        llm=None,
    ):
        self.doc_path = Path(doc_path)
        self.top_k = top_k
        self.llm = llm or default_llm()

        text = self.doc_path.read_text()
        fingerprint = hashlib.sha256(
            f"{text}|{chunk_size}|{chunk_overlap}|{EMBEDDING_MODEL}".encode()
        ).hexdigest()[:10]
        stem = re.sub(r"[^a-zA-Z0-9_-]", "-", self.doc_path.stem)
        collection_name = f"{stem}-{fingerprint}"

        self.store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings or default_embeddings(),
            persist_directory=str(persist_dir),
        )
        if not self.store.get(limit=1)["ids"]:  # empty -> first run for this fingerprint
            chunks = split_markdown(text, chunk_size, chunk_overlap)
            self.store.add_documents(chunks)

        self.chain = PROMPT | self.llm | StrOutputParser()

    def retrieve(self, question: str) -> list[str]:
        docs = self.store.similarity_search(question, k=self.top_k)
        return [d.page_content for d in docs]

    def answer(self, question: str) -> RagResult:
        context = self.retrieve(question)
        answer = self.chain.invoke(
            {"context": "\n\n".join(context), "question": question}
        )
        return RagResult(answer=answer, retrieval_context=context)
