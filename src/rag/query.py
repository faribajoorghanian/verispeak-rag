import hashlib
import logging
from functools import lru_cache
from typing import Iterable, Optional

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate

from src.config import CHROMA_DIR, Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the multilingual embedding model once per process."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_vector_db() -> Chroma:
    """Load the persisted Chroma collection once per process."""
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embeddings(),
    )


def get_doc_chunk_id(doc) -> str:
    """Return a stable chunk id, falling back to a content hash."""
    metadata = getattr(doc, "metadata", None) or {}
    for key in ("id", "chunk_id"):
        value = metadata.get(key)
        if value:
            return str(value)
    content = getattr(doc, "page_content", "") or ""
    return hashlib.md5(content.encode("utf-8")).hexdigest()


def get_doc_source(doc) -> str:
    metadata = getattr(doc, "metadata", None) or {}
    source = metadata.get("source") or metadata.get("file_path") or "project_info.txt"
    return str(source).replace("\\", "/").split("/")[-1]


def retrieve_documents(
    question: str,
    k: int = 4,
    boost_ids: Optional[Iterable[str]] = None,
):
    """Retrieve relevant chunks with an optional graph-memory boost.

    A small candidate pool is fetched, then chunks seen in the speaker's
    history/session are moved to the front.  Failures degrade to an empty
    result so a missing/empty Chroma store does not crash the agent.
    """
    try:
        db = get_vector_db()
        pool_size = max(k, 8)
        documents = db.similarity_search(question, k=pool_size)
    except Exception as exc:  # pragma: no cover - depends on local DB state
        logger.error("Chroma retrieval failed: %s", exc)
        return []

    boost_set = {str(item) for item in (boost_ids or []) if item}
    if boost_set and documents:
        indexed = list(enumerate(documents))
        indexed.sort(key=lambda pair: (0 if get_doc_chunk_id(pair[1]) in boost_set else 1, pair[0]))
        documents = [doc for _, doc in indexed]

    return documents[:k]


def format_context(documents) -> str:
    return "\n\n".join(getattr(doc, "page_content", str(doc)) for doc in documents)


def get_llm(temperature: float = 0.1):
    """Create a ChatGroq client, validating the key only when needed."""
    from langchain_groq import ChatGroq

    api_key = Config.require_llm_key()
    return ChatGroq(
        temperature=temperature,
        model_name=Config.LLM_MODEL_NAME,
        api_key=api_key,
    )


def generate_answer(question: str, documents, tool_context: str | None = None) -> str:
    """Generate a grounded Persian answer from retrieved documents."""
    context = format_context(documents)
    llm = get_llm()

    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are VeriSpeak's AI assistant. Answer the user's question "
                "strictly in Persian (Farsi) based ONLY on the provided context "
                "and tool results. If the context does not contain the answer, "
                "say you don't know. Do not invent facts.\n\n"
                "Context:\n{context}\n\nTool results:\n{tool_context}",
            ),
            ("user", "{question}"),
        ]
    )

    chain = prompt_template | llm
    response = chain.invoke(
        {
            "context": context or "—",
            "tool_context": tool_context or "—",
            "question": question,
        }
    )
    return response.content


def query_rag_system(question: str) -> tuple[str, str]:
    """Backward-compatible helper: returns ``(answer, context)``."""
    documents = retrieve_documents(question, k=2)
    context = format_context(documents)
    answer = generate_answer(question, documents)
    return answer, context


if __name__ == "__main__":
    print("\n⏳ Testing VeriSpeak RAG System...")

    test_query = "سیستم وری‌اسپیک از چه مدل‌هایی استفاده می‌کند؟"
    print(f"\n❓ Question: {test_query}")

    try:
        answer, retrieved_context = query_rag_system(test_query)

        print("\n📄 Retrieved Context (From ChromaDB):")
        print("-" * 50)
        print(retrieved_context)
        print("-" * 50)

        print("\n🤖 AI Answer (From Llama 3.3 via Groq):")
        print("-" * 50)
        print(answer)
        print("-" * 50)

    except Exception as e:
        print(f"\n❌ Error: {e}")
