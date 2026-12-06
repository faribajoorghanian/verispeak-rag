import hashlib
import logging
import os
import shutil

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from src.config import CHROMA_DIR, DOCUMENTS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_vector_database(reset: bool = True):
    """Read documents, chunk them, and store embeddings in ChromaDB.

    ``reset=True`` (the default) guarantees a clean re-ingestion instead of
    silently appending duplicate chunks to an old collection.
    """
    os.makedirs(DOCUMENTS_DIR, exist_ok=True)

    if reset and CHROMA_DIR.exists():
        logger.info("Removing existing ChromaDB at %s", CHROMA_DIR)
        shutil.rmtree(CHROMA_DIR, ignore_errors=True)

    print("\n⏳ Loading documents from directory...")

    loader = DirectoryLoader(
        str(DOCUMENTS_DIR),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()

    if not documents:
        print("❌ No documents found. Please add a .txt file to 'data/documents'.")
        return

    print(f"✅ Loaded {len(documents)} document(s).")

    print("\n⏳ Splitting text into smaller chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks = text_splitter.split_documents(documents)

    for chunk in chunks:
        chunk.metadata["id"] = hashlib.md5(
            chunk.page_content.encode("utf-8")
        ).hexdigest()
        source = chunk.metadata.get("source")
        if source:
            chunk.metadata["source"] = os.path.basename(str(source))

    print(f"✅ Created {len(chunks)} chunks.")

    print("\n⏳ Loading Multilingual Embedding Model (Downloading on first run)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    print("\n⏳ Building and saving Chroma Vector Database...")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    print(f"\n🎉 Success! Vector database initialized and saved locally at '{CHROMA_DIR}'.")


if __name__ == "__main__":
    build_vector_database()
