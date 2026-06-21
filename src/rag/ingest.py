import os
import logging
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

logging.basicConfig(level=logging.INFO)

DOCS_DIR = "data/documents"
DB_DIR = "data/chroma_db"

def build_vector_database():
    """Reads documents, chunks them, and stores embeddings in ChromaDB."""
    print("\n⏳ Loading documents from directory...")
    
    # Load text files with UTF-8 encoding
    loader = DirectoryLoader(
        DOCS_DIR, 
        glob="**/*.txt", 
        loader_cls=TextLoader, 
        loader_kwargs={'encoding': 'utf-8'}
    )
    documents = loader.load()
    
    if not documents:
        print("❌ No documents found. Please add a .txt file to 'data/documents'.")
        return

    print(f"✅ Loaded {len(documents)} document(s).")
    
    print("\n⏳ Splitting text into smaller chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks.")

    print("\n⏳ Loading Multilingual Embedding Model (Downloading on first run)...")
    # Using a fast multilingual model optimized for non-English languages including Persian
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    print("\n⏳ Building and saving Chroma Vector Database...")
    vector_db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=DB_DIR
    )
    
    print(f"\n🎉 Success! Vector database initialized and saved locally at '{DB_DIR}'.")

if __name__ == "__main__":
    os.makedirs(DOCS_DIR, exist_ok=True)
    build_vector_database()