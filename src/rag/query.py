import logging
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from src.config import Config

logging.basicConfig(level=logging.INFO)

DB_DIR = "data/chroma_db"

def query_rag_system(question: str) -> tuple[str, str]:
    """Retrieves context from ChromaDB and generates an answer using Groq LLM."""
    
    # 1. Load Embeddings and Vector DB
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vector_db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    
    # 2. Retrieve relevant chunks
    docs = vector_db.similarity_search(question, k=2)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # 3. Setup LLM
    llm = ChatGroq(
        temperature=0.1,
        model_name=Config.LLM_MODEL_NAME,
        api_key=Config.GROQ_API_KEY
    )
    
    # 4. Create Prompt Template
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are VeriSpeak's AI assistant. Answer the user's question strictly in Persian (Farsi) based ONLY on the provided context. If the context does not contain the answer, say you don't know.\n\nContext:\n{context}"),
        ("user", "{question}")
    ])
    
    # 5. Generate Response
    chain = prompt_template | llm
    response = chain.invoke({"context": context, "question": question})
    
    return response.content, context

if __name__ == "__main__":
    print("\n⏳ Testing VeriSpeak RAG System...")
    
    # A test question based on the document we ingested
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