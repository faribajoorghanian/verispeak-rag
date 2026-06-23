import logging
import asyncio
import hashlib
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from src.pipeline.voice_frontend import VoiceFrontend
from src.rag.query import query_rag_system
from src.pipeline.tts_backend import TTSBackend

# --- Add these imports for Graph Memory ---
import os
import uuid
from src.graph_memory.graph_service import GraphMemoryService
# ----------------------------------------

logging.basicConfig(level=logging.INFO)

# --- Initialize Graph Service ---
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "your_password") # Replace with actual password

# We instantiate it globally for the workflow
graph_service = GraphMemoryService(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
# --------------------------------

# 1. Update State Schema to include memory tracking
class VeriSpeakState(TypedDict):
    audio_path: str
    enrollment_audio: str
    transcript: Optional[str]
    ai_response: Optional[str]
    output_audio_path: Optional[str]
    status: str
    
    # --- New fields for graph tracking ---
    speaker_id: str
    session_id: str
    prior_query_id: Optional[str]
    current_query_id: Optional[str]
    retrieved_chunk_ids: list[str]
    # -------------------------------------

# 2. Nodes
def process_voice_node(state: VeriSpeakState) -> dict:
    frontend = VoiceFrontend(enrollment_audio=state["enrollment_audio"])
    result = frontend.process_audio(state["audio_path"])
    return {
        "status": result["status"],
        "transcript": result.get("transcript", "")
    }

async def rag_node(state: VeriSpeakState) -> dict:
    transcript = state["transcript"]
    speaker_id = state["speaker_id"]
    prior_query_id = state["prior_query_id"]

    try:
        history_boosts = await graph_service.get_speaker_retrieval_history(speaker_id)
        session_context = await graph_service.get_session_context_docs(prior_query_id) if prior_query_id else []
    except Exception as e:
        logging.warning(f"Neo4j Read Error: {e}")
        history_boosts, session_context = [], []

    answer, docs = query_rag_system(transcript)
    
    # --- SMART ID GENERATION SECTION ---
    retrieved_chunk_ids = []
    if docs:
        if isinstance(docs, str):
            doc_hash = hashlib.md5(docs.encode('utf-8')).hexdigest()
            retrieved_chunk_ids.append(doc_hash)
            
        elif isinstance(docs, list):
            for doc in docs:
                if hasattr(doc, "metadata") and isinstance(doc.metadata, dict) and "id" in doc.metadata:
                    retrieved_chunk_ids.append(str(doc.metadata["id"]))
                elif isinstance(doc, str):
                    doc_hash = hashlib.md5(doc.encode('utf-8')).hexdigest()
                    retrieved_chunk_ids.append(doc_hash)
    # -----------------------------------

    current_query_id = None
    try:
        current_query_id = await graph_service.record_query_event(
            speaker_id=speaker_id,
            session_id=state["session_id"],
            query_transcript=transcript,
            retrieved_chunk_ids=retrieved_chunk_ids,
            prior_query_id=prior_query_id
        )
    except Exception as e:
        logging.error(f"Neo4j Write Error: {e}")

    return {
        "ai_response": answer,
        "current_query_id": current_query_id,
        "retrieved_chunk_ids": retrieved_chunk_ids
    }

def tts_node(state: VeriSpeakState) -> dict:
    tts = TTSBackend(voice="fa-IR-DilaraNeural")
    output_path = tts.synthesize(state["ai_response"])
    return {"output_audio_path": output_path}

# 3. Router
def route_after_voice(state: VeriSpeakState) -> str:
    if state["status"] == "accepted":
        return "rag_node"
    return END

# 4. Compile Graph
def build_graph():
    workflow = StateGraph(VeriSpeakState)
    
    workflow.add_node("process_voice", process_voice_node)
    workflow.add_node("rag_node", rag_node)
    workflow.add_node("tts_node", tts_node)
    
    workflow.set_entry_point("process_voice")
    workflow.add_conditional_edges("process_voice", route_after_voice)
    
    workflow.add_edge("rag_node", "tts_node")
    workflow.add_edge("tts_node", END)
    
    return workflow.compile()

if __name__ == "__main__":
    print("\n⏳ Initializing VeriSpeak Speech-to-Speech Workflow...")
    
    # Initialize the Neo4j schema synchronously before running
    from src.graph_memory.schema_init import initialize_schema
    from neo4j import GraphDatabase
    
    try:
        sync_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        initialize_schema(sync_driver)
        sync_driver.close()
        print("✅ Neo4j Schema Initialized.")
    except Exception as e:
        print(f"⚠️ Neo4j Schema Init Failed (Check if DB is running): {e}")

    app = build_graph()
    
    # Setup initial state with required graph tracking fields
    initial_state = {
        "audio_path": "data/raw_audio/test.wav",
        "enrollment_audio": "data/enrollment/my_voice.wav",
        "transcript": None,
        "ai_response": None,
        "output_audio_path": None,
        "status": "pending",
        
        "speaker_id": "user_001",           # Mock ID for testing
        "session_id": str(uuid.uuid4()),    # Generate a unique session per run
        "prior_query_id": None,             # First query has no prior
        "current_query_id": None,
        "retrieved_chunk_ids": []
    }
    
    try:
        final_state = app.invoke(initial_state)
        
        print("\n" + "="*50)
        print(f"VERIFICATION STATUS: {final_state['status'].upper()}")
        print("-" * 50)
        
        if final_state['status'] == 'accepted':
            print(f"🎤 USER TRANSCRIBED TEXT:\n{final_state['transcript']}\n")
            print(f"🤖 VERISPEAK AI RESPONSE:\n{final_state['ai_response']}\n")
            print(f"🔗 NEO4J QUERY ID GENERATED:\n{final_state.get('current_query_id', 'None')}\n")
            print(f"🔊 AI VOICE RESPONSE GENERATED AT:\n{final_state['output_audio_path']}")
        else:
            print("🚫 Access Denied. Pipeline terminated.")
            
        print("="*50 + "\n")
        
    except Exception as e:
        print(f"\n❌ Execution Error: {e}")