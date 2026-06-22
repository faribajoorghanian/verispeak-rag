import logging
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from src.pipeline.voice_frontend import VoiceFrontend
from src.rag.query import query_rag_system
from src.pipeline.tts_backend import TTSBackend

logging.basicConfig(level=logging.INFO)

# 1. Update State Schema to include output audio
class VeriSpeakState(TypedDict):
    audio_path: str
    enrollment_audio: str
    transcript: Optional[str]
    ai_response: Optional[str]
    output_audio_path: Optional[str]
    status: str

# 2. Nodes
def process_voice_node(state: VeriSpeakState) -> dict:
    frontend = VoiceFrontend(enrollment_audio=state["enrollment_audio"])
    result = frontend.process_audio(state["audio_path"])
    return {
        "status": result["status"],
        "transcript": result.get("transcript", "")
    }

def rag_node(state: VeriSpeakState) -> dict:
    answer, _ = query_rag_system(state["transcript"])
    return {"ai_response": answer}

def tts_node(state: VeriSpeakState) -> dict:
    # New node to convert AI text response back to voice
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
    
    # Connect RAG directly to TTS, then end
    workflow.add_edge("rag_node", "tts_node")
    workflow.add_edge("tts_node", END)
    
    return workflow.compile()

if __name__ == "__main__":
    print("\n⏳ Initializing VeriSpeak Speech-to-Speech Workflow...")
    app = build_graph()
    
    initial_state = {
        "audio_path": "data/raw_audio/test.wav",
        "enrollment_audio": "data/enrollment/my_voice.wav",
        "transcript": None,
        "ai_response": None,
        "output_audio_path": None,
        "status": "pending"
    }
    
    try:
        final_state = app.invoke(initial_state)
        
        print("\n" + "="*50)
        print(f"VERIFICATION STATUS: {final_state['status'].upper()}")
        print("-" * 50)
        
        if final_state['status'] == 'accepted':
            print(f"🎤 USER TRANSCRIBED TEXT:\n{final_state['transcript']}\n")
            print(f"🤖 VERISPEAK AI RESPONSE:\n{final_state['ai_response']}\n")
            print(f"🔊 AI VOICE RESPONSE GENERATED AT:\n{final_state['output_audio_path']}")
        else:
            print("🚫 Access Denied. Pipeline terminated.")
            
        print("="*50 + "\n")
        
    except Exception as e:
        print(f"\n❌ Execution Error: {e}")