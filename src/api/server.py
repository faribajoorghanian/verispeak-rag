import os
import shutil
import uuid
import logging
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.agent.workflow import build_graph, graph_service

logging.basicConfig(level=logging.INFO)

workflow_app = build_graph()

TEMP_AUDIO_DIR = "data/temp_requests"
ENROLLMENT_AUDIO = "data/enrollment/my_voice.wav"
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)

app = FastAPI(title="VeriSpeak RAG API")

class ProcessResponse(BaseModel):
    status: str
    transcript: str | None = None
    ai_response: str | None = None
    audio_url: str | None = None
    query_id: str | None = None

class TopDocumentInfo(BaseModel):
    doc_id: str | None = None
    count: int

class SpeakerAnalyticsResponse(BaseModel):
    speaker_id: str
    total_sessions: int
    total_queries_asked: int
    top_retrieved_documents: list[TopDocumentInfo]

@app.post("/ask", response_model=ProcessResponse)
async def process_voice_query(
    audio_file: UploadFile = File(...),
    session_id: str = Form(default_factory=lambda: str(uuid.uuid4())),
    speaker_id: str = Form(default="user_001"),
    prior_query_id: str | None = Form(default=None)
):
    temp_path = os.path.join(TEMP_AUDIO_DIR, f"temp_{audio_file.filename}")
    
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(audio_file.file, buffer)
            
        initial_state = {
            "audio_path": temp_path,
            "enrollment_audio": ENROLLMENT_AUDIO,
            "transcript": None,
            "ai_response": None,
            "output_audio_path": None,
            "status": "pending",
            "speaker_id": speaker_id,
            "session_id": session_id,
            "prior_query_id": prior_query_id,
            "current_query_id": None,
            "retrieved_chunk_ids": []
        }
        
        final_state = await workflow_app.ainvoke(initial_state)
        
        if final_state["status"] == "rejected":
            return ProcessResponse(status="rejected")
            
        output_path = final_state.get("output_audio_path")
        output_filename = os.path.basename(output_path) if output_path else None
        audio_url = f"/audio/{output_filename}" if output_filename else None
        
        return ProcessResponse(
            status="accepted",
            transcript=final_state.get("transcript"),
            ai_response=final_state.get("ai_response"),
            audio_url=audio_url,
            query_id=final_state.get("current_query_id")
        )
        
    except Exception as e:
        logging.error(f"API Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal Server Error")
        
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.get("/analytics/speaker/{speaker_id}", response_model=SpeakerAnalyticsResponse)
async def get_speaker_analytics(speaker_id: str):
    try:
        analytics = await graph_service.get_speaker_analytics(speaker_id)
        return analytics
    except Exception as e:
        logging.error(f"Analytics API Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch speaker analytics")

@app.get("/audio/{filename}")
def get_audio(filename: str):
    file_path = os.path.join(TEMP_AUDIO_DIR, filename)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="audio/mpeg")
    raise HTTPException(status_code=404, detail="Audio file not found")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)