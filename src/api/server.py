import logging
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import shutil

from src.pipeline.voice_frontend import VoiceFrontend
from src.rag.query import query_rag_system
from src.pipeline.tts_backend import TTSBackend

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="VeriSpeak RAG API")

frontend = VoiceFrontend()
tts = TTSBackend(voice="fa-IR-DilaraNeural")

TEMP_AUDIO_DIR = "data/temp_requests"
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)

class ProcessResponse(BaseModel):
    status: str
    transcript: str | None = None
    ai_response: str | None = None
    audio_url: str | None = None

@app.post("/ask", response_model=ProcessResponse)
def process_voice_query(audio_file: UploadFile = File(...)):
    temp_path = os.path.join(TEMP_AUDIO_DIR, f"temp_{audio_file.filename}")
    
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(audio_file.file, buffer)
            
        result = frontend.process_audio(temp_path)
        
        if result["status"] == "rejected":
            return ProcessResponse(status="rejected")
            
        transcript = result["transcript"]
        answer, _ = query_rag_system(transcript)
        
        output_filename = f"response_{audio_file.filename}.mp3"
        output_path = os.path.join(TEMP_AUDIO_DIR, output_filename)
        tts.synthesize(answer, output_path)
        
        return ProcessResponse(
            status="accepted",
            transcript=transcript,
            ai_response=answer,
            audio_url=f"/audio/{output_filename}"
        )
        
    except Exception as e:
        logging.error(f"API Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal Server Error")
        
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.get("/audio/{filename}")
def get_audio(filename: str):
    file_path = os.path.join(TEMP_AUDIO_DIR, filename)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="audio/mpeg")
    raise HTTPException(status_code=404, detail="Audio file not found")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)