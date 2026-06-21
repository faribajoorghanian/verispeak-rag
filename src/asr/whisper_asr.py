import logging
from faster_whisper import WhisperModel

logging.basicConfig(level=logging.INFO)

class WhisperASR:
    def __init__(self, model_size="large-v3", device="cuda", compute_type="float16"):
        self.model = WhisperModel(
            model_size, 
            device=device, 
            compute_type=compute_type,
            local_files_only=True
        )

    def transcribe(self, audio_path: str) -> str:
        segments, info = self.model.transcribe(audio_path, language="fa")
        return " ".join(seg.text for seg in segments).strip()

if __name__ == "__main__":
    print("\n⏳ Loading Whisper model into GPU (Local Mode)...")
    
    try:
        asr = WhisperASR()
        test_audio = "data/raw_audio/test.mp3"
        print(f"\n✅ Model loaded! Now transcribing '{test_audio}'...")
        
        transcript = asr.transcribe(test_audio)
        print("\n🎉 Transcription Result:")
        print("-" * 30)
        print(transcript)
        print("-" * 30)
    except Exception as e:
        print("\n❌ Error:", e)