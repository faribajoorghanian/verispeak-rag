import os
import logging
import torch  

from src.speaker_verification.ecapa_verifier import SpeakerVerifier
from src.asr.whisper_asr import WhisperASR

logging.basicConfig(level=logging.INFO)

class VoiceFrontend:
    def __init__(self, enrollment_audio: str, verification_threshold: float = 0.25):
        self.enrollment_audio = enrollment_audio
        self.threshold = verification_threshold
        
        self.verifier = SpeakerVerifier()
        self.asr = WhisperASR()

    def process_audio(self, test_audio: str) -> dict:
        score, is_same = self.verifier.verify(self.enrollment_audio, test_audio)
        
        if score < self.threshold:
            return {
                "status": "rejected",
                "score": score,
                "transcript": None,
                "message": "Speaker verification failed. Unauthorized user."
            }
            
        transcript = self.asr.transcribe(test_audio)
        return {
            "status": "accepted",
            "score": score,
            "transcript": transcript,
            "message": "Speaker verified successfully."
        }

if __name__ == "__main__":
    print("\n⏳ Initializing VeriSpeak Voice Frontend...")
    
    ENROLLMENT_FILE = "data/enrollment/my_voice.wav"
    TEST_FILE = "data/raw_audio/test.wav"
    
    if not os.path.exists(ENROLLMENT_FILE):
        import shutil
        os.makedirs(os.path.dirname(ENROLLMENT_FILE), exist_ok=True)
        shutil.copy(TEST_FILE, ENROLLMENT_FILE)
        
    try:
        frontend = VoiceFrontend(enrollment_audio=ENROLLMENT_FILE)
        print(f"\n✅ Processing test audio: {TEST_FILE}")
        
        result = frontend.process_audio(TEST_FILE)
        
        print("\n" + "="*50)
        print(f"Status:  {result['status'].upper()}")
        print(f"Score:   {result['score']:.2f}")
        if result['transcript']:
            print(f"Text:    {result['transcript']}")
        print("="*50 + "\n")
        
    except Exception as e:
        print("\n❌ Pipeline Error:", e)