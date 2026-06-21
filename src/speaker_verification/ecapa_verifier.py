import logging
from speechbrain.pretrained import SpeakerRecognition

logging.basicConfig(level=logging.INFO)

class SpeakerVerifier:
    def __init__(self, model_source="pretrained_models/spkrec-ecapa-voxceleb", device="cuda"):
        self.verifier = SpeakerRecognition.from_hparams(
            source=model_source,
            savedir=model_source,
            run_opts={"device": device}
        )

    def verify(self, audio_path1: str, audio_path2: str) -> tuple[float, bool]:
        score, prediction = self.verifier.verify_files(audio_path1, audio_path2)
        return score.item(), prediction.item()

if __name__ == "__main__":
    print("\n⏳ Loading ECAPA-TDNN Speaker Verification model...")
    
    try:
        verifier = SpeakerVerifier()
        print("\n✅ Model loaded successfully!")
        
        audio1 = "data/raw_audio/test.wav"
        audio2 = "data/raw_audio/test.wav"
        
        print(f"\nComparing '{audio1}' with '{audio2}'...")
        score, is_same = verifier.verify(audio1, audio2)
        
        print("\n🔍 Verification Result:")
        print("-" * 30)
        print(f"Similarity Score: {score:.2f}")
        print(f"Same Speaker? : {'Yes ✅' if is_same else 'No ❌'}")
        print("-" * 30)
        
    except Exception as e:
        print("\n❌ Error:", e)