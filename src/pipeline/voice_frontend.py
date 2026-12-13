import time
import logging
import torch
import torchaudio
import numpy as np
import onnxruntime as ort
from faster_whisper import WhisperModel
from speechbrain.pretrained import EncoderClassifier

from src.config import PROJECT_ROOT

logging.basicConfig(level=logging.INFO)

MODEL_DIR = PROJECT_ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"

class VoiceFrontend:
    def __init__(
        self,
        enrollment_audio: str | None = None,
        load_reference: bool = True,
    ):
        self.asr_model = WhisperModel("small", device="cpu", compute_type="int8")

        self.classifier = None
        self.ort_session = None
        self.onnx_path = str(MODEL_DIR / "ecapa_tdnn.onnx")
        self.enrollment_audio = str(enrollment_audio) if enrollment_audio else None
        self.reference_embedding = None
        if load_reference:
            self._ensure_verifier()
            if self.enrollment_audio:
                self.reference_embedding = self._get_embedding_onnx(
                    self.enrollment_audio
                )

    def _ensure_verifier(self) -> None:
        if self.classifier is not None and self.ort_session is not None:
            return
        self.classifier = EncoderClassifier.from_hparams(
            source=str(MODEL_DIR),
            savedir=str(MODEL_DIR),
        )
        self.ort_session = ort.InferenceSession(self.onnx_path)

    def _get_embedding_onnx(self, audio_path: str) -> torch.Tensor:
        self._ensure_verifier()
        signal, fs = torchaudio.load(audio_path)
        if fs != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)
            signal = resampler(signal)

        with torch.no_grad():
            feats = self.classifier.mods.compute_features(signal)
            feats = self.classifier.mods.mean_var_norm(feats, torch.tensor([1.0]))

        ort_inputs = {'features': feats.numpy()}
        ort_outs = self.ort_session.run(None, ort_inputs)

        return torch.tensor(ort_outs[0]).squeeze()

    def verify_user(self, test_audio: str) -> bool:
        if self.reference_embedding is None:
            raise RuntimeError("No enrollment reference is loaded")
        start_time = time.time()
        
        test_embedding = self._get_embedding_onnx(test_audio)
        
        similarity = torch.nn.functional.cosine_similarity(
            self.reference_embedding.unsqueeze(0), 
            test_embedding.unsqueeze(0)
        )
        
        latency = time.time() - start_time
        score = similarity.item()
        
        logging.info(f"ONNX Auth Latency: {latency:.4f}s | Match Score: {score:.3f}")
        
        return score > 0.25

    def transcribe(self, audio_path: str) -> str:
        segments, _ = self.asr_model.transcribe(audio_path, language="fa")
        return " ".join([segment.text for segment in segments])

    def process_audio(self, audio_path: str) -> dict:
        is_authorized = self.verify_user(audio_path)
        
        if not is_authorized:
            return {"status": "rejected", "transcript": None}
            
        transcript = self.transcribe(audio_path)
        return {"status": "accepted", "transcript": transcript}