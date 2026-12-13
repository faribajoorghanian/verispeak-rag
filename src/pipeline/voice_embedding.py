"""ECAPA-TDNN voice embedding extraction and SQLite blob helpers.

Heavy ML imports are intentionally lazy so importing the API (and running
offline tests) does not load torch, torchaudio, speechbrain, or onnxruntime.
"""

from __future__ import annotations

import array
import logging
from functools import lru_cache
from pathlib import Path

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

MODEL_DIR = PROJECT_ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"


@lru_cache(maxsize=1)
def _load_embedder():
    import onnxruntime as ort
    import torch
    from speechbrain.pretrained import EncoderClassifier

    classifier = EncoderClassifier.from_hparams(
        source=str(MODEL_DIR),
        savedir=str(MODEL_DIR),
    )
    onnx_path = str(MODEL_DIR / "ecapa_tdnn.onnx")
    session = ort.InferenceSession(onnx_path)
    return torch, classifier, session


def extract_voice_embedding(audio_path: str) -> list[float]:
    """Extract a normalized ECAPA-TDNN embedding from an audio file."""
    import torchaudio

    torch, classifier, session = _load_embedder()
    signal, sample_rate = torchaudio.load(audio_path)
    if sample_rate != 16000:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sample_rate,
            new_freq=16000,
        )
        signal = resampler(signal)

    with torch.no_grad():
        features = classifier.mods.compute_features(signal)
        features = classifier.mods.mean_var_norm(
            features,
            torch.tensor([1.0]),
        )

    outputs = session.run(None, {"features": features.numpy()})
    embedding = outputs[0].reshape(-1)
    values = [float(value) for value in embedding]
    if not values:
        raise ValueError("ECAPA-TDNN returned an empty embedding")
    return values


def embedding_to_blob(embedding: list[float]) -> tuple[bytes, int]:
    """Serialize a float vector to a compact SQLite BLOB."""
    if not embedding:
        raise ValueError("voice embedding is empty")
    values = array.array("f", (float(value) for value in embedding))
    return values.tobytes(), len(values)


def blob_to_embedding(blob: bytes | bytearray | memoryview | None, dimension: int | None) -> list[float]:
    """Deserialize a SQLite BLOB into a float vector."""
    if not blob:
        return []
    values = array.array("f")
    values.frombytes(bytes(blob))
    if dimension is not None and len(values) != int(dimension):
        logger.warning(
            "Voice embedding dimension mismatch: stored=%s expected=%s",
            len(values),
            dimension,
        )
    return [float(value) for value in values]


def model_available() -> bool:
    """Return True when the local ECAPA-TDNN artifacts are present."""
    return (
        (MODEL_DIR / "hyperparams.yaml").exists()
        and (MODEL_DIR / "ecapa_tdnn.onnx").exists()
    )


def model_path() -> Path:
    return MODEL_DIR
