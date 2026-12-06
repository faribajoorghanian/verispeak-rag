import asyncio
import logging
from pathlib import Path

import edge_tts

from src.config import OUTPUT_AUDIO_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TTSBackend:
    def __init__(self, voice: str = "fa-IR-DilaraNeural"):
        # You can change to "fa-IR-FaridNeural" for a male voice
        self.voice = voice

    async def _generate_audio(self, text: str, output_path: str) -> None:
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(output_path)

    async def synthesize(self, text: str, output_path: str | Path | None = None) -> str:
        """Convert text to speech without blocking the running event loop.

        This method is intentionally ``async`` so LangGraph async nodes can
        simply ``await`` it.  Use :meth:`synthesize_sync` only from synchronous
        scripts that are not already inside an event loop.
        """
        if not text or not text.strip():
            raise ValueError("TTS text must not be empty.")

        target = Path(output_path) if output_path else OUTPUT_AUDIO_DIR / "response.mp3"
        target.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Synthesizing speech -> %s", target)
        await self._generate_audio(text, str(target))
        logger.info("Audio successfully saved to: %s", target)
        return str(target)

    def synthesize_sync(self, text: str, output_path: str | Path | None = None) -> str:
        """Synchronous convenience wrapper for CLI use outside an event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.synthesize(text, output_path))
        raise RuntimeError(
            "synthesize_sync() was called from a running event loop; "
            "await TTSBackend.synthesize() instead."
        )
