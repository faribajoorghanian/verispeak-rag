import asyncio
import os
import logging
import edge_tts

logging.basicConfig(level=logging.INFO)

class TTSBackend:
    def __init__(self, voice="fa-IR-DilaraNeural"): 
        # You can change to "fa-IR-FaridNeural" for a male voice
        self.voice = voice

    async def _generate_audio(self, text: str, output_path: str):
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(output_path)

    def synthesize(self, text: str, output_path: str = "data/output_audio/response.mp3") -> str:
        """Converts text to speech and saves it as an audio file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        print("\n⏳ Synthesizing speech...")
        # Run the async edge-tts function in a synchronous wrapper
        asyncio.run(self._generate_audio(text, output_path))
        print(f"✅ Audio successfully saved to: {output_path}")
        
        return output_path