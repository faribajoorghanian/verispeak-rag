import os
from dotenv import load_dotenv

# Load environment variables from the .env file at the project root
load_dotenv()

class Config:
    """Centralized configuration class for the VeriSpeak project."""
    
    # LLM Settings
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    LLM_MODEL_NAME = "llama-3.3-70b-versatile"
    
    @classmethod
    def validate(cls):
        """Checks if all required API keys and variables are present."""
        if not cls.GROQ_API_KEY:
            raise ValueError("❌ GROQ_API_KEY is missing. Please check your .env file.")

# Run a quick validation when the config is imported
Config.validate()