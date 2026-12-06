import time
from groq import Groq
from src.config import Config

def test_groq_connection():
    """Tests the connection to Groq API and measures response latency."""
    try:
        client = Groq(api_key=Config.require_llm_key())
        
        print(f"\n⏳ Sending request to {Config.LLM_MODEL_NAME} via Groq...")
        start_time = time.time()
        
        response = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a highly intelligent and fast AI assistant. Reply strictly in Persian (Farsi) in one short and friendly sentence."
                },
                {
                    "role": "user",
                    "content": "سلام! خودت رو معرفی کن و بگو سرعت پردازشت چطوره؟"
                }
            ],
            model=Config.LLM_MODEL_NAME,
        )
        
        end_time = time.time()
        latency = end_time - start_time
        
        print("\n✅ Response Received!")
        print("-" * 50)
        print(response.choices[0].message.content)
        print("-" * 50)
        print(f"⏱️ Total Latency: {latency:.2f} seconds")
        
    except Exception as e:
        print(f"\n❌ Error connecting to Groq: {e}")

if __name__ == "__main__":
    test_groq_connection()