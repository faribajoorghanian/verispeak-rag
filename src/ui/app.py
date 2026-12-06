import os
os.environ["NO_PROXY"] = "localhost, 127.0.0.1, 0.0.0.0"

import requests
import gradio as gr

API_URL = "http://localhost:8000/ask"

def process_voice_assistant(audio_path):
    if not audio_path:
        return "Please record your voice first.", None
        
    try:
        with open(audio_path, "rb") as f:
            files = {"audio_file": (os.path.basename(audio_path), f, "audio/wav")}
            response = requests.post(API_URL, files=files)
            
        if response.status_code == 200:
            data = response.json()
            
            if data["status"] == "rejected":
                return "🚫 VOICE AUTHENTICATION FAILED!\nAccess Denied. The system does not recognize your voice.", None
                
            transcript = data.get("transcript", "")
            ai_response = data.get("ai_response", "")
            audio_url = data.get("audio_url") or ""
            
            full_audio_url = f"http://localhost:8000{audio_url}" if audio_url else None
            
            result_text = (
                f"🔐 AUTHENTICATION: SUCCESSFUL\n"
                f"{'='*40}\n"
                f"🎤 YOUR QUESTION:\n{transcript}\n\n"
                f"🤖 VERISPEAK RESPONSE:\n{ai_response}"
            )
            return result_text, full_audio_url
        else:
            return f"❌ API Error: Server returned status code {response.status_code}", None
            
    except Exception as e:
        return f"❌ Connection Error: Could not connect to FastAPI server.\nDetails: {str(e)}", None

with gr.Blocks(title="VeriSpeak RAG Assistant") as demo:
    gr.Markdown("# VeriSpeak RAG — Persian Speech-to-Speech Assistant")
    gr.Markdown("Record your voice to authenticate and query the grounded knowledge base.")
    
    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(
                sources=["microphone"],
                type="filepath",
                label="Click the microphone icon and speak in Persian"
            )
            submit_btn = gr.Button("Submit Query", variant="primary")
            
        with gr.Column():
            text_output = gr.Textbox(
                label="Pipeline Execution & Logs",
                lines=10,
                interactive=False
            )
            audio_output = gr.Audio(
                label="AI Audio Response",
                autoplay=True
            )
            
    submit_btn.click(
        fn=process_voice_assistant,
        inputs=[audio_input],
        outputs=[text_output, audio_output]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)