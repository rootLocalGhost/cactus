import os
import gradio as gr
from gradio_app import create_app, CUSTOM_CSS

if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 7860))
    print(f"Starting Needle 3 & Whistle Gradio Web UI on http://127.0.0.1:{port} ...")
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )

