from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, render_template, request

from src.chatbot import DEFAULT_MODEL, KpeleFrenchChatbot


app = Flask(__name__)
chatbot: KpeleFrenchChatbot | None = None
startup_error: str | None = None

try:
    chatbot = KpeleFrenchChatbot(DEFAULT_MODEL)
except Exception as exc:  # pragma: no cover - visible in /api/health
    startup_error = str(exc)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "ok": chatbot is not None,
            "model_path": str(Path(DEFAULT_MODEL)),
            "error": startup_error,
            "features": [
                "conversation_memory",
                "intent_detection",
                "dictionary_retrieval",
                "service_phrase_patterns",
                "paragraph_translation",
                "word_by_word_translation",
                "audio_reference_analysis",
                "generated_voice_browser",
            ],
        }
    )


@app.post("/api/chat")
def chat():
    if chatbot is None:
        return jsonify({"error": startup_error or "Modele non charge."}), 503
    payload = request.get_json(force=True, silent=True) or {}
    message = str(payload.get("message", "")).strip()
    direction = str(payload.get("direction", "auto"))
    history = payload.get("history", [])
    if not isinstance(history, list):
        history = []
    response = chatbot.reply(message, direction, history[-12:])
    return jsonify(response)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
