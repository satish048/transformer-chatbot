import os
import requests

# === Gemini API-based chatbot response function ===
def response(user_message):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Get a key from https://aistudio.google.com/apikey and set it, "
            "e.g. `export GEMINI_API_KEY=your_key_here`."
        )

    url = f"https://generativelanguage.googleapis.com/v1/models/gemini-1.5-flash:generateContent?key={api_key}"

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "You are a helpful, friendly, and intelligent chatbot. "
                            "Respond to the user's message naturally, like a human would. "
                            "Keep your responses polite, brief, and helpful. "
                            "Only respond as a chatbot; do not repeat or rephrase the user's message."
                        )
                    }
                ]
            },
            {
                "role": "user",
                "parts": [{"text": user_message}]
            }
        ]
    }

    headers = {"Content-Type": "application/json"}
    try:
        response = requests.post(url, json=payload, headers=headers)
        response.raise_for_status()
        result = response.json()
        chat_reply = result["candidates"][0]["content"]["parts"][0]["text"].strip()
        return chat_reply
    except Exception as e:
        return f"Error: {str(e)}"
