from flask import Flask, jsonify, render_template, request
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rl_agent import suggest_action, update_q_table
from tts_engine import text_to_audio
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)

app = Flask(__name__)

STATIC_FOLDER = "static"
os.makedirs(STATIC_FOLDER, exist_ok=True)

MODEL = "gemini-3.6-flash"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}

last_state = {"emotion": "neutral", "action": ("Comedy", "Short")}


def analyze_image(image_bytes, mime_type="image/jpeg"):
    prompt = (
        "Describe this image in 2-3 sentences. Then on a new line write ONLY "
        "one word for the dominant emotion: happy, sad, dark, neutral, excited, or calm."
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
    )

    lines = response.text.strip().split("\n")
    description = " ".join(lines[:-1]).strip()
    emotion = lines[-1].strip().lower()

    valid_emotions = ["happy", "sad", "dark", "neutral", "excited", "calm"]
    if emotion not in valid_emotions:
        emotion = "neutral"

    return description, emotion


def generate_story(description, emotion, genre, length):
    length_map = {
        "Tweet": "in exactly 1-2 sentences (like a tweet)",
        "Short": "in 3-4 sentences",
        "Full": "in 2-3 full paragraphs",
    }

    prompt = f"""You are a creative storyteller.

Image description: {description}
Dominant emotion detected: {emotion}
Story genre: {genre}
Story length: {length_map.get(length, 'in 3-4 sentences')}

Write a creative {genre} story inspired by this image. Make it engaging and match the {emotion} mood.
Write ONLY the story, no titles or labels."""

    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text.strip()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_file = request.files["image"]
    image_bytes = image_file.read()
    mime_type = image_file.mimetype or "image/jpeg"

    try:
        description, emotion = analyze_image(image_bytes, mime_type)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    suggested_genre, suggested_length = suggest_action(emotion)

    last_state["emotion"] = emotion
    last_state["action"] = (suggested_genre, suggested_length)

    return jsonify({
        "description": description,
        "emotion": emotion,
        "suggested_genre": suggested_genre,
        "suggested_length": suggested_length,
    })


@app.route("/generate", methods=["POST"])
def generate():
    data = request.json or {}
    description = data.get("description", "")
    emotion = data.get("emotion", "neutral")
    genre = data.get("genre", "Comedy")
    length = data.get("length", "Short")

    last_state["action"] = (genre, length)

    try:
        story = generate_story(description, emotion, genre, length)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    audio_path = None
    voice_name = None
    tts_provider = None
    audio_error = None

    try:
        audio_path, voice_name, tts_provider = text_to_audio(
            story, genre, emotion, STATIC_FOLDER, gemini_client=client
        )
    except Exception as e:
        audio_error = str(e)

    response = {"story": story}
    if audio_path:
        response["audio_url"] = "/" + audio_path.replace("\\", "/")
        response["narrator_voice"] = voice_name
        response["narration_style"] = genre
        response["tts_provider"] = tts_provider
    if audio_error:
        response["warning"] = f"Story ready, but narration failed: {audio_error}"

    return jsonify(response)


@app.route("/feedback", methods=["POST"])
def feedback():
    data = request.json or {}
    rating = int(data.get("rating", 3))
    emotion = last_state["emotion"]
    action = last_state["action"]

    reward = (rating - 3) / 2
    new_q = update_q_table(emotion, action, reward)

    return jsonify({
        "message": "Thank you! Vizora learned from your feedback.",
        "new_q_value": new_q,
    })


if __name__ == "__main__":
    app.run(debug=True)
