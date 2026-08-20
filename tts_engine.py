import asyncio
import base64
import os
import re
import wave

from google.genai import types

GEMINI_TTS_MODEL = "gemini-3.1-flash-tts-preview"
AUDIO_RATE = 24000

GENRE_PROFILES = {
    "Horror": {
        "gemini_voice": "Enceladus",
        "edge_voice": "en-US-SteffanNeural",
        "edge_rate": "-22%",
        "edge_pitch": "-10Hz",
        "edge_volume": "-5%",
        "label": "Steffan",
        "pause_ms": 900,
        "gemini_tags": "[whispers, trembling, slowly]",
    },
    "Romance": {
        "gemini_voice": "Achernar",
        "edge_voice": "en-US-JennyNeural",
        "edge_rate": "-14%",
        "edge_pitch": "+3Hz",
        "edge_volume": "-8%",
        "label": "Jenny",
        "pause_ms": 500,
        "gemini_tags": "[softly, warmly, with emotion]",
    },
    "Comedy": {
        "gemini_voice": "Puck",
        "edge_voice": "en-US-GuyNeural",
        "edge_rate": "+14%",
        "edge_pitch": "+6Hz",
        "edge_volume": "+4%",
        "label": "Guy",
        "pause_ms": 250,
        "gemini_tags": "[cheerfully, with playful energy]",
    },
    "Mystery": {
        "gemini_voice": "Charon",
        "edge_voice": "en-US-DavisNeural",
        "edge_rate": "-12%",
        "edge_pitch": "-4Hz",
        "edge_volume": "-6%",
        "label": "Davis",
        "pause_ms": 700,
        "gemini_tags": "[serious, slowly, with intrigue]",
    },
}

EMOTION_TWEAKS = {
    "happy": {"rate": "+4%", "pitch": "+2Hz"},
    "sad": {"rate": "-8%", "pitch": "-3Hz"},
    "dark": {"rate": "-10%", "pitch": "-5Hz"},
    "neutral": {"rate": "+0%", "pitch": "+0Hz"},
    "excited": {"rate": "+10%", "pitch": "+4Hz"},
    "calm": {"rate": "-6%", "pitch": "-1Hz"},
}


def _adjust_rate(base_rate, tweak_rate):
    base = int(base_rate.replace("%", ""))
    tweak = int(tweak_rate.replace("%", ""))
    return f"{base + tweak:+d}%"


def _adjust_pitch(base_pitch, tweak_pitch):
    base = int(base_pitch.replace("Hz", ""))
    tweak = int(tweak_pitch.replace("Hz", ""))
    return f"{base + tweak:+d}Hz"


def get_voice_label(genre, provider="edge"):
    profile = GENRE_PROFILES.get(genre, GENRE_PROFILES["Mystery"])
    return profile["gemini_voice"] if provider == "gemini" else profile["label"]


def _split_with_pauses(story_text, pause_ms):
    chunks = [part.strip() for part in re.split(r"(?<=[.!?])\s+", story_text.strip()) if part.strip()]
    if len(chunks) <= 1:
        return story_text.strip()
    pause_tag = f'<break time="{pause_ms}ms"/>'
    return f" {pause_tag} ".join(chunks)


def _build_gemini_prompt(story_text, genre, emotion):
    profile = GENRE_PROFILES.get(genre, GENRE_PROFILES["Mystery"])
    return f"""# Audio Profile
{genre} storyteller matching a {emotion} mood.

# Director's Notes
Deliver with strong {genre.lower()} atmosphere. Let emotion guide pacing and intensity.

# Transcript
{profile["gemini_tags"]} {story_text.strip()}"""


def _save_pcm_as_wav(filename, pcm_bytes):
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_RATE)
        wf.writeframes(pcm_bytes)


def _extract_gemini_pcm(response):
    for part in response.candidates[0].content.parts:
        if part.inline_data and part.inline_data.data:
            data = part.inline_data.data
            return base64.b64decode(data) if isinstance(data, str) else data
    raise ValueError("Gemini TTS returned no audio.")


async def _edge_synthesize(story_text, genre, emotion, output_dir):
    import edge_tts

    profile = GENRE_PROFILES.get(genre, GENRE_PROFILES["Mystery"])
    tweak = EMOTION_TWEAKS.get(emotion, EMOTION_TWEAKS["neutral"])
    audio_path = os.path.join(output_dir, "output.mp3")

    narration = _split_with_pauses(story_text, profile["pause_ms"])
    communicate = edge_tts.Communicate(
        text=narration,
        voice=profile["edge_voice"],
        rate=_adjust_rate(profile["edge_rate"], tweak["rate"]),
        pitch=_adjust_pitch(profile["edge_pitch"], tweak["pitch"]),
        volume=profile["edge_volume"],
    )
    await communicate.save(audio_path)
    return audio_path, profile["label"], "edge"


def _gemini_synthesize(client, story_text, genre, emotion, output_dir):
    profile = GENRE_PROFILES.get(genre, GENRE_PROFILES["Mystery"])
    audio_path = os.path.join(output_dir, "output.wav")
    prompt = _build_gemini_prompt(story_text, genre, emotion)

    response = client.models.generate_content(
        model=GEMINI_TTS_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=profile["gemini_voice"]
                    )
                )
            ),
        ),
    )

    _save_pcm_as_wav(audio_path, _extract_gemini_pcm(response))
    return audio_path, profile["gemini_voice"], "gemini"


def text_to_audio(story_text, genre, emotion, output_dir="static", gemini_client=None):
    provider = os.getenv("TTS_PROVIDER", "edge").lower()

    if provider in {"gemini", "auto"} and gemini_client is not None:
        try:
            return _gemini_synthesize(gemini_client, story_text, genre, emotion, output_dir)
        except Exception:
            if provider == "gemini":
                raise

    return asyncio.run(_edge_synthesize(story_text, genre, emotion, output_dir))
