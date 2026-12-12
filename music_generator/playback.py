import io
import wave
from pathlib import Path

import numpy as np
from music21 import chord, converter, note

SAMPLE_RATE = 22050
MAX_SECONDS = 600       # refuse previews longer than 10 minutes
RELEASE_SECONDS = 0.15  # how long a note fades after it ends


def notes_from_midi(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("The MIDI file is missing or empty.")

    score = converter.parse(str(path))
    events = []
    for item in score.flatten().secondsMap:
        element = item["element"]
        start = float(item["offsetSeconds"])
        length = float(item["durationSeconds"])
        if length <= 0:
            continue
        if isinstance(element, note.Note):
            pitches = [element.pitch.midi]
        elif isinstance(element, chord.Chord):
            pitches = [p.midi for p in element.pitches]
        else:
            continue
        for pitch_number in pitches:
            events.append((start, length, pitch_number))

    if not events:
        raise ValueError("The MIDI file contains no notes.")
    return events


def render_samples(events, sample_rate=SAMPLE_RATE):
    end = max(start + length for start, length, _pitch in events) + RELEASE_SECONDS
    if end > MAX_SECONDS:
        raise ValueError(f"The music is longer than {MAX_SECONDS // 60} minutes; use fewer notes.")

    audio = np.zeros(int(end * sample_rate) + 1, dtype="float64")

    for start, length, pitch_number in events:
        frequency = 440.0 * 2 ** ((pitch_number - 69) / 12)
        count = int((length + RELEASE_SECONDS) * sample_rate)
        first = int(start * sample_rate)
        count = min(count, len(audio) - first)
        if count <= 0:
            continue

        t = np.arange(count) / sample_rate

        # A main tone plus two quieter overtones (skipping any too high to play)
        tone = np.sin(2 * np.pi * frequency * t)
        for harmonic, loudness in ((2, 0.4), (3, 0.2)):
            if frequency * harmonic < sample_rate / 2:
                tone += loudness * np.sin(2 * np.pi * frequency * harmonic * t)

        attack = np.minimum(1.0, t / 0.01)                      # quick fade-in
        decay = np.exp(-2.5 * t / max(length, 0.3))             # fades like a struck key
        release = np.clip(1.0 - (t - length) / RELEASE_SECONDS, 0.0, 1.0)  # fade-out after the note
        audio[first:first + count] += tone * attack * decay * release

    peak = float(np.abs(audio).max())
    if peak > 0:
        audio *= 0.8 / peak   # keep it loud enough but never clipped
    return audio


def midi_to_wav_bytes(path, sample_rate=SAMPLE_RATE):
    audio = render_samples(notes_from_midi(path), sample_rate)
    pcm = (audio * 32767).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


def save_wav(path, wav_path=None):
    path = Path(path)
    wav_path = Path(wav_path) if wav_path else path.with_suffix(".wav")
    wav_path.write_bytes(midi_to_wav_bytes(path))
    return wav_path