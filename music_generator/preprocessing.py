"""Turn MIDI files into numbers the LSTM can learn from.
For every file:
  load -> pick the melody (highest part) -> keep the top note of every chord
  -> round durations -> move to C major / A minor -> tokens like "60_1"
Then:
  tokens -> integer ids -> training windows (32 tokens in, next token out)
"""

import json
from pathlib import Path

import numpy as np
from music21 import chord, note, pitch

from music_generator.midi_loader import load_midi

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_DIR / "processed"

DATA_FILE = "training_data.npz"
VOCAB_FILE = "vocabulary.json"

SEQUENCE_LENGTH = 32   # how many notes the model sees before predicting
DURATION_STEP = 0.25   # durations are rounded to a sixteenth note
MAX_DURATION = 4.0     # longest note we keep (a whole note)
MIN_EXAMPLES = 500     # fewer training examples than this is too little data


# TOKENS

def make_token(pitch_number, duration):
    """Build a token from a MIDI pitch and a duration.   (60, 1.0) -> "60_1" """
    return f"{pitch_number}_{duration:g}"


def parse_token(token):
    """Split a token back into numbers.   "60_1" -> (60, 1.0) """
    pitch_text, duration_text = token.split("_")
    return int(pitch_text), float(duration_text)


def describe_token(token):
    """Human-readable text.   "60_1" -> "C4 for 1 beat(s)" """
    pitch_number, duration = parse_token(token)
    name = pitch.Pitch(midi=pitch_number).nameWithOctave
    return f"{name} for {duration:g} beat(s)"


def quantize_duration(quarter_length):
    """Round a duration to the nearest 0.25 beat, between 0.25 and 4.

    1.0 -> 1.0     0.9 -> 1.0     0.0 -> 0.25     8.0 -> 4.0
    """
    steps = max(1, round(float(quarter_length) / DURATION_STEP))
    return min(steps * DURATION_STEP, MAX_DURATION)


# FINDING THE MELODY

def top_pitch(element):
    """Highest MIDI pitch of a note or chord (None for anything else)."""
    if isinstance(element, note.Note):
        return element.pitch.midi
    if isinstance(element, chord.Chord):
        return max(p.midi for p in element.pitches)
    return None


def pick_melody_part(score):
    """Return the part with the highest average pitch (the melody).

    If the file has only one part, that part is used.
    Returns None if no part contains any notes.
    """
    parts = list(getattr(score, "parts", []))
    candidates = parts if parts else [score]

    best_part, best_average = None, None
    for part in candidates:
        pitches = [top_pitch(e) for e in part.flatten().notes]
        pitches = [p for p in pitches if p is not None]
        if not pitches:
            continue
        average = sum(pitches) / len(pitches)
        if best_average is None or average > best_average:
            best_part, best_average = part, average
    return best_part


# MOVING TO C MAJOR / A MINOR

def shift_for_key(tonic_pitch_class, mode):
    """Semitones to move a song so it ends up in C major or A minor.

    Always the shortest move (at most 6 semitones up or down).
    D major (tonic 2) -> -2      G major (tonic 7) -> +5      A minor -> 0
    """
    target = 9 if mode == "minor" else 0   # A = 9, C = 0
    shift = (target - tonic_pitch_class) % 12
    return shift - 12 if shift > 6 else shift


def detect_shift(score):
    """Ask music21 for the song's key and return the shift. 0 if it fails."""
    try:
        key = score.analyze("key")
        return shift_for_key(key.tonic.pitchClass, key.mode)
    except Exception:
        return 0

def extract_tokens(score, transpose=True):
    """Turn a music21 score into a list of tokens (the melody line)."""
    part = pick_melody_part(score)
    if part is None:
        return []

    shift = detect_shift(score) if transpose else 0

    # If several notes start at the same moment, keep only the highest one
    by_offset = {}
    for element in part.flatten().notes:
        pitch_number = top_pitch(element)
        if pitch_number is None:
            continue
        start = round(float(element.offset), 4)
        duration = quantize_duration(element.quarterLength)
        if start not in by_offset or pitch_number > by_offset[start][0]:
            by_offset[start] = (pitch_number, duration)

    tokens = []
    for start in sorted(by_offset):
        pitch_number, duration = by_offset[start]
        pitch_number += shift
        if 0 <= pitch_number <= 127:   # the valid MIDI range
            tokens.append(make_token(pitch_number, duration))
    return tokens


def process_file(path, sequence_length=SEQUENCE_LENGTH, transpose=True):
    """Load one MIDI file and return (tokens, problem).

    problem is an empty string when everything is fine.
    """
    try:
        score = load_midi(path)
    except ValueError as error:
        return [], str(error)

    tokens = extract_tokens(score, transpose)
    needed = sequence_length + 1
    if len(tokens) < needed:
        return [], f"only {len(tokens)} usable notes (need {needed})"
    return tokens, ""


# TOKENS -> NUMBERS -> TRAINING DATA

def build_vocabulary(sequences):
    """List every different token once (sorted by pitch, then length).

    Returns (vocabulary, token_to_id). The position of a token in the
    vocabulary list is its integer id.
    """
    unique = sorted({token for tokens in sequences for token in tokens}, key=parse_token)
    token_to_id = {token: index for index, token in enumerate(unique)}
    return unique, token_to_id


def make_training_data(sequences, token_to_id, sequence_length=SEQUENCE_LENGTH,
                       step=1, min_examples=MIN_EXAMPLES):
    """Slide a window over every song.

    Returns (inputs, targets):
      inputs  has shape (examples, sequence_length)  - ids the model reads
      targets has shape (examples,)                  - the id that comes next
    """
    inputs, targets = [], []
    for tokens in sequences:
        ids = [token_to_id[token] for token in tokens]
        for start in range(0, len(ids) - sequence_length, step):
            inputs.append(ids[start:start + sequence_length])
            targets.append(ids[start + sequence_length])

    if len(inputs) < min_examples:
        raise ValueError(
            f"Only {len(inputs)} training examples were created, but at least "
            f"{min_examples} are needed. Add more MIDI files to data/midi."
        )
    return np.array(inputs, dtype="int32"), np.array(targets, dtype="int32")


# FOR SAVING AND LOADING

def save_processed(inputs, targets, vocabulary, settings, folder=None):
    """Save the training data (.npz) and the vocabulary (.json)."""
    folder = Path(folder) if folder else DEFAULT_PROCESSED_DIR
    folder.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(folder / DATA_FILE, X=inputs, y=targets)
    with open(folder / VOCAB_FILE, "w", encoding="utf-8") as file:
        json.dump({"tokens": vocabulary, "settings": settings}, file, indent=2)


def load_processed(folder=None):
    """Load what save_processed() saved: (inputs, targets, vocabulary, settings)."""
    folder = Path(folder) if folder else DEFAULT_PROCESSED_DIR
    data_path = folder / DATA_FILE
    vocab_path = folder / VOCAB_FILE

    if not data_path.exists() or not vocab_path.exists():
        raise FileNotFoundError(
            "Processed data not found. Run:  python preprocess_data.py"
        )

    with np.load(data_path) as data:
        inputs, targets = data["X"], data["y"]
    with open(vocab_path, encoding="utf-8") as file:
        info = json.load(file)
    return inputs, targets, info["tokens"], info["settings"]