"""Turn generated note tokens into a MIDI file, and check the file."""

import re
from pathlib import Path

from music21 import chord, converter, instrument, note, stream, tempo

from music_generator.preprocessing import parse_token

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output"

DEFAULT_TEMPO = 100
MIN_TEMPO = 40
MAX_TEMPO = 200
DEFAULT_NAME = "generated_music"
MAX_NAME_LENGTH = 50


def validate_tokens(tokens):
    if not isinstance(tokens, (list, tuple)) or len(tokens) == 0:
        raise ValueError("There are no notes to convert.")

    notes = []
    for position, token in enumerate(tokens, start=1):
        try:
            pitch_number, duration = parse_token(token)
        except Exception:
            raise ValueError(f"Note {position} ({token!r}) is not a valid note token.")
        if not 0 <= pitch_number <= 127:
            raise ValueError(f"Note {position} has pitch {pitch_number}, outside the MIDI range 0 to 127.")
        if duration <= 0:
            raise ValueError(f"Note {position} has a length of {duration} beats. It must be above 0.")
        notes.append((pitch_number, duration))
    return notes


def validate_tempo(tempo_bpm):
    if (
        not isinstance(tempo_bpm, (int, float))
        or isinstance(tempo_bpm, bool)
        or not MIN_TEMPO <= tempo_bpm <= MAX_TEMPO
    ):
        raise ValueError(f"Tempo must be a number from {MIN_TEMPO} to {MAX_TEMPO} beats per minute.")

def sanitize_filename(name):
    name = str(name or "").strip()
    name = re.sub(r"\.(mid|midi)$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"[^A-Za-z0-9_-]", "_", name)   # only letters, digits, _ and -
    name = re.sub(r"_+", "_", name).strip("_")
    return name[:MAX_NAME_LENGTH] or DEFAULT_NAME


def unique_path(folder, base_name):
    """folder/base_name.mid, or base_name_2.mid, base_name_3.mid ... if it exists."""
    folder = Path(folder)
    path = folder / f"{base_name}.mid"
    counter = 2
    while path.exists():
        path = folder / f"{base_name}_{counter}.mid"
        counter += 1
    return path

def tokens_to_stream(tokens, tempo_bpm=DEFAULT_TEMPO):
    notes = validate_tokens(tokens)
    validate_tempo(tempo_bpm)

    music = stream.Stream()
    music.insert(0, tempo.MetronomeMark(number=tempo_bpm))
    music.insert(0, instrument.Piano())

    offset = 0.0
    for pitch_number, duration in notes:
        music.insert(offset, note.Note(pitch_number, quarterLength=duration))
        offset += duration
    return music


def save_midi(tokens, filename=DEFAULT_NAME, tempo_bpm=DEFAULT_TEMPO, output_dir=None):
    music = tokens_to_stream(tokens, tempo_bpm)

    folder = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = unique_path(folder, sanitize_filename(filename))

    music.write("midi", fp=str(path))

    total_beats = sum(duration for _pitch, duration in validate_tokens(tokens))
    return {
        "path": path,
        "file_name": path.name,
        "notes": len(tokens),
        "tempo": tempo_bpm,
        "total_beats": total_beats,
        "seconds": total_beats * 60.0 / tempo_bpm,
        "size_bytes": path.stat().st_size,
    }


def read_back_notes(path):
    score = converter.parse(str(path))
    found = []
    for element in score.flatten().notes:
        if isinstance(element, chord.Chord):
            pitch_number = max(p.midi for p in element.pitches)
        else:
            pitch_number = element.pitch.midi
        found.append((pitch_number, float(element.quarterLength), float(element.offset)))
    return sorted(found, key=lambda item: item[2])


def validate_midi_file(path, tokens, tolerance=0.05):
    path = Path(path)
    problems = []

    if not path.is_file():
        return {"ok": False, "problems": ["file does not exist"], "size_bytes": 0}
    if path.stat().st_size == 0:
        return {"ok": False, "problems": ["file is empty (0 bytes)"], "size_bytes": 0}

    expected = validate_tokens(tokens)
    try:
        notes_read = read_back_notes(path)
    except Exception as error:
        return {"ok": False, "problems": [f"cannot be read back ({type(error).__name__})"],
                "size_bytes": path.stat().st_size}

    if len(notes_read) != len(expected):
        problems.append(f"expected {len(expected)} notes, found {len(notes_read)}")
    else:
        for position, ((want_pitch, want_beats), (got_pitch, got_beats, _start)) in enumerate(
            zip(expected, notes_read), start=1
        ):
            if want_pitch != got_pitch:
                problems.append(f"note {position}: pitch {got_pitch}, expected {want_pitch}")
            if abs(want_beats - got_beats) > tolerance:
                problems.append(f"note {position}: length {got_beats:g}, expected {want_beats:g}")

    return {
        "ok": not problems,
        "problems": problems,
        "size_bytes": path.stat().st_size,
        "notes_read": len(notes_read),
        "total_beats_read": sum(beats for _p, beats, _s in notes_read),
    }