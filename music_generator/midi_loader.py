"""Find, load and validate MIDI files."""

from pathlib import Path

from music21 import chord, converter, note

# data/midi, found relative to this file so it works from any folder
DEFAULT_MIDI_DIR = Path(__file__).resolve().parent.parent / "data" / "midi"

# A file with fewer notes than this is too short to learn from
MIN_NOTES = 20


def find_midi_files(folder=None):
    """Return a sorted list of .mid / .midi files in the folder."""
    folder = Path(folder) if folder else DEFAULT_MIDI_DIR
    if not folder.exists():
        raise FileNotFoundError(f"MIDI folder not found: {folder}")
    return sorted(
        path for path in folder.iterdir() if path.suffix.lower() in (".mid", ".midi")
    )


def load_midi(path):
    """Read one MIDI file with music21 and return the music score.

    Raises ValueError with a friendly message if the file is missing,
    empty, or cannot be read.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError("file not found")
    if path.stat().st_size == 0:
        raise ValueError("file is empty (0 bytes)")
    try:
        return converter.parse(str(path))
    except Exception as error:
        raise ValueError(f"cannot be read as MIDI ({type(error).__name__})")


def count_notes(score):
    """Count notes and chords, and collect every pitch (as MIDI numbers)."""
    notes = 0
    chords = 0
    pitches = []
    for element in score.flatten().notes:
        if isinstance(element, note.Note):
            notes += 1
            pitches.append(element.pitch.midi)
        elif isinstance(element, chord.Chord):
            chords += 1
            pitches.extend(pitch.midi for pitch in element.pitches)
    return notes, chords, pitches


def validate_file(path, min_notes=MIN_NOTES):
    """Check one file and report what is in it.

    status is one of: "ok", "empty_file", "corrupt", "too_few_notes"
    """
    path = Path(path)
    result = {
        "file": path.name,
        "status": "ok",
        "message": "",
        "notes": 0,
        "chords": 0,
        "min_pitch": None,
        "max_pitch": None,
    }

    try:
        score = load_midi(path)
    except ValueError as error:
        message = str(error)
        result["status"] = "empty_file" if "empty" in message else "corrupt"
        result["message"] = message
        return result

    notes, chords, pitches = count_notes(score)
    result["notes"] = notes
    result["chords"] = chords

    if pitches:
        result["min_pitch"] = min(pitches)
        result["max_pitch"] = max(pitches)

    if notes + chords < min_notes:
        result["status"] = "too_few_notes"
        result["message"] = f"only {notes + chords} notes/chords (need {min_notes})"

    return result


def summarize(results):
    """Combine many validate_file() results into one summary."""
    good = [r for r in results if r["status"] == "ok"]
    bad = [r for r in results if r["status"] != "ok"]
    pitches_low = [r["min_pitch"] for r in good if r["min_pitch"] is not None]
    pitches_high = [r["max_pitch"] for r in good if r["max_pitch"] is not None]
    return {
        "total": len(results),
        "valid": len(good),
        "bad": bad,
        "total_notes": sum(r["notes"] for r in good),
        "total_chords": sum(r["chords"] for r in good),
        "lowest_pitch": min(pitches_low) if pitches_low else None,
        "highest_pitch": max(pitches_high) if pitches_high else None,
    }