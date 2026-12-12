import os
import tempfile
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from music_generator.midi_converter import (
    DEFAULT_OUTPUT_DIR,
    sanitize_filename,
    save_midi,
    validate_midi_file,
)
from music_generator.playback import midi_to_wav_bytes, save_wav

MELODY = ["60_1", "64_2", "67_1", "62_0.5"]

print("Hand-made melody -> MIDI file")
info = save_midi(MELODY, "test_melody", tempo_bpm=100)
print("File     :", info["path"])
print("Notes    :", info["notes"])
print("Length   :", info["total_beats"], "beats =", round(info["seconds"], 2), "seconds at", info["tempo"], "BPM")
print("Size     :", info["size_bytes"], "bytes")

print("\n 2. Read the file back and compare ")
report = validate_midi_file(info["path"], MELODY)
print("Notes read back :", report["notes_read"])
print("Total beats read:", report["total_beats_read"])
print("File is valid   :", report["ok"])
for problem in report["problems"]:
    print("  PROBLEM:", problem)

print("\n== File names are made safe")
for typed in ["My Song!.mid", "../../evil", "", "???", "melody_01"]:
    print(f"  {typed!r:16} -> {sanitize_filename(typed)}")

print("\n=. Saving twice never overwrites")
with tempfile.TemporaryDirectory() as folder:
    first = save_midi(MELODY, "unique_test", output_dir=folder)
    second = save_midi(MELODY, "unique_test", output_dir=folder)
    print("  first :", first["file_name"])
    print("  second:", second["file_name"])

print("\n== Bad input gives clear errors")
with tempfile.TemporaryDirectory() as folder:
    for label, tokens, tempo in [
        ("empty list", [], 100),
        ("not a token", ["hello"], 100),
        ("pitch 200", ["200_1"], 100),
        ("length 0", ["60_0"], 100),
        ("tempo 10", ["60_1"], 10),
    ]:
        try:
            save_midi(tokens, "bad", tempo_bpm=tempo, output_dir=folder)
            print(f"  {label:12} -> accepted (unexpected)")
        except ValueError as error:
            print(f"  {label:12} -> ValueError: {error}")

    broken = Path(folder) / "broken.mid"
    broken.write_text("not a midi file")
    print("  broken file  ->", validate_midi_file(broken, MELODY)["problems"])
    empty = Path(folder) / "empty.mid"
    empty.write_bytes(b"")
    print("  empty file   ->", validate_midi_file(empty, MELODY)["problems"])

print("\nWAV preview")
wav_bytes = midi_to_wav_bytes(info["path"])
print("Starts with RIFF:", wav_bytes[:4] == b"RIFF", "(the sign of a real WAV file)")
print("WAV size        :", len(wav_bytes), "bytes")
wav_path = save_wav(info["path"])
print("Saved           :", wav_path)

print("\n Music from your trained model")
try:
    from music_generator.generate import MusicGenerator

    generator = MusicGenerator()
except FileNotFoundError as error:
    print("Skipped:", str(error).splitlines()[0])
    print("Train first with: python train_model.py")
else:
    result = generator.generate(num_notes=64, temperature=1.0, random_seed=5)
    song = save_midi(result["generated_tokens"], "ai_music_test", tempo_bpm=100)
    check = validate_midi_file(song["path"], result["generated_tokens"])
    print("MIDI file  :", song["path"])
    print("Notes      :", song["notes"], "| length:", round(song["seconds"], 1), "seconds")
    print("File valid :", check["ok"])
    print("Preview    :", save_wav(song["path"]))

print("\nMIDI check finished. Listen to the .wav files in the output folder.")