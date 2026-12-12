from fractions import Fraction
from music21 import chord, note, stream
from music_generator.preprocessing import (
    build_vocabulary,
    describe_token,
    extract_tokens,
    make_training_data,
    quantize_duration,
    shift_for_key,
)

print("1. Rounding durations")
for value in [1.0, 0.5, Fraction(1, 3), 0.0, 8.0, 0.9]:
    print(f"  {str(value):>5} beats -> {quantize_duration(value)}")

print("\n2. Moving songs to C major / A minor ===")
for name, tonic, mode in [
    ("D major", 2, "major"),
    ("G major", 7, "major"),
    ("C major", 0, "major"),
    ("E minor", 4, "minor"),
    ("C# minor", 1, "minor"),
    ("A minor", 9, "minor"),
]:
    print(f"  {name:9} -> shift {shift_for_key(tonic, mode):+d} semitones")

print("\n3. Notes, a chord and a rest -> tokens ===")
melody = stream.Stream()
melody.append(note.Note("C4", quarterLength=1))
melody.append(note.Note("E4", quarterLength=2))
melody.append(chord.Chord(["C4", "E4", "G4"], quarterLength=1))
melody.append(note.Rest(quarterLength=1))
melody.append(note.Note("D4", quarterLength=0.5))

tokens = extract_tokens(melody, transpose=False)
print("Tokens:", tokens)
for token in tokens:
    print(f"  {token:8} = {describe_token(token)}")

print("\n4. Tokens -> integer ids ===")
vocabulary, token_to_id = build_vocabulary([tokens])
print("Vocabulary:", token_to_id)
print("Our melody as ids:", [token_to_id[t] for t in tokens])

print("\n5. Training windows (window of 2, only for this demo) ===")
inputs, targets = make_training_data(
    [tokens], token_to_id, sequence_length=2, min_examples=1
)
for window, answer in zip(inputs, targets):
    print(f"  input {window.tolist()} -> answer {int(answer)}")

print("\n 6. Too little data is rejected ===")
try:
    make_training_data([tokens], token_to_id, sequence_length=2)
except ValueError as error:
    print("  ValueError:", error)