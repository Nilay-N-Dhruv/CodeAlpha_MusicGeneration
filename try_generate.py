import argparse
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np

from music_generator.generate import MusicGenerator
from music_generator.preprocessing import describe_token, parse_token

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=None,
                    help="optional path to a different .keras file (e.g. the quick test model)")
args = parser.parse_args()

# Load
try:
    generator = MusicGenerator(model_path=args.model)
except (FileNotFoundError, ValueError) as error:
    print("ERROR:", error)
    raise SystemExit(1)

print("Loaded")
print("Model file        :", generator.model_path.name)
print("Vocabulary size   :", generator.vocab_size)
print("Sequence length   :", generator.sequence_length)
print("Seed phrases      :", len(generator.inputs))

print("\nOne composition (32 new notes, temperature 1.0)")
result = generator.generate(num_notes=32, temperature=1.0, seed_index=0, random_seed=1)
print("Seed (last 5 of the 32 opening notes, NOT part of the new music):")
for token in result["seed_tokens"][-5:]:
    print("   ", describe_token(token))
print("New notes (first 10):")
for token in result["generated_tokens"][:10]:
    print("   ", describe_token(token))
print("Total length of the new music:", result["total_beats"], "beats")

print("\n Same seed, different temperatures (first 8 notes)")
for temperature in [0.5, 1.0, 1.5]:
    out = generator.generate(num_notes=8, temperature=temperature, seed_index=0, random_seed=1)
    print(f"  T={temperature}: {out['generated_tokens']}")

print("\nSame random_seed gives the same music?")
first = generator.generate(num_notes=16, temperature=1.0, seed_index=0, random_seed=7)
second = generator.generate(num_notes=16, temperature=1.0, seed_index=0, random_seed=7)
third = generator.generate(num_notes=16, temperature=1.0, seed_index=0, random_seed=8)
print("  seed 7 vs seed 7:", first["generated_ids"] == second["generated_ids"])
print("  seed 7 vs seed 8:", first["generated_ids"] == third["generated_ids"], "(expected False)")

print("\nLearned music or random notes?")
V = generator.vocab_size
inputs = generator.inputs

# Every pair of neighbouring notes that exists in the training data
training_pairs = np.unique((inputs[:, :-1].astype("int64") * V + inputs[:, 1:]).ravel())


def pair_coverage(ids):
    ids = np.asarray(ids, dtype="int64")
    pairs = ids[:-1] * V + ids[1:]
    return float(np.isin(pairs, training_pairs).mean())


def average_leap(ids):
    pitches = np.array([parse_token(generator.vocabulary[i])[0] for i in ids])
    return float(np.abs(np.diff(pitches)).mean())


rng = np.random.default_rng(0)
random_ids = rng.integers(0, V, size=200).tolist()
model_ids = generator.generate(num_notes=200, temperature=1.0, seed_index=0, random_seed=3)["generated_ids"]
safe_ids = generator.generate(num_notes=200, temperature=0.5, seed_index=0, random_seed=3)["generated_ids"]

print(f"  {'':28} {'pairs seen in training':>24}   {'average leap':>12}")
for label, ids in [("Random notes", random_ids),
                   ("Model, temperature 1.0", model_ids),
                   ("Model, temperature 0.5", safe_ids)]:
    print(f"  {label:28} {pair_coverage(ids):>23.0%}   {average_leap(ids):>9.1f} st")


print("\nBad settings give clear errors")
for label, options in [
    ("num_notes=0", {"num_notes": 0}),
    ("num_notes=1000", {"num_notes": 1000}),
    ("num_notes='ten'", {"num_notes": "ten"}),
    ("temperature=0", {"temperature": 0}),
    ("temperature=5", {"temperature": 5}),
    ("seed_index=-1", {"seed_index": -1}),
]:
    try:
        generator.generate(**options)
        print(f"  {label:16} -> accepted (unexpected)")
    except ValueError as error:
        print(f"  {label:16} -> ValueError: {error}")

print("\nGeneration check finished.")