import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np

from music_generator.model import build_model, random_guess_loss
from music_generator.preprocessing import describe_token, load_processed

# Load the processed data 
try:
    inputs, targets, vocabulary, settings = load_processed()
except FileNotFoundError as error:
    print("ERROR:", error)
    print("\nThe model needs your processed data. Run these in order:")
    print("  python get_bach_dataset.py")
    print("  python check_dataset.py")
    print("  python preprocess_data.py")
    raise SystemExit(1)

vocab_size = len(vocabulary)
sequence_length = inputs.shape[1]

print("1. Your data")
print("Training examples :", len(inputs))
print("Vocabulary size   :", vocab_size)
print("Input shape       :", inputs.shape)
print("Largest id in data:", int(max(inputs.max(), targets.max())), "(must be below the vocabulary size)")

print("\n2. Build the model")
model = build_model(vocab_size, sequence_length=sequence_length)
model.summary()

print("\n3. Untrained model on real data")
sample = min(512, len(inputs))
loss, accuracy = model.evaluate(inputs[:sample], targets[:sample], verbose=0)
print(f"Loss               : {loss:.3f}")
print(f"Random-guess loss  : {random_guess_loss(vocab_size):.3f}   (= ln of vocabulary size)")
print(f"Accuracy           : {accuracy:.3f}   (1 / vocabulary size = {1 / vocab_size:.3f})")

print("\n4. One prediction (the model has not learned anything yet)")
probabilities = model.predict(inputs[:1], verbose=0)[0]
print("Output length                :", len(probabilities), "(one probability per token)")
print("Probabilities add up to      :", round(float(probabilities.sum()), 4))
print("Real next note               :", describe_token(vocabulary[targets[0]]))
print("Model's top 3 guesses (random for now):")
for token_id in np.argsort(probabilities)[::-1][:3]:
    print(f"   {probabilities[token_id]:.3f}  {describe_token(vocabulary[token_id])}")


print("\n5. Bad settings give clear errors")
for label, options in [
    ("vocab_size=1", {"vocab_size": 1}),
    ("dropout=1.5", {"vocab_size": 10, "dropout": 1.5}),
    ("lstm_units=0", {"vocab_size": 10, "lstm_units": 0}),
]:
    try:
        build_model(**options)
    except ValueError as error:
        print(f"  {label:14} -> ValueError: {error}")

print("\nModel check finished.")