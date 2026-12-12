#Checks that every library we need works on this computer.

import os
import tempfile

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" 

import numpy as np
import streamlit
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import music21
from music21 import converter, corpus, note, stream

print("1. Library versions")
print("Python      :", __import__("sys").version.split()[0])
print("TensorFlow  :", tf.__version__)
print("Keras       :", keras.__version__)
print("music21     :", music21.__version__)
print("NumPy       :", np.__version__)
print("Streamlit   :", streamlit.__version__)

print("\n 2. Hardware TensorFlow will use")
gpus = tf.config.list_physical_devices("GPU")
print("GPU found   :", len(gpus) > 0, "(training will use the CPU if False)")

print("\n3. Notes as numbers (music21)")
for name in ["C4", "D4", "E4"]:
    print(f"{name} -> MIDI number {note.Note(name).pitch.midi}")

print("\n 4. Write a tiny MIDI file and read it back ")
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "test.mid")

    melody = stream.Stream()
    for name in ["C4", "E4", "G4"]:
        melody.append(note.Note(name, quarterLength=1))
    melody.write("midi", fp=path)
    print("File size   :", os.path.getsize(path), "bytes")

    reread = converter.parse(path)
    names = [n.nameWithOctave for n in reread.recurse().notes]
    print("Notes read back:", names)

print("\n5. Built-in Bach chorale (no download needed)")
chorale = corpus.parse("bach/bwv66.6")
count = len(chorale.flatten().notes)
print("Loaded 'bach/bwv66.6' with", count, "notes and chords")

print("\n6. Train, save and load a tiny LSTM (random data, only a test)")
rng = np.random.default_rng(0)
x = rng.random((32, 10, 1)).astype("float32")
y = rng.integers(0, 5, size=32)

model = keras.Sequential(
    [
        keras.Input(shape=(10, 1)),
        layers.LSTM(8),
        layers.Dense(5, activation="softmax"),
    ]
)
model.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
history = model.fit(x, y, epochs=2, batch_size=8, verbose=0)
print("Loss after 2 epochs:", [round(float(v), 3) for v in history.history["loss"]])

with tempfile.TemporaryDirectory() as folder:
    model_path = os.path.join(folder, "tiny.keras")
    model.save(model_path)
    loaded = keras.models.load_model(model_path)
    same = np.allclose(model.predict(x, verbose=0), loaded.predict(x, verbose=0))
    print("Saved and reloaded model gives the same predictions:", same)

print("\nSetup check finished.")