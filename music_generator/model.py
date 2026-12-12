"""The LSTM model that learns to predict the next note.
32 note ids -> Embedding -> LSTM -> Dropout -> LSTM -> Dropout -> Dense(softmax)
"""

import math
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from tensorflow import keras
from tensorflow.keras import layers

DEFAULT_SEQUENCE_LENGTH = 32
DEFAULT_EMBEDDING_DIM = 64
DEFAULT_LSTM_UNITS = 128
DEFAULT_DROPOUT = 0.3
DEFAULT_LEARNING_RATE = 0.002


def random_guess_loss(vocab_size):
    """The loss of a model that guesses completely at random: ln(vocab_size)."""
    return math.log(vocab_size)


def build_model(
    vocab_size,
    sequence_length=DEFAULT_SEQUENCE_LENGTH,
    embedding_dim=DEFAULT_EMBEDDING_DIM,
    lstm_units=DEFAULT_LSTM_UNITS,
    dropout=DEFAULT_DROPOUT,
    learning_rate=DEFAULT_LEARNING_RATE,
):
    """Build and compile the music model. Returns a Keras model."""
    if not isinstance(vocab_size, int) or vocab_size < 2:
        raise ValueError("vocab_size must be a whole number of at least 2.")
    if not isinstance(sequence_length, int) or sequence_length < 1:
        raise ValueError("sequence_length must be a positive whole number.")
    if not isinstance(embedding_dim, int) or embedding_dim < 1:
        raise ValueError("embedding_dim must be a positive whole number.")
    if not isinstance(lstm_units, int) or lstm_units < 1:
        raise ValueError("lstm_units must be a positive whole number.")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be at least 0 and less than 1.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than 0.")

    model = keras.Sequential(
        [
            keras.Input(shape=(sequence_length,), dtype="int32"),
            layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim),
            layers.LSTM(lstm_units, return_sequences=True),
            layers.Dropout(dropout),
            layers.LSTM(lstm_units),
            layers.Dropout(dropout),
            layers.Dense(vocab_size, activation="softmax"),
        ],
        name="music_lstm",
    )
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        metrics=["accuracy"],
    )
    return model