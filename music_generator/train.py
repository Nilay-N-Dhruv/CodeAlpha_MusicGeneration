"""Train the LSTM on the processed note sequences and save it."""

import json
import os
import time
from pathlib import Path

# Make TensorFlow quieter (set BEFORE importing tensorflow)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from tensorflow import keras

from music_generator.model import build_model, random_guess_loss
from music_generator.preprocessing import load_processed

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_DIR / "models"
MODEL_FILE = "trained_music_model.keras"

MIN_TRAINING_EXAMPLES = 200  # fewer than this is too little data to train on


def info_path_for(model_path):
    """models/trained_music_model.keras -> models/trained_music_model_info.json"""
    model_path = Path(model_path)
    return model_path.parent / f"{model_path.stem}_info.json"


def split_data(inputs, targets, validation_fraction):
    """Hold back the LAST part of the data for validation.

    Returns ((train_x, train_y), (val_x, val_y)); the validation part is
    None when validation_fraction is 0.
    """
    validation_count = int(len(inputs) * validation_fraction)
    if validation_count == 0:
        return (inputs, targets), None
    split = len(inputs) - validation_count
    return (inputs[:split], targets[:split]), (inputs[split:], targets[split:])


def diagnose(info):
    """Read the training history and return plain-English messages.

    These are rules of thumb, not exact science.
    """
    history = info["history"]
    train_losses = history["loss"]

    if any(not np.isfinite(value) for value in train_losses):
        return [
            "PROBLEM: the loss became NaN or infinite. Re-run the training. "
            "If it happens again, lower DEFAULT_LEARNING_RATE in model.py "
            "(for example to 0.001)."
        ]

    messages = []
    baseline = random_guess_loss(info["vocab_size"])
    final_train = train_losses[-1]

    if final_train > 0.9 * baseline:
        messages.append(
            f"PROBLEM: final training loss ({final_train:.2f}) is barely below "
            f"random guessing ({baseline:.2f}). The model learned very little. "
            "Try more epochs or more MIDI files."
        )
    else:
        messages.append(
            f"GOOD: training loss ({final_train:.2f}) is clearly below random "
            f"guessing ({baseline:.2f}), so the model learned patterns."
        )

    if len(train_losses) > 1 and train_losses[-1] >= train_losses[0]:
        messages.append("WARNING: the loss did not go down over training.")

    validation_losses = history.get("val_loss")
    if validation_losses:
        gap = validation_losses[-1] - final_train
        if gap > 0.5:
            messages.append(
                f"WARNING: validation loss ({validation_losses[-1]:.2f}) is much "
                f"higher than training loss ({final_train:.2f}). This is a sign "
                "of overfitting. The saved model uses the best epoch, but more "
                "MIDI files would help."
            )
        else:
            messages.append(
                "GOOD: training and validation losses are close, so the model "
                "is not memorizing badly."
            )
    return messages


def train_model(
    epochs=30,
    batch_size=64,
    validation_fraction=0.1,
    patience=5,
    max_examples=None,
    model_path=None,
    seed=42,
):
    """Train the model and save it. Returns a dictionary describing the run."""
    # ---- check the settings ----
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a whole number of at least 1.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a whole number of at least 1.")
    if not 0 <= validation_fraction < 0.5:
        raise ValueError("validation_fraction must be from 0 up to (not including) 0.5.")
    if not isinstance(patience, int) or patience < 1:
        raise ValueError("patience must be a whole number of at least 1.")

    # ---- load the data ----
    inputs, targets, vocabulary, settings = load_processed()  # FileNotFoundError if missing
    if max_examples:
        inputs, targets = inputs[:max_examples], targets[:max_examples]

    vocab_size = len(vocabulary)
    if len(inputs) < MIN_TRAINING_EXAMPLES:
        raise ValueError(
            f"Only {len(inputs)} training examples are available, but at least "
            f"{MIN_TRAINING_EXAMPLES} are needed. Add more MIDI files, then run "
            "preprocess_data.py again."
        )
    if int(max(inputs.max(), targets.max())) >= vocab_size:
        raise ValueError(
            "The training data and the vocabulary do not match. "
            "Run preprocess_data.py again."
        )

    keras.utils.set_random_seed(seed)  # same results every run

    (train_x, train_y), validation = split_data(inputs, targets, validation_fraction)

    # ---- build the model ----
    model = build_model(vocab_size, sequence_length=inputs.shape[1])

    model_path = Path(model_path) if model_path else DEFAULT_MODELS_DIR / MODEL_FILE
    model_path.parent.mkdir(parents=True, exist_ok=True)

    monitor = "val_loss" if validation else "loss"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(model_path), monitor=monitor, save_best_only=True
        ),
        keras.callbacks.EarlyStopping(
            monitor=monitor, patience=patience, restore_best_weights=True
        ),
    ]

    print(f"Training on {len(train_x)} examples", end="")
    print(f", validating on {len(validation[0])}." if validation else ".")
    print(f"Vocabulary size: {vocab_size}. Up to {epochs} epochs, batch size {batch_size}.")
    print("Press Ctrl + C to stop early. The best model so far is already saved.\n")

    # ---- train ----
    started = time.time()
    history = model.fit(
        train_x,
        train_y,
        validation_data=validation,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )
    seconds = time.time() - started

    model.save(model_path)  # the in-memory model holds the best weights

    history_dict = {
        name: [float(value) for value in values]
        for name, values in history.history.items()
    }
    epochs_run = len(history_dict["loss"])
    best_index = int(np.argmin(history_dict[monitor]))

    info = {
        "model_file": model_path.name,
        "vocab_size": vocab_size,
        "sequence_length": int(inputs.shape[1]),
        "train_examples": int(len(train_x)),
        "validation_examples": int(len(validation[0])) if validation else 0,
        "epochs_requested": epochs,
        "epochs_run": epochs_run,
        "batch_size": batch_size,
        "best_epoch": best_index + 1,
        "best_monitored_loss": history_dict[monitor][best_index],
        "monitored": monitor,
        "random_guess_loss": random_guess_loss(vocab_size),
        "seconds": round(seconds, 1),
        "seconds_per_example_epoch": seconds / (epochs_run * len(train_x)),
        "history": history_dict,
    }
    with open(info_path_for(model_path), "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2)
    return info


def load_training_info(model_path=None):
    """Read the saved training summary, or None if there isn't one yet."""
    model_path = Path(model_path) if model_path else DEFAULT_MODELS_DIR / MODEL_FILE
    path = info_path_for(model_path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file)