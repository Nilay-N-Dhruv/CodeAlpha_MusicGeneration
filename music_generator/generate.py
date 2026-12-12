import math
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from tensorflow import keras

from music_generator.preprocessing import load_processed, parse_token
from music_generator.train import DEFAULT_MODELS_DIR, MODEL_FILE

MIN_TEMPERATURE = 0.1
MAX_TEMPERATURE = 2.0
MIN_NOTES = 1
MAX_NOTES = 500


def validate_settings(num_notes, temperature):
    if (
        not isinstance(num_notes, int)
        or isinstance(num_notes, bool)
        or not MIN_NOTES <= num_notes <= MAX_NOTES
    ):
        raise ValueError(
            f"Number of notes must be a whole number from {MIN_NOTES} to {MAX_NOTES}."
        )
    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or not MIN_TEMPERATURE <= temperature <= MAX_TEMPERATURE
    ):
        raise ValueError(
            f"Temperature must be a number from {MIN_TEMPERATURE} to {MAX_TEMPERATURE}."
        )


def sample_from_probabilities(probabilities, temperature, rng):
    probabilities = np.clip(np.asarray(probabilities, dtype="float64"), 1e-10, None)
    logits = np.log(probabilities) / temperature
    logits -= logits.max()            # keeps the numbers from overflowing
    weights = np.exp(logits)
    weights /= weights.sum()          # now they add up to exactly 1
    return int(rng.choice(len(weights), p=weights))


class MusicGenerator:
    def __init__(self, model_path=None, processed_dir=None):
        model_path = Path(model_path) if model_path else DEFAULT_MODELS_DIR / MODEL_FILE
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}\n"
                "Train it first with:  python train_model.py"
            )

        # The processed data gives us the vocabulary and the seed phrases
        self.inputs, _targets, self.vocabulary, self.settings = load_processed(processed_dir)
        self.model = keras.models.load_model(model_path)
        self.model_path = model_path

        output_size = self.model.output_shape[-1]
        if output_size != len(self.vocabulary):
            raise ValueError(
                f"The model predicts {output_size} different notes but the vocabulary "
                f"has {len(self.vocabulary)}. The model and the processed data do not "
                "belong together. Run preprocess_data.py and train_model.py again."
            )

        self.sequence_length = int(self.model.input_shape[1])
        if self.sequence_length != self.inputs.shape[1]:
            raise ValueError(
                "The model and the processed data use different sequence lengths. "
                "Run preprocess_data.py and train_model.py again."
            )

    @property
    def vocab_size(self):
        return len(self.vocabulary)

    def next_probabilities(self, window):
        batch = np.asarray([window], dtype="int32")
        return self.model(batch, training=False).numpy()[0]

    def generate(self, num_notes=64, temperature=1.0, seed_index=None, random_seed=None):
        validate_settings(num_notes, temperature)
        rng = np.random.default_rng(random_seed)

        if seed_index is None:
            seed_index = int(rng.integers(len(self.inputs)))
        elif (
            not isinstance(seed_index, int)
            or isinstance(seed_index, bool)
            or not 0 <= seed_index < len(self.inputs)
        ):
            raise ValueError(f"seed_index must be from 0 to {len(self.inputs) - 1}.")

        window = [int(token_id) for token_id in self.inputs[seed_index]]
        seed_ids = list(window)
        generated_ids = []

        for _ in range(num_notes):
            probabilities = self.next_probabilities(window)
            next_id = sample_from_probabilities(probabilities, temperature, rng)
            generated_ids.append(next_id)
            window = window[1:] + [next_id]    # slide the window forward by one note

        generated_tokens = [self.vocabulary[i] for i in generated_ids]
        total_beats = sum(parse_token(token)[1] for token in generated_tokens)

        return {
            "seed_index": seed_index,
            "seed_tokens": [self.vocabulary[i] for i in seed_ids],
            "generated_ids": generated_ids,
            "generated_tokens": generated_tokens,
            "temperature": float(temperature),
            "num_notes": num_notes,
            "total_beats": total_beats,
        }