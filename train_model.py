"""Trains the music model.

Quick test (2 short epochs, saves to a separate file):
    python train_model.py --quick

Full training:
    python train_model.py
"""

import argparse

from music_generator.preprocessing import load_processed
from music_generator.train import (
    DEFAULT_MODELS_DIR,
    diagnose,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(description="Train the AI music model.")
    parser.add_argument("--epochs", type=int, default=30, help="maximum epochs (default 30)")
    parser.add_argument("--batch-size", type=int, default=64, help="batch size (default 64)")
    parser.add_argument("--quick", action="store_true",
                        help="tiny test run to check that training works and measure speed")
    args = parser.parse_args()

    try:
        if args.quick:
            info = train_model(
                epochs=2,
                batch_size=args.batch_size,
                max_examples=1500,
                model_path=DEFAULT_MODELS_DIR / "quick_test_model.keras",
            )
        else:
            info = train_model(epochs=args.epochs, batch_size=args.batch_size)
    except FileNotFoundError as error:
        print("ERROR:", error)
        return
    except ValueError as error:
        print("ERROR:", error)
        return

    print("\n=== TRAINING SUMMARY ===")
    print("Epochs run           :", info["epochs_run"], "of", info["epochs_requested"])
    print("Best epoch           :", info["best_epoch"])
    print(f"Best {info['monitored']:<16}: {info['best_monitored_loss']:.3f}")
    print(f"Random-guess loss    : {info['random_guess_loss']:.3f}")
    print("Training time        :", info["seconds"], "seconds")

    print("\n=== WHAT THIS MEANS ===")
    for message in diagnose(info):
        print(" -", message)

    if args.quick:
        total_examples = len(load_processed()[0])
        full_epoch = info["seconds_per_example_epoch"] * total_examples * 0.9
        print("\n=== TIME ESTIMATE FOR FULL TRAINING ===")
        print(f"One full epoch: about {full_epoch / 60:.1f} minutes")
        print(f"30 epochs     : up to about {full_epoch * 30 / 60:.0f} minutes")
        print("(The quick run includes start-up time, so the real time is probably a bit lower.)")
        print("Quick test saved to models/quick_test_model.keras (not your final model).")
    else:
        print("\nSaved: models/trained_music_model.keras")


main()