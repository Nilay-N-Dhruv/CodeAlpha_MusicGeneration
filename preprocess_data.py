from music_generator.midi_loader import find_midi_files
from music_generator.preprocessing import (
    SEQUENCE_LENGTH,
    build_vocabulary,
    describe_token,
    make_training_data,
    process_file,
    save_processed,
)


def main():
    try:
        files = find_midi_files()
    except FileNotFoundError as error:
        print("ERROR:", error)
        return

    if not files:
        print("No MIDI files found in data/midi. Run get_bach_dataset.py first.")
        return

    print(f"Processing {len(files)} MIDI files (this can take a minute or two)...\n")

    sequences = []   # one list of tokens per good file
    skipped = []     # (file name, reason)

    for number, path in enumerate(files, start=1):
        tokens, problem = process_file(path)
        if problem:
            skipped.append((path.name, problem))
            print(f"  SKIPPED  {path.name}: {problem}")
        else:
            sequences.append(tokens)
        if number % 10 == 0:
            print(f"  ... processed {number} files")

    if not sequences:
        print("\nNo usable files. Nothing was saved.")
        return

    vocabulary, token_to_id = build_vocabulary(sequences)

    try:
        inputs, targets = make_training_data(sequences, token_to_id)
    except ValueError as error:
        print("\nERROR:", error)
        return

    total_tokens = sum(len(tokens) for tokens in sequences)
    settings = {
        "sequence_length": SEQUENCE_LENGTH,
        "transposed_to_c_or_a": True,
        "files_used": len(sequences),
        "total_tokens": total_tokens,
    }
    save_processed(inputs, targets, vocabulary, settings)

    print("\nPREPROCESSING SUMMARY")
    print("Files used          :", len(sequences))
    print("Files skipped       :", len(skipped))
    print("Total tokens (notes):", total_tokens)
    print("Vocabulary size     :", len(vocabulary))
    print("Training examples   :", len(inputs))
    print("Input array shape   :", inputs.shape)
    print("Target array shape  :", targets.shape)

    print("\nOne training example, read back as music:")
    for token_id in inputs[0][:5]:
        print("   ", describe_token(vocabulary[token_id]))
    print("    ... (27 more notes) ...")
    print("  Model must predict ->", describe_token(vocabulary[targets[0]]))

    print("\nSaved to the processed/ folder. Ready for the LSTM.")


main()