# Checks every MIDI file in data/midi and prints a summary.

from music21 import pitch

from music_generator.midi_loader import find_midi_files, summarize, validate_file


def pitch_name(midi_number):
    if midi_number is None:
        return "-"
    return f"{pitch.Pitch(midi=midi_number).nameWithOctave} ({midi_number})"


def main():
    try:
        files = find_midi_files()
    except FileNotFoundError as error:
        print("ERROR:", error)
        return

    if not files:
        print("No MIDI files found in data/midi.")
        print("Run get_bach_dataset.py first, or copy your own .mid files there.")
        return

    print(f"Checking {len(files)} MIDI files...\n")

    results = []
    for number, path in enumerate(files, start=1):
        result = validate_file(path)
        results.append(result)

        if result["status"] != "ok":
            print(f"  PROBLEM  {result['file']}: {result['message']}")
        elif number <= 5:
            print(
                f"  ok       {result['file']}: {result['notes']} notes, "
                f"{result['chords']} chords"
            )
        elif number % 10 == 0:
            print(f"  ... checked {number} files")

    summary = summarize(results)

    print("\n DATASET SUMMARY")
    print("Files found     :", summary["total"])
    print("Valid files     :", summary["valid"])
    print("Problem files   :", len(summary["bad"]))
    print("Total notes     :", summary["total_notes"])
    print("Total chords    :", summary["total_chords"])
    print("Lowest pitch    :", pitch_name(summary["lowest_pitch"]))
    print("Highest pitch   :", pitch_name(summary["highest_pitch"]))

    if summary["bad"]:
        print("\nFiles to remove or replace:")
        for bad_file in summary["bad"]:
            print(f"  - {bad_file['file']} ({bad_file['status']}): {bad_file['message']}")

    if summary["valid"] < 20:
        print("\nWARNING: fewer than 20 valid files. Add more for better results.")
    else:
        print("\nThe dataset is ready for preprocessing.")


main()