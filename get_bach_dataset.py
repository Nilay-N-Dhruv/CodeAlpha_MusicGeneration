from pathlib import Path

from music21 import converter, corpus

OUTPUT_DIR = Path("data") / "midi"
HOW_MANY = 60  # change this to export more or fewer files


def find_chorales():
    """Return (method_name, list_of_sources). Tries three ways, newest first."""
    # Method 1: the chorale collection (music21 7 and newer)
    try:
        sources = list(corpus.chorales.Iterator(returnType="filename"))
        if sources:
            return "corpus.chorales.Iterator", sources
    except Exception as error:
        print(f"  (method 1 did not work: {type(error).__name__}: {error})")

    # Method 2: all works by Bach, keeping the BWV-numbered chorales
    try:
        sources = [s for s in corpus.getComposer("bach") if "bwv" in str(s).lower()]
        if sources:
            return "corpus.getComposer('bach')", sources
    except Exception as error:
        print(f"  (method 2 did not work: {type(error).__name__}: {error})")

    # Method 3: search the corpus metadata
    try:
        found = corpus.search("bach", "composer")
        sources = [item.sourcePath for item in found]
        if sources:
            return "corpus.search('bach')", sources
    except Exception as error:
        print(f"  (method 3 did not work: {type(error).__name__}: {error})")

    return None, []


def load_source(source):
    """Parse one chorale, whether the source is a corpus name or a file path."""
    text = str(source)
    if Path(text).exists():
        return converter.parse(text)
    return corpus.parse(text)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    method, sources = find_chorales()
    if not sources:
        print("ERROR: could not find any Bach chorales in your music21 installation.")
        print("Run this and send me the output:")
        print('  python -c "import music21; print(music21.__version__)"')
        return

    print(f"Found {len(sources)} chorales using {method}.")
    print(f"Exporting up to {HOW_MANY} to {OUTPUT_DIR} (this can take a few minutes)...\n")

    done = 0
    skipped = 0
    used_names = set()

    for source in sources:
        if done >= HOW_MANY:
            break
        name = Path(str(source)).stem.replace(".", "_")
        if name in used_names:
            continue
        used_names.add(name)
        target = OUTPUT_DIR / f"bach_{name}.mid"

        if target.exists():
            done += 1
            continue

        try:
            score = load_source(source)
            score.write("midi", fp=str(target))
            done += 1
            print(f"  saved {target.name}")
        except Exception as error:
            skipped += 1
            print(f"  skipped {name}: {type(error).__name__}: {error}")

    total = len(list(OUTPUT_DIR.glob("*.mid")))
    print(f"\nFinished. Files in {OUTPUT_DIR}: {total} (skipped: {skipped})")


main()