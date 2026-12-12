# Dataset

**Source:** Bach chorales from the music21 built-in corpus
(`corpus.getBachChorales()`), exported to MIDI with `get_bach_dataset.py`.

**Files used:** 60 chorales in `data/midi/`.

**Licence note:** Bach's compositions are in the public domain. The encoded
files are distributed with the music21 library; see the music21 documentation
for its licence terms.

**Not uploaded to GitHub:** `data/midi/*` is listed in `.gitignore`. To recreate
the dataset, run `python get_bach_dataset.py`.