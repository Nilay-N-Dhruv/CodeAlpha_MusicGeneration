# AI Music Generator

**An LSTM neural network that learns patterns from Bach chorales and composes new melodies.**

Built for the **CodeAlpha Artificial Intelligence Internship, Task 3**.

---

## Project Overview

This project trains a deep learning model on real MIDI music and then uses it to generate new music. The model reads sequences of notes, learns which notes tend to follow which, and then composes a new melody one note at a time. The result is saved as a MIDI file that you can play and download from a simple Streamlit web page.

The notes come from probabilities calculated by the **trained LSTM**, not from random choice. The model is trained from scratch on the dataset in this project. No pretrained model is used.

**Honest expectation:** the model is small and is trained on a small dataset, on a normal computer. It produces a **single melody line** that is music-like in places and odd in others. It is a learning project, not a professional composer.

## Project Objectives

1. Collect MIDI music data (classical).
2. Preprocess MIDI files into note sequences using music21.
3. Build a deep learning model using an LSTM (a type of RNN).
4. Train the model to learn music patterns.
5. Generate new music sequences.
6. Convert the generated sequences into MIDI files.
7. Play or save the generated music.

## Features

- Loads and validates MIDI files, and skips corrupted, empty, or too-short files
- Extracts notes and chords with **music21**
- Converts notes into numbers (tokens made of pitch and duration, then integer IDs)
- Two-layer **LSTM** built with TensorFlow/Keras
- Training with a validation split, early stopping, and automatic saving of the best model
- Music generation with a configurable **number of notes** and **temperature** (creativity)
- Optional repeatable results using a seed number
- Converts generated notes into a valid **MIDI file**, then reads the file back to check it
- Audio preview in the browser (a simple synthesized WAV preview)
- **Download MIDI** button and a session history
- Safe file names, and clear error messages for invalid settings
- Dark-themed Streamlit page with a model status line and training details

## Technologies Used

| Area | Technology |
|---|---|
| Language | Python 3.10, 3.11 or 3.12 |
| Deep learning | TensorFlow / Keras (Embedding, LSTM, Dropout, Dense) |
| Music processing | music21, MIDI files |
| Numbers | NumPy |
| Interface | Streamlit (dark theme) |
| Version control | Git, GitHub |

## Dataset

- **Source:** Bach chorales from music21's built-in corpus, exported to MIDI by `get_bach_dataset.py`
- **Size:** 60 chorales by default (you can change `HOW_MANY` in the script)
- **Why this dataset:** the chorales are short, consistent, and in a clear style, which suits a small model on a laptop
- **Licence:** Bach's compositions are in the public domain. The encoded files come with the music21 library; see the music21 documentation for its licence terms.
- **Not stored in this repository:** the MIDI files are listed in `.gitignore`. Recreate them with `python get_bach_dataset.py`.

You can also add your own `.mid` files to `data/midi/`, as long as you are allowed to use them.

## MIDI Preprocessing

A MIDI file stores music as instructions (which note, when, how long), not as sound. The preprocessing steps are:

| Step | What happens |
|---|---|
| 1. Load | music21 reads each file. Empty, corrupted, or too-short files are skipped with a message |
| 2. Pick the melody | The part with the highest average pitch is used |
| 3. Handle chords | If a chord appears, its highest note is kept |
| 4. Round durations | Lengths are rounded to the nearest sixteenth note (max 4 beats) |
| 5. Transpose | Each song is moved to C major or A minor, so songs in different keys share patterns |
| 6. Make tokens | Each note becomes a token such as `60_1` (pitch 60, lasting 1 beat) |
| 7. Make IDs | Every different token gets an integer ID (the vocabulary) |
| 8. Training windows | A window of 32 tokens is the input, and the next token is the answer |

Processed data is saved in `processed/` (`training_data.npz` and `vocabulary.json`).

## LSTM Model Architecture

```
32 note IDs → Embedding(64) → LSTM(128) → Dropout(0.3) → LSTM(128) → Dropout(0.3) → Dense(softmax)
```

| Layer | Purpose |
|---|---|
| Embedding | Turns each note ID into a short list of learned numbers |
| LSTM (first) | Reads the sequence in order and passes a summary of every position onward |
| Dropout | Randomly switches off 30% of connections during training to reduce overfitting |
| LSTM (second) | Reduces the sequence to one summary |
| Dense + softmax | Outputs a probability for every possible next note |

- **Loss function:** sparse categorical crossentropy
- **Optimizer:** Adam, learning rate 0.002
- **Reference point:** a model that guesses at random has a loss of about `ln(vocabulary size)`. A trained model should end clearly below that.

## Training Process

```
python train_model.py
```

- Up to 30 epochs, batch size 64
- The last 10% of the examples are held back as validation data
- **EarlyStopping** stops training when validation loss stops improving for 5 epochs and restores the best weights
- **ModelCheckpoint** saves the best model to `models/trained_music_model.keras`
- A training summary is saved to `models/trained_music_model_info.json`
- `python train_model.py --quick` runs a tiny test and estimates the time for a full run

### Training results

Fill this in after your own training run (the numbers are in the training summary):

| Item | Value |
|---|---|
| MIDI files used | |
| Vocabulary size | |
| Training examples | |
| Epochs run | |
| Best validation loss | |
| Random-guess loss | |

## Music Generation Workflow

```
seed: 32 real notes from the training data
        │
        ▼
model predicts a probability for every possible next note ◄─────┐
        │                                                       │
        ▼                                                       │
pick ONE note using those probabilities (temperature)           │
        │                                                       │
        ▼                                                       │
add it to the end, drop the oldest note ────────────────────────┘
        │   (repeat for the number of notes you asked for)
        ▼
convert the new notes into a MIDI file → preview + download
```

**Temperature** controls how adventurous the choice is:

| Temperature | Effect |
|---|---|
| Low (0.5) | Safe and predictable, may repeat |
| Normal (1.0) | Exactly what the model learned |
| High (1.5 to 2.0) | Adventurous, with more odd notes |

## Project Folder Structure

```
CodeAlpha_MusicGeneration/
├── app.py                    # Streamlit page
├── requirements.txt          # Python packages
├── README.md                 # This file
├── .gitignore                # Files Git should ignore
├── get_bach_dataset.py       # Exports Bach chorales to data/midi/
├── check_dataset.py          # Validates the MIDI files
├── preprocess_data.py        # Builds the training data
├── train_model.py            # Trains and saves the model
├── .streamlit/
│   └── config.toml           # Dark theme
├── data/
│   └── midi/                 # Training MIDI files (not uploaded)
├── processed/                # Saved note sequences and vocabulary (not uploaded)
├── models/                   # Trained model (not uploaded)
├── output/                   # Generated MIDI and WAV files (not uploaded)
├── music_generator/
│   ├── __init__.py
│   ├── midi_loader.py        # Finds, loads, and validates MIDI files
│   ├── preprocessing.py      # Notes → tokens → numbers → training windows
│   ├── model.py              # The LSTM
│   ├── train.py              # Training logic
│   ├── generate.py           # Predicts new notes
│   ├── midi_converter.py     # New notes → MIDI file, and file checks
│   └── playback.py           # MIDI → WAV preview for the browser
├── tests/                    # Automated tests (in progress)
└── screenshots/              # Images for this README
```

The `try_*.py` and `check_setup.py` files are small scripts used while learning and testing each stage. They are not needed to run the app.

## Installation

### Requirements

- **Python 3.10, 3.11 or 3.12.** TensorFlow does not support every Python version, and Python 3.11 is the safest choice.
- Git
- A normal computer. Training runs on the CPU and takes minutes to an hour or so, depending on the dataset size and the computer.

### Steps (Windows PowerShell)

1. **Download the project**

   ```
   git clone https://github.com/YOUR_USERNAME/CodeAlpha_MusicGeneration.git
   cd CodeAlpha_MusicGeneration
   ```

2. **Create and activate a virtual environment**

   ```
   python -m venv venv
   venv\Scripts\activate
   ```

   If PowerShell blocks scripts, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

3. **Install the packages** (TensorFlow is large, so this can take several minutes)

   ```
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

## How to Run

Run these in order the first time:

```
python get_bach_dataset.py     # 1. export the MIDI dataset
python check_dataset.py        # 2. check that every file is valid
python preprocess_data.py      # 3. build the training data
python train_model.py          # 4. train the model
streamlit run app.py           # 5. open the app
```

Then open **http://localhost:8501**. After the first run, you only need the last command.

**Using the app:** choose the number of notes and the creativity, press **Generate music**, listen to the preview, and download the MIDI file. Generated files are also saved in the `output/` folder.

> The TensorFlow messages `tf.reset_default_graph is deprecated` and `Object was never used (TensorArray)` can appear in the terminal when the model runs. They come from inside Keras and do not stop the app.

## Sample Output

Add your own generated files and screenshots here after running the project:

- Generated MIDI: `output/your_file.mid` (not uploaded by default. You can upload one small example if you like.)
- Screenshots below

## Screenshots

Add your screenshots to the `screenshots/` folder and update the file names.

| Home page | Generated music |
|---|---|
| ![Home](screenshots/home.png) | ![Result](screenshots/result.png) |

## MIDI vs Audio

A MIDI file contains instructions: which notes to play, when, and for how long. It is tiny, and any instrument or software can play it. An audio file (MP3 or WAV) is a recording of the sound itself. Browsers cannot play MIDI directly, so the app creates a simple WAV preview built from sine-wave tones. It sounds like a basic electronic keyboard. The downloaded MIDI file sounds better in a real MIDI player.

## Limitations

- **Melody only.** The model learns a single line, so there is no harmony or chords.
- **Short memory.** It looks back only 32 notes, so it cannot plan a structure or an ending.
- **Small model and dataset.** Quality is limited, and low temperatures can repeat phrases while high ones can sound random.
- **Style is limited to the training data.** It imitates Bach chorales.
- **Preview sound is simple.** Higher-quality audio would need a tool such as FluidSynth with a soundfont.
- **Not a pretrained or generative-audio model.** It works with notes, not with raw sound.

## Future Improvements

- Train on more data and with a larger model, using a GPU
- Handle chords and multiple voices
- Learn rests, dynamics, and instruments
- Use attention or Transformer models for longer structure
- Better audio rendering with FluidSynth and a soundfont
- Extra training controls inside the web page
- Automated tests for every module
- Deploy the app online

## Internship Information

| | |
|---|---|
| **Internship** | CodeAlpha, Artificial Intelligence |
| **Task** | Task 3: Music Generation with AI |
| **Author** | Nilay Dhruv |

- GitHub: https://github.com/Nilay-Dhruv
- LinkedIn: https://www.linkedin.com/in/nilay-dhruv-89837b295

## Acknowledgements

Thanks to [CodeAlpha](https://www.codealpha.tech/) for the internship opportunity, and to the TensorFlow, Keras, music21, NumPy, and Streamlit teams for their open-source libraries.
