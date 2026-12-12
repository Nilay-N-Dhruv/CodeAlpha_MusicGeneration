#Run with:  streamlit run app.py


import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import streamlit as st

from music_generator.generate import MAX_TEMPERATURE, MIN_TEMPERATURE, MusicGenerator
from music_generator.midi_converter import (
    DEFAULT_NAME,
    DEFAULT_TEMPO,
    MAX_TEMPO,
    MIN_TEMPO,
    save_midi,
    validate_midi_file,
)
from music_generator.playback import midi_to_wav_bytes
from music_generator.preprocessing import describe_token, load_processed
from music_generator.train import load_training_info

st.set_page_config(page_title="AI Music Generator", page_icon="🎵", layout="centered")



@st.cache_resource(show_spinner="Loading the trained model...")
def load_generator():
    return MusicGenerator()


generator = None
load_error = None
try:
    generator = load_generator()
except FileNotFoundError as error:
    load_error = str(error)
except Exception as error:
    load_error = f"The model could not be loaded: {error}"

if "current" not in st.session_state:
    st.session_state.current = None   # the music that was just made
if "history" not in st.session_state:
    st.session_state.history = []     # every piece made in this session

st.title("AI Music Generator")
st.write(
    "An LSTM neural network, trained on Bach chorales, composes a new melody "
    "one note at a time. Choose your settings and press Generate.\n\n"
    "Name:Nilay Dhruv"
    "\n\n"
    "Student_ID: CA/DF1/437354"
)

if generator is None:
    st.error("No trained model is ready yet.")
    st.write(load_error)
    st.write("Run these in your terminal, then restart this page:")
    st.code("python preprocess_data.py\npython train_model.py", language="bash")
    st.stop()

st.success(f"Model ready · it knows {generator.vocab_size} different notes")



num_notes = st.slider("Number of notes", min_value=16, max_value=300, value=64, step=8)

temperature = st.slider(
    "Creativity (temperature)",
    min_value=float(MIN_TEMPERATURE),
    max_value=float(MAX_TEMPERATURE),
    value=1.0,
    step=0.1,
    help="Low = safe and repetitive. High = adventurous but more odd notes. "
         "Around 0.8 to 1.2 usually works best.",
)

with st.expander("More options"):
    tempo = st.number_input(
        "Tempo (beats per minute)", min_value=MIN_TEMPO, max_value=MAX_TEMPO,
        value=DEFAULT_TEMPO, step=5,
    )
    file_name = st.text_input("File name", value=DEFAULT_NAME)
    use_seed = st.checkbox("Repeatable result (same settings give the same music)")
    seed_number = st.number_input("Seed number", min_value=0, max_value=999999, value=42, disabled=not use_seed)


if st.button("Generate music", type="primary", use_container_width=True):
    try:
        with st.spinner("Composing..."):
            result = generator.generate(
                num_notes=int(num_notes),
                temperature=round(float(temperature), 1),
                random_seed=int(seed_number) if use_seed else None,
            )
            info = save_midi(result["generated_tokens"], file_name, tempo_bpm=int(tempo))
            check = validate_midi_file(info["path"], result["generated_tokens"])

            wav_bytes, wav_problem = None, ""
            try:
                wav_bytes = midi_to_wav_bytes(info["path"])
            except ValueError as error:
                wav_problem = str(error)

        st.session_state.current = {
            "info": info,
            "result": result,
            "midi_bytes": info["path"].read_bytes(),
            "wav_bytes": wav_bytes,
            "wav_problem": wav_problem,
            "valid": check["ok"],
            "problems": check["problems"],
        }
        st.session_state.history.insert(0, {
            "File": info["file_name"],
            "Notes": info["notes"],
            "Creativity": result["temperature"],
            "Tempo": info["tempo"],
            "Seconds": round(info["seconds"]),
        })
    except ValueError as error:
        st.error(str(error))
    except Exception:
        st.error("Something went wrong while composing. Please try again.")


current = st.session_state.current
if current:
    info = current["info"]
    st.divider()
    st.subheader("Your music")

    first, second, third = st.columns(3)
    first.metric("Notes", info["notes"])
    second.metric("Length", f"{info['seconds']:.0f} s")
    third.metric("Tempo", f"{info['tempo']} BPM")

    if current["wav_bytes"]:
        st.audio(current["wav_bytes"], format="audio/wav")
        st.caption(
            "This preview uses simple synthesized sound. The downloaded MIDI "
            "file sounds richer in a real MIDI player."
        )
    else:
        st.warning(f"Audio preview is not available ({current['wav_problem']}). You can still download the MIDI file.")

    if not current["valid"]:
        st.warning("The saved MIDI file did not match what was generated: " + "; ".join(current["problems"]))

    st.download_button(
        "Download MIDI file",
        data=current["midi_bytes"],
        file_name=info["file_name"],
        mime="audio/midi",
        use_container_width=True,
    )
    st.caption(f"Also saved on your computer in the output folder as {info['file_name']}")

    with st.expander("See the first notes"):
        for token in current["result"]["generated_tokens"][:12]:
            st.write(describe_token(token))


if st.session_state.history:
    with st.expander(f"History ({len(st.session_state.history)})"):
        st.table(st.session_state.history)
        st.caption("History lasts until you close this page. The files stay in the output folder.")


with st.expander("Model and dataset details"):
    st.write("**Dataset**")
    left, middle, right = st.columns(3)
    left.metric("MIDI files", generator.settings.get("files_used", "?"))
    middle.metric("Notes in dataset", generator.settings.get("total_tokens", "?"))
    right.metric("Training examples", len(generator.inputs))

    st.write("**Training**")
    training = load_training_info()
    if training:
        one, two, three = st.columns(3)
        one.metric("Epochs run", f"{training['epochs_run']} of {training['epochs_requested']}")
        two.metric("Best loss", f"{training['best_monitored_loss']:.2f}")
        three.metric("Random-guess loss", f"{training['random_guess_loss']:.2f}")
        st.caption("A loss clearly below the random-guess loss means the model learned patterns.")
    else:
        st.caption("No training summary found. Run train_model.py to create one.")

st.caption("CodeAlpha AI Internship · Task 3 · AI Music Generator")