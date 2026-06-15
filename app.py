import os
import tempfile
import numpy as np
import streamlit as st
import joblib
import matplotlib.pyplot as plt

from feature_extract import extract_features

EMOJI = {
    "angry": "😠", "disgust": "🤢", "fear": "😨", "happy": "😄",
    "neutral": "😐", "sad": "😢", "surprise": "😲", "calm": "😌",
}


@st.cache_resource
def load_artifacts():
    model = joblib.load("ser_model.joblib")
    scaler = joblib.load("scaler.joblib")
    le = joblib.load("label_encoder.joblib")
    return model, scaler, le


def predict(path, model, scaler, le):
    feats = scaler.transform(extract_features(path).reshape(1, -1))
    idx = int(model.predict(feats)[0])
    emotion = le.inverse_transform([idx])[0]
    proba = model.predict_proba(feats)[0] if hasattr(model, "predict_proba") else None
    return emotion, idx, proba


st.set_page_config(page_title="Speech Emotion Recognition", page_icon="🎙️")
st.title("🎙️ Speech Emotion Recognition")
st.write("Upload a short speech clip and the model predicts the speaker's emotion.")

with st.sidebar:
    st.header("How to use")
    st.markdown(
        "1. Upload a `.wav` (or mp3/ogg/flac) clip of speech.\n"
        "2. The app applies the same preprocessing and feature extraction "
        "used in training.\n"
        "3. It shows the predicted emotion and per-class confidence.\n\n"
        "Best results on clear, single-speaker clips of roughly 1–5 seconds."
    )

model, scaler, le = load_artifacts()

uploaded = st.file_uploader("Choose an audio file", type=["wav", "mp3", "ogg", "flac"])

if uploaded is not None:
    st.audio(uploaded)
    suffix = os.path.splitext(uploaded.name)[1] or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        with st.spinner("Analyzing..."):
            emotion, idx, proba = predict(tmp_path, model, scaler, le)

        st.subheader(f"{EMOJI.get(emotion, '🎵')}  {emotion.upper()}")
        if proba is not None:
            st.metric("Confidence", f"{proba[idx] * 100:.1f}%")
            order = np.argsort(proba)
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.barh([le.classes_[i] for i in order],
                    [proba[i] for i in order], color="#2c7fb8")
            ax.set_xlim(0, 1)
            ax.set_xlabel("probability")
            st.pyplot(fig)
    except Exception as e:
        st.error(f"Could not process this file: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)