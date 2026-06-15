import numpy as np
import librosa
from preprocess import preprocess, SR

N_MFCC = 40
N_MELS = 128

def _stats(feat):
    return np.concatenate([feat.mean(axis=1), feat.std(axis=1)])

def extract_features(path, sr=SR):
    y = preprocess(path, sr=sr)
    stft = np.abs(librosa.stft(y))
    parts = [
        _stats(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)),
        _stats(librosa.feature.chroma_stft(S=stft, sr=sr)),
        _stats(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)),
        _stats(librosa.feature.spectral_centroid(S=stft, sr=sr)),
        _stats(librosa.feature.spectral_rolloff(S=stft, sr=sr)),
        _stats(librosa.feature.zero_crossing_rate(y)),
        _stats(librosa.feature.rms(S=stft)),
    ]
    return np.concatenate(parts).astype(np.float32)
