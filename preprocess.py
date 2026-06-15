import numpy as np
import librosa

SR = 16000
TOP_DB = 25

def preprocess(path, sr=SR, top_db=TOP_DB):
    y, _ = librosa.load(path, sr=sr, mono=True)
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    if yt.size > 0:
        y = yt
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    return y.astype(np.float32)
