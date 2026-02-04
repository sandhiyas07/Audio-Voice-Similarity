import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine
from librosa.sequence import dtw
import os

# -----------------------------
# Configuration
# -----------------------------
AUDIO1_PATH = "audio/audio1.wav"
AUDIO2_PATH = "audio/audio2.wav"
OUTPUT_DIR = "output"
TARGET_SR = 16000
N_MFCC = 13

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Load & preprocess audio
# -----------------------------
y1, sr1 = librosa.load(AUDIO1_PATH, sr=TARGET_SR, mono=True)
y2, sr2 = librosa.load(AUDIO2_PATH, sr=TARGET_SR, mono=True)

# Normalize loudness
y1 = librosa.util.normalize(y1)
y2 = librosa.util.normalize(y2)

# Make same length (important for FFT)
min_len = min(len(y1), len(y2))
y1 = y1[:min_len]
y2 = y2[:min_len]

# -----------------------------
# FFT comparison
# -----------------------------
fft1 = np.abs(np.fft.rfft(y1))
fft2 = np.abs(np.fft.rfft(y2))
freqs = np.fft.rfftfreq(min_len, 1 / sr1)

plt.figure(figsize=(10, 5))
plt.plot(freqs, fft1, label="Audio 1", alpha=0.7)
plt.plot(freqs, fft2, label="Audio 2", alpha=0.7)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Frequency Domain Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/frequency_comparison.png")
plt.show()

# -----------------------------
# MFCC extraction (FULL sequence)
# -----------------------------
mfcc1 = librosa.feature.mfcc(
    y=y1,
    sr=sr1,
    n_mfcc=N_MFCC,
    n_fft=2048,
    hop_length=512
)

mfcc2 = librosa.feature.mfcc(
    y=y2,
    sr=sr2,
    n_mfcc=N_MFCC,
    n_fft=2048,
    hop_length=512
)

# Transpose for DTW
mfcc1 = mfcc1.T
mfcc2 = mfcc2.T

# -----------------------------
# DTW-based similarity
# -----------------------------
D, wp = dtw(mfcc1.T, mfcc2.T, metric="euclidean")
distance = D[-1, -1]
similarity_dtw = 1 / (1 + distance)


# -----------------------------
# Cosine similarity (mean MFCC)
# -----------------------------
mfcc1_mean = np.mean(mfcc1, axis=0)
mfcc2_mean = np.mean(mfcc2, axis=0)
similarity_cosine = 1 - cosine(mfcc1_mean, mfcc2_mean)

# -----------------------------
# Results
# -----------------------------
print("\n--- Voice Similarity Results ---")
print("DTW Similarity Score   :", round(similarity_dtw, 4))
print("Cosine Similarity Score:", round(similarity_cosine, 4))

if similarity_dtw > 0.85:
    print("Result: Same speaker (high confidence)")
elif similarity_dtw > 0.65:
    print("Result: Possibly same speaker")
else:
    print("Result: Different speakers")

# -----------------------------
# MFCC visual comparison
# -----------------------------
plt.figure(figsize=(10, 4))
librosa.display.specshow(mfcc1.T, x_axis="time")
plt.colorbar()
plt.title("MFCC - Audio 1")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
librosa.display.specshow(mfcc2.T, x_axis="time")
plt.colorbar()
plt.title("MFCC - Audio 2")
plt.tight_layout()
plt.show()
