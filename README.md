# Audio Voice Similarity Analysis

## Project Overview
This project compares two audio recordings and determines how similar the voices are using digital signal processing and machine learning techniques.

The system analyzes the frequency characteristics and speech features of two audio files and produces:
- A frequency-domain comparison graph
- A numerical voice similarity score

---

## Technologies Used
- Python
- Librosa
- NumPy
- Matplotlib
- SciPy

---

## Project Structure
Audio-Voice-Similarity/
├── audio/
│   ├── audio1.wav
│   └── audio2.wav
├── output/
│   └── frequency_comparison.png
├── analysis.py
└── README.md

---

## Methodology

### 1. Audio Loading
Both audio files are loaded in mono format to ensure uniform processing.

### 2. Frequency Domain Analysis
Fast Fourier Transform (FFT) is applied to convert time-domain signals into frequency-domain representations. This helps visualize and compare frequency components of both audio signals.

### 3. MFCC Feature Extraction
Mel-Frequency Cepstral Coefficients (MFCCs) are extracted to capture important speech characteristics such as tone and timbre.

### 4. Similarity Measurement
Two techniques are used:
- Dynamic Time Warping (DTW) to handle time variations in speech
- Cosine similarity on MFCC features for global voice comparison

---

## Output
- Frequency comparison plot saved as `frequency_comparison.png`
- Voice similarity score printed in the terminal

---

## Conclusion
This project demonstrates an effective approach to voice similarity analysis using standard audio processing techniques. It can be extended for applications such as speaker verification and voice authentication.
