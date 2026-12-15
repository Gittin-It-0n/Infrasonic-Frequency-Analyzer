# Infrasonic Frequency Analyzer — Technical Architecture (v2.0)

## What Changed in v2.0
Version 2.0 removes the theoretical Track 4 (Harmonic Resonance Reconstruction) and the legacy Phase 4 unscaled linear band-averaging matrix (`t1_raw_0_to_50Hz`, etc.) and addresses four security, performance, and statistical review findings across both the Python desktop pipeline (`bioacoustics_pipeline.py`) and the browser port (`infrasonic_frequency_analyzer.html`).

---

## 1. Memory Safety & DoS Mitigation (`float32` + SOS IIR + Overlap-Add FIR)
- **32-Bit Floating-Point Ingestion:** Audio is ingested directly as `float32` instead of `float64`, cutting peak RAM usage in half while preserving ~144 dB of dynamic range—well beyond 16-bit and 24-bit bioacoustic field recorders.
- **Zero-Phase SOS Butterworth Low-Pass Filter:** Full-signal FFT zeroing (`np.fft.rfft(data)`) required contiguous multi-gigabyte allocations on long, high-sample-rate recordings (e.g., 1-hour 192 kHz WAVs). Track 2 now uses an 8th-order Butterworth IIR filter factored into Second-Order Sections (`scipy.signal.butter(..., output='sos')` with `sosfiltfilt`), operating in $O(N)$ time and $O(1)$ working memory with zero phase distortion.
- **Overlap-Add FIR Filtering:** Track 3 (Infrasonic EQ) applies `firwin2` linear-phase FIR taps via overlap-add convolution (`scipy.signal.oaconvolve` in Python; fixed-block overlap-add in JavaScript), bounding memory usage regardless of recording duration.

## 2. Configuration & Path Security
- **XML Bomb Protection:** `bioacoustics_pipeline.py` replaces Python's stdlib `xml.etree.ElementTree` with `defusedxml.ElementTree` and enforces a 256 KB config size ceiling to block Billion Laughs entity expansion attacks. The HTML port rejects `<!DOCTYPE` and `<!ENTITY` declarations before invoking `DOMParser`.
- **Path Traversal Containment:** All paths read from `bioacoustics.conf` or CLI flags (`--config`, `--input`) are canonicalized with `os.path.realpath(os.path.abspath(...))` and verified against the workspace root using `os.path.commonpath`. Output filenames (`output_base`) are stripped to safe basename characters.

## 3. Honest Sample-Rate & Playback Handling in the Web Port
- **DSP Analysis:** Native RIFF/WAVE binary parsing extracts PCM (8/16/24/32-bit) and IEEE Float samples at their exact recorded sample rate (e.g., `2000 Hz`, Nyquist `1000 Hz`) without calling `AudioContext.decodeAudioData`.
- **Audio Playback:** Browsers resample Web Audio `AudioContext` buffers to the hardware output rate (typically 44.1 kHz or 48 kHz). To avoid hidden `AudioContext` resampling, the web port encodes each processed `Float32Array` track into a standard 16-bit PCM WAV `Blob` URL played via a native HTML5 `<audio>` element. Infrasonic audition speed-ups (4×, 8×, 12×) adjust the WAV header sample rate explicitly so sub-20 Hz rumbles become audible on standard speakers.

## 4. Amplitude-Invariant Spectral Shape Clustering (Replacing Legacy Phase 4)
Clustering on raw linear band energy (`0–50 Hz`) separates loud and quiet recordings of the *same* animal rather than distinguishing acoustic structure or individual subjects. Version 2.0 extracts per-second spectral shape features from Track 3:
1. **Frame RMS Normalization:** Each 1-second analysis window is normalized to unit RMS before FFT projection so absolute volume (e.g., 70 dB vs. 90 dB) does not distort feature geometry.
2. **Infrasonic Mel-Frequency Cepstral Coefficients (`mfcc_1`–`mfcc_12`):** Computed across a 24-band triangular Mel filterbank spanning `0 Hz` to `min(500 Hz, Nyquist)` using Type-II DCT, **excluding `C0` (log-energy)** to maintain strict amplitude invariance.
3. **Pitch & Spectral Moments:** Fundamental frequency (`f0_pitch_hz`) via normalized autocorrelation (`5–120 Hz`), plus `spectral_centroid_hz`, `spectral_bandwidth_hz`, and `spectral_rolloff85_hz`.
4. **Unsupervised Clustering & Drift:** SVD PCA (`PC1`, `PC2`) and Ward hierarchical clustering run on the Z-scored `mfcc_1`–`mfcc_12` vectors, while continuous-time OLS regression tracks spectral centroid drift over time.
