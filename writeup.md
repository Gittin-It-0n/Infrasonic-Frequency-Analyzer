In WAV files, audio is captured as discrete pressure measurements over time (samples). Because the sample rate (fs) for this track is 2000 Hz, 1 second of audio contains exactly 2000 individual samples.

When R reads these samples, they are represented as integers up to ±32768 (for 16-bit audio). The code scales these numbers down by dividing by 32768, converting them into standard floating-point values between -1.0 and 1.0. A value of 0.0 represents absolute silence (no membrane displacement), while 1.0 or -1.0 represents the maximum possible physical volume limit of the microphone before digital clipping occurs.

When the script runs stats::fft(segment), it performs a mathematical operation that matches the 1-second block of time samples against a series of perfect, repeating sine and cosine waves.

Because the window size (N) is exactly 2000 samples long for that second, the FFT outputs exactly 2000 complex numbers. Each number represents a specific frequency component, spaced evenly across the spectrum.

    The Nyquist Limit: Digital audio can onnly track frequencies up to exactly half of the sample rate (fs/2). With a 2000 Hz sample rate, your upper limit is 1000 Hz. The second half of the FFT output is a mirror image of the first half, so the script immediately discards it using [1:(fs/2)], leaving exactly 1000 independent frequency bins.

    Bin Resolution: Because there are  1000 bins spread evenly between 0 Hz and 1000 Hz, each individual bin represents exactly 1 Hz of bandwidth. Bin #1 holds the energy for 1 Hz, Bin #50 holds the energy for 50 Hz, and Bin #1000 holds the energy for 1000 Hz.

If an elephant, in this case,  produces a deep, powerful rumble, that specific column value might jump from 0.001 (background noise floor) up to 0.085 or higher, signaling that the low-frequency wave energy suddenly surged to 8.5% of the system's maximum structural headroom

```
. Ingestion and Amplitude Scaling

The raw audio data is ingested as discrete pressure measurements (samples) sampled at a rate (fs) of 2000 Hz. For any given 1-second analysis window, the segment contains exactly 2000 individual samples.

Because standard 16-bit audio formats store these samples as large integers ranging up to ±32768, the processing script normalizes the vector by dividing all values by 32768. This maps the audio data onto a standard linear floating-point scale between -1.0 and 1.0, where 0.0 represents absolute digital silence and ±1.0 represents the maximum structural headroom limit of the recording hardware before digital clipping occurs.
2. Time-Domain to Frequency-Domain Transformation

The normalized 1-second segment of 2000 samples is processed via stats::fft(), which computes the discrete Fourier transform. This operation decomposes the complex time-domain waveform by correlating it against a series of sine and cosine basis functions.

Because the analysis window length (N) is 2000 samples, the FFT output contains exactly 2000 complex numbers representing the frequency spectrum.

    The Nyquist Frequency Boundary: Digital signal processing limits the detectable frequency spectrum to exactly half of the sample rate (fs/2). With an fs of 2000 Hz, the upper physical limit is 1000 Hz. The second half of the FFT output array consists of symmetrical mirror spectral values and is discarded using the subset bracket [1:(fs/2)], leaving exactly 1000 independent bins.

    Spectral Resolution: Spreading 1000 discrete bins evenly across a 0 to 1000 Hz spectrum yields a fixed bin resolution where each index represents exactly a 1 Hz bandwidth increment (Bin 1 corresponds to 1 Hz, Bin 50 to 50 Hz, and so on).

3. Energy Magnitude Normalization

The raw complex numbers returned by the FFT preserve both phase and magnitude. To isolate the physical energy, the script takes the absolute value (abs()) of the complex array, calculating the Euclidean distance from zero to yield raw amplitude magnitudes.

This raw magnitude scales linearly with the window length (N). To ensure the output reflects true physical scale independent of window size, the array is divided by the length of the segment (current_wl). This normalization ensures that a pure sine wave with a peak amplitude of 0.5 in the time domain resolves to a value of exactly 0.5 in its corresponding frequency bin.
4. Sub-Acoustic Band Integration (Binning)

Once the normalized 1000-point frequency vector is established, the script aggregates the 1 Hz bins into specific sub-acoustic target ranges using logical arrays:
R

energy_0_to_50Hz = mean(fft_t1[freqs >= 0 & freqs < 50])

For the 0–50 Hz band, the script isolates the first 50 bins (0 Hz to 49 Hz) and calculates the mathematical mean of their normalized magnitudes.
Interpretation of Output Values

The final values written to the tracking matrix represent an absolute linear amplitude ratio, rather than a logarithmic decibel scale (dB).

A value of 0.0125 in the t1_raw_0_to_50Hz column indicates that, averaged across that specific 1-second window, the acoustic energy contained within the 0 to 50 Hz frequency band possessed an average wave amplitude equal to 1.25% of the total digital capacity of the recording system. A significant acoustic event within this band causes a distinct linear surge in the localized mean value relative to the ambient background noise floor.
```

```
The Discrete Fourier Transform (DFT)—which the Fast Fourier Transform (FFT) computes via an optimized, computationally efficient O(NlogN) algorithm—is mathematically defined by the following forward transform equation:
Xk​=n=0∑N−1​xn​⋅e−i2πkn/N

For restoring the time-domain signal from the frequency domain components, the Inverse Discrete Fourier Transform (IDFT) equation is used:
xn​=N1​k=0∑N−1​Xk​⋅ei2πkn/N
Variable Definitions

    N: The total number of discrete data samples in the analysis window (in the specific audio data script, N=2000).

    n: The time-domain sample index, where n∈{0,1,2,…,N−1}.

    xn​: The raw input value at time index n (the normalized, floating-point amplitude of the audio waveform).

    k: The frequency-domain bin index, where k∈{0,1,2,…,N−1}.

    Xk​: The resulting complex number output for frequency bin k, containing both real and imaginary components that represent amplitude and phase.

    e: The base of the natural logarithm (Euler's number).

    i: The imaginary unit, defined by i2=−1.

Mathematical Mechanics of the Equation

The equation operates by projecting the time-domain signal onto a series of orthogonal complex exponential functions.

Using Euler's formula (e−iθ=cosθ−isinθ), the forward transform can be expanded directly into real trigonometric components:
Xk​=n=0∑N−1​xn​⋅[cos(N2πkn​)−isin(N2πkn​)]

This expansion demonstrates exactly how the raw values are generated:

    Correlation: For every discrete frequency bin k, the input signal xn​ is multiplied element-wise by a cosine wave (the real part) and a sine wave (the imaginary part) oscillating at a frequency proportional to k.

    Summation: The products are summed across the entire window length from 0 to N−1.

    Magnitude Extraction: The resulting complex number Xk​=Realk​+i⋅Imagk​ is what stats::fft() returns. To find the absolute linear energy magnitude used in the tracking matrix, the script computes the Euclidean distance (the absolute value) of that complex point:

∣Xk​∣=Realk2​+Imagk2​​
```
# Addition to final to account for FFT variance
Enchanced tracking matrix for sample rate correction:
```
# Metadata calculation for spectral verification
raw_matrix_list[[length(raw_matrix_list) + 1]] <- data.table(
    timestamp_seconds = t,
    sampling_rate_fs  = fs,
    window_length_n   = current_wl,
    bin_width_hz      = fs / current_wl
)
```

Frequency and Resolution Parameters

Frequency Range (Nyquist Limit): The maximum detectable frequency is defined by the Nyquist–Shannon sampling theorem as exactly one-half of the sampling rate (Fs​/2). Consequently, given a sampling rate of Fs​=2000 Hz, the analysis is limited to a maximum frequency of 1000 Hz.

Frequency Resolution (Bin Width): This parameter represents the spectral "grain size" of the analysis, dictating the precision with which individual frequency components can be isolated. It is defined as:
Bin Width (Hz)=NFs​​

Where Fs​ represents the sampling rate and N represents the window length in samples.
The Time-Frequency Trade-off

The precision of the analysis is subject to the Gabor limit (the Time-Frequency Uncertainty Principle), which mandates an inverse relationship between temporal and spectral resolution:

    Extended Window Length (N): Enhances frequency resolution (narrower bin widths), facilitating the isolation of discrete spectral peaks at the cost of temporal precision.

    Reduced Window Length (N): Enhances temporal resolution, permitting the precise localization of transient acoustic events, at the cost of spectral precision (increased bin widths).

Analytical Metadata Integration

To maintain rigorous scientific documentation of the precision for each sampled window, the following parameters should be computed and appended to the primary data matrix:
R
```
# Metadata calculation for spectral verification
raw_matrix_list[[length(raw_matrix_list) + 1]] <- data.table(
    timestamp_seconds = t,
    sampling_rate_fs  = fs,
    window_length_n   = current_wl,
    bin_width_hz      = fs / current_wl
)
```
Integrating these variables directly into the resultant dataset provides an empirical validation of the analytical granularity maintained throughout the duration of the recording, ensuring consistency across disparate acoustic segments.


This needs to go into 060 and test 061:
```
# ==============================================================================
# DIAGNOSTIC: RAW WAVEFORM
# ==============================================================================
cat("[-] Generating isolated raw diagnostic plot...\n")

# Using the pre-normalized raw signal from Phase 2
png(filename = "raw_waveform.png", width = 1600, height = 600, res = 150)

plot(track1_master_norm, type = "l", col = "black", 
     main = "Baseline Data: Raw Audio Baseline (Unprocessed)", 
     xlab = "Sample Index", ylab = "Normalized Amplitude")

dev.off()
cat("[+] Isolated raw plot generated: 'raw_waveform.png'\n")
```

