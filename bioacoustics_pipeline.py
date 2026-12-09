#!/usr/bin/env python3
"""
Bioacoustics Infrasonic Signal Processing Pipeline
Ported from R Beta Rev 0.6.6 to Python 3.
Optimized for standalone desktop application compilation.
"""

import os
import sys
import argparse
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt
from scipy import signal
from scipy.stats import linregress
from scipy.cluster.hierarchy import linkage, fcluster

def parse_arguments():
    parser = argparse.ArgumentParser(description="Advanced Bioacoustics Processing Engine")
    parser.add_argument("-c", "--config", type=str, default="bioacoustics.conf", help="Path to XML configuration file")
    parser.add_argument("-i", "--input", type=str, help="Override input WAV file path")
    parser.add_argument("-o", "--output", type=str, help="Override output base filename")
    return parser.parse_args()

def load_xml_config(config_path, fs):
    if not os.path.exists(config_path):
        print(f"❌ Configuration file not found at: {config_path}. Utilizing pipeline structural definitions.")
        sys.exit(1)

    tree = ET.parse(config_path)
    root = tree.getroot()
    nyquist = fs / 2.0

    # 📁 IO Setup
    input_wav = root.find("io/input_wav").text
    output_base = root.find("io/output_base").text

    # 🎛️ FFT Setup
    wl_size = int(root.find("fft/window_length").text)
    window_type = root.find("fft/window_type").text
    overlap = float(root.find("fft/overlap").text)

    # 🔊 LPF Setup
    lpf_cutoff = float(root.find("low_pass_filter/frequency_hz").text)

    # 📊 Track 3 EQ Setup (With dynamic Nyquist resolving)
    eq_freqs, eq_gains = [], []
    for stage in root.findall("infrasonic_eq/stage"):
        f_val = stage.get("frequency")
        freq = nyquist if f_val == "Nyquist" else float(f_val)
        eq_freqs.append(freq)
        eq_gains.append(float(stage.get("gain")))

    # 🧬 Track 4 Resonance Setup
    res_freqs, res_weights = [], []
    for stage in root.findall("harmonic_resonance/stage"):
        f_val = stage.get("frequency")
        freq = nyquist if f_val == "Nyquist" else float(f_val)
        res_freqs.append(freq)
        res_weights.append(float(stage.get("weight")))

    # 📈 Analysis Bands Setup
    bands = []
    for band in root.findall("analysis_bands/band"):
        bands.append((float(band.get("min")), float(band.get("max"))))

    return {
        "input_wav": input_wav, "output_base": output_base, "wl_size": wl_size,
        "window_type": window_type, "overlap": overlap, "lpf_cutoff": lpf_cutoff,
        "eq_freqs": np.array(eq_freqs), "eq_gains": np.array(eq_gains),
        "res_freqs": np.array(res_freqs), "res_weights": np.array(res_weights),
        "bands": bands
    }

def brick_wall_lpf(data, fs, cutoff):
    """Replicates seewave::ffilter frequency domain zeroing"""
    n = len(data)
    fft_vals = np.fft.rfft(data)
    freqs = np.fft.rfftfreq(n, d=1/fs)
    fft_vals[freqs > cutoff] = 0
    return np.fft.irfft(fft_vals, n=n)

def main():
    args = parse_arguments()

    # ==============================================================================
    # 1. ENVIRONMENT & INGESTION
    # ==============================================================================
    print("[-] Phase 1: Ingesting Raw Audio Signal...")

    # Peek sample rate first to properly build dynamic Nyquist grid
    try:
        with sf.SoundFile(args.input if args.input else "AfricanForestElephants_original.wav") as f:
            fs = f.samplerate
    except Exception as e:
        print(f"❌ Error reading wave metadata: {e}")
        sys.exit(1)

    # Load parameters from XML config
    config_file = args.config
    cfg = load_xml_config(config_file, fs)

    # CLI Overrides
    input_wav = args.input if args.input else cfg["input_wav"]
    output_base = args.output if args.output else cfg["output_base"]

    # Native float delivery safely replaces manual integer division (s1_raw / 32768)
    track1_master_norm, fs = sf.read(input_wav, dtype='float64')
    if len(track1_master_norm.shape) > 1:
        track1_master_norm = track1_master_norm[:, 0] # Default to left channel if stereo

    # ==============================================================================
    # 2. DIGITAL SIGNAL CHAINS
    # ==============================================================================
    print("[-] Phase 2: Processing and Normalizing Digital Signal Chains...")

    # --- TRACK 2: LPF ISOLATION ---
    track2_cleaned_norm = brick_wall_lpf(track1_master_norm, fs, cfg["lpf_cutoff"])

    # --- TRACK 3: INFRASONIC PROFILE BOOST ---
    eq_linear = 10 ** (cfg["eq_gains"] / 20.0)
    b_track3 = signal.firwin2(cfg["wl_size"], cfg["eq_freqs"], eq_linear, fs=fs, window=cfg["window_type"])
    track3_boosted_norm = signal.lfilter(b_track3, 1.0, track1_master_norm)

    # --- TRACK 4: HARMONIC RESONANCE RECONSTRUCTION ---
    res_linear = 10 ** (cfg["res_weights"] / 20.0)
    b_track4 = signal.firwin2(cfg["wl_size"], cfg["res_freqs"], res_linear, fs=fs, window=cfg["window_type"])
    track4_resonance_norm = signal.lfilter(b_track4, 1.0, track1_master_norm)

    # --- DIAGNOSTIC: PLOT COMPARATIVE VALIDATION (NOW WITH TRACK 4 ADDED) ---
    print("[-] Generating comparative diagnostic plots for validation...")
    comp_file = f"{output_base}_comparative_validation.png"
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(track1_master_norm, color="black", linewidth=0.5)
    axes[0].set_title("Empirical Baseline (Track 1: Raw)")
    axes[0].set_ylabel("Normalized Amplitude")

    axes[1].plot(track3_boosted_norm, color="darkred", linewidth=0.5)
    axes[1].set_title("Biological Perception Model (Track 3: Boosted)")
    axes[1].set_ylabel("Normalized Amplitude")

    axes[2].plot(track4_resonance_norm, color="darkgreen", linewidth=0.5)
    axes[2].set_title("Harmonic Resonance Reconstruction (Track 4: Resonant)")
    axes[2].set_ylabel("Normalized Amplitude")
    axes[2].set_xlabel("Samples")

    plt.tight_layout()
    plt.savefig(comp_file, dpi=150)
    plt.close()
    print(f"[+] Comparative validation plots generated: '{comp_file}'")

    # ==============================================================================
    # 3. HIGH-RESOLUTION SPECTROGRAM IMAGING
    # ==============================================================================
    print("[-] Phase 3: Writing Spectrogram Visual Matrices...")
    spec_file = f"{output_base}.png"
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    nperseg = cfg["wl_size"]
    noverlap = int(nperseg * cfg["overlap"])

    for idx, (data, title) in enumerate([
        (track1_master_norm, "Track 1: Unfiltered Control"),
        (track2_cleaned_norm, "Track 2: Heavy Low-Pass Filter"),
        (track3_boosted_norm, "Track 3: Low-End Accentuation EQ")
    ]):
        f_bins, t_bins, Sxx = signal.spectrogram(data, fs=fs, window=cfg["window_type"], nperseg=nperseg, noverlap=noverlap)
        # Limit display matrix to 0 - 500 Hz (0.5 kHz limit matching seewave flim context)
        mask = f_bins <= 500
        axes[idx].pcolormesh(t_bins, f_bins[mask], 10 * np.log10(Sxx[mask, :] + 1e-10), cmap='inferno', shading='gouraud')
        axes[idx].set_title(title)
        axes[idx].set_ylabel("Frequency (Hz)")

    axes[-1].set_xlabel("Time (Seconds)")
    plt.tight_layout()
    plt.savefig(spec_file, dpi=150)
    plt.close()

    # ==============================================================================
    # 4. QUANTITATIVE NUMERICAL ENGINE & FEATURE EXPANSION
    # ==============================================================================
    print("[-] Phase 4: Compiling Normalized Infrasonic Value Matrices...")
    duration_seconds = int(len(track1_master_norm) // fs)
    raw_matrix_list = []

    for t in range(duration_seconds):
        start_sample = int(t * fs)
        end_sample = int(min((t + 1) * fs, len(track1_master_norm)))
        current_wl = end_sample - start_sample

        seg_t1 = track1_master_norm[start_sample:end_sample]
        seg_t2 = track2_cleaned_norm[start_sample:end_sample]
        seg_t3 = track3_boosted_norm[start_sample:end_sample]
        seg_t4 = track4_resonance_norm[start_sample:end_sample]

        # Unscaled raw linear spectrum amplitude mapping matching R scaling mechanics
        fft_t1 = np.abs(np.fft.fft(seg_t1)) / current_wl
        fft_t2 = np.abs(np.fft.fft(seg_t2)) / current_wl
        fft_t3 = np.abs(np.fft.fft(seg_t3)) / current_wl
        fft_t4 = np.abs(np.fft.fft(seg_t4)) / current_wl

        num_freq_bins = int(fs // 2)
        freqs = np.linspace(0, fs/2, num_freq_bins)

        # Truncate to positive half spectrum indices
        fft_t1, fft_t2 = fft_t1[:num_freq_bins], fft_t2[:num_freq_bins]
        fft_t3, fft_t4 = fft_t3[:num_freq_bins], fft_t4[:num_freq_bins]

        row = {"timestamp_seconds": t}

        # Execute uniform band extraction loops across configured limits
        for (b_min, b_max) in cfg["bands"]:
            mask = (freqs >= b_min) & (freqs < b_max)
            b_label = f"{int(b_min)}_to_{int(b_max)}Hz"

            row[f"t1_raw_{b_label}"] = np.mean(fft_t1[mask]) if np.any(mask) else 0.0
            row[f"t2_lpf_{b_label}"] = np.mean(fft_t2[mask]) if np.any(mask) else 0.0
            row[f"t3_boost_{b_label}"] = np.mean(fft_t3[mask]) if np.any(mask) else 0.0
            row[f"t4_res_{b_label}"] = np.mean(fft_t4[mask]) if np.any(mask) else 0.0

        # 🚀 ADDED ADVANCED METRICS FOR INDIVIDUAL TRACKS: RMS Energy, Peak Amp, and Dominant Freq
        for idx, (f_arr, s_arr) in enumerate([(fft_t1, seg_t1), (fft_t2, seg_t2), (fft_t3, seg_t3), (fft_t4, seg_t4)], 1):
            row[f"t{idx}_rms_energy"] = np.sqrt(np.mean(s_arr**2)) if len(s_arr) > 0 else 0.0
            row[f"t{idx}_peak_amplitude"] = np.max(np.abs(s_arr)) if len(s_arr) > 0 else 0.0
            row[f"t{idx}_dominant_freq_hz"] = freqs[np.argmax(f_arr)] if len(f_arr) > 0 else 0.0

        raw_matrix_list.append(row)

    df_features = pd.DataFrame(raw_matrix_list)
    cluster_cols = [c for c in df_features.columns if "t3_boost_" in c and "Hz" in c]

    # ==============================================================================
    # 5. POST-PROCESSING EXTENSION CHAIN
    # ==============================================================================
    print("[-] Phase 5: Executing Downstream Feature Analysis Pipeline...")

    # Native lightweight SVD implementation for PCA (eliminates bulky scikit-learn dependency size)
    if len(df_features) >= 3:
        X = df_features[cluster_cols].values
        X_mean = X.mean(axis=0)
        X_std = X.std(axis=0, ddof=1)
        X_std[X_std == 0] = 1.0 # Protect against zero variance division errors
        X_scaled = (X - X_mean) / X_std

        U, S, Vt = np.linalg.svd(X_scaled, full_matrices=False)
        PCs = X_scaled @ Vt.T
        df_features["PC1"] = PCs[:, 0]
        df_features["PC2"] = PCs[:, 1]

        # Hierarchical Clustering Extraction
        Z = linkage(X_scaled, method='ward')
        df_features["unsupervised_subject_cluster"] = fcluster(Z, 3, criterion='maxclust')

    # Continuous Time Structural Regression Modeling
    if len(df_features) >= 5:
        target_y = [c for c in df_features.columns if "t3_boost_0_to_50" in c][0]
        slope, intercept, r_val, p_val, std_err = linregress(df_features["timestamp_seconds"], df_features[target_y])
        df_features["structural_drift_p_value"] = p_val

    # --- GENERATE EXTENDED INDEPENDENT ENERGY TRACKING CHART (NOW WITH TRACK 4 INCORPORATED) ---
    track_plot_file = f"{output_base}_independent_tracking.png"
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(df_features["timestamp_seconds"], df_features.get("t1_raw_0_to_50Hz", 0), color="black", linewidth=2)
    axes[0].set_title("Track 1: Normalized Raw Energy (0-50 Hz)")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(df_features["timestamp_seconds"], df_features.get("t2_lpf_0_to_50Hz", 0), color="darkblue", linewidth=2)
    axes[1].set_title("Track 2: Normalized Filtered Energy (0-50 Hz)")
    axes[1].set_ylabel("Amplitude")

    axes[2].plot(df_features["timestamp_seconds"], df_features.get("t3_boost_0_to_50Hz", 0), color="darkred", linewidth=2)
    axes[2].set_title("Track 3: Normalized Boosted Energy (0-50 Hz)")
    axes[2].set_ylabel("Amplitude")

    # Newly added 4th diagnostic panel mapping Track 4's low-end performance
    axes[3].plot(df_features["timestamp_seconds"], df_features.get("t4_res_0_to_50Hz", 0), color="darkgreen", linewidth=2)
    axes[3].set_title("Track 4: Normalized Resonant Energy (0-50 Hz)")
    axes[3].set_ylabel("Amplitude")
    axes[3].set_xlabel("Seconds")

    plt.tight_layout()
    plt.savefig(track_plot_file, dpi=150)
    plt.close()

    # Save out structured output data matrices
    df_features.to_csv(f"{output_base}.csv", index=False)
    print(f"\n[+] Script Completed successfully. Data matrices exported to '{output_base}.csv'")
    print(df_features[["timestamp_seconds", "t1_raw_0_to_50Hz", "t2_lpf_0_to_50Hz", "t3_boost_0_to_50Hz"]].head(2))

if __name__ == '__main__':
    main()
