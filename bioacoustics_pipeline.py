#!/usr/bin/env python3
"""
Bioacoustics Infrasonic Signal Processing Pipeline (v2.0)
Hardened for memory safety (float32 + SOS IIR + Overlap-Add FIR),
XML/path security (defusedxml + workspace containment), and
amplitude-invariant spectral-shape clustering (MFCCs + F0 pitch contour).
"""

import os
import re
import sys
import argparse
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import dct
from scipy.stats import linregress
from scipy.cluster.hierarchy import linkage, fcluster

try:
    import defusedxml.ElementTree as ET
except ImportError as exc:
    print(
        "[!] Missing required security dependency 'defusedxml'. "
        "Install with: pip install defusedxml",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc


ALLOWED_AUDIO_EXTS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
MAX_XML_BYTES = 262_144  # 256 KB ceiling against oversized config DoS


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Infrasonic Frequency Analyzer v2.0 — Hardened Bioacoustics Engine"
    )
    parser.add_argument(
        "-c", "--config", type=str, default="bioacoustics.conf",
        help="Path to XML configuration file (must reside within workspace)",
    )
    parser.add_argument(
        "-i", "--input", type=str,
        help="Override input audio file path (must reside within workspace)",
    )
    parser.add_argument(
        "-o", "--output", type=str,
        help="Override output base filename (sanitized basename)",
    )
    parser.add_argument(
        "-w", "--workspace", type=str, default=os.getcwd(),
        help="Allowed root directory for path traversal containment (default: cwd)",
    )
    return parser.parse_args()


def sanitize_workspace_path(user_path: str, base_dir: str, must_exist: bool = True) -> str:
    """Resolve user_path and verify it cannot escape base_dir via .. or symlinks."""
    if not user_path or not isinstance(user_path, str):
        raise ValueError("Empty or invalid file path.")

    base_real = os.path.realpath(os.path.abspath(base_dir))
    candidate = user_path if os.path.isabs(user_path) else os.path.join(base_real, user_path)
    target_real = os.path.realpath(os.path.abspath(candidate))

    if os.path.commonpath([base_real, target_real]) != base_real:
        raise ValueError(
            f"Path traversal blocked: '{user_path}' resolves outside workspace '{base_real}'."
        )

    if must_exist and not os.path.isfile(target_real):
        raise FileNotFoundError(f"File not found inside workspace: '{target_real}'")

    return target_real


def sanitize_output_base(output_base: str) -> str:
    """Restrict output_base to a safe filename stem inside the workspace."""
    stem = os.path.basename((output_base or "bioacoustics_v2").strip())
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem).lstrip(".")
    if not stem:
        stem = "bioacoustics_v2"
    return stem


def load_xml_config(config_path: str, fs: float, workspace_dir: str) -> dict:
    safe_cfg_path = sanitize_workspace_path(config_path, workspace_dir, must_exist=True)
    if os.path.getsize(safe_cfg_path) > MAX_XML_BYTES:
        raise ValueError(f"Config file exceeds {MAX_XML_BYTES} bytes limit.")

    tree = ET.parse(safe_cfg_path)
    root = tree.getroot()
    nyquist = fs / 2.0

    input_wav = (root.findtext("io/input_wav") or "AfricanForestElephants.wav").strip()
    output_base = sanitize_output_base(root.findtext("io/output_base") or "bioacoustics_v2")

    wl_size = max(64, int(root.findtext("fft/window_length") or 512))
    window_type = (root.findtext("fft/window_type") or "blackman").strip().lower()
    overlap = float(np.clip(float(root.findtext("fft/overlap") or 0.875), 0.0, 0.95))

    lpf_cutoff = float(root.findtext("low_pass_filter/frequency_hz") or 330.0)
    lpf_order = max(2, min(12, int(root.findtext("low_pass_filter/order") or 8)))

    def parse_stages(xpath: str, attr: str):
        pairs = []
        for stage in root.findall(xpath):
            f_val = (stage.get("frequency") or "0").strip()
            freq = nyquist if f_val.lower() == "nyquist" else float(np.clip(float(f_val), 0.0, nyquist))
            pairs.append((freq, float(stage.get(attr) or 0.0)))
        pairs.sort(key=lambda p: p[0])
        if not pairs:
            pairs = [(0.0, 0.0), (nyquist, 0.0)]
        if pairs[0][0] > 0.0:
            pairs.insert(0, (0.0, pairs[0][1]))
        if pairs[-1][0] < nyquist:
            pairs.append((nyquist, pairs[-1][1]))
        return np.array([p[0] for p in pairs], dtype=np.float64), np.array([p[1] for p in pairs], dtype=np.float64)

    eq_freqs, eq_gains = parse_stages("infrasonic_eq/stage", "gain")

    n_mfcc = max(4, min(20, int(root.findtext("spectral_clustering/n_mfcc") or 12)))
    n_mels = max(n_mfcc + 4, int(root.findtext("spectral_clustering/n_mels") or 24))
    max_freq_hz = min(nyquist, float(root.findtext("spectral_clustering/max_freq_hz") or 500.0))
    n_clusters = max(2, min(8, int(root.findtext("spectral_clustering/n_clusters") or 3)))
    f0_min_hz = max(1.0, float(root.findtext("spectral_clustering/f0_min_hz") or 5.0))
    f0_max_hz = min(nyquist, float(root.findtext("spectral_clustering/f0_max_hz") or 120.0))

    return {
        "input_wav": input_wav,
        "output_base": output_base,
        "wl_size": wl_size,
        "window_type": window_type,
        "overlap": overlap,
        "lpf_cutoff": lpf_cutoff,
        "lpf_order": lpf_order,
        "eq_freqs": eq_freqs,
        "eq_gains": eq_gains,
        "n_mfcc": n_mfcc,
        "n_mels": n_mels,
        "max_freq_hz": max_freq_hz,
        "n_clusters": n_clusters,
        "f0_min_hz": f0_min_hz,
        "f0_max_hz": f0_max_hz,
    }


def sos_lowpass_filter(data: np.ndarray, fs: float, cutoff: float, order: int = 8) -> np.ndarray:
    """Memory-safe O(N) zero-phase Butterworth SOS IIR LPF (avoids full-signal FFT OOM)."""
    nyquist = fs / 2.0
    if cutoff >= nyquist * 0.99:
        return data.astype(np.float32, copy=True)
    sos = signal.butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
    filtered = signal.sosfiltfilt(sos, data)
    return np.ascontiguousarray(filtered, dtype=np.float32)


def fir_overlap_add(data: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Memory-bounded overlap-add FIR convolution returning float32."""
    out = signal.oaconvolve(data, taps.astype(np.float32), mode="same")
    return np.ascontiguousarray(out, dtype=np.float32)


def build_mel_filterbank(n_fft: int, fs: float, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Triangular Mel filterbank tailored for low-frequency / infrasonic bioacoustics."""
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    fb = np.zeros((n_mels, len(fft_freqs)), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (fft_freqs - f_left) / max(1e-9, f_center - f_left)
        down = (f_right - fft_freqs) / max(1e-9, f_right - f_center)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
        area = fb[m].sum()
        if area > 0:
            fb[m] /= area
    return fb


def estimate_f0_autocorr(seg: np.ndarray, fs: float, f_min: float, f_max: float) -> float:
    """Normalized autocorrelation fundamental frequency (F0) estimator."""
    x = seg - np.mean(seg)
    energy = float(np.dot(x, x))
    if energy < 1e-10:
        return 0.0
    n = len(x)
    min_lag = max(1, int(fs / f_max))
    max_lag = min(n - 1, int(fs / f_min))
    if max_lag <= min_lag:
        return 0.0
    # Compute autocorrelation via padded FFT of the 1-second segment
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
    acf_slice = acf[min_lag : max_lag + 1]
    best_idx = int(np.argmax(acf_slice))
    if acf_slice[best_idx] / energy < 0.15:
        return 0.0
    best_lag = min_lag + best_idx
    return float(fs / best_lag)


def extract_spectral_shape_features(
    track3: np.ndarray, fs: float, cfg: dict
) -> pd.DataFrame:
    """
    Amplitude-invariant spectral shape extraction per 1-second window:
    - MFCCs 1..N (C0 energy excluded, spectrum L2-normalized so 70 dB and 90 dB calls cluster identically)
    - Spectral Centroid (Hz), Spectral Bandwidth (Hz), Spectral Roll-off (85%, Hz)
    - F0 Pitch Contour (Hz) via normalized autocorrelation
    """
    duration_seconds = int(len(track3) // fs)
    if duration_seconds == 0:
        return pd.DataFrame()

    n_seg = int(fs)
    n_fft = 1 << (n_seg - 1).bit_length()
    win = signal.get_window(cfg["window_type"], n_seg, fftbins=True).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mel_fb = build_mel_filterbank(n_fft, fs, cfg["n_mels"], 0.0, cfg["max_freq_hz"])
    band_mask = freqs <= cfg["max_freq_hz"]

    rows = []
    for t in range(duration_seconds):
        start = int(t * fs)
        seg = track3[start : start + n_seg]
        if len(seg) < n_seg:
            break

        # Peak/L2 normalize frame before spectral projection for strict amplitude invariance
        rms = float(np.sqrt(np.mean(seg * seg)))
        seg_norm = (seg / rms) if rms > 1e-8 else seg
        spec = np.abs(np.fft.rfft(seg_norm * win, n=n_fft)) ** 2
        spec_sum = float(np.sum(spec[band_mask])) + 1e-12

        # Spectral shape moments
        p_norm = spec[band_mask] / spec_sum
        f_sub = freqs[band_mask]
        centroid = float(np.sum(f_sub * p_norm))
        bandwidth = float(np.sqrt(np.sum(((f_sub - centroid) ** 2) * p_norm)))
        cumsum = np.cumsum(p_norm)
        rolloff_idx = int(np.searchsorted(cumsum, 0.85))
        rolloff_hz = float(f_sub[min(rolloff_idx, len(f_sub) - 1)])

        # Log-Mel energies -> DCT-II -> drop C0 (loudness) -> keep MFCC 1..n_mfcc
        mel_energies = np.maximum(1e-10, mel_fb @ spec.astype(np.float32))
        log_mel = np.log(mel_energies)
        ceps = dct(log_mel, type=2, norm="ortho")
        mfccs = ceps[1 : 1 + cfg["n_mfcc"]]

        f0_hz = estimate_f0_autocorr(seg, fs, cfg["f0_min_hz"], cfg["f0_max_hz"])

        row = {
            "timestamp_seconds": t,
            "sampling_rate_fs": fs,
            "f0_pitch_hz": f0_hz,
            "spectral_centroid_hz": centroid,
            "spectral_bandwidth_hz": bandwidth,
            "spectral_rolloff85_hz": rolloff_hz,
        }
        for k, val in enumerate(mfccs, 1):
            row[f"mfcc_{k}"] = float(val)
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    args = parse_arguments()
    workspace_dir = os.path.realpath(os.path.abspath(args.workspace))

    # ==========================================================================
    # PHASE 1: HARDENED ENVIRONMENT & INGESTION (float32 + defusedxml + sandbox)
    # ==========================================================================
    print("[-] Phase 1: Validating Config & Ingesting Audio (float32)...")
    try:
        safe_cfg = sanitize_workspace_path(args.config, workspace_dir, must_exist=True)
        # Pre-read input path from XML if CLI override is absent
        prelim_tree = ET.parse(safe_cfg)
        xml_input = (prelim_tree.getroot().findtext("io/input_wav") or "AfricanForestElephants.wav").strip()
        raw_input_path = args.input if args.input else xml_input
        safe_input_path = sanitize_workspace_path(raw_input_path, workspace_dir, must_exist=True)

        ext = os.path.splitext(safe_input_path)[1].lower()
        if ext not in ALLOWED_AUDIO_EXTS:
            raise ValueError(f"Unsupported audio extension '{ext}'. Allowed: {sorted(ALLOWED_AUDIO_EXTS)}")

        with sf.SoundFile(safe_input_path) as f:
            fs = float(f.samplerate)

        cfg = load_xml_config(safe_cfg, fs, workspace_dir)
        output_base = sanitize_output_base(args.output if args.output else cfg["output_base"])
        output_prefix = os.path.join(workspace_dir, output_base)

        track1_raw, fs_read = sf.read(safe_input_path, dtype="float32")
        fs = float(fs_read)
        if track1_raw.ndim > 1:
            track1_raw = np.ascontiguousarray(track1_raw[:, 0], dtype=np.float32)
    except Exception as exc:
        print(f"[!] Ingestion / Security Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # ==========================================================================
    # PHASE 2: MEMORY-SAFE DIGITAL SIGNAL CHAINS (SOS IIR + Overlap-Add FIR)
    # ==========================================================================
    print("[-] Phase 2: Processing float32 Digital Signal Chains...")
    track2_lpf = sos_lowpass_filter(track1_raw, fs, cfg["lpf_cutoff"], order=cfg["lpf_order"])

    eq_linear = 10.0 ** (cfg["eq_gains"] / 20.0)
    fir_taps = cfg["wl_size"] | 1  # Odd Type-I FIR: avoids SciPy Nyquist ValueError & gives exact integer group delay
    b_track3 = signal.firwin2(fir_taps, cfg["eq_freqs"], eq_linear, fs=fs, window=cfg["window_type"])
    track3_boost = fir_overlap_add(track1_raw, b_track3)

    comp_file = f"{output_prefix}_comparative_validation.png"
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    time_axis = np.arange(len(track1_raw), dtype=np.float32) / fs
    for ax, sig, title, col in [
        (axes[0], track1_raw, "Track 1: Empirical Baseline (Raw float32)", "black"),
        (axes[1], track2_lpf, f"Track 2: Zero-Phase SOS Butterworth LPF ({cfg['lpf_cutoff']:.0f} Hz)", "darkblue"),
        (axes[2], track3_boost, "Track 3: Biological Perception Model (Boosted EQ)", "darkred"),
    ]:
        ax.plot(time_axis, sig, color=col, linewidth=0.5)
        ax.set_title(title)
        ax.set_ylabel("Amplitude")
    axes[-1].set_xlabel("Time (Seconds)")
    plt.tight_layout()
    plt.savefig(comp_file, dpi=150)
    plt.close()
    print(f"[+] Comparative validation plot saved: '{comp_file}'")

    # ==========================================================================
    # PHASE 3: HIGH-RESOLUTION SPECTROGRAM IMAGING
    # ==========================================================================
    print("[-] Phase 3: Rendering High-Resolution Spectrograms...")
    spec_file = f"{output_prefix}_spectrograms.png"
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    nperseg = cfg["wl_size"]
    noverlap = int(nperseg * cfg["overlap"])

    for idx, (data, title) in enumerate([
        (track1_raw, "Track 1: Unfiltered Control"),
        (track2_lpf, f"Track 2: Zero-Phase SOS LPF ({cfg['lpf_cutoff']:.0f} Hz)"),
        (track3_boost, "Track 3: Low-End Accentuation EQ"),
    ]):
        f_bins, t_bins, Sxx = signal.spectrogram(
            data, fs=fs, window=cfg["window_type"], nperseg=nperseg, noverlap=noverlap
        )
        mask = f_bins <= cfg["max_freq_hz"]
        axes[idx].pcolormesh(
            t_bins, f_bins[mask], 10.0 * np.log10(Sxx[mask, :] + 1e-10),
            cmap="inferno", shading="gouraud",
        )
        axes[idx].set_title(title)
        axes[idx].set_ylabel("Frequency (Hz)")
    axes[-1].set_xlabel("Time (Seconds)")
    plt.tight_layout()
    plt.savefig(spec_file, dpi=150)
    plt.close()
    print(f"[+] Spectrogram matrix saved: '{spec_file}'")

    # ==========================================================================
    # PHASE 4 (v2): AMPLITUDE-INVARIANT SPECTRAL SHAPE CLUSTERING (MFCC + F0)
    # (Legacy Phase 4 raw-band linear energy averaging removed in v2.0)
    # ==========================================================================
    print("[-] Phase 4 (v2): Extracting Amplitude-Invariant MFCCs & Clustering...")
    df_shape = extract_spectral_shape_features(track3_boost, fs, cfg)
    mfcc_cols = [c for c in df_shape.columns if c.startswith("mfcc_")]

    if len(df_shape) >= cfg["n_clusters"] and len(mfcc_cols) >= 2:
        X = df_shape[mfcc_cols].to_numpy(dtype=np.float64)
        X_mean = X.mean(axis=0)
        X_std = X.std(axis=0, ddof=1)
        X_std[X_std == 0] = 1.0
        X_scaled = (X - X_mean) / X_std

        _, _, Vt = np.linalg.svd(X_scaled, full_matrices=False)
        PCs = X_scaled @ Vt.T
        df_shape["PC1"] = PCs[:, 0]
        df_shape["PC2"] = PCs[:, 1]

        Z = linkage(X_scaled, method="ward")
        df_shape["spectral_shape_cluster"] = fcluster(Z, cfg["n_clusters"], criterion="maxclust")

    if len(df_shape) >= 5:
        _, _, r_val, p_val, _ = linregress(df_shape["timestamp_seconds"], df_shape["spectral_centroid_hz"])
        df_shape["centroid_drift_r"] = r_val
        df_shape["centroid_drift_p_value"] = p_val

    csv_file = f"{output_prefix}_spectral_shape.csv"
    df_shape.to_csv(csv_file, index=False)
    print(f"[+] Spectral-shape feature matrix exported to '{csv_file}' ({len(df_shape)} windows)")


if __name__ == "__main__":
    main()
