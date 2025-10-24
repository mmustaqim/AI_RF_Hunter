#!/usr/bin/env python3
# hunt_undocumented_rf_ai_v4.py
# Live HackRF capture + real-time spectrum/waterfall + event detection + automatic demodulation -> WAVs
#
# Usage:
#  python hunt_undocumented_rf_ai_v4.py --freq 433920000 --rate 2000000 --dur 15 --gain 25
#
# Outputs:
#  - capture.iq                raw IQ file
#  - waterfall_live.mp4        recorded waterfall video
#  - spectrum_events.png       annotated spectrogram showing detections
#  - hunt_summary.json         detection metadata
#  - demod_cluster_{id}_{mode}.wav  demodulated audio per cluster and mode (am, fm, ook, fsk)
#
# Limitations: heuristic demodulators are best-effort only.

import argparse
import subprocess
import numpy as np
import matplotlib.pyplot as plt
import time
import json
import os
from scipy import signal
from scipy.io import wavfile
from sklearn.cluster import DBSCAN
from matplotlib.animation import FFMpegWriter

# -----------------------------
# Utility: read/write IQ helpers
# -----------------------------
def iq_from_bytes(raw):
    """Convert raw interleaved int8 bytes (I,Q,I,Q,...) to complex float numpy array in [-1,1]."""
    arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if arr.size % 2 != 0:
        arr = arr[:-1]
    I = arr[0::2]
    Q = arr[1::2]
    iq = (I + 1j * Q) / 128.0
    return iq

# -----------------------------
# Capture generator
# -----------------------------
def run_live_capture(freq, samp_rate, duration, gain, outfile):
    """Capture IQ from HackRF to stdout and yield small iq chunks; also save raw file."""
    cmd = [
        "hackrf_transfer",
        "-r", "-",               # stream to stdout
        "-f", str(int(freq)),
        "-s", str(int(samp_rate)),
        "-x", str(int(gain)),
        "-a", "1"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    chunk_size = 4096 * 2  # bytes (I+Q)
    start = time.time()
    saved = open(outfile, "wb")
    try:
        while time.time() - start < duration:
            raw = proc.stdout.read(chunk_size)
            if not raw or len(raw) < 2:
                break
            saved.write(raw)
            iq = iq_from_bytes(raw)
            yield iq
    finally:
        saved.close()
        proc.terminate()
        proc.wait()

# -----------------------------
# Live display + video saving
# -----------------------------
def live_plot_and_capture(freq, samp_rate, duration, gain, outfile):
    """Real-time spectrum and waterfall while saving video; returns concatenated IQ."""
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7))
    plt.subplots_adjust(hspace=0.35)

    nfft = 2048
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / samp_rate))
    spectrum_line, = ax1.plot(freqs / 1e6, np.zeros(nfft), lw=1)
    ax1.set_xlim(freqs[0] / 1e6, freqs[-1] / 1e6)
    ax1.set_ylim(-120, 0)
    ax1.set_xlabel("Frequency (MHz, relative)")
    ax1.set_ylabel("Power (dB)")
    ax1.set_title("Live Spectrum")

    n_water = 300
    waterfall = np.full((n_water, nfft), -120.0)
    img = ax2.imshow(waterfall, extent=[freqs[0]/1e6, freqs[-1]/1e6, 0, n_water],
                     aspect='auto', origin='lower', cmap='viridis', vmin=-120, vmax=0)
    ax2.set_title("Waterfall (scrolling spectrogram)")
    ax2.set_xlabel("Frequency (MHz, relative)")
    ax2.set_ylabel("Time (frames)")

    stream = run_live_capture(freq, samp_rate, duration, gain, outfile)
    iq_chunks = []

    # Setup video writer
    video_file = "waterfall_live.mp4"
    writer = FFMpegWriter(fps=20, codec="libx264", bitrate=2500)
    print(f"[INFO] Recording live waterfall to {video_file} ...")
    writer.setup(fig, video_file, dpi=150)

    start_time = time.time()
    try:
        while time.time() - start_time < duration:
            try:
                iq = next(stream)
            except StopIteration:
                break
            spec = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(iq, nfft))) + 1e-12)
            waterfall[:-1] = waterfall[1:]
            waterfall[-1, :] = spec
            spectrum_line.set_ydata(spec)
            img.set_data(waterfall)
            fig.canvas.draw()
            fig.canvas.flush_events()
            iq_chunks.append(iq)
            writer.grab_frame()
            plt.pause(0.05)
    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")
    finally:
        writer.finish()
        plt.close(fig)
        print("[INFO] Capture complete, video saved.")
    if len(iq_chunks) == 0:
        return np.array([], dtype=np.complex64)
    return np.concatenate(iq_chunks)

# -----------------------------
# Detection (spectrogram threshold + DBSCAN)
# -----------------------------
def detect_events(iq, samp_rate, threshold_db=8.0, save_json="hunt_summary.json"):
    """Detect spectral events and cluster them; returns events list and spectrogram arrays."""
    print("[INFO] Running event detection...")
    if iq.size == 0:
        print("[WARN] Empty IQ input to detect_events.")
        return [], None, None, None

    nperseg = 2048
    noverlap = nperseg // 2
    f, t, Sxx = signal.spectrogram(iq, fs=samp_rate, nperseg=nperseg, noverlap=noverlap, mode='complex')
    P = 10 * np.log10(np.abs(Sxx) ** 2 + 1e-12)
    median_floor = np.median(P)
    mask = P > (median_floor + threshold_db)
    coords = np.column_stack(np.nonzero(mask))
    if coords.size == 0:
        print("[INFO] No significant events found.")
        return [], f, t, P

    # cluster coordinates (freq_idx, time_idx)
    clustering = DBSCAN(eps=3, min_samples=8).fit(coords)
    labels = clustering.labels_
    clusters = []
    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        idxs = coords[labels == lab]
        freq_idxs = idxs[:, 0]
        time_idxs = idxs[:, 1]
        freq_min = f[freq_idxs].min()
        freq_max = f[freq_idxs].max()
        time_min = t[time_idxs].min()
        time_max = t[time_idxs].max()
        clusters.append({
            "cluster": int(lab),
            "freq_min": float(freq_min),
            "freq_max": float(freq_max),
            "time_min": float(time_min),
            "time_max": float(time_max)
        })

    with open(save_json, "w") as jf:
        json.dump(clusters, jf, indent=2)

    # Save annotated spectrogram
    plt.figure(figsize=(10, 6))
    plt.imshow(P, aspect='auto', origin='lower',
               extent=[t.min(), t.max(), f.min()/1e6, f.max()/1e6], cmap='viridis')
    plt.colorbar(label='Power (dB)')
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (MHz)")
    plt.title("Detected events")
    for c in clusters:
        plt.hlines(np.mean([c["freq_min"], c["freq_max"]])/1e6, c["time_min"], c["time_max"], colors='red', linewidth=2)
    plt.savefig("spectrum_events.png", dpi=150)
    plt.close()
    print(f"[INFO] Detection saved to {save_json} and spectrum_events.png")
    return clusters, f, t, P

# -----------------------------
# Demodulation helpers
# -----------------------------
def extract_band_segment(iq, samp_rate, center_offset_hz, bandwidth_hz):
    """Shift IQ by center_offset_hz and lowpass to bandwidth_hz. Returns complex baseband segment."""
    N = len(iq)
    t = np.arange(N) / samp_rate
    lo = np.exp(-2j * np.pi * center_offset_hz * t)
    shifted = iq * lo
    # design FIR lowpass
    nyq = samp_rate / 2.0
    cutoff = bandwidth_hz / 2.0
    if cutoff <= 0:
        return shifted
    norm_cutoff = min(cutoff / nyq, 0.99)
    taps = signal.firwin(129, norm_cutoff)
    filtered = signal.lfilter(taps, [1.0], shifted)
    return filtered

def resample_audio(x, src_rate, dst_rate):
    """Resample real-valued signal x from src_rate to dst_rate using scipy.signal.resample."""
    if x.size == 0:
        return np.array([], dtype=np.float32)
    num = int(np.round(len(x) * float(dst_rate) / src_rate))
    if num < 1:
        return np.array([], dtype=np.float32)
    y = signal.resample(x, num)
    # normalize to int16 range later
    return y

def demod_am(iq_bb, samp_rate, audio_rate=48000):
    """AM demodulation via envelope (rectify + lowpass). Returns float32 audio."""
    env = np.abs(iq_bb)
    # remove DC with highpass
    b, a = signal.butter(3, 300.0 / (0.5 * samp_rate), btype='highpass', analog=False)
    try:
        env_hp = signal.filtfilt(b, a, env)
    except Exception:
        env_hp = env - np.mean(env)
    # lowpass audio to 8k-16k
    b2, a2 = signal.butter(4, 8000.0 / (0.5 * samp_rate))
    audio = signal.filtfilt(b2, a2, env_hp)
    # normalize
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return resample_audio(audio, samp_rate, audio_rate)

def demod_fm(iq_bb, samp_rate, audio_rate=48000):
    """FM demodulation using phase derivative (discriminator)."""
    # complex demod: d/dt angle
    phase = np.angle(iq_bb)
    unp = np.unwrap(phase)
    inst_freq = np.diff(unp) / (2.0 * np.pi) * samp_rate
    # pad to same length
    inst_freq = np.concatenate(([inst_freq[0]], inst_freq))
    # highpass remove DC
    inst_freq = inst_freq - np.mean(inst_freq)
    # lowpass audio
    b, a = signal.butter(4, 8000.0 / (0.5 * samp_rate))
    try:
        audio = signal.filtfilt(b, a, inst_freq)
    except Exception:
        audio = inst_freq
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return resample_audio(audio, samp_rate, audio_rate)

def demod_ook(iq_bb, samp_rate, audio_rate=48000):
    """OOK demod: envelope + coarse binary -> produce audio representation of envelope."""
    env = np.abs(iq_bb)
    # smooth envelope
    win = int(max(1, samp_rate // 2000))  # smoothing window ~0.5ms-1ms
    env_smooth = np.convolve(env, np.ones(win)/win, mode='same')
    audio = env_smooth - np.mean(env_smooth)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return resample_audio(audio, samp_rate, audio_rate)

def demod_fsk(iq_bb, samp_rate, audio_rate=48000):
    """FSK demod: frequency discriminator -> produce audio representation of instantaneous freq."""
    phase = np.angle(iq_bb)
    unp = np.unwrap(phase)
    inst_freq = np.diff(unp) / (2.0 * np.pi) * samp_rate
    inst_freq = np.concatenate(([inst_freq[0]], inst_freq))
    inst_freq = inst_freq - np.mean(inst_freq)
    audio = signal.medfilt(inst_freq, kernel_size=5)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return resample_audio(audio, samp_rate, audio_rate)

# Save WAV utility
def save_wav_float(filepath, audio, fs):
    """Save float audio in [-1,1] to 16-bit WAV."""
    if audio.size == 0:
        print(f"[WARN] Empty audio for {filepath}, skipping.")
        return
    scaled = np.int16(np.clip(audio, -1.0, 1.0) * 32767)
    wavfile.write(filepath, int(fs), scaled)
    print(f"[INFO] Saved {filepath} (fs={int(fs)})")

# -----------------------------
# Master: demodulate clusters
# -----------------------------
def demodulate_clusters(clusters, iq_full, f_bins, t_bins, samp_rate, audio_rate=48000):
    """For each cluster: extract IQ snippet, run demods, save WAVs."""
    results = []
    if iq_full.size == 0:
        return results
    for c in clusters:
        # compute center frequency and time indices to sample indices
        freq_center = 0.5 * (c["freq_min"] + c["freq_max"])  # in Hz relative to tuned center
        time_center = 0.5 * (c["time_min"] + c["time_max"])  # seconds
        # estimate bandwidth and time span
        bw = max( (c["freq_max"] - c["freq_min"]), 100.0)
        dur = max( (c["time_max"] - c["time_min"]), 0.01)
        # map times to sample indices (iq_full assumed captured for duration starting at 0)
        start_idx = int(max(0, (c["time_min"]) * samp_rate))
        end_idx = int(min(len(iq_full), (c["time_max"]) * samp_rate))
        if end_idx <= start_idx:
            # fallback: take small centered snippet
            center_idx = int(time_center * samp_rate)
            half = int(0.05 * samp_rate)
            start_idx = max(0, center_idx - half)
            end_idx = min(len(iq_full), center_idx + half)
        snippet = iq_full[start_idx:end_idx]
        if snippet.size == 0:
            continue

        # shift to baseband using freq_center (f_bins are in Hz relative to center)
        # but our detect_events used f values in Hz; use freq_center directly as offset (Hz).
        bb = extract_band_segment(snippet, samp_rate, center_offset_hz=freq_center, bandwidth_hz=bw*1.5)

        cluster_id = c.get("cluster", int(time.time()*1000)%100000)
        out_prefix = f"demod_cluster_{cluster_id}"

        # AM
        am_audio = demod_am(bb, samp_rate, audio_rate)
        save_wav_float(f"{out_prefix}_am.wav", am_audio, audio_rate)

        # FM
        fm_audio = demod_fm(bb, samp_rate, audio_rate)
        save_wav_float(f"{out_prefix}_fm.wav", fm_audio, audio_rate)

        # OOK (envelope)
        ook_audio = demod_ook(bb, samp_rate, audio_rate)
        save_wav_float(f"{out_prefix}_ook.wav", ook_audio, audio_rate)

        # FSK (freq discriminator)
        fsk_audio = demod_fsk(bb, samp_rate, audio_rate)
        save_wav_float(f"{out_prefix}_fsk.wav", fsk_audio, audio_rate)

        results.append({
            "cluster": cluster_id,
            "start_idx": start_idx,
            "end_idx": end_idx,
            "freq_center_hz": freq_center,
            "bandwidth_hz": bw,
            "saved": {
                "am": f"{out_prefix}_am.wav",
                "fm": f"{out_prefix}_fm.wav",
                "ook": f"{out_prefix}_ook.wav",
                "fsk": f"{out_prefix}_fsk.wav"
            }
        })
    return results

# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Hunt undocumented RF protocols (v4): live + demod to WAV")
    parser.add_argument("--freq", required=True, type=float, help="Center freq (Hz)")
    parser.add_argument("--rate", type=float, default=2e6, help="Sample rate (S/s)")
    parser.add_argument("--dur", type=float, default=10.0, help="Capture duration (s)")
    parser.add_argument("--gain", type=int, default=20, help="RX gain")
    parser.add_argument("--threshold_db", type=float, default=8.0, help="Detection threshold above median (dB)")
    parser.add_argument("--out", type=str, default="capture.iq", help="Output IQ filename")
    parser.add_argument("--audio_rate", type=int, default=48000, help="Audio WAV sample rate")
    args = parser.parse_args()

    # Capture & display
    iq = live_plot_and_capture(args.freq, args.rate, args.dur, args.gain, args.out)

    # Detection
    clusters, f, t, P = detect_events(iq, args.rate, threshold_db=args.threshold_db, save_json="hunt_summary.json")
    if len(clusters) == 0:
        print("[INFO] No clusters to demodulate.")
        return

    # Demodulate clusters and save WAVs
    demod_results = demodulate_clusters(clusters, iq, f, t, args.rate, audio_rate=args.audio_rate)

    # Save demod summary
    with open("demod_summary.json", "w") as dj:
        json.dump(demod_results, dj, indent=2)
    print("[INFO] Demodulation complete. See demod_summary.json for saved files.")

if __name__ == "__main__":
    main()
