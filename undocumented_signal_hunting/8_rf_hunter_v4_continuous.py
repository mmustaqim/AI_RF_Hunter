#!/usr/bin/env python3
"""
rf_hunter_v4_continuous.py

Continuous RF hunter (v4-continuous):
- Live spectrum + waterfall (interactive)
- Records live waterfall video (waterfall_live.mp4)
- Splits capture into segments (configurable duration)
- For each segment: detect events (spectrogram + DBSCAN)
- For each detected cluster: attempt demodulation (AM, FM, OOK, FSK) and save WAVs
- Runs continuously until interrupted (Ctrl+C)
- Outputs per-segment JSON and a master captures/hunt_log.json

Requirements:
- hackrf_transfer (in PATH)
- python packages: numpy, scipy, matplotlib, scikit-learn
- ffmpeg (for video via Matplotlib's FFMpegWriter)
"""

import argparse
import os
import time
import json
import warnings
from datetime import datetime
import subprocess

import numpy as np
from scipy import signal
from scipy.io import wavfile
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from sklearn.cluster import DBSCAN

# Suppress the spectrogram UserWarning about complex input
warnings.filterwarnings("ignore", category=UserWarning, module="scipy.signal")

# ---------------------------
# Utilities
# ---------------------------
def iq_from_bytes(raw):
    """Convert interleaved int8 bytes (I,Q,I,Q...) to complex64 normalized [-1,1]."""
    arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if arr.size % 2 != 0:
        arr = arr[:-1]
    I = arr[0::2]; Q = arr[1::2]
    return (I + 1j * Q) / 128.0

def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def run_hackrf_capture_chunk(freq, samp_rate, gain, duration_s, out_file):
    """
    Run hackrf_transfer -r - and collect raw bytes for duration_s seconds.
    Saves raw bytes to out_file and returns complex IQ array.
    """
    cmd = [
        "hackrf_transfer",
        "-r", "-",                # raw to stdout
        "-f", str(int(freq)),
        "-s", str(int(samp_rate)),
        "-x", str(int(gain)),
        "-a", "1"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    start = time.time()
    buf = bytearray()
    with open(out_file, "wb") as fw:
        try:
            while time.time() - start < duration_s:
                chunk = proc.stdout.read(8192)
                if not chunk:
                    break
                fw.write(chunk)
                buf += chunk
        finally:
            proc.terminate()
            proc.wait()
    if len(buf) == 0:
        return np.array([], dtype=np.complex64)
    return iq_from_bytes(bytes(buf))

# ---------------------------
# Spectrogram detection + clustering
# ---------------------------
def detect_clusters(iq, samp_rate, threshold_db=8.0, nperseg=2048, noverlap=None):
    """
    Compute spectrogram and detect clusters above median+threshold_db using DBSCAN on (freq_idx,time_idx).
    Returns clusters list and spectrogram arrays (f, t, power_db).
    """
    if iq.size == 0:
        return [], None, None, None
    if noverlap is None:
        noverlap = nperseg // 2
    # use complex mode to get two-sided spectrogram (we suppressed the warning)
    f, t, Sxx = signal.spectrogram(iq, fs=samp_rate, nperseg=nperseg, noverlap=noverlap, mode="complex", return_onesided=False)
    power_db = 10 * np.log10(np.abs(Sxx)**2 + 1e-12)
    median_floor = np.median(power_db)
    mask = power_db > (median_floor + threshold_db)
    coords = np.column_stack(np.nonzero(mask))  # (freq_idx, time_idx)
    if coords.size == 0:
        return [], f, t, power_db

    # DBSCAN clustering in spectrogram index space
    clustering = DBSCAN(eps=3, min_samples=6).fit(coords)
    labels = clustering.labels_
    clusters = []
    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        idxs = coords[labels == lab]
        f_idxs = idxs[:, 0]; t_idxs = idxs[:, 1]
        f_min = float(f[f_idxs].min()); f_max = float(f[f_idxs].max())
        t_min = float(t[t_idxs].min()); t_max = float(t[t_idxs].max())
        clusters.append({
            "cluster": int(lab),
            "freq_min": f_min,
            "freq_max": f_max,
            "time_min": t_min,
            "time_max": t_max
        })
    return clusters, f, t, power_db

# ---------------------------
# Band extraction and demodulators (heuristic)
# ---------------------------
def extract_band(iq, samp_rate, center_offset_hz, bandwidth_hz):
    """Shift IQ by center_offset_hz and lowpass filter to bandwidth_hz (simple FIR)."""
    if iq.size == 0:
        return iq
    N = len(iq)
    t = np.arange(N) / float(samp_rate)
    lo = np.exp(-2j * np.pi * center_offset_hz * t)
    shifted = iq * lo
    # simple lowpass FIR
    nyq = samp_rate / 2.0
    cutoff = min(bandwidth_hz/2.0, nyq * 0.99)
    if cutoff <= 0:
        return shifted
    norm_cutoff = cutoff / nyq
    taps = signal.firwin(129, norm_cutoff)
    filtered = signal.lfilter(taps, [1.0], shifted)
    return filtered

def resample_audio(x, src_rate, dst_rate):
    if x.size == 0:
        return np.array([], dtype=np.float32)
    num = int(round(len(x) * float(dst_rate) / src_rate))
    if num < 1:
        return np.array([], dtype=np.float32)
    return signal.resample(x, num)

def demod_am(iq_bb, samp_rate, audio_rate=48000):
    env = np.abs(iq_bb)
    # DC removal
    env = env - np.mean(env)
    # lowpass to audio band
    try:
        b, a = signal.butter(4, 8000.0/(0.5*samp_rate))
        audio = signal.filtfilt(b, a, env)
    except Exception:
        audio = env
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return resample_audio(audio, samp_rate, audio_rate)

def demod_fm(iq_bb, samp_rate, audio_rate=48000):
    ph = np.angle(iq_bb)
    unp = np.unwrap(ph)
    inst_freq = np.diff(unp) / (2.0*np.pi) * samp_rate
    inst_freq = np.concatenate(([inst_freq[0]], inst_freq))
    inst_freq = inst_freq - np.mean(inst_freq)
    try:
        b, a = signal.butter(4, 8000.0/(0.5*samp_rate))
        audio = signal.filtfilt(b, a, inst_freq)
    except Exception:
        audio = inst_freq
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return resample_audio(audio, samp_rate, audio_rate)

def demod_ook(iq_bb, samp_rate, audio_rate=48000):
    env = np.abs(iq_bb)
    win = int(max(1, samp_rate//2000))
    if win > 1:
        env = np.convolve(env, np.ones(win)/win, mode='same')
    audio = env - np.mean(env)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return resample_audio(audio, samp_rate, audio_rate)

def demod_fsk(iq_bb, samp_rate, audio_rate=48000):
    ph = np.angle(iq_bb)
    unp = np.unwrap(ph)
    inst_freq = np.diff(unp) / (2.0*np.pi) * samp_rate
    inst_freq = np.concatenate(([inst_freq[0]], inst_freq))
    inst_freq = inst_freq - np.mean(inst_freq)
    try:
        audio = signal.medfilt(inst_freq, kernel_size=5)
    except Exception:
        audio = inst_freq
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return resample_audio(audio, samp_rate, audio_rate)

def save_wav_float(path, audio, fs):
    if audio.size == 0:
        return
    scaled = np.int16(np.clip(audio, -1.0, 1.0) * 32767)
    wavfile.write(path, int(fs), scaled)

# ---------------------------
# Continuous capture + live UI + demod loop
# ---------------------------
def continuous_run(args):
    os.makedirs("captures", exist_ok=True)
    master_log_path = os.path.join("captures", "hunt_log.json")
    master_log = []

    # Setup matplotlib live figure & waterfall/video writer
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(2,1, figsize=(11,7))
    plt.subplots_adjust(hspace=0.35)
    nfft = 2048
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0/args.rate))
    spectrum_line, = ax1.plot(freqs/1e6, np.zeros(nfft), lw=1)
    ax1.set_xlim(freqs[0]/1e6, freqs[-1]/1e6)
    ax1.set_ylim(-120, 0)
    ax1.set_xlabel("Frequency (MHz relative)")
    ax1.set_ylabel("Power (dB)")
    ax1.set_title("Live Spectrum")

    n_water = 400
    waterfall = np.full((n_water, nfft), -120.0)
    img = ax2.imshow(waterfall, extent=[freqs[0]/1e6, freqs[-1]/1e6, 0, n_water],
                     aspect='auto', origin='lower', cmap='viridis', vmin=-120, vmax=0)
    ax2.set_title("Waterfall (scrolling)")
    ax2.set_xlabel("Frequency (MHz relative)")
    ax2.set_ylabel("Time (frames)")

    # Video writer (continuous)
    video_file = "waterfall_live.mp4"
    writer = FFMpegWriter(fps=20, codec="libx264", bitrate=2500)
    writer.setup(fig, video_file, dpi=150)
    print(f"[INFO] Recording live waterfall to {video_file} (press Ctrl+C to stop).")

    seg_count = 0
    try:
        while True:
            seg_count += 1
            seg_ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            seg_prefix = f"captures/seg{seg_count:04d}_{seg_ts}"
            out_iq = seg_prefix + "_iq.raw"
            print(f"\n[INFO] Starting segment {seg_count} -> {out_iq}")
            # capture one segment chunk and also update live UI frame-by-frame inside that segment
            # We'll capture in smaller internal sub-frames to keep UI responsive (e.g., 0.5s reads)
            seg_duration = args.segment_duration
            subframe_dur = args.subframe_duration
            num_subframes = max(1, int(np.ceil(seg_duration / subframe_dur)))
            seg_iq_chunks = []

            # start capture process streaming to stdout so we can update UI during capture
            cmd = [
                "hackrf_transfer", "-r", "-", "-f", str(int(args.freq)),
                "-s", str(int(args.rate)), "-x", str(int(args.gain)), "-a", "1"
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            start_seg = time.time()
            with open(out_iq, "wb") as fw:
                while time.time() - start_seg < seg_duration:
                    # read small chunk
                    want = int(args.rate * subframe_dur) * 2  # bytes (I+Q int8)
                    raw = proc.stdout.read(want)
                    if not raw or len(raw) < 2:
                        break
                    fw.write(raw)
                    iq = iq_from_bytes(raw)
                    seg_iq_chunks.append(iq)

                    # update spectrum & waterfall using this subframe
                    if len(iq) >= nfft:
                        spec = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(iq[:nfft], nfft))) + 1e-12)
                    else:
                        padded = np.zeros(nfft, dtype=complex)
                        padded[:len(iq)] = iq
                        spec = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(padded, nfft))) + 1e-12)
                    waterfall[:-1] = waterfall[1:]
                    waterfall[-1, :] = spec
                    spectrum_line.set_ydata(spec)
                    img.set_data(waterfall)
                    fig.canvas.draw()
                    fig.canvas.flush_events()
                    writer.grab_frame()
                    # small pause to allow GUI events
                    plt.pause(0.01)

                # finish segment capture
                proc.terminate()
                proc.wait()

            # concatenate segment IQ
            if len(seg_iq_chunks) == 0:
                seg_iq = np.array([], dtype=np.complex64)
            else:
                seg_iq = np.concatenate(seg_iq_chunks)

            # run detection on this segment
            clusters, f_spec, t_spec, P = detect_clusters(seg_iq, args.rate, threshold_db=args.threshold_db)
            seg_summary = {
                "segment": seg_count,
                "timestamp": seg_ts,
                "iq_file": out_iq,
                "events_detected": len(clusters),
                "clusters": clusters
            }
            seg_json = seg_prefix + "_summary.json"
            save_json(seg_json, seg_summary)
            master_log.append(seg_summary)
            save_json(master_log_path, master_log)
            print(f"[INFO] Segment {seg_count} done: {len(clusters)} clusters detected. Summary -> {seg_json}")

            # demodulate each cluster (best-effort) and save WAVs
            if len(clusters) > 0:
                for c in clusters:
                    # determine center offset in Hz (f_spec contains freq bins in Hz relative to tuned center)
                    # map freq_min/freq_max (already in Hz) -> center
                    center_hz = 0.5*(c["freq_min"] + c["freq_max"])
                    bw = max(200.0, (c["freq_max"] - c["freq_min"]))
                    # map time bounds in seconds relative to segment
                    t0 = c["time_min"]; t1 = c["time_max"]
                    s_idx = int(max(0, t0 * args.rate))
                    e_idx = int(min(len(seg_iq), t1 * args.rate))
                    if e_idx <= s_idx:
                        # fallback window around center
                        center_sample = int(((t0+t1)/2.0) * args.rate)
                        s_idx = max(0, center_sample - int(0.05*args.rate))
                        e_idx = min(len(seg_iq), center_sample + int(0.05*args.rate))
                    snippet = seg_iq[s_idx:e_idx]
                    if snippet.size == 0:
                        continue
                    bb = extract_band(snippet, args.rate, center_offset_hz=center_hz, bandwidth_hz=bw*1.2)
                    cid = c.get("cluster", int(time.time()*1000)%100000)
                    prefix = f"{seg_prefix}_cl{cid}"
                    # AM
                    am_audio = demod_am(bb, args.rate, audio_rate=args.audio_rate)
                    am_path = prefix + "_am.wav"
                    save_wav_float(am_path, am_audio, args.audio_rate)
                    # FM
                    fm_audio = demod_fm(bb, args.rate, audio_rate=args.audio_rate)
                    fm_path = prefix + "_fm.wav"
                    save_wav_float(fm_path, fm_audio, args.audio_rate)
                    # OOK
                    ook_audio = demod_ook(bb, args.rate, audio_rate=args.audio_rate)
                    ook_path = prefix + "_ook.wav"
                    save_wav_float(ook_path, ook_audio, args.audio_rate)
                    # FSK
                    fsk_audio = demod_fsk(bb, args.rate, audio_rate=args.audio_rate)
                    fsk_path = prefix + "_fsk.wav"
                    save_wav_float(fsk_path, fsk_audio, args.audio_rate)

                    print(f"[INFO] Demod saved for cluster {cid}: {am_path}, {fm_path}, {ook_path}, {fsk_path}")

            # short pause between segments
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[INFO] User requested stop. Finalizing...")
    finally:
        try:
            writer.finish()
        except Exception:
            pass
        try:
            plt.close(fig)
        except Exception:
            pass
        save_json(master_log_path, master_log)
        print(f"[INFO] Master log saved to {master_log_path}")
        print("[INFO] Exiting.")

# ---------------------------
# CLI
# ---------------------------
def build_parser():
    p = argparse.ArgumentParser(description="rf_hunter_v4_continuous.py - continuous live + demod")
    p.add_argument("--freq", required=True, type=float, help="Center frequency (Hz)")
    p.add_argument("--rate", default=2e6, type=float, help="Sample rate (S/s)")
    p.add_argument("--gain", default=20, type=int, help="RX gain (dB)")
    p.add_argument("--segment-duration", dest="segment_duration", default=5.0, type=float,
                   help="Per-segment capture duration in seconds (each segment is analyzed/demodulated)")
    p.add_argument("--subframe-duration", dest="subframe_duration", default=0.25, type=float,
                   help="Subframe read duration (s) for updating live display within a segment")
    p.add_argument("--threshold-db", dest="threshold_db", default=8.0, type=float,
                   help="Detection threshold dB above median")
    p.add_argument("--audio-rate", dest="audio_rate", default=48000, type=int, help="WAV sample rate")
    return p

# ---------------------------
# Entry
# ---------------------------
if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    # convenience: create master captures dir
    os.makedirs("captures", exist_ok=True)
    # keep master_log in-memory
    master_log = []
    # attach to args for demod functions
    args.audio_rate = args.audio_rate
    continuous_run(args)
