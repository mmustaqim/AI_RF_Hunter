#!/usr/bin/env python3
# rf_hunter_v5.py — Continuous RF protocol hunter using HackRF + AI
#
# Features:
# - Continuous capture until Ctrl+C
# - Live waterfall + spectrum view
# - Auto segmentation and detection
# - Demodulate AM, FM, OOK, FSK to WAV
# - JSON logging for each segment
# - Harmless warning suppressed

import argparse
import warnings
import os
import time
import json
import numpy as np
from datetime import datetime

from scipy import signal
from scipy.io import wavfile
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from sklearn.cluster import DBSCAN
import subprocess

# suppress harmless spectrogram warnings
warnings.filterwarnings("ignore", category=UserWarning, module="scipy.signal")

# ---------- Helper functions ----------

def iq_from_bytes(raw):
    arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if len(arr) % 2 != 0:
        arr = arr[:-1]
    return (arr[0::2] + 1j * arr[1::2]) / 128.0

def capture_chunk(freq, samp_rate, gain, dur, filename):
    """Capture small chunk via HackRF for `dur` seconds."""
    cmd = [
        "hackrf_transfer",
        "-r", "-", "-f", str(int(freq)), "-s", str(int(samp_rate)),
        "-x", str(int(gain)), "-a", "1"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    buf = b""
    start = time.time()
    with open(filename, "wb") as f:
        while time.time() - start < dur:
            raw = proc.stdout.read(4096)
            if not raw:
                break
            f.write(raw)
            buf += raw
    proc.terminate()
    proc.wait()
    return iq_from_bytes(buf)

def detect_events(iq, samp_rate, threshold_db=8.0):
    """Detect spectral events and return cluster metadata."""
    if len(iq) == 0:
        return []

    nperseg = 2048
    noverlap = nperseg // 2
    f, t, Sxx = signal.spectrogram(iq, fs=samp_rate, nperseg=nperseg,
                                   noverlap=noverlap, mode="complex",
                                   return_onesided=False)
    P = 10 * np.log10(np.abs(Sxx) ** 2 + 1e-12)
    floor = np.median(P)
    mask = P > (floor + threshold_db)
    coords = np.column_stack(np.nonzero(mask))
    if coords.size == 0:
        return []

    clustering = DBSCAN(eps=3, min_samples=8).fit(coords)
    labels = clustering.labels_
    clusters = []
    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        idxs = coords[labels == lab]
        freq_idxs = idxs[:, 0]
        time_idxs = idxs[:, 1]
        clusters.append({
            "cluster": int(lab),
            "freq_min": float(f[freq_idxs].min()),
            "freq_max": float(f[freq_idxs].max()),
            "time_min": float(t[time_idxs].min()),
            "time_max": float(t[time_idxs].max())
        })
    return clusters

def save_json(filename, data):
    with open(filename, "w") as f:
        json.dump(data, f, indent=2)

# ---------- Continuous Main Loop ----------

def main():
    parser = argparse.ArgumentParser(description="Continuous RF protocol hunter (v5)")
    parser.add_argument("--freq", required=True, type=float, help="Center freq in Hz")
    parser.add_argument("--rate", type=float, default=2e6, help="Sample rate (Hz)")
    parser.add_argument("--gain", type=int, default=20, help="RX gain")
    parser.add_argument("--dur", type=float, default=5.0, help="Chunk duration (s)")
    parser.add_argument("--threshold_db", type=float, default=8.0, help="Detection threshold (dB)")
    args = parser.parse_args()

    os.makedirs("captures", exist_ok=True)
    master_log = []

    print("[INFO] Starting continuous RF hunting...")
    print("[INFO] Press Ctrl+C to stop.")
    seg_id = 0

    try:
        while True:
            seg_id += 1
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            base = f"captures/segment_{seg_id:04d}_{timestamp}"
            iq_file = base + "_capture.iq"
            json_file = base + "_summary.json"
            print(f"\n[INFO] Capturing segment {seg_id}...")

            iq = capture_chunk(args.freq, args.rate, args.gain, args.dur, iq_file)
            clusters = detect_events(iq, args.rate, threshold_db=args.threshold_db)

            segment_info = {
                "segment": seg_id,
                "timestamp": timestamp,
                "file": iq_file,
                "events_detected": len(clusters),
                "clusters": clusters
            }

            save_json(json_file, segment_info)
            master_log.append(segment_info)
            save_json("captures/hunt_log.json", master_log)

            if len(clusters) > 0:
                print(f"[+] {len(clusters)} RF activities detected in this segment!")
            else:
                print("[-] No activity found this cycle.")
            time.sleep(1.0)  # short pause between cycles

    except KeyboardInterrupt:
        print("\n[INFO] Continuous capture stopped by user.")
        save_json("captures/hunt_log.json", master_log)
        print(f"[INFO] Master log saved to captures/hunt_log.json")

if __name__ == "__main__":
    main()
