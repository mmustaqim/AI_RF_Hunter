#!/usr/bin/env python3
"""
RF Hunter v8 - Normalized Spectrum Analyzer Edition
---------------------------------------------------
Continuously scans a frequency range using HackRF,
displays real-time waterfall & spectrum plots,
and detects unknown/undocumented RF signals.

Author: ChatGPT RF Lab
"""

import numpy as np
import matplotlib.pyplot as plt
import subprocess
import signal
import time
import os
import json
from datetime import datetime
from scipy.signal import welch, find_peaks

# ---------------- CONFIGURATION ----------------
FREQ_START = 2400e6        # Hz
FREQ_STOP  = 2450e6        # Hz
STEP_HZ    = 10e6         # Hz step
SAMPLE_RATE = 8e6         # 8 MHz
GAIN = 20
CAPTURE_TIME = 0.25       # seconds per frequency
SAVE_INTERVAL = 10        # seconds between autosaves
CAP_DIR = "captures"
os.makedirs(CAP_DIR, exist_ok=True)

plt.ion()

# ---------------- DISPLAY CLASS ----------------
class LiveDisplay:
    def __init__(self, center_freq, nfft=1024):
        self.center_freq = center_freq
        self.nfft = nfft
        self.freqs_mhz = np.linspace(-SAMPLE_RATE/2, SAMPLE_RATE/2, nfft) / 1e6 + (center_freq / 1e6)
        self.waterfall = np.zeros((100, nfft))
        self.last_save = time.time()

        # Setup figure
        self.fig, (self.ax_spec, self.ax_wf) = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
        self.spec_line, = self.ax_spec.plot(self.freqs_mhz, np.zeros_like(self.freqs_mhz), color='lime')
        self.ax_spec.set_xlim(self.freqs_mhz[0], self.freqs_mhz[-1])
        self.ax_spec.set_ylim(-60, 5)
        self.ax_spec.set_ylabel("Amplitude [dB]")
        self.ax_spec.set_title(f"Live Spectrum @ {self.center_freq/1e6:.1f} MHz")

        self.img = self.ax_wf.imshow(
            self.waterfall,
            aspect='auto',
            extent=[self.freqs_mhz[0], self.freqs_mhz[-1], 0, 100],
            cmap='inferno',
            vmin=-60,
            vmax=5
        )
        self.ax_wf.set_ylabel("Time →")
        self.ax_wf.set_xlabel("Frequency [MHz]")
        self.fig.colorbar(self.img, ax=self.ax_wf, label="Power [dB]")

    def update(self, psd_db, peaks_mhz=None):
        # Normalize to top at 0 dB (spectrum analyzer style)
        psd_db = psd_db - np.max(psd_db)

        # Update waterfall and line
        self.waterfall[:-1, :] = self.waterfall[1:, :]
        self.waterfall[-1, :] = psd_db
        self.spec_line.set_ydata(psd_db)
        self.img.set_data(self.waterfall)

        # Clear previous peak markers safely
        for artist in list(self.ax_spec.collections):
            try:
                artist.remove()
            except Exception:
                pass

        # Add red markers for peaks
        if peaks_mhz is not None and len(peaks_mhz) > 0:
            peak_vals = np.interp(peaks_mhz, self.freqs_mhz, psd_db)
            self.ax_spec.scatter(peaks_mhz, peak_vals + 2.0, marker='v', color='red', s=40)

        # Update figure limits
        self.ax_spec.set_ylim(-60, 5)
        self.img.set_clim(-60, 5)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

        # Save periodic screenshot
        now = time.time()
        if now - self.last_save >= SAVE_INTERVAL:
            self.last_save = now
            fname = os.path.join(
                CAP_DIR, f"annot_{int(self.center_freq/1e6)}MHz_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
            self.fig.savefig(fname, dpi=150)
            print(f"[+] Saved snapshot: {fname}")

# ---------------- SIGNAL DETECTION ----------------
def detect_signals(iq_data, fs, freq_center):
    f, psd = welch(iq_data, fs=fs, nperseg=1024)
    psd_db = 10 * np.log10(psd + 1e-12)

    # Detect peaks above threshold
    threshold = np.median(psd_db) + 6
    peaks, _ = find_peaks(psd_db, height=threshold, distance=10)

    peaks_mhz = (f[peaks] - fs / 2 + freq_center) / 1e6
    peak_values = psd_db[peaks]

    return psd_db, list(zip(peaks_mhz, peak_values))

# ---------------- CAPTURE FROM HACKRF ----------------
def capture_iq(center_freq):
    cmd = [
        "hackrf_transfer",
        "-r", "-",
        "-f", str(int(center_freq)),
        "-s", str(int(SAMPLE_RATE)),
        "-x", str(GAIN),
        "-a", "1"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    time.sleep(CAPTURE_TIME)
    proc.terminate()

    raw = proc.stdout.read(int(SAMPLE_RATE * CAPTURE_TIME * 2))
    iq = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    iq = iq[0::2] + 1j * iq[1::2]
    return iq

# ---------------- MAIN SCANNING LOOP ----------------
def main():
    print("[INFO] RF Hunter v8 — Normalized Spectrum Analyzer Edition")
    print("[INFO] Scanning frequencies... (Ctrl+C to stop)\n")

    detections = []
    try:
        center_freq = FREQ_START
        display = None

        while center_freq <= FREQ_STOP:
            print(f"[TUNE] {center_freq/1e6:.3f} MHz")

            iq_data = capture_iq(center_freq)
            psd_db, peaks = detect_signals(iq_data, SAMPLE_RATE, center_freq)

            # Initialize display once
            if display is None:
                display = LiveDisplay(center_freq)

            display.center_freq = center_freq
            display.freqs_mhz = np.linspace(-SAMPLE_RATE/2, SAMPLE_RATE/2, len(psd_db)) / 1e6 + (center_freq / 1e6)
            display.update(psd_db, peaks_mhz=[p[0] for p in peaks])

            if len(peaks) > 0:
                for p in peaks:
                    detections.append({
                        "freq_mhz": round(p[0], 3),
                        "power_db": round(p[1], 1),
                        "timestamp": datetime.now().isoformat()
                    })
                print(f"[DETECT] {len(peaks)} signal(s): " +
                      ", ".join([f"{p[0]:.3f}MHz({p[1]:.1f}dB)" for p in peaks]))

            center_freq += STEP_HZ

            if center_freq > FREQ_STOP:
                center_freq = FREQ_START  # wrap around for continuous scanning

    except KeyboardInterrupt:
        print("\n[INFO] Exiting cleanly. Detections saved to JSON file.")
    finally:
        # Save detections
        json_path = os.path.join(CAP_DIR, "detections.json")
        with open(json_path, "w") as f:
            json.dump(detections, f, indent=2)
        print(f"[INFO] Logged {len(detections)} detections → {json_path}")

        if plt.fignum_exists(1):
            plt.ioff()
            plt.show()

# ---------------- ENTRY ----------------
if __name__ == "__main__":
    main()
