#!/usr/bin/env python3
"""
RF Hunter v7.3 — Auto Scan + Detection + Visualization (Terminate-Safe)
-----------------------------------------------------------------------
✅ Real-time spectrum + waterfall visualization
✅ Accurate detection (median + MAD threshold)
✅ Matplotlib-safe overlay clearing (no ArtistList error)
✅ Graceful process termination (no TimeoutExpired)
✅ Auto-saves annotated snapshots + continuous scan
"""

import os
import time
import json
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# --------------------------
# CONFIGURATION
# --------------------------
START_FREQ = 2440.0e6      # Start frequency (Hz)
STOP_FREQ  = 2450.0e6      # Stop frequency (Hz)
STEP_FREQ  = 1e6           # Step size (Hz)
SAMPLE_RATE = 8e6          # Sample rate
GAIN = 20                  # RX gain
DWELL_TIME = 4.0           # Seconds per frequency
NFFT = 4096
AVG_FRAMES = 4
WATERFALL_ROWS = 300
CHUNK_BYTES = 8192 * 4
SAVE_INTERVAL = 12
DETECT_K = 6.0
CAP_DIR = "captures"
os.makedirs(CAP_DIR, exist_ok=True)

# --------------------------
# UTILITIES
# --------------------------
def iq_from_bytes(raw):
    a = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if a.size % 2 != 0:
        a = a[:-1]
    return (a[0::2] + 1j * a[1::2]) / 128.0

def start_hackrf(freq):
    cmd = [
        "hackrf_transfer",
        "-r", "-",
        "-f", str(int(freq)),
        "-s", str(int(SAMPLE_RATE)),
        "-x", str(int(GAIN)),
        "-a", "1"
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

def median_abs_dev(x):
    med = np.median(x)
    return np.median(np.abs(x - med)), med

# --------------------------
# DISPLAY CLASS
# --------------------------
class LiveDisplay:
    def __init__(self, center_freq_hz):
        plt.ion()
        self.center_freq = center_freq_hz
        self.fig, (self.ax_spec, self.ax_wf) = plt.subplots(2,1, figsize=(11,7))
        self.nfft = NFFT
        self.freqs = np.fft.fftshift(np.fft.fftfreq(self.nfft, d=1.0/SAMPLE_RATE))
        self.freqs_mhz = (self.center_freq + self.freqs) / 1e6
        self.spec_line, = self.ax_spec.plot(self.freqs_mhz, np.zeros_like(self.freqs_mhz), lw=1)
        self.ax_spec.set_xlabel("Frequency (MHz)")
        self.ax_spec.set_ylabel("Power (dB)")
        self.ax_spec.set_ylim(-140, -10)
        self.ax_spec.set_title(f"Spectrum (center {self.center_freq/1e6:.3f} MHz)")

        self.waterfall = np.full((WATERFALL_ROWS, self.nfft), -140.0)
        self.img = self.ax_wf.imshow(self.waterfall, aspect='auto', origin='lower',
                                     extent=[self.freqs_mhz[0], self.freqs_mhz[-1], 0, WATERFALL_ROWS],
                                     cmap='viridis', vmin=-140, vmax=-10)
        self.ax_wf.set_xlabel("Frequency (MHz)")
        self.ax_wf.set_ylabel("Time (frames)")
        self.last_save = 0.0

    def update_center(self, center_freq_hz):
        self.center_freq = center_freq_hz
        self.freqs_mhz = (self.center_freq + self.freqs) / 1e6
        self.ax_spec.set_title(f"Spectrum (center {self.center_freq/1e6:.3f} MHz)")
        self.img.set_extent([self.freqs_mhz[0], self.freqs_mhz[-1], 0, WATERFALL_ROWS])
        self.spec_line.set_xdata(self.freqs_mhz)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def update(self, psd_db, peaks_mhz=None):
        self.waterfall[:-1,:] = self.waterfall[1:,:]
        self.waterfall[-1,:] = psd_db
        self.spec_line.set_ydata(psd_db)
        self.spec_line.set_xdata(self.freqs_mhz)
        self.img.set_data(self.waterfall)

        # Safe clearing of overlays
        for artist in list(self.ax_spec.collections):
            try:
                artist.remove()
            except Exception:
                pass

        # Plot peaks
        if peaks_mhz is not None and len(peaks_mhz) > 0:
            peak_vals = np.interp(peaks_mhz, self.freqs_mhz, psd_db)
            self.ax_spec.scatter(peaks_mhz, peak_vals + 2.0, marker='v', color='red', s=40)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

        # Save annotated image periodically
        now = time.time()
        if now - self.last_save >= SAVE_INTERVAL:
            self.last_save = now
            fname = os.path.join(CAP_DIR, f"annot_{int(self.center_freq/1e6)}MHz_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            self.fig.savefig(fname, dpi=150)
            print(f"[+] Saved snapshot: {fname}")

# --------------------------
# SIGNAL DETECTION
# --------------------------
def compute_avg_psd_from_stream(proc, frames=AVG_FRAMES, nfft=NFFT):
    samples_needed = nfft * frames
    bytes_needed = samples_needed * 2
    buf = bytearray()
    while len(buf) < bytes_needed:
        chunk = proc.stdout.read(min(CHUNK_BYTES, bytes_needed - len(buf)))
        if not chunk:
            break
        buf += chunk
    if len(buf) < 2:
        return None
    iq = iq_from_bytes(buf)
    total_samples = (len(iq) // nfft) * nfft
    if total_samples < nfft:
        iq = np.pad(iq, (0, nfft - len(iq)), 'constant')
        total_samples = nfft
    iq = iq[:total_samples].reshape(-1, nfft)

    psd_accum = np.zeros(nfft, dtype=np.float64)
    window = np.hanning(nfft)
    for frame in iq:
        fft = np.fft.fft(frame * window, nfft)
        psd_accum += (np.abs(np.fft.fftshift(fft))**2)
    psd_accum /= max(1, iq.shape[0])
    psd_db = 10.0 * np.log10(psd_accum + 1e-18)
    return psd_db

def detect_peaks_from_psd(psd_db, freqs_mhz, k=DETECT_K):
    mad, med = median_abs_dev(psd_db)
    threshold = med + k * mad
    peaks_idx = np.where(psd_db >= threshold)[0]
    if peaks_idx.size == 0:
        return []
    groups = np.split(peaks_idx, np.where(np.diff(peaks_idx) != 1)[0] + 1)
    peak_locs = []
    for g in groups:
        idx = g[np.argmax(psd_db[g])]
        peak_locs.append((freqs_mhz[idx], psd_db[idx]))
    return peak_locs

# --------------------------
# MAIN LOOP
# --------------------------
def main():
    print("[INFO] RF Hunter v7.3 — Auto Scanning (Ctrl+C to stop)")
    detections = []
    freq = START_FREQ
    display = None

    try:
        while True:
            print(f"\n[TUNE] {freq/1e6:.3f} MHz")
            proc = start_hackrf(freq)
            if display is None:
                display = LiveDisplay(freq)
            else:
                display.update_center(freq)

            dwell_start = time.time()
            while time.time() - dwell_start < DWELL_TIME:
                psd_db = compute_avg_psd_from_stream(proc)
                if psd_db is None:
                    time.sleep(0.1)
                    continue

                peaks = detect_peaks_from_psd(psd_db, display.freqs_mhz)
                if peaks:
                    print(f"[DETECT] {len(peaks)} signal(s): {', '.join(f'{p[0]:.3f}MHz({p[1]:.1f}dB)' for p in peaks)}")
                    ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
                    for p in peaks:
                        detections.append({
                            "timestamp": ts,
                            "freq_mhz": p[0],
                            "power_db": p[1],
                            "center_mhz": freq / 1e6
                        })
                    with open(os.path.join(CAP_DIR, "detections.json"), "w") as jf:
                        json.dump(detections, jf, indent=2)

                display.update(psd_db, peaks_mhz=[p[0] for p in peaks])
                time.sleep(0.05)

            # Safe terminate block
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            freq += STEP_FREQ
            if freq > STOP_FREQ:
                freq = START_FREQ  # loop again
    except KeyboardInterrupt:
        print("\n[INFO] User stopped scanning.")
    finally:
        try:
            if proc and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=0.5)
        except Exception:
            pass
        print("[INFO] Exiting cleanly. Detections saved to:", os.path.join(CAP_DIR, "detections.json"))

# --------------------------
# RUN
# --------------------------
if __name__ == "__main__":
    main()
