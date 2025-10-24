#!/usr/bin/env python3
"""
rf_hunter_v7_fix_detect.py

Auto-scan + live spectrum & waterfall with improved detection:
- Averaged PSD (better SNR)
- Robust thresholding (median + k*MAD)
- Absolute frequency axis (MHz)
- Mark detected peaks on live plot and saved PNG
- Continuous scan loop (Ctrl+C to stop)

Works on macOS / Linux. Requires: hackrf_transfer, numpy, matplotlib.
"""

import os
import time
import json
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import sys

# --------------------------
# CONFIG
# --------------------------
START_FREQ = 933.0e6    # Hz start (change to test freq)
STOP_FREQ  = 945.0e6    # Hz end (for scanning; can be same as start to monitor single freq)
STEP_FREQ  = 1e6        # Hz step
SAMPLE_RATE = 2e6       # S/s
GAIN = 20               # hackrf RX gain
DWELL_TIME = 4.0        # seconds per frequency
NFFT = 4096             # FFT bins (larger helps resolution)
AVG_FRAMES = 4          # number of FFT frames to average -> raises SNR
DISPLAY_DECIM = 4       # decimation for display (rendering)
WATERFALL_ROWS = 300
CHUNK_BYTES = 8192 * 4  # read chunk bytes from hackrf (must be even)
SAVE_INTERVAL = 12      # seconds between saved annotated PNGs
DETECT_K = 6.0          # multiplier for MAD threshold
CAP_DIR = "captures"
os.makedirs(CAP_DIR, exist_ok=True)

# --------------------------
# HELPERS
# --------------------------
def iq_from_bytes(raw):
    a = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if a.size % 2 != 0:
        a = a[:-1]
    return (a[0::2] + 1j * a[1::2]) / 128.0

def start_hackrf(freq):
    """Start hackrf_transfer streaming to stdout."""
    cmd = [
        "hackrf_transfer",
        "-r", "-",               # raw to stdout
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
# Live display class
# --------------------------
class LiveDisplay:
    def __init__(self, center_freq_hz):
        plt.ion()
        self.center_freq = center_freq_hz
        self.fig, (self.ax_spec, self.ax_wf) = plt.subplots(2,1, figsize=(11,7))
        self.nfft = NFFT
        # frequency axis (Hz) for FFT bins, two-sided
        self.freqs = np.fft.fftshift(np.fft.fftfreq(self.nfft, d=1.0/SAMPLE_RATE))
        self.freqs_mhz = (self.center_freq + self.freqs) / 1e6  # absolute MHz
        self.spec_line, = self.ax_spec.plot(self.freqs_mhz, np.zeros_like(self.freqs_mhz), lw=1)
        self.ax_spec.set_xlabel("Frequency (MHz)")
        self.ax_spec.set_ylabel("Power (dB)")
        self.ax_spec.set_ylim(-140, -10)
        self.ax_spec.set_title(f"Spectrum (center {self.center_freq/1e6:.6f} MHz)")

        self.waterfall = np.full((WATERFALL_ROWS, self.nfft), -140.0)
        self.img = self.ax_wf.imshow(self.waterfall, aspect='auto', origin='lower',
                                     extent=[self.freqs_mhz[0], self.freqs_mhz[-1], 0, WATERFALL_ROWS],
                                     cmap='viridis', vmin=-140, vmax=-10)
        self.ax_wf.set_xlabel("Frequency (MHz)")
        self.ax_wf.set_ylabel("Time (frames)")
        self.last_save = 0.0
        self.save_interval = SAVE_INTERVAL

    def update_center(self, center_freq_hz):
        self.center_freq = center_freq_hz
        self.freqs_mhz = (self.center_freq + self.freqs) / 1e6
        self.ax_spec.set_title(f"Spectrum (center {self.center_freq/1e6:.6f} MHz)")
        self.img.set_extent([self.freqs_mhz[0], self.freqs_mhz[-1], 0, WATERFALL_ROWS])
        self.spec_line.set_xdata(self.freqs_mhz)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def update(self, psd_db, peaks_mhz=None):
        # psd_db must be length == nfft
        self.waterfall[:-1,:] = self.waterfall[1:,:]
        self.waterfall[-1,:] = psd_db
        self.spec_line.set_ydata(psd_db)
        # update X axis if center changed
        self.spec_line.set_xdata(self.freqs_mhz)
        self.img.set_data(self.waterfall)
        # overlay peaks
        self.ax_spec.collections.clear()  # remove previous scatter overlays if any
        if peaks_mhz is not None and len(peaks_mhz) > 0:
            # plot small red triangles at peak locations at their dB values
            peak_vals = np.interp(peaks_mhz, self.freqs_mhz, psd_db)
            self.ax_spec.scatter(peaks_mhz, peak_vals + 2.0, marker='v', color='red', s=40)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

        # auto save annotated image periodically
        now = time.time()
        if now - self.last_save >= self.save_interval:
            self.last_save = now
            fname = os.path.join(CAP_DIR, f"annot_{int(self.center_freq/1e6)}MHz_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            # annotate peaks and save
            self.ax_spec.set_xlim(self.freqs_mhz[0], self.freqs_mhz[-1])
            self.img.set_data(self.waterfall)
            self.fig.savefig(fname, dpi=150)
            print(f"[+] Saved annotated snapshot: {fname}")

# --------------------------
# Detection (averaged PSD + MAD)
# --------------------------
def compute_avg_psd_from_stream(proc, frames=AVG_FRAMES, nfft=NFFT):
    """
    Read frames*chunk samples from proc.stdout, compute FFTs and return averaged PSD in dB.
    We read flexible amounts per FFT using available bytes; ensure we get enough samples.
    """
    # determine samples per fft: nfft
    samples_needed = nfft * frames
    bytes_needed = samples_needed * 2  # I+Q int8
    buf = bytearray()
    while len(buf) < bytes_needed:
        chunk = proc.stdout.read(min(CHUNK_BYTES, bytes_needed - len(buf)))
        if not chunk:
            break
        buf += chunk
    if len(buf) < 2:
        return None  # no data
    iq = iq_from_bytes(buf)
    # reshape into frames of length nfft (drop incomplete tail)
    total_samples = (len(iq) // nfft) * nfft
    if total_samples < nfft:
        # pad with zeros
        iq = np.pad(iq, (0, nfft - len(iq)), 'constant', constant_values=(0,0))
        total_samples = nfft
    iq = iq[:total_samples]
    iq_frames = iq.reshape(-1, nfft)
    # compute PSD per frame
    psd_accum = np.zeros(nfft, dtype=np.float64)
    window = np.hanning(nfft)
    for frame in iq_frames:
        fft = np.fft.fft(frame * window, nfft)
        psd_accum += (np.abs(np.fft.fftshift(fft))**2)
    psd_accum /= max(1, iq_frames.shape[0])
    psd_db = 10.0 * np.log10(psd_accum + 1e-18)
    return psd_db

def detect_peaks_from_psd(psd_db, freqs_mhz, k=DETECT_K):
    # robust threshold: median + k*MAD
    mad, med = median_abs_dev(psd_db)
    threshold = med + k * mad
    # find frequency bins above threshold
    peaks_idx = np.where(psd_db >= threshold)[0]
    peaks = freqs_mhz[peaks_idx]
    peak_vals = psd_db[peaks_idx]
    # Optionally refine by grouping adjacent bins into single peaks (collapse)
    if peaks_idx.size == 0:
        return []
    groups = np.split(peaks_idx, np.where(np.diff(peaks_idx) != 1)[0] + 1)
    peak_locs = []
    for g in groups:
        if g.size == 0: 
            continue
        # pick bin with max power in group
        idx = g[np.argmax(psd_db[g])]
        peak_locs.append((idx, psd_db[idx]))
    # return list of (freq_mhz, db)
    return [(freqs_mhz[i], float(db)) for (i, db) in peak_locs]

# --------------------------
# Main auto-scan loop
# --------------------------
def main():
    print("[INFO] Starting RF Hunter v7 (fix detect). Ctrl+C to stop.")
    detections = []
    try:
        freq = START_FREQ
        display = None
        while True:
            print(f"\n[TUNE] Tuning to {freq/1e6:.6f} MHz")
            proc = start_hackrf(freq)
            # create display once and re-use; update center freq mapping
            if display is None:
                display = LiveDisplay(freq)
            else:
                display.update_center(freq)
            dwell_start = time.time()
            while time.time() - dwell_start < DWELL_TIME:
                psd_db = compute_avg_psd_from_stream(proc, frames=AVG_FRAMES, nfft=NFFT)
                if psd_db is None:
                    print("[WARN] no data from device")
                    time.sleep(0.2)
                    continue
                # calculate absol freq axis in MHz for display
                freqs_mhz = display.freqs_mhz
                # detect peaks
                peaks = detect_peaks_from_psd(psd_db, freqs_mhz, k=DETECT_K)
                if len(peaks) > 0:
                    print(f"[DETECT] {len(peaks)} peaks at {', '.join(f'{p[0]:.6f}MHz({p[1]:.1f}dB)' for p in peaks)}")
                    # add to detection log with timestamp
                    ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
                    for p in peaks:
                        detections.append({"ts": ts, "freq_mhz": float(p[0]), "power_db": float(p[1]), "tuned_center_mhz": freq/1e6})
                    # save JSON (append)
                    with open(os.path.join(CAP_DIR, "detections.json"), "w") as jf:
                        json.dump(detections, jf, indent=2)
                # update live plot with PSD and peak locations
                peak_freqs = [p[0] for p in peaks] if peaks else []
                display.update(psd_db, peaks_mhz=peak_freqs)
                # small sleep to keep UI responsive
                time.sleep(0.05)
            # finish this freq dwell - kill process and step next
            proc.terminate()
            proc.wait(timeout=1.0)
            freq += STEP_FREQ
            if freq > STOP_FREQ:
                freq = START_FREQ
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    finally:
        try:
            proc.terminate()
        except Exception:
            pass
        print("[INFO] Done. Detections saved to:", os.path.join(CAP_DIR, "detections.json"))

if __name__ == "__main__":
    main()
