#!/usr/bin/env python3
"""
RF Hunter v4 Lite+ (Optimized)
--------------------------------
Lightweight continuous RF spectrum & waterfall monitor
with HackRF using low CPU and automatic image snapshots.

Features:
- Real-time spectrum & waterfall (optimized)
- Easy center frequency tuning
- Continuous HackRF stream (no restart)
- Automatic screenshots of spectrum/waterfall
- Lightweight detection with auto JSON logging
"""

import os, time, json, subprocess, threading, signal
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# ----------------------------
# CONFIGURATION
# ----------------------------
CENTER_FREQ = 945.92e6     # Hz (Change here)
SAMPLE_RATE = 2e6          # Samples per second
GAIN = 20                  # Tx gain (dB)
CHUNK = 8192               # Samples per read
DISPLAY_DECIM = 8          # Reduce samples for FFT display
NFFT = 2048                # FFT size
WATERFALL_ROWS = 200       # Number of waterfall lines
SAVE_INTERVAL = 10         # Seconds between auto image saves
THRESH_DB = 10             # Detection threshold (above noise)
CAPTURE_DIR = "captures"

os.makedirs(CAPTURE_DIR, exist_ok=True)

# ----------------------------
# UTILS
# ----------------------------
def iq_from_bytes(raw):
    arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if arr.size % 2 != 0:
        arr = arr[:-1]
    return (arr[0::2] + 1j * arr[1::2]) / 128.0

# ----------------------------
# Visualization
# ----------------------------
class LiveDisplay:
    def __init__(self):
        plt.ion()
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 6))
        self.freqs = np.fft.fftshift(np.fft.fftfreq(NFFT, 1.0 / SAMPLE_RATE)) / 1e6

        self.line, = self.ax1.plot(self.freqs, np.zeros(NFFT))
        self.ax1.set_title(f"Spectrum (Center: {CENTER_FREQ/1e6:.2f} MHz)")
        self.ax1.set_xlabel("Frequency (MHz)")
        self.ax1.set_ylabel("Power (dB)")
        self.ax1.set_ylim(-120, 0)

        self.waterfall = np.full((WATERFALL_ROWS, NFFT), -120.0)
        self.img = self.ax2.imshow(
            self.waterfall, extent=[self.freqs[0], self.freqs[-1], 0, WATERFALL_ROWS],
            aspect='auto', origin='lower', cmap='viridis', vmin=-120, vmax=0
        )
        self.ax2.set_title("Waterfall Display")
        self.lock = threading.Lock()
        self.last_save = time.time()

    def update(self, iq):
        if len(iq) < NFFT:
            return
        with self.lock:
            fft = np.fft.fftshift(np.fft.fft(iq[:NFFT], NFFT))
            power = 20 * np.log10(np.abs(fft) + 1e-12)

            self.waterfall[:-1] = self.waterfall[1:]
            self.waterfall[-1] = power

            self.line.set_ydata(power)
            self.img.set_data(self.waterfall)

            self.fig.canvas.draw()
            self.fig.canvas.flush_events()

            if time.time() - self.last_save >= SAVE_INTERVAL:
                self.last_save = time.time()
                fname = os.path.join(CAPTURE_DIR, f"spectrum_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                plt.savefig(fname, dpi=150)
                print(f"[+] Saved snapshot: {fname}")

# ----------------------------
# MAIN FUNCTION
# ----------------------------
def run():
    print(f"[INFO] Starting HackRF @ {CENTER_FREQ/1e6:.3f} MHz | {SAMPLE_RATE/1e6:.1f} MS/s | Gain {GAIN} dB")
    cmd = [
        "hackrf_transfer",
        "-r", "-",
        "-f", str(int(CENTER_FREQ)),
        "-s", str(int(SAMPLE_RATE)),
        "-x", str(GAIN)
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    live = LiveDisplay()
    noise_floor = -90
    detections = []

    try:
        while True:
            raw = proc.stdout.read(CHUNK * 2)
            if not raw:
                break
            iq = iq_from_bytes(raw)
            iq_disp = iq[::DISPLAY_DECIM]

            live.update(iq_disp)

            # Signal detection (simple average power)
            pwr = 10 * np.log10(np.mean(np.abs(iq)**2) + 1e-12)
            noise_floor = 0.99 * noise_floor + 0.01 * pwr

            if pwr > noise_floor + THRESH_DB:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                detections.append({"timestamp": ts, "power_db": pwr})
                print(f"[DETECTED] {pwr:.1f} dB (threshold {noise_floor + THRESH_DB:.1f})")
                with open(os.path.join(CAPTURE_DIR, "detections.json"), "w") as f:
                    json.dump(detections, f, indent=2)

            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n[INFO] Stopping gracefully...")
    finally:
        proc.terminate()
        plt.ioff()
        plt.close()
        print("[INFO] Exited cleanly.")

# ----------------------------
# ENTRY POINT
# ----------------------------
if __name__ == "__main__":
    run()
