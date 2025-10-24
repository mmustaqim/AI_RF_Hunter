#!/usr/bin/env python3
"""
RF Hunter v6 - Stable Real-Time Spectrum & Waterfall Viewer
-----------------------------------------------------------
✅ Live spectrum & waterfall display
✅ Continuous capture from HackRF
✅ Keyboard tuning (W/S or ↑/↓ = ±1 MHz)
✅ Auto screenshot saving
✅ JSON logging of detections
✅ Optimized for low CPU use and stability
"""

import os
import time
import json
import select
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import sys
import termios
import tty

# ----------------------------
# CONFIGURATION
# ----------------------------
CENTER_FREQ = 945.92e6      # Hz (changeable live)
SAMPLE_RATE = 2e6           # Samples/sec
GAIN = 20                   # HackRF gain
CHUNK = 32768               # Samples per read
DISPLAY_DECIM = 16          # Decimation for plotting
NFFT = 2048                 # FFT bins
WATERFALL_ROWS = 200        # Waterfall depth
SAVE_INTERVAL = 10          # Auto screenshot every X sec
THRESH_DB = 10              # Detection threshold
CAPTURE_DIR = "captures"    # Folder for logs and images
os.makedirs(CAPTURE_DIR, exist_ok=True)

# ----------------------------
# UTILS
# ----------------------------
def iq_from_bytes(raw):
    arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if arr.size % 2 != 0:
        arr = arr[:-1]
    return (arr[0::2] + 1j * arr[1::2]) / 128.0

def start_hackrf(freq):
    """Start HackRF stream"""
    cmd = [
        "hackrf_transfer",
        "-r", "-",               # Output to stdout
        "-f", str(int(freq)),    # Center freq
        "-s", str(int(SAMPLE_RATE)),
        "-x", str(GAIN)
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

# ----------------------------
# KEYBOARD HANDLING
# ----------------------------
def get_key_nonblocking():
    """Non-blocking single key read (Linux/macOS)"""
    dr, _, _ = select.select([sys.stdin], [], [], 0)
    if dr:
        return sys.stdin.read(1)
    return None

# ----------------------------
# LIVE DISPLAY
# ----------------------------
class LiveDisplay:
    def __init__(self, center_freq):
        plt.ion()
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 6))
        self.center_freq = center_freq
        self.freqs = np.fft.fftshift(np.fft.fftfreq(NFFT, 1.0 / SAMPLE_RATE)) / 1e6

        self.line, = self.ax1.plot(self.freqs, np.zeros(NFFT))
        self.ax1.set_ylim(-120, 0)
        self.ax1.set_title(f"Spectrum (Center: {center_freq/1e6:.2f} MHz)")
        self.ax1.set_xlabel("Frequency (MHz)")
        self.ax1.set_ylabel("Power (dB)")

        self.waterfall = np.full((WATERFALL_ROWS, NFFT), -120.0)
        self.img = self.ax2.imshow(
            self.waterfall,
            extent=[self.freqs[0], self.freqs[-1], 0, WATERFALL_ROWS],
            aspect="auto", origin="lower", cmap="viridis", vmin=-120, vmax=0
        )
        self.ax2.set_title("Waterfall Display")
        self.last_save = time.time()

    def update(self, iq):
        fft = np.fft.fftshift(np.fft.fft(iq[:NFFT], NFFT))
        power = 20 * np.log10(np.abs(fft) + 1e-12)
        self.waterfall[:-1] = self.waterfall[1:]
        self.waterfall[-1] = power

        self.line.set_ydata(power)
        self.ax1.set_title(f"Spectrum (Center: {self.center_freq/1e6:.2f} MHz)")
        self.img.set_data(self.waterfall)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

        # Auto screenshot
        if time.time() - self.last_save > SAVE_INTERVAL:
            self.last_save = time.time()
            fname = os.path.join(CAPTURE_DIR, f"spectrum_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            plt.savefig(fname, dpi=150)
            print(f"[+] Saved screenshot: {fname}")

# ----------------------------
# MAIN LOOP
# ----------------------------
def main():
    global CENTER_FREQ
    print(f"[INFO] Starting HackRF at {CENTER_FREQ/1e6:.3f} MHz...")
    proc = start_hackrf(CENTER_FREQ)
    display = LiveDisplay(CENTER_FREQ)
    detections = []
    noise_floor = -90

    try:
        while True:
            raw = proc.stdout.read(CHUNK * 2)
            if not raw:
                break
            iq = iq_from_bytes(raw)
            if len(iq) == 0:
                continue

            iq_disp = iq[::DISPLAY_DECIM]
            display.update(iq_disp)

            # Detection
            pwr = 10 * np.log10(np.mean(np.abs(iq)**2) + 1e-12)
            noise_floor = 0.98 * noise_floor + 0.02 * pwr
            if pwr > noise_floor + THRESH_DB:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                detections.append({"timestamp": ts, "power_db": round(pwr, 1), "freq": CENTER_FREQ})
                with open(os.path.join(CAPTURE_DIR, "detections.json"), "w") as f:
                    json.dump(detections, f, indent=2)
                print(f"[DETECTED] {pwr:.1f} dB @ {CENTER_FREQ/1e6:.2f} MHz")

            # Keyboard control
            key = get_key_nonblocking()
            if key:
                if key.lower() == 'q':
                    raise KeyboardInterrupt
                elif key in ['w', 'W']:
                    CENTER_FREQ += 1e6
                elif key in ['s', 'S']:
                    CENTER_FREQ -= 1e6
                elif key == '\x1b':  # arrow keys
                    seq = sys.stdin.read(2)
                    if seq == '[A':
                        CENTER_FREQ += 1e6
                    elif seq == '[B':
                        CENTER_FREQ -= 1e6

                if key in ['w', 's', 'W', 'S', '\x1b']:
                    print(f"[+] Retuning to {CENTER_FREQ/1e6:.3f} MHz...")
                    proc.terminate()
                    time.sleep(0.5)
                    proc = start_hackrf(CENTER_FREQ)
                    display.center_freq = CENTER_FREQ

    except KeyboardInterrupt:
        print("\n[INFO] User terminated capture.")
    finally:
        proc.terminate()
        plt.ioff()
        plt.close()
        print("[INFO] Exited cleanly.")

# ----------------------------
# ENTRY
# ----------------------------
if __name__ == "__main__":
    main()
