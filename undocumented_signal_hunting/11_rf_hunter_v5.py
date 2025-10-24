#!/usr/bin/env python3
"""
RF Hunter v5
-------------
Optimized continuous RF spectrum & waterfall monitor using HackRF.

✅ Live Spectrum + Waterfall (lightweight)
✅ Continuous operation (runs until Ctrl+C)
✅ Keyboard tuning (↑↓ or W/S = ±1 MHz)
✅ Auto screenshot saving (every SAVE_INTERVAL sec)
✅ JSON logging of detections
"""

import os, time, json, subprocess, signal, threading
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
import sys
import termios
import tty

# ----------------------------
# CONFIGURATION
# ----------------------------
CENTER_FREQ = 945.92e6      # Hz (changeable at runtime)
SAMPLE_RATE = 2e6           # Samples per second
GAIN = 20                   # HackRF gain
CHUNK = 8192                # Samples per read
DISPLAY_DECIM = 8           # Decimation for lighter plotting
NFFT = 2048                 # FFT bins
WATERFALL_ROWS = 200        # Waterfall depth
SAVE_INTERVAL = 10          # Auto screenshot interval (seconds)
THRESH_DB = 10              # Detection threshold (above noise)
CAPTURE_DIR = "captures"    # Output folder
os.makedirs(CAPTURE_DIR, exist_ok=True)

# ----------------------------
# UTILITIES
# ----------------------------
def iq_from_bytes(raw):
    arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if arr.size % 2 != 0:
        arr = arr[:-1]
    return (arr[0::2] + 1j * arr[1::2]) / 128.0

def run_hackrf(freq):
    """Start hackrf_transfer as subprocess"""
    cmd = [
        "hackrf_transfer",
        "-r", "-",             # Output to stdout
        "-f", str(int(freq)),
        "-s", str(int(SAMPLE_RATE)),
        "-x", str(GAIN)
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

# ----------------------------
# NON-BLOCKING KEYBOARD INPUT
# ----------------------------
def get_key_nonblocking():
    """Check for keypress without blocking (Linux/Mac only)."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        if os.read(fd, 1):
            return sys.stdin.read(1)
    except Exception:
        return None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return None

# ----------------------------
# LIVE VISUALIZATION
# ----------------------------
class LiveDisplay:
    def __init__(self, center_freq):
        plt.ion()
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 6))
        self.center_freq = center_freq
        self.freqs = np.fft.fftshift(np.fft.fftfreq(NFFT, 1.0 / SAMPLE_RATE)) / 1e6
        self.line, = self.ax1.plot(self.freqs, np.zeros(NFFT))
        self.ax1.set_title(f"Spectrum (Center: {self.center_freq/1e6:.2f} MHz)")
        self.ax1.set_xlabel("Frequency (MHz)")
        self.ax1.set_ylabel("Power (dB)")
        self.ax1.set_ylim(-120, 0)
        self.waterfall = np.full((WATERFALL_ROWS, NFFT), -120.0)
        self.img = self.ax2.imshow(
            self.waterfall, extent=[self.freqs[0], self.freqs[-1], 0, WATERFALL_ROWS],
            aspect='auto', origin='lower', cmap='viridis', vmin=-120, vmax=0
        )
        self.ax2.set_title("Waterfall")
        self.last_save = time.time()

    def update(self, iq):
        if len(iq) < NFFT:
            return
        fft = np.fft.fftshift(np.fft.fft(iq[:NFFT], NFFT))
        power = 20 * np.log10(np.abs(fft) + 1e-12)
        self.waterfall[:-1] = self.waterfall[1:]
        self.waterfall[-1] = power
        self.line.set_ydata(power)
        self.img.set_data(self.waterfall)
        self.ax1.set_title(f"Spectrum (Center: {self.center_freq/1e6:.2f} MHz)")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

        # Auto save screenshot
        if time.time() - self.last_save >= SAVE_INTERVAL:
            self.last_save = time.time()
            fname = os.path.join(CAPTURE_DIR, f"spectrum_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            plt.savefig(fname, dpi=150)
            print(f"[+] Saved snapshot: {fname}")

# ----------------------------
# MAIN LOOP
# ----------------------------
def run():
    global CENTER_FREQ
    detections = []
    noise_floor = -90
    print(f"[INFO] Starting HackRF @ {CENTER_FREQ/1e6:.3f} MHz")
    proc = run_hackrf(CENTER_FREQ)
    live = LiveDisplay(CENTER_FREQ)

    try:
        while True:
            raw = proc.stdout.read(CHUNK * 2)
            if not raw:
                break
            iq = iq_from_bytes(raw)
            iq_disp = iq[::DISPLAY_DECIM]
            live.update(iq_disp)

            # Detection
            pwr = 10 * np.log10(np.mean(np.abs(iq)**2) + 1e-12)
            noise_floor = 0.99 * noise_floor + 0.01 * pwr
            if pwr > noise_floor + THRESH_DB:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                detections.append({"timestamp": ts, "power_db": round(pwr, 1), "freq": CENTER_FREQ})
                with open(os.path.join(CAPTURE_DIR, "detections.json"), "w") as f:
                    json.dump(detections, f, indent=2)
                print(f"[DETECTED] {pwr:.1f} dB (threshold {noise_floor + THRESH_DB:.1f})")

            # Keyboard control
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.read(1)
                if key.lower() in ["q", "\x03"]:
                    raise KeyboardInterrupt
                elif key in ["w", "W"]:
                    CENTER_FREQ += 1e6
                elif key in ["s", "S"]:
                    CENTER_FREQ -= 1e6
                elif key == "\x1b":  # arrow keys
                    next1 = sys.stdin.read(2)
                    if next1 == "[A":  # up
                        CENTER_FREQ += 1e6
                    elif next1 == "[B":  # down
                        CENTER_FREQ -= 1e6

                if key in ["w", "s", "W", "S", "\x1b"]:
                    print(f"[+] Changing freq to {CENTER_FREQ/1e6:.3f} MHz")
                    proc.terminate()
                    time.sleep(0.5)
                    proc = run_hackrf(CENTER_FREQ)
                    live.center_freq = CENTER_FREQ
                    live.ax1.set_title(f"Spectrum (Center: {CENTER_FREQ/1e6:.2f} MHz)")

    except KeyboardInterrupt:
        print("\n[INFO] User stopped capture.")
    finally:
        proc.terminate()
        plt.ioff()
        plt.close()
        print("[INFO] Exited cleanly.")

# ----------------------------
# ENTRY POINT
# ----------------------------
if __name__ == "__main__":
    import select
    run()
