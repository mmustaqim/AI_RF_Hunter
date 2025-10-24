#!/usr/bin/env python3
"""
rf_hunter_v4_lite.py
Optimized real-time RF protocol hunter using HackRF.

Features:
- Continuous capture (single hackrf_transfer session)
- Live spectrum + waterfall (lightweight update)
- Energy threshold-based signal detection
- Auto-demodulation (AM/FM/OOK)
- Saves JSON event log + optional audio snippets
- Efficient CPU and memory usage
"""

import os, sys, time, json, signal, subprocess, threading
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal as dsp
from scipy.io import wavfile

# ------------------------
# Parameters
# ------------------------
FREQ = 433.92e6         # Hz
RATE = 2e6              # samples/sec
GAIN = 20               # dB
CHUNK = 8192            # samples per read
DISPLAY_DECIM = 8       # show every Nth sample
THRESH_DB = 12          # detection threshold above noise
WATER_ROWS = 200        # waterfall lines
AUDIO_RATE = 48000      # WAV sample rate
CAPTURE_DIR = "captures"

os.makedirs(CAPTURE_DIR, exist_ok=True)

# ------------------------
# Helpers
# ------------------------
def iq_from_bytes(raw):
    arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if arr.size % 2 != 0:
        arr = arr[:-1]
    return (arr[0::2] + 1j*arr[1::2]) / 128.0

def save_wav(path, audio, fs=AUDIO_RATE):
    audio = np.int16(np.clip(audio / np.max(np.abs(audio) + 1e-9), -1, 1) * 32767)
    wavfile.write(path, fs, audio)

def demod_am(iq, fs):
    env = np.abs(iq)
    env = env - np.mean(env)
    return dsp.resample(env, int(len(env) * AUDIO_RATE / fs))

def demod_fm(iq, fs):
    ph = np.unwrap(np.angle(iq))
    freq = np.diff(ph)
    freq = np.concatenate(([freq[0]], freq))
    freq = freq - np.mean(freq)
    return dsp.resample(freq, int(len(freq) * AUDIO_RATE / fs))

def demod_ook(iq, fs):
    env = np.abs(iq)
    env = np.convolve(env, np.ones(100)/100, mode='same')
    return dsp.resample(env, int(len(env) * AUDIO_RATE / fs))

# ------------------------
# Visualization Thread
# ------------------------
class LivePlot:
    def __init__(self, nfft=2048):
        plt.ion()
        self.nfft = nfft
        self.fig, (self.ax1, self.ax2) = plt.subplots(2,1, figsize=(10,6))
        freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0/RATE))
        self.freqs = freqs/1e6
        self.line, = self.ax1.plot(self.freqs, np.zeros(nfft))
        self.ax1.set_ylim(-120, 0)
        self.ax1.set_title("Live Spectrum")
        self.ax1.set_xlabel("Freq (MHz)")
        self.ax1.set_ylabel("Power (dB)")
        self.water = np.full((WATER_ROWS, nfft), -120.0)
        self.img = self.ax2.imshow(self.water, extent=[self.freqs[0], self.freqs[-1], 0, WATER_ROWS],
                                   aspect='auto', origin='lower', cmap='viridis', vmin=-120, vmax=0)
        self.ax2.set_title("Waterfall")
        self.lock = threading.Lock()

    def update(self, iq):
        with self.lock:
            if len(iq) < self.nfft:
                return
            fft = np.fft.fftshift(np.fft.fft(iq[:self.nfft], self.nfft))
            pwr = 20*np.log10(np.abs(fft) + 1e-12)
            self.water[:-1] = self.water[1:]
            self.water[-1] = pwr
            self.line.set_ydata(pwr)
            self.img.set_data(self.water)
            plt.pause(0.001)

# ------------------------
# Detection
# ------------------------
def detect_signal(iq):
    pwr = 10*np.log10(np.mean(np.abs(iq)**2) + 1e-12)
    return pwr

# ------------------------
# Main loop
# ------------------------
def run():
    print(f"[INFO] Starting HackRF @ {FREQ/1e6:.3f} MHz, {RATE/1e6:.2f} MS/s")
    cmd = ["hackrf_transfer", "-r", "-", "-f", str(int(FREQ)), "-s", str(int(RATE)), "-x", str(GAIN)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    live = LivePlot()
    noise_floor = -90
    events = []
    t0 = time.time()

    try:
        while True:
            raw = proc.stdout.read(CHUNK*2)
            if not raw: break
            iq = iq_from_bytes(raw)
            # Decimate for display
            disp_iq = iq[::DISPLAY_DECIM]
            live.update(disp_iq)

            pwr = detect_signal(iq)
            noise_floor = 0.98*noise_floor + 0.02*pwr
            if pwr > noise_floor + THRESH_DB:
                ts = time.strftime("%Y%m%d_%H%M%S")
                fn_base = f"{CAPTURE_DIR}/det_{ts}"
                print(f"[DETECTED] {pwr:.1f} dB (>{noise_floor+THRESH_DB:.1f}), saving...")
                save_wav(fn_base+"_am.wav", demod_am(iq, RATE))
                save_wav(fn_base+"_fm.wav", demod_fm(iq, RATE))
                save_wav(fn_base+"_ook.wav", demod_ook(iq, RATE))
                events.append({"timestamp": ts, "power_db": pwr})
                with open(f"{CAPTURE_DIR}/detections.json","w") as f:
                    json.dump(events, f, indent=2)
            # optional slow-down for CPU
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n[INFO] User stopped.")
    finally:
        proc.terminate()
        plt.ioff()
        plt.close()
        print("[INFO] Exiting cleanly.")

# ------------------------
# Entry
# ------------------------
if __name__ == "__main__":
    run()
