# hunt_undocumented_rf_live.py
# HackRF live spectrum and waterfall analyzer with post-capture event detection
# Requires: hackrf_transfer, numpy, scipy, matplotlib
#
# Run example:
#   python hunt_undocumented_rf_live.py --freq 433920000 --rate 2000000 --dur 10
#
# It displays a real-time FFT (spectrum) and scrolling waterfall while capturing.

import argparse, subprocess, numpy as np, matplotlib.pyplot as plt, sys, time, os
from scipy import signal
from matplotlib.animation import FuncAnimation

def run_live_capture(freq, samp_rate, duration, gain):
    """Run hackrf_transfer in stdout pipe mode (-r -) and yield IQ chunks"""
    cmd = [
        "hackrf_transfer",
        "-r", "-",  # output to stdout
        "-f", str(int(freq)),
        "-s", str(int(samp_rate)),
        "-x", str(int(gain)),
        "-a", "1",
    ]
    print("Starting HackRF stream:", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    chunk_size = 4096 * 2  # I+Q int8 pairs
    start = time.time()
    try:
        while time.time() - start < duration:
            raw = proc.stdout.read(chunk_size)
            if len(raw) < chunk_size:
                break
            iq = np.frombuffer(raw, dtype=np.int8)
            if iq.size < 2: 
                continue
            iq = iq.astype(np.float32).view(np.complex64)
            iq = (iq.real + 1j * iq.imag) / 128.0
            yield iq
    finally:
        proc.terminate()
        proc.wait()

def live_plot(freq, samp_rate, duration, gain):
    """Show live FFT and waterfall using matplotlib animation"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
    plt.subplots_adjust(hspace=0.3)

    nfft = 2048
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / samp_rate))
    spectrum_line, = ax1.plot(freqs / 1e6, np.zeros_like(freqs), lw=1)
    ax1.set_xlim(freqs[0] / 1e6, freqs[-1] / 1e6)
    ax1.set_ylim(-120, 0)
    ax1.set_xlabel("Frequency (MHz, relative)")
    ax1.set_ylabel("Power (dB)")
    ax1.set_title("Live Spectrum")

    # waterfall buffer
    n_water = 200
    waterfall = np.zeros((n_water, nfft))
    img = ax2.imshow(
        waterfall,
        extent=[freqs[0] / 1e6, freqs[-1] / 1e6, 0, n_water],
        aspect='auto',
        origin='lower',
        cmap='viridis',
        vmin=-120, vmax=0
    )
    ax2.set_title("Waterfall (scrolling spectrogram)")
    ax2.set_xlabel("Frequency (MHz, relative)")
    ax2.set_ylabel("Time (frames)")

    stream = run_live_capture(freq, samp_rate, duration, gain)

    def update(_):
        try:
            iq = next(stream)
        except StopIteration:
            plt.close(fig)
            return spectrum_line,
        spec = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(iq, nfft))) + 1e-12)
        spectrum_line.set_ydata(spec)
        # update waterfall
        waterfall[:-1] = waterfall[1:]
        waterfall[-1, :] = spec
        img.set_data(waterfall)
        return spectrum_line, img

    ani = FuncAnimation(fig, update, interval=50, blit=False)
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="HackRF live spectrum + waterfall analyzer")
    parser.add_argument("--freq", type=float, required=True, help="Center frequency in Hz")
    parser.add_argument("--rate", type=float, default=2e6, help="Sample rate (S/s)")
    parser.add_argument("--dur", type=float, default=10.0, help="Duration (s)")
    parser.add_argument("--gain", type=int, default=20, help="Gain (dB)")
    args = parser.parse_args()

    live_plot(args.freq, args.rate, args.dur, args.gain)
    print("Capture complete.")

if __name__ == "__main__":
    main()
