# hunt_undocumented_rf_ai.py
# Hunting Undocumented RF Protocols with SDR & AI (HackRF)
# Live spectrum + waterfall + event detection
#
# Usage example:
#   python hunt_undocumented_rf_ai.py --freq 433920000 --rate 2000000 --dur 10
#
# Requirements: hackrf_transfer, numpy, scipy, matplotlib, scikit-learn

import argparse, subprocess, numpy as np, matplotlib.pyplot as plt, time, json, os
from scipy import signal
from matplotlib.animation import FuncAnimation
from sklearn.cluster import DBSCAN

def run_live_capture(freq, samp_rate, duration, gain, outfile):
    """Stream HackRF samples to stdout and save simultaneously"""
    cmd = [
        "hackrf_transfer",
        "-r", "-",               # raw to stdout
        "-f", str(int(freq)),
        "-s", str(int(samp_rate)),
        "-x", str(int(gain)),
        "-a", "1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    chunk_size = 4096 * 2
    start = time.time()
    saved = open(outfile, "wb")

    iq_buffer = []

    try:
        while time.time() - start < duration:
            raw = proc.stdout.read(chunk_size)
            if len(raw) < chunk_size:
                break
            saved.write(raw)
            iq = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
            iq = iq[0::2] + 1j * iq[1::2]
            iq /= 128.0
            iq_buffer.append(iq)
            yield iq
    finally:
        saved.close()
        proc.terminate()
        proc.wait()

    return np.concatenate(iq_buffer)

def live_plot_and_capture(freq, samp_rate, duration, gain, outfile):
    """Live FFT + waterfall + capture"""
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

    stream = run_live_capture(freq, samp_rate, duration, gain, outfile)
    iq_accum = []

    def update(_):
        try:
            iq = next(stream)
        except StopIteration:
            plt.close(fig)
            return spectrum_line,
        spec = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(iq, nfft))) + 1e-12)
        spectrum_line.set_ydata(spec)
        waterfall[:-1] = waterfall[1:]
        waterfall[-1, :] = spec
        iq_accum.append(iq)
        img.set_data(waterfall)
        return spectrum_line, img

    ani = FuncAnimation(fig, update, interval=50, blit=False)
    plt.show()
    print("Capture complete.")
    return np.concatenate(iq_accum)

def detect_events(iq, samp_rate, threshold_db=8.0, save_json="hunt_summary.json"):
    """Spectral event detection + clustering"""
    print("Analyzing spectrum for hidden signals...")
    f, t, Sxx = signal.spectrogram(iq, fs=samp_rate, nperseg=2048, noverlap=1024)
    power_db = 10 * np.log10(Sxx + 1e-12)
    mean_floor = np.median(power_db)
    mask = power_db > (mean_floor + threshold_db)

    event_coords = np.column_stack(np.nonzero(mask))
    if len(event_coords) == 0:
        print("No events found.")
        return []

    clustering = DBSCAN(eps=3, min_samples=5).fit(event_coords)
    labels = clustering.labels_
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"Detected {n_clusters} candidate signals.")

    results = []
    for cid in set(labels):
        if cid == -1: continue
        idxs = event_coords[labels == cid]
        tf = f[idxs[:, 0]]
        tt = t[idxs[:, 1]]
        results.append({
            "cluster": int(cid),
            "freq_range": [float(tf.min()), float(tf.max())],
            "time_range": [float(tt.min()), float(tt.max())],
        })

    plt.figure(figsize=(10, 6))
    plt.imshow(power_db, aspect='auto', origin='lower',
               extent=[t.min(), t.max(), f.min()/1e6, f.max()/1e6], cmap='viridis')
    plt.title("Detected Undocumented RF Events")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (MHz)")
    for r in results:
        plt.hlines(np.mean(r["freq_range"])/1e6, r["time_range"][0], r["time_range"][1],
                   colors='red', lw=2)
    plt.colorbar(label="Power (dB)")
    plt.savefig("spectrum_events.png", dpi=150)
    plt.close()

    with open(save_json, "w") as fjson:
        json.dump(results, fjson, indent=2)

    print(f"Saved event summary to {save_json}")
    return results

def main():
    parser = argparse.ArgumentParser(description="Hunt Undocumented RF Protocols with SDR & AI")
    parser.add_argument("--freq", type=float, required=True, help="Center frequency in Hz")
    parser.add_argument("--rate", type=float, default=2e6, help="Sample rate")
    parser.add_argument("--dur", type=float, default=10.0, help="Capture duration (s)")
    parser.add_argument("--gain", type=int, default=20, help="Gain (dB)")
    parser.add_argument("--threshold_db", type=float, default=8.0, help="Detection threshold (dB above noise)")
    parser.add_argument("--out", type=str, default="capture.iq", help="Output IQ file")
    args = parser.parse_args()

    iq = live_plot_and_capture(args.freq, args.rate, args.dur, args.gain, args.out)
    detect_events(iq, args.rate, threshold_db=args.threshold_db)

if __name__ == "__main__":
    main()
