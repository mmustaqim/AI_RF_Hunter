# hunt_undocumented_rf.py
# Purpose: Capture IQ with HackRF (via hackrf_transfer), analyze spectrum to find undocumented/unknown signals,
# cluster transient spectral events, and attempt basic demodulation (OOK/FSK heuristics).
#
# Usage (example):
#   python hunt_undocumented_rf.py --freq 433920000 --rate 2000000 --dur 10 --out capture.iq
#
# Requirements (recommended):
#   - hackrf_transfer (CLI from libhackrf)
#   - Python packages: numpy, scipy, matplotlib, scikit-learn (scikit-learn is optional but improves clustering)
#
# Notes:
#   - The script calls hackrf_transfer to record raw interleaved int8 I/Q samples (I then Q).
#   - If hackrf_transfer is not available or you prefer to provide an existing IQ file, use --no-capture
#     and the script will skip capture and analyze the provided file.
#   - The script writes diagnostic PNG images and a JSON summary of detected events.
#
# Author: ChatGPT (GPT-5 Thinking mini)
# License: MIT-style (use at your own risk)

import argparse
import subprocess
import os
import sys
import json
import time
import math

# Try to import optional packages. We'll continue gracefully if some are missing.
try:
    import numpy as np
except Exception as e:
    print("ERROR: numpy is required. Install with `pip install numpy`.", file=sys.stderr)
    raise

try:
    from scipy import signal
except Exception as e:
    print("WARNING: scipy not found. Some signal processing features will be limited.", file=sys.stderr)
    signal = None

try:
    import matplotlib.pyplot as plt
except Exception as e:
    print("WARNING: matplotlib not found. Plotting will be disabled.", file=sys.stderr)
    plt = None

# sklearn is optional; used for DBSCAN clustering of events.
have_sklearn = True
try:
    from sklearn.cluster import DBSCAN
except Exception:
    have_sklearn = False
    DBSCAN = None
    print("INFO: scikit-learn not found. Falling back to simple threshold clustering.", file=sys.stderr)


def run_hackrf_capture(freq_hz, samp_rate, duration_s, out_file, gain=20):
    """Call hackrf_transfer to capture raw int8 IQ interleaved samples to out_file."""
    # compute number of samples hackrf_transfer expects as bytes; hackrf_transfer uses -n for number of samples.
    # But easiest: use -r out_file -f freq -s samp_rate -n (duration*samprate)
    num_samples = int(samp_rate * duration_s)
    cmd = [
        "hackrf_transfer",
        "-r", out_file,
        "-f", str(int(freq_hz)),
        "-s", str(int(samp_rate)),
        "-n", str(num_samples),
        "-x", str(int(gain)),
        "-a", "1",
    ]
    print("Running capture command:", " ".join(cmd))
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        print("hackrf_transfer failed:", e, file=sys.stderr)
        raise
    return out_file


def read_iq_file_i8(filename):
    """Read interleaved int8 IQ file produced by hackrf_transfer (I,Q,I,Q,...).
    Returns complex64 numpy array normalized to [-1,1]."""
    filesize = os.path.getsize(filename)
    if filesize % 2 != 0:
        print("Warning: file size is odd; last byte will be ignored.")
    raw = np.fromfile(filename, dtype=np.int8)
    if raw.size % 2 != 0:
        raw = raw[:-1]
    I = raw[0::2].astype(np.float32)
    Q = raw[1::2].astype(np.float32)
    # normalize from int8 (-128..127) to float roughly in [-1,1]
    I /= 128.0
    Q /= 128.0
    iq = I + 1j * Q
    return iq


def compute_spectrogram(iq, samp_rate, nperseg=2048, noverlap=1024):
    """Compute power spectrogram (dB) and return (frequencies, times, Sxx_db)."""
    if signal is None:
        raise RuntimeError("scipy.signal required for spectrogram computation.")
    # Use scipy.signal.spectrogram on complex input: it will compute one-sided if real;
    # for complex signals use 'centered' FFT via detrending None and window.
    f, t, Sxx = signal.spectrogram(iq, fs=samp_rate, window='hann',
                                   nperseg=nperseg, noverlap=noverlap, mode='complex')
    # Convert to power spectral density (magnitude squared)
    power = np.abs(Sxx) ** 2
    # convert to dB scale with floor
    eps = 1e-12
    Sxx_db = 10 * np.log10(power + eps)
    return f, t, Sxx_db


def detect_peaks_spectrogram(f, t, Sxx_db, threshold_db_above_median=8.0, min_duration_s=0.001, samp_rate=None):
    """Detect spectral peaks in spectrogram by thresholding relative to median and grouping contiguous bins into events.
    Returns list of events: dict with center_freq, start_time, end_time, bandwidth_hz, peak_db, coords list of (time_idx, freq_idx)."""
    median_db = np.median(Sxx_db)
    thresh = median_db + threshold_db_above_median
    mask = Sxx_db > thresh
    events = []
    # We'll find connected components in the 2D boolean mask. Simpler approach: iterate over time slices and find freq clusters.
    time_bins, freq_bins = Sxx_db.shape[1], Sxx_db.shape[0]
    visited = np.zeros_like(mask, dtype=bool)
    for ti in range(time_bins):
        active_freqs = np.where(mask[:, ti])[0]
        if active_freqs.size == 0:
            continue
        # group adjacent freq bins as one chunk
        groups = np.split(active_freqs, np.where(np.diff(active_freqs) != 1)[0] + 1)
        for g in groups:
            if len(g) == 0:
                continue
            # expand in time: include adjacent time bins that have overlap of freq bins
            coords = [(ti, idx) for idx in g.tolist()]
            # grow forward/backward
            for dt in [1, -1]:
                cur_t = ti + dt
                while 0 <= cur_t < time_bins:
                    freq_idxs = np.where(mask[:, cur_t])[0]
                    if freq_idxs.size == 0:
                        break
                    # check intersection with group's frequency range
                    if (freq_idxs.min() <= g.max()) and (freq_idxs.max() >= g.min()):
                        # include overlap
                        overlap = np.intersect1d(freq_idxs, np.arange(g.min(), g.max() + 1))
                        if overlap.size == 0:
                            break
                        coords += [(cur_t, int(x)) for x in overlap.tolist()]
                        cur_t += dt
                    else:
                        break
            # build event from coords
            coords = list(set(coords))
            times = [t[c[0]] for c in coords]
            freqs = [f[c[1]] for c in coords]
            duration = max(times) - min(times) if len(times) > 1 else 0.0
            if duration < min_duration_s:
                # optional: skip very short events
                pass
            peak_db = float(np.max([Sxx_db[c[1], c[0]] for c in coords]))
            center_freq = float(np.mean(freqs))
            bw = float(np.max(freqs) - np.min(freqs))
            event = {
                "center_freq": center_freq,
                "start_time": float(min(times)),
                "end_time": float(max(times)),
                "bandwidth_hz": bw,
                "peak_db": peak_db,
                "coords": coords
            }
            events.append(event)
    # merge overlapping events (by time/freq proximity)
    # simple merge: if centers within bandwidth+time tolerance, merge
    merged = []
    for ev in events:
        merged_flag = False
        for m in merged:
            if abs(ev["center_freq"] - m["center_freq"]) < max(ev["bandwidth_hz"], m["bandwidth_hz"]) * 1.5 and \
               not (ev["end_time"] < m["start_time"] or ev["start_time"] > m["end_time"]):
                # merge
                m["start_time"] = min(m["start_time"], ev["start_time"])
                m["end_time"] = max(m["end_time"], ev["end_time"])
                m["bandwidth_hz"] = max(m["bandwidth_hz"], ev["bandwidth_hz"])
                m["peak_db"] = max(m["peak_db"], ev["peak_db"])
                m["coords"].extend(ev["coords"])
                merged_flag = True
                break
        if not merged_flag:
            merged.append(ev)
    # tidy coords unique
    for m in merged:
        m["coords"] = list(set(m["coords"]))
    return merged


def cluster_events_dbscan(events):
    """Cluster detected events by (center_freq, center_time) using DBSCAN if available."""
    if not have_sklearn:
        return events  # nothing to do
    X = []
    for ev in events:
        center_time = 0.5 * (ev["start_time"] + ev["end_time"])
        X.append([ev["center_freq"], center_time])
    if len(X) == 0:
        return events
    X = np.array(X)
    # eps: choose in Hz-t seconds; scale time to Hz by multiplying by (samp_rate?) We'll choose eps heuristically.
    db = DBSCAN(eps=2000, min_samples=1).fit(X)
    labels = db.labels_
    clustered = {}
    for label, ev in zip(labels, events):
        clustered.setdefault(int(label), []).append(ev)
    merged_clusters = []
    for k, evs in clustered.items():
        center_freq = np.mean([e["center_freq"] for e in evs])
        start_time = min([e["start_time"] for e in evs])
        end_time = max([e["end_time"] for e in evs])
        bandwidth = max([e["bandwidth_hz"] for e in evs])
        peak_db = max([e["peak_db"] for e in evs])
        merged_clusters.append({
            "cluster_id": int(k),
            "center_freq": float(center_freq),
            "start_time": float(start_time),
            "end_time": float(end_time),
            "bandwidth_hz": float(bandwidth),
            "peak_db": float(peak_db),
            "members": evs
        })
    return merged_clusters


def extract_band(iq, samp_rate, center_freq_offset_hz, bandwidth_hz):
    """Shift IQ to baseband at offset center_freq_offset_hz and low-pass filter to bandwidth_hz.
    This assumes the IQ provided is centered at the tuned frequency (i.e., zero-IF)."""
    N = len(iq)
    t = np.arange(N) / float(samp_rate)
    # frequency shift
    lo = np.exp(-2j * np.pi * center_freq_offset_hz * t)
    shifted = iq * lo
    # lowpass via FFT windowing
    # compute FFT, zero out bins outside ±bandwidth/2
    X = np.fft.fftshift(np.fft.fft(shifted))
    freqs = np.fft.fftshift(np.fft.fftfreq(N, 1.0 / samp_rate))
    mask = np.abs(freqs) <= (bandwidth_hz / 2.0)
    X_filtered = X * mask
    filt = np.fft.ifft(np.fft.ifftshift(X_filtered))
    return filt


def demod_ook(iq_segment, samp_rate):
    """Heuristic OOK demod: envelope detection and threshold crossing -> bit stream"""
    # envelope via magnitude and lowpass smoothing
    env = np.abs(iq_segment)
    # lowpass with simple moving average
    win = int(max(1, samp_rate // 1000))  # ~1 ms smoothing window
    if win > 1:
        env = np.convolve(env, np.ones(win) / win, mode='same')
    thresh = np.median(env) + (np.max(env) - np.median(env)) * 0.25
    bits = (env > thresh).astype(int)
    # simple run-length encode to estimate bit durations and return a heuristic bitstring
    # compress consecutive identical bits into durations, then map durations to bits by majority
    # This is only heuristic; real demod requires symbol sync.
    runs = []
    if bits.size == 0:
        return {"bitstream": "", "notes": "empty segment"}
    cur = bits[0]
    count = 1
    for b in bits[1:]:
        if b == cur:
            count += 1
        else:
            runs.append((cur, count))
            cur = b
            count = 1
    runs.append((cur, count))
    # Normalize durations to shortest > 0 as single symbol unit
    durations = [r[1] for r in runs]
    min_d = min(durations) if durations else 1
    bitstream = ""
    for val, dur in runs:
        repeats = int(round(dur / float(min_d)))
        bitstream += str(int(val)) * max(1, repeats)
    return {"bitstream": bitstream, "notes": f"runs={len(runs)}, min_unit={min_d}"}


def demod_fsk(iq_segment, samp_rate):
    """Heuristic FSK demod: estimate instantaneous frequency and look for two or more clusters.
    Returns approximate bit transitions by thresholding instantaneous frequency around cluster centers."""
    # instantaneous phase derivative
    phase = np.angle(iq_segment)
    # unwrap and differentiate
    unp = np.unwrap(phase)
    inst_freq = np.diff(unp) / (2.0 * np.pi) * samp_rate
    # pad to same length as iq_segment
    inst_freq = np.concatenate(([inst_freq[0]], inst_freq))
    if len(inst_freq) == 0:
        return {"bits": "", "notes": "no data"}
    # cluster frequencies by simple k-means-like splitting into 2 clusters using means
    # We'll try two clusters: low and high
    f_low = np.percentile(inst_freq, 25)
    f_high = np.percentile(inst_freq, 75)
    center_low = f_low
    center_high = f_high
    # classify each sample to nearest center iteratively a few times
    for _ in range(5):
        mask = np.abs(inst_freq - center_low) < np.abs(inst_freq - center_high)
        if np.sum(mask) > 0:
            center_low = np.mean(inst_freq[mask])
        if np.sum(~mask) > 0:
            center_high = np.mean(inst_freq[~mask])
    bits = (np.abs(inst_freq - center_high) < np.abs(inst_freq - center_low)).astype(int)
    # compress bits
    bit_runs = []
    if bits.size == 0:
        return {"bits": "", "notes": "empty"}
    cur = bits[0]
    count = 1
    for b in bits[1:]:
        if b == cur:
            count += 1
        else:
            bit_runs.append((cur, count))
            cur = b
            count = 1
    bit_runs.append((cur, count))
    bitstream = "".join(str(int(b)) * 1 for b, _ in bit_runs)
    return {"bits": bitstream, "notes": f"centers={center_low:.1f},{center_high:.1f}"}


def save_summary_json(filename, summary):
    with open(filename, "w") as f:
        json.dump(summary, f, indent=2)


def plot_spectrogram_and_events(f, t, Sxx_db, events, out_png):
    if plt is None:
        print("Plotting disabled (matplotlib not available).")
        return
    plt.figure(figsize=(10, 6))
    plt.pcolormesh(t, f, Sxx_db, shading='auto')
    plt.ylabel('Freq (Hz) relative to center')
    plt.xlabel('Time (s)')
    plt.title('Spectrogram (dB)')
    # overlay event boxes
    for ev in events:
        start = ev.get("start_time", 0)
        end = ev.get("end_time", 0)
        cf = ev.get("center_freq", 0)
        bw = ev.get("bandwidth_hz", 0)
        plt.gca().add_patch(plt.Rectangle((start, cf - bw / 2.0), end - start, bw, fill=False, linewidth=1.5))
        plt.text(start, cf, f"{cf/1e6:.6f}MHz", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png)
    print("Saved spectrogram plot to", out_png)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Hunt undocumented RF protocols with HackRF and heuristic AI.")
    parser.add_argument("--freq", type=float, required=True, help="Center frequency in Hz (e.g., 433920000)")
    parser.add_argument("--rate", type=float, default=2e6, help="Sample rate in samples/sec (e.g., 2000000)")
    parser.add_argument("--dur", type=float, default=5.0, help="Duration to capture in seconds")
    parser.add_argument("--out", type=str, default="capture.iq", help="Output raw IQ filename (int8 interleaved)")
    parser.add_argument("--no-capture", action="store_true", help="Skip capture; analyze existing --out file")
    parser.add_argument("--gain", type=int, default=20, help="RX gain (hackrf_transfer -x)")
    parser.add_argument("--nperseg", type=int, default=2048, help="Spectrogram nperseg (FFT size)")
    parser.add_argument("--threshold_db", type=float, default=8.0, help="dB above median to call a detection")
    parser.add_argument("--save-json", type=str, default="hunt_summary.json", help="Summary JSON filename")
    args = parser.parse_args()

    if not args.no_capture:
        print(f"Capturing {args.dur}s at {args.freq} Hz, sample rate {args.rate} S/s to {args.out}")
        try:
            run_hackrf_capture(args.freq, args.rate, args.dur, args.out, gain=args.gain)
        except Exception as e:
            print("Capture failed:", e, file=sys.stderr)
            print("You can retry with --no-capture if you already have a file to analyze.", file=sys.stderr)
            sys.exit(1)
    else:
        if not os.path.exists(args.out):
            print("File not found:", args.out, file=sys.stderr)
            sys.exit(1)
    print("Reading IQ file...")
    iq = read_iq_file_i8(args.out)
    print("Total samples:", iq.size)
    # compute spectrogram
    f, t, Sxx_db = compute_spectrogram(iq, args.rate, nperseg=args.nperseg, noverlap=int(args.nperseg/2))
    # adjust frequency axis to Hz relative to center (scipy returned bins in Hz)
    # detect peaks/events
    events = detect_peaks_spectrogram(f, t, Sxx_db, threshold_db_above_median=args.threshold_db, min_duration_s=0.0001, samp_rate=args.rate)
    print(f"Detected {len(events)} raw events. Running clustering...")
    clusters = cluster_events_dbscan(events)
    print(f"Reduced to {len(clusters)} clusters (if DBSCAN available).")

    # Attempt demodulation for each cluster by extracting a band around cluster center and running heuristics
    analysis_results = []
    for i, cl in enumerate(clusters):
        center_freq = cl["center_freq"]
        bw = max(200.0, cl.get("bandwidth_hz", 1000.0))  # ensure some bandwidth
        # Map center_freq (relative to spectrogram) to frequency offset in Hz: f array units are Hz relative to center
        cf_offset = center_freq  # since f is relative to center, that's the offset in Hz
        # extract full-time region for the cluster: convert times to sample indices
        start_sample = int(max(0, cl["start_time"] * args.rate))
        end_sample = int(min(iq.size, cl["end_time"] * args.rate))
        if end_sample <= start_sample:
            start_sample = 0
            end_sample = min(len(iq), int(args.rate * args.dur))
        seg = iq[start_sample:end_sample]
        if seg.size == 0:
            notes = "empty segment, skipping"
            analysis_results.append({"cluster": i, "notes": notes})
            continue
        try:
            band = extract_band(seg, args.rate, cf_offset, bw)
        except Exception as e:
            band = seg
        ook = demod_ook(band, args.rate)
        fsk = demod_fsk(band, args.rate)
        analysis_results.append({
            "cluster": i,
            "center_freq": center_freq,
            "bandwidth_hz": bw,
            "start_time": cl["start_time"],
            "end_time": cl["end_time"],
            "peak_db": cl["peak_db"],
            "ook": ook,
            "fsk": fsk,
        })

    summary = {
        "capture_file": args.out,
        "center_tuned_hz": args.freq,
        "sample_rate": args.rate,
        "duration_s": args.dur,
        "detected_clusters": analysis_results,
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        }
    }
    save_summary_json(args.save_json, summary)
    print("Saved summary to", args.save_json)
    # plotting
    plot_spectrogram_and_events(f, t, Sxx_db, events, out_png="spectrogram_events.png")
    # save small per-cluster plots
    if plt is not None:
        for ar in analysis_results:
            try:
                i = ar["cluster"]
                plt.figure(figsize=(8, 2.5))
                start = max(0, int(ar["start_time"] * args.rate))
                end = min(len(iq), int(ar["end_time"] * args.rate))
                snippet = iq[start:end]
                if snippet.size == 0:
                    continue
                times = np.arange(snippet.size) / float(args.rate)
                plt.plot(times, np.abs(snippet))
                plt.xlabel("Time (s)")
                plt.ylabel("Amplitude")
                plt.title(f"Cluster {i} amplitude (heuristic)")
                fname = f"cluster_{i}_amp.png"
                plt.tight_layout()
                plt.savefig(fname)
                plt.close()
                print("Saved", fname)
            except Exception as e:
                print("Plot cluster failed:", e, file=sys.stderr)

    print("Done. Summary saved and plots generated (if matplotlib available).")


if __name__ == "__main__":
    main()
