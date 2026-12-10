"""
Continuous wavelet transform (CWT) scalogram of a time signal.

Input: a CSV file whose first two columns are time [s] and a signal,
for example the pressure at a monitor point in the CFD model.
Output: a time-frequency plot (complex Morlet wavelet) showing when
oscillations at each frequency appear, e.g. during geyser boiling.

Usage:
    python wavelet_scalogram.py <signal.csv> [--max-scale 200] [--wavelet cmor1.5-1.0] [--save plot.png]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt


def load_signal(path):
    """Read the first two columns (time, signal) and drop non-numeric rows such as headers."""
    df = pd.read_csv(path, header=None, usecols=[0, 1], names=["Time", "Signal"])
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    return df["Time"].to_numpy(), df["Signal"].to_numpy()


def main():
    parser = argparse.ArgumentParser(description="Plot a CWT scalogram of a time signal.")
    parser.add_argument("csv", help="CSV file with time in column 1 and the signal in column 2")
    parser.add_argument("--max-scale", type=float, default=200,
                        help="largest wavelet scale; lowest frequency = 1 / (max_scale x time step)")
    parser.add_argument("--wavelet", default="cmor1.5-1.0", help="PyWavelets wavelet name")
    parser.add_argument("--save", help="save the figure to this file instead of showing it")
    args = parser.parse_args()

    time, signal = load_signal(args.csv)
    # Remove the mean: a large constant offset (e.g. absolute pressure) creates strong edge
    # artefacts at the start and end of the record that hide the real oscillations.
    signal = signal - signal.mean()
    # Log-spaced scales give even resolution on the log-frequency axis. Scale 2 is the
    # Nyquist frequency for this wavelet (centre frequency 1.0), so smaller scales add nothing.
    scales = np.geomspace(2, args.max_scale, 150)
    sampling_period = np.mean(np.diff(time))  # mean time between samples

    coefficients, frequencies = pywt.cwt(signal, scales, args.wavelet, sampling_period=sampling_period)

    # Frequency is proportional to 1/scale, so the rows are NOT evenly spaced in frequency.
    # pcolormesh places each row at its true frequency (imshow with a linear extent would not).
    plt.figure(figsize=(12, 6))
    plt.pcolormesh(time, frequencies, np.abs(coefficients), shading="auto", cmap="jet")
    plt.yscale("log")
    plt.colorbar(label="Magnitude")
    plt.ylabel("Frequency [Hz]")
    plt.xlabel("Time [s]")
    plt.title("Wavelet Scalogram (CWT)")
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=200)
        print(f"Saved: {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
