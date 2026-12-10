"""
PSD Dominant Frequency & Harmonics Analyzer
============================================
Reads PSD_M500.xlsx, detects dominant (especially low) frequencies,
and checks for harmonic series in the spectrum.

Requirements:
    pip install pandas openpyxl numpy scipy matplotlib
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import find_peaks
from scipy.stats import linregress
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIG  –  adjust as needed
# ─────────────────────────────────────────────
FILE_PATH = r"path\to\your\PSD_file.xlsx"

# Column names in the Excel file (set to None to auto-detect)
FREQ_COL        = None   # e.g. "Frequency" or None → first numeric col
PSD_COL         = None   # e.g. "PSD"         or None → second numeric col

# Peak detection sensitivity (lower = more peaks found)
PROMINENCE_FACTOR  = 0.05   # fraction of max PSD for peak prominence threshold
DISTANCE_HZ        = None   # minimum Hz between peaks; None = auto

# Harmonic analysis
FUND_CANDIDATES    = 5       # how many top peaks to test as fundamental
HARMONIC_TOLERANCE = 0.05    # relative tolerance: |f_n - n*f1| / (n*f1) < this

# Low-frequency region (highlighted separately)
LOW_FREQ_LIMIT     = None    # Hz; None = auto (bottom 20% of freq range)

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

def load_psd(path):
    """Load Excel and return (freq, psd) numpy arrays."""
    xl  = pd.ExcelFile(path)
    print(f"[INFO] Sheets found: {xl.sheet_names}")
    df  = pd.read_excel(path, sheet_name=0, header=None)

    # Try to locate a header row
    header_row = None
    for i, row in df.iterrows():
        vals = [str(v).strip().lower() for v in row if pd.notna(v)]
        if any(k in " ".join(vals) for k in ["freq", "hz", "psd", "power", "density"]):
            header_row = i
            break

    if header_row is not None:
        df.columns = df.iloc[header_row]
        df = df.iloc[header_row + 1:].reset_index(drop=True)
        df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    else:
        df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")

    # Pick columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        raise ValueError("Need at least 2 numeric columns (frequency, PSD).")

    global FREQ_COL, PSD_COL
    if FREQ_COL is None:
        FREQ_COL = numeric_cols[0]
    if PSD_COL is None:
        PSD_COL  = numeric_cols[1]

    print(f"[INFO] Using columns → Frequency: '{FREQ_COL}'   PSD: '{PSD_COL}'")
    freq = df[FREQ_COL].values.astype(float)
    psd  = df[PSD_COL].values.astype(float)

    # Sort by frequency
    order = np.argsort(freq)
    return freq[order], psd[order]


def detect_peaks(freq, psd, prominence_factor=0.05, distance_hz=None):
    psd_smooth = np.convolve(psd, np.ones(3)/3, mode="same")   # light smooth

    prominence = prominence_factor * np.max(psd)
    distance   = 1
    if distance_hz is not None:
        df_step  = np.median(np.diff(freq))
        distance = max(1, int(distance_hz / df_step))

    peaks, props = find_peaks(
        psd_smooth,
        prominence=prominence,
        distance=distance
    )
    # Sort by PSD value descending
    order  = np.argsort(psd[peaks])[::-1]
    return peaks[order], props


def find_harmonics(freq_peaks, freq_all, psd_all, n_candidates=5, tol=0.05):
    """
    For each candidate fundamental, test whether integer multiples (harmonics)
    exist in the peak list.  Returns list of dicts ordered by score.
    """
    results = []
    top_peaks = freq_peaks[:n_candidates]

    for f1 in top_peaks:
        n_max = int(freq_all[-1] / f1)
        found_harmonics = []
        for n in range(2, n_max + 1):
            target = n * f1
            # look for a peak near target
            diffs  = np.abs(freq_peaks - target)
            if diffs.min() / target < tol:
                idx_peak = np.argmin(diffs)
                found_harmonics.append({
                    "n":    n,
                    "expected_hz": target,
                    "found_hz":    freq_peaks[idx_peak],
                    "psd":         psd_all[np.argmin(np.abs(freq_all - freq_peaks[idx_peak]))]
                })
        results.append({
            "fundamental_hz": f1,
            "n_harmonics":    len(found_harmonics),
            "harmonics":      found_harmonics
        })

    # Sort by number of harmonics found
    results.sort(key=lambda x: x["n_harmonics"], reverse=True)
    return results


def classify_peaks(freq_peaks, psd_peaks, low_limit):
    low  = [(f, p) for f, p in zip(freq_peaks, psd_peaks) if f <= low_limit]
    high = [(f, p) for f, p in zip(freq_peaks, psd_peaks) if f >  low_limit]
    return low, high


def print_report(freq, psd, peak_idx, harmonic_results, low_limit):
    freq_peaks = freq[peak_idx]
    psd_peaks  = psd[peak_idx]
    low, high  = classify_peaks(freq_peaks, psd_peaks, low_limit)

    print("\n" + "="*65)
    print("  PSD DOMINANT FREQUENCY REPORT")
    print("="*65)
    print(f"  Frequency range : {freq[0]:.4g} – {freq[-1]:.4g} Hz")
    print(f"  Low-freq limit  : {low_limit:.4g} Hz")
    print(f"  Total peaks     : {len(peak_idx)}")
    print("-"*65)

    print("\n  ► LOW-FREQUENCY DOMINANT PEAKS")
    if low:
        for rank, (f, p) in enumerate(low, 1):
            print(f"     #{rank:2d}  f = {f:>10.4f} Hz   PSD = {p:.4e}")
    else:
        print("     (none found below the low-freq limit)")

    print("\n  ► OTHER SIGNIFICANT PEAKS")
    if high:
        for rank, (f, p) in enumerate(high[:10], 1):
            print(f"     #{rank:2d}  f = {f:>10.4f} Hz   PSD = {p:.4e}")
        if len(high) > 10:
            print(f"     … and {len(high)-10} more peak(s).")
    else:
        print("     (none above the low-freq limit)")

    print("\n  ► HARMONIC SERIES ANALYSIS")
    if harmonic_results and harmonic_results[0]["n_harmonics"] > 0:
        for r in harmonic_results:
            if r["n_harmonics"] == 0:
                continue
            f1 = r["fundamental_hz"]
            print(f"\n     Fundamental: {f1:.4f} Hz  →  {r['n_harmonics']} harmonic(s) found")
            for h in r["harmonics"]:
                err = abs(h["found_hz"] - h["expected_hz"]) / h["expected_hz"] * 100
                print(f"       n={h['n']}  expected {h['expected_hz']:.4f} Hz  "
                      f"found {h['found_hz']:.4f} Hz  (err {err:.2f}%)")
    else:
        print("     No clear harmonic series detected.")

    print("\n" + "="*65)


def _semilogy_setup(ax, low_limit=None, label_limit=None):
    """Apply log-X / linear-Y formatting to an axis."""
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda val, _: f"{val:g}")
    )
    ax.grid(True, which="major", axis="x", alpha=0.4, linestyle="-")
    ax.grid(True, which="minor", axis="x", alpha=0.15, linestyle=":")
    ax.grid(True, which="major", axis="y", alpha=0.3, linestyle="-")
    if low_limit is not None:
        lbl = label_limit if label_limit else f"{low_limit:.3g} Hz"
        ax.axvline(low_limit, color="orange", lw=1.3, ls="--",
                   label=f"Low-freq limit ({lbl})")


def plot_results(freq, psd, peak_idx, harmonic_results, low_limit, file_path):
    freq_peaks = freq[peak_idx]
    psd_peaks  = psd[peak_idx]

    # Keep only positive frequencies for log-x axis
    pos        = freq > 0
    freq_p     = freq[pos]
    psd_p      = psd[pos]
    pk_pos     = freq_peaks > 0
    fp_pos     = freq_peaks[pk_pos]
    pp_pos     = psd_peaks[pk_pos]

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("PSD Analysis — Semi-Log Scale  (log Frequency | linear PSD)",
                 fontsize=13, fontweight="bold")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.50, wspace=0.38)

    # ── Plot 1: Full spectrum — semi-log  (top, spans both columns) ────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(freq_p, psd_p, color="#2d6fa8", lw=0.9, label="PSD")
    ax1.scatter(fp_pos, pp_pos, color="red", zorder=5,
                s=55, label="Detected peaks")
    _semilogy_setup(ax1, low_limit)

    # Annotate top-5 peaks
    for f, p in zip(fp_pos[:5], pp_pos[:5]):
        ax1.annotate(f"{f:.4g} Hz", xy=(f, p),
                     xytext=(0, 9), textcoords="offset points",
                     fontsize=7.5, ha="center", color="darkred",
                     arrowprops=dict(arrowstyle="-", color="red", lw=0.6))

    ax1.set_xlabel("Frequency (Hz)  —  log scale", fontsize=9)
    ax1.set_ylabel("PSD  (linear)", fontsize=9)
    ax1.set_title("Full PSD Spectrum", fontsize=10)
    ax1.legend(fontsize=8)

    # ── Plot 2: Low-frequency zoom — semi-log ─────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    zoom_mask   = freq_p <= low_limit * 3     # show 3× the low-freq limit
    if zoom_mask.sum() > 2:
        ax2.plot(freq_p[zoom_mask], psd_p[zoom_mask],
                 color="#2d6fa8", lw=1.1)
        zp_mask = fp_pos <= low_limit * 3
        if zp_mask.sum():
            ax2.scatter(fp_pos[zp_mask], pp_pos[zp_mask],
                        color="red", zorder=5, s=65)
            for f, p in zip(fp_pos[zp_mask], pp_pos[zp_mask]):
                ax2.annotate(f"{f:.4g} Hz", xy=(f, p),
                             xytext=(0, 9), textcoords="offset points",
                             fontsize=7.5, ha="center", color="darkred")
        _semilogy_setup(ax2, low_limit)
        ax2.set_xlabel("Frequency (Hz)  —  log scale", fontsize=9)
        ax2.set_ylabel("PSD  (linear)", fontsize=9)
        ax2.set_title("Low-Frequency Region (zoom)", fontsize=10)
        ax2.legend(fontsize=8)

    # ── Plot 3: Harmonic view — semi-log ──────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(freq_p, psd_p, color="#2d6fa8", lw=0.9, alpha=0.7)
    ax3.scatter(fp_pos, pp_pos, color="red", zorder=5, s=40)
    _semilogy_setup(ax3, low_limit)

    colors_h = ["limegreen", "magenta", "darkorange", "cyan"]
    legend_added = False
    for ci, r in enumerate(harmonic_results[:4]):
        if r["n_harmonics"] == 0:
            continue
        f1    = r["fundamental_hz"]
        color = colors_h[ci % len(colors_h)]
        label = f"f₁={f1:.4g} Hz  ({r['n_harmonics']} harmonics)"
        ax3.axvline(f1, color=color, lw=1.4, ls="-", label=label, zorder=4)
        for h in r["harmonics"]:
            ax3.axvline(h["found_hz"], color=color, lw=0.9, ls="--",
                        alpha=0.75, zorder=3)
        legend_added = True

    if not legend_added:
        ax3.text(0.5, 0.5, "No harmonic series\ndetected",
                 transform=ax3.transAxes, ha="center", va="center",
                 fontsize=10, color="gray")

    ax3.set_xlabel("Frequency (Hz)  —  log scale", fontsize=9)
    ax3.set_ylabel("PSD  (linear)", fontsize=9)
    ax3.set_title("Harmonic Series Overlay", fontsize=10)
    if legend_added:
        ax3.legend(fontsize=7.5, loc="upper right")

    # Also overlay harmonics on ax1
    for ci, r in enumerate(harmonic_results[:4]):
        if r["n_harmonics"] == 0:
            continue
        f1    = r["fundamental_hz"]
        color = colors_h[ci % len(colors_h)]
        ax1.axvline(f1, color=color, lw=1.1, ls=":",
                    label=f"Harmonic f₁={f1:.4g} Hz")
        for h in r["harmonics"]:
            ax1.axvline(h["found_hz"], color=color, lw=0.7,
                        ls=":", alpha=0.6)
    ax1.legend(fontsize=7, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = file_path.replace(".xlsx", "_PSD_analysis.png")
    try:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"\n[INFO] Plot saved → {out_path}")
    except Exception as e:
        print(f"[WARN] Could not save to original folder ({e}). Saving locally.")
        fig.savefig("PSD_analysis.png", dpi=150, bbox_inches="tight")
        print("[INFO] Plot saved → PSD_analysis.png (current directory)")

    plt.show()


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    print(f"\n[INFO] Loading: {FILE_PATH}")
    freq, psd = load_psd(FILE_PATH)
    print(f"[INFO] Loaded {len(freq)} data points  |  "
          f"f_min={freq[0]:.4g} Hz   f_max={freq[-1]:.4g} Hz")

    # Auto-set low-frequency limit (bottom 20% of range)
    global LOW_FREQ_LIMIT
    if LOW_FREQ_LIMIT is None:
        LOW_FREQ_LIMIT = freq[0] + 0.20 * (freq[-1] - freq[0])
    print(f"[INFO] Low-frequency threshold set to: {LOW_FREQ_LIMIT:.4g} Hz")

    # Auto distance between peaks
    dist_hz = DISTANCE_HZ
    if dist_hz is None:
        dist_hz = (freq[-1] - freq[0]) * 0.005   # 0.5% of total range

    # ── Detect peaks
    peak_idx, _ = detect_peaks(freq, psd,
                                prominence_factor=PROMINENCE_FACTOR,
                                distance_hz=dist_hz)
    if len(peak_idx) == 0:
        print("[WARN] No peaks found. Reduce PROMINENCE_FACTOR in CONFIG.")
        return

    freq_peaks = freq[peak_idx]

    # ── Harmonic analysis
    harmonic_results = find_harmonics(
        freq_peaks, freq, psd,
        n_candidates=FUND_CANDIDATES,
        tol=HARMONIC_TOLERANCE
    )

    # ── Report
    print_report(freq, psd, peak_idx, harmonic_results, LOW_FREQ_LIMIT)

    # ── Plot
    plot_results(freq, psd, peak_idx, harmonic_results, LOW_FREQ_LIMIT, FILE_PATH)


if __name__ == "__main__":
    main()
