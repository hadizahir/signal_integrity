"""
Play with the FFT of a sampled sine wave.

Signal:   x[n] = sin(w * t_n),   w = 2*pi*f,   T = 1/f
Sampling: N samples spread over a record of length alpha * T:
              t_n = n * dt,   dt = alpha * T / N,   n = 0 .. N-1

Two knobs:
    N      - data length (number of samples)
    alpha  - record length in periods (alpha = 1.0 means exactly one period)

What to look for:
    * integer alpha  -> the sine lands exactly on one bin: one clean line,
                        correct amplitude, nothing else (no leakage)
    * non-integer    -> the record does not join up with itself when the
                        FFT repeats it, so energy leaks into many bins and
                        the peak amplitude reads too low
    * larger N at fixed alpha only raises the sample rate (more bins up to
      a higher Nyquist frequency); it does NOT make the bins finer
    * larger alpha (longer record) makes the bins finer: spacing = f / alpha

Examples:
    python sine_fft_playground.py
    python sine_fft_playground.py --N 64 --alpha 1 1.3 2.5
    python sine_fft_playground.py --N 256 --alpha 10.5 --window hann
    python sine_fft_playground.py --alpha 3 3.5 --db --save leakage.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from fft_from_scratch import hann, single_sided_amplitude


def analyse(N, alpha, f, amplitude, window, max_harmonic):
    """Sample the sine, take the FFT, and return everything needed to plot."""
    T = 1 / f
    dt = alpha * T / N                       # sampling interval
    t = np.arange(N) * dt                    # sample times t_n
    x = amplitude * np.sin(2 * np.pi * f * t)

    w = hann(N) if window == "hann" else None
    freqs, amp = single_sided_amplitude(x, dt, w)

    fs = 1 / dt
    df = 1 / (N * dt)                        # = f / alpha
    k_peak = int(np.argmax(amp))
    summary = (
        f"N={N}, alpha={alpha:g}: fs={fs/f:.1f}·f, bin spacing={df/f:.3f}·f, "
        f"peak {amp[k_peak]:.3f} at {freqs[k_peak]/f:.3f}·f (true {amplitude:g} at 1·f)"
    )
    if N / alpha <= 2:
        summary += "  !! fewer than 2 samples per period: aliasing"
    return t, x, freqs, amp, summary, max_harmonic * f


def main():
    p = argparse.ArgumentParser(description="FFT of a sampled sine, written from scratch.")
    p.add_argument("--N", type=int, default=64, help="number of samples (data length)")
    p.add_argument("--alpha", type=float, nargs="+", default=[1.0, 1.3],
                   help="record length in periods; give several to compare")
    p.add_argument("--freq", type=float, default=1.0, help="sine frequency f (any unit)")
    p.add_argument("--amp", type=float, default=1.0, help="sine amplitude")
    p.add_argument("--window", choices=["none", "hann"], default="none")
    p.add_argument("--db", action="store_true", help="plot amplitude in dB")
    p.add_argument("--fmax", type=float, default=5.0, help="show spectrum up to fmax·f")
    p.add_argument("--save", help="save the figure to this file instead of showing it")
    args = p.parse_args()

    rows = len(args.alpha)
    fig, axs = plt.subplots(rows, 2, figsize=(11, 3.2 * rows), squeeze=False)

    for i, alpha in enumerate(args.alpha):
        t, x, freqs, amp, summary, fmax = analyse(
            args.N, alpha, args.freq, args.amp, args.window, args.fmax)
        print(summary)

        # --- left: the samples the FFT actually sees, plus the true sine ---
        ax = axs[i, 0]
        t_fine = np.linspace(0, alpha / args.freq, 2000)
        ax.plot(t_fine * args.freq, args.amp * np.sin(2 * np.pi * args.freq * t_fine),
                color="#B4B2A9", lw=1, label="sin(ωt)")
        ax.plot(t * args.freq, x, "o", ms=3, color="#185FA5", label=f"{args.N} samples")
        ax.set_xlabel("t / T (periods)")
        ax.set_title(f"Record: α = {alpha:g} periods, N = {args.N}")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)

        # --- right: the amplitude spectrum ---
        ax = axs[i, 1]
        m = freqs <= fmax
        y = 20 * np.log10(np.maximum(amp[m], 1e-12)) if args.db else amp[m]
        ax.stem(freqs[m] / args.freq, y, linefmt="#D85A30", markerfmt="o", basefmt=" ",
                bottom=-80 if args.db else 0)   # in dB, stems start at the floor
        ax.axvline(1, color="#0F6E56", ls="--", lw=1, label="true frequency")
        ax.set_xlabel("f / f_sine")
        ax.set_ylabel("Amplitude (dB)" if args.db else "Amplitude")
        if args.db:
            ax.set_ylim(-80, 5)
        win_label = "Hann window" if args.window == "hann" else "no window"
        ax.set_title(f"FFT ({win_label}), bin spacing = f/{alpha:g}")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=130)
        print(f"Saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
