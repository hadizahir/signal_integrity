"""
Build a 50 % duty-cycle square wave from its harmonics (inverse Fourier
transform done "by hand", as described by Bogatin), then give every
harmonic a random Gaussian phase and see what happens.

The ideal square wave (amplitude +-1, period T = 1/f) is

    x(t) = sum over odd n of  (4 / (n*pi)) * sin(2*pi*n*f*t + phi_n)

with phi_n = 0 for every harmonic. Even harmonics are zero for a 50 %
duty cycle. Here each phi_n is drawn from a Gaussian distribution with
standard deviation sigma (in degrees).

The script makes two figures:

1. Build-up: the waveform after adding 1, 2, 3, ... harmonics, starting
   at the low-frequency end, like Bogatin's Figure 2-7.
2. Random phases: for each sigma, the time waveform, the random phases
   that were used, and the amplitude spectrum computed with our own FFT.
   The amplitudes stay identical; only the shape in time changes.

Examples:
    python square_from_harmonics.py
    python square_from_harmonics.py --harmonics 25 --sigma 0 5 20 60 180
    python square_from_harmonics.py --seed 7 --save square
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from fft_from_scratch import single_sided_amplitude


def ordinal(k):
    """1 -> '1st', 3 -> '3rd', 11 -> '11th', 23 -> '23rd'."""
    if 10 <= k % 100 <= 20:
        return f"{k}th"
    return f"{k}" + {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")


def harmonic_table(n_harmonics):
    """Harmonic numbers n (odd only) and their amplitudes 4/(n*pi)."""
    n = np.arange(1, 2 * n_harmonics, 2)          # 1, 3, 5, ... (n_harmonics terms)
    b = 4 / (n * np.pi)
    return n, b


def synthesize(t, f, n, b, phases):
    """
    Inverse Fourier transform by hand: turn each frequency component into its
    sine wave and add them all up at every time point.
    """
    x = np.zeros_like(t)
    for n_k, b_k, phi_k in zip(n, b, phases):     # low-frequency end first
        x += b_k * np.sin(2 * np.pi * n_k * f * t + phi_k)
    return x


def main():
    p = argparse.ArgumentParser(description="Square wave from harmonics with random phases.")
    p.add_argument("--freq", type=float, default=1.0, help="square-wave frequency f")
    p.add_argument("--harmonics", type=int, default=15,
                   help="number of odd harmonics to add (1, 3, 5, ...)")
    p.add_argument("--sigma", type=float, nargs="+", default=[0, 10, 30, 90],
                   help="standard deviation of the random phase in degrees; give several")
    p.add_argument("--periods", type=float, default=2.0, help="periods to plot")
    p.add_argument("--seed", type=int, default=1, help="random seed (same seed = same phases)")
    p.add_argument("--save", help="file prefix; saves <prefix>_buildup.png and <prefix>_phases.png")
    args = p.parse_args()

    f, T = args.freq, 1 / args.freq
    n, b = harmonic_table(args.harmonics)
    t = np.linspace(0, args.periods * T, 4000)
    ideal_square = np.sign(np.sin(2 * np.pi * f * t))        # reference only

    # ---------- Figure 1: build-up, harmonic by harmonic (zero phases) ----------
    steps = sorted({1, 2, 3, 5, args.harmonics})
    fig1, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(t / T, ideal_square, color="#D3D1C7", lw=2, label="ideal square wave")
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(steps)))
    for c, k in zip(colors, steps):
        x = synthesize(t, f, n[:k], b[:k], np.zeros(k))
        ax.plot(t / T, x, color=c, lw=1.3, label=f"up to {ordinal(n[k-1])} harmonic ({k} terms)")
    ax.set_xlabel("t / T")
    ax.set_ylabel("Amplitude")
    ax.set_title("Inverse Fourier transform by hand: adding harmonics from the low end")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig1.tight_layout()

    # ---------- Figure 2: random Gaussian phase on each harmonic ----------
    rng = np.random.default_rng(args.seed)
    base = rng.standard_normal(len(n))           # one draw, scaled by each sigma,
                                                 # so the rows differ only in sigma
    rows = len(args.sigma)
    fig2, axs = plt.subplots(rows, 3, figsize=(14, 2.9 * rows), squeeze=False,
                             gridspec_kw={"width_ratios": [2.2, 1, 1]})

    # one exact period for the spectrum: harmonics land exactly on bins (coherent)
    N_fft = 2048
    t_fft = np.arange(N_fft) * T / N_fft

    x_ref = synthesize(t, f, n, b, np.zeros(len(n)))
    for i, sigma_deg in enumerate(args.sigma):
        phases = np.deg2rad(sigma_deg) * base
        x = synthesize(t, f, n, b, phases)

        # time domain
        ax = axs[i, 0]
        ax.plot(t / T, x_ref, color="#B4B2A9", lw=1, label="all phases 0")
        ax.plot(t / T, x, color="#185FA5", lw=1.3, label=f"random phases, σ = {sigma_deg:g}°")
        ax.set_ylim(-2.6, 2.6)
        ax.set_xlabel("t / T")
        ax.set_title(f"Time domain: peak {np.max(np.abs(x)):.2f} (zero-phase peak {np.max(np.abs(x_ref)):.2f})")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)

        # the phases that were used
        ax = axs[i, 1]
        ax.stem(n, np.rad2deg(phases), linefmt="#D85A30", markerfmt="o", basefmt=" ")
        ax.axhline(0, color="#888780", lw=0.8)
        lim = max(10, 3.2 * sigma_deg)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("Harmonic n")
        ax.set_ylabel("Phase (deg)")
        ax.set_title(f"Phases φₙ ~ N(0, {sigma_deg:g}°)")
        ax.grid(alpha=0.3)

        # amplitude spectrum with our own FFT
        x_one_period = synthesize(t_fft, f, n, b, phases)
        freqs, amp = single_sided_amplitude(x_one_period, T / N_fft)
        m = freqs <= (n[-1] + 2) * f
        ax = axs[i, 2]
        ax.stem(freqs[m] / f, amp[m], linefmt="#0F6E56", markerfmt="o", basefmt=" ")
        ax.plot(n, b, "_", color="k", ms=10, mew=2, label="4/(nπ)")
        ax.set_xlabel("Harmonic n")
        ax.set_ylabel("Amplitude")
        ax.set_title("Spectrum (FFT): unchanged")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)

        print(f"sigma = {sigma_deg:6.1f} deg: peak |x| = {np.max(np.abs(x)):.3f}, "
              f"rms = {np.sqrt(np.mean(x**2)):.3f}, "
              f"max amplitude error vs 4/(n*pi) = {np.max(np.abs(amp[n] - b)):.1e}")

    fig2.tight_layout()

    if args.save:
        fig1.savefig(f"{args.save}_buildup.png", dpi=130)
        fig2.savefig(f"{args.save}_phases.png", dpi=130)
        print(f"Saved {args.save}_buildup.png and {args.save}_phases.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()
