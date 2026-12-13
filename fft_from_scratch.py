"""
FFT written from scratch (no numpy.fft, no scipy.fft).

Two transforms are implemented:

1. dft(x)  - the textbook Discrete Fourier Transform, O(N^2).
             Used as the reference to check the FFT.
2. fft(x)  - a recursive mixed-radix Cooley-Tukey FFT.
             Works for ANY length N (not only powers of two), so you can
             play freely with the data length. It is fastest when N has
             many small factors (e.g. 256, 1000, 1024) and falls back to
             the plain DFT for the prime parts of N.

Both compute the same sum:

            N-1
    X[k] =  sum  x[n] * exp(-j * 2*pi * k * n / N),     k = 0 .. N-1
            n=0
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Plain DFT (reference)
# ---------------------------------------------------------------------------
def dft(x):
    """Direct evaluation of the DFT sum. O(N^2) operations."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    n = np.arange(N)
    k = n.reshape((N, 1))                  # column of output indices
    W = np.exp(-2j * np.pi * k * n / N)    # N x N matrix of "twiddle factors"
    return W @ x                           # each row: one X[k]


# ---------------------------------------------------------------------------
# 2. FFT (recursive mixed-radix Cooley-Tukey)
# ---------------------------------------------------------------------------
def _smallest_factor(N):
    """Smallest prime factor of N (returns N itself if N is prime)."""
    if N % 2 == 0:
        return 2
    f = 3
    while f * f <= N:
        if N % f == 0:
            return f
        f += 2
    return N


def fft(x):
    """
    Cooley-Tukey FFT for any length N.

    Idea: if N = p * M, split x into p interleaved sub-sequences
        x_r[m] = x[p*m + r],   r = 0..p-1,  m = 0..M-1
    Each sub-sequence has length M, so its DFT F_r is a smaller problem
    (solved recursively). The full spectrum is then rebuilt with

        X[k] = sum_{r=0}^{p-1}  exp(-j*2*pi*r*k/N) * F_r[k mod M]

    The exponential is the "twiddle factor": it shifts each sub-sequence
    back to its true position in time. For p = 2 this is the classic
    radix-2 butterfly. Repeating the split until the pieces are small
    turns O(N^2) work into O(N log N).
    """
    x = np.asarray(x, dtype=complex)
    N = len(x)

    # Base case: a single sample is its own DFT.
    if N == 1:
        return x.copy()

    p = _smallest_factor(N)

    # If N is prime, it cannot be split: use the plain DFT for this piece.
    if p == N:
        return dft(x)

    M = N // p

    # Step 1: transform each interleaved sub-sequence (recursion).
    #   F[r] is the length-M spectrum of x[r], x[r+p], x[r+2p], ...
    F = np.array([fft(x[r::p]) for r in range(p)])      # shape (p, M)

    # Step 2: combine the p small spectra into the full one.
    k = np.arange(N)                                     # all output bins
    X = np.zeros(N, dtype=complex)
    for r in range(p):
        twiddle = np.exp(-2j * np.pi * r * k / N)        # phase shift of sub-sequence r
        X += twiddle * F[r][k % M]                       # F_r is periodic in k with period M
    return X


# ---------------------------------------------------------------------------
# 3. Helpers to turn the raw FFT into something physical
# ---------------------------------------------------------------------------
def hann(N):
    """Hann window, written out: w[n] = 0.5 * (1 - cos(2*pi*n / (N-1)))."""
    if N == 1:
        return np.ones(1)
    n = np.arange(N)
    return 0.5 * (1 - np.cos(2 * np.pi * n / (N - 1)))


def single_sided_amplitude(x, dt, window=None):
    """
    Amplitude spectrum in the same units as x (e.g. volts).

    - Optional window is applied first.
    - Dividing by sum(window) instead of N corrects for the energy
      the window removes (for no window, sum = N).
    - Bins 1 .. N/2 are doubled because the energy of a real signal is
      split between positive and negative frequencies.

    Returns (frequencies, amplitudes) for 0 .. fs/2.
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    w = np.ones(N) if window is None else window
    X = fft(x * w)

    n_half = N // 2 + 1                      # bins 0 .. N/2 (Nyquist)
    amp = np.abs(X[:n_half]) / np.sum(w)
    amp[1:] *= 2                             # fold negative frequencies in
    if N % 2 == 0:
        amp[-1] /= 2                         # Nyquist bin is not doubled
    freqs = np.arange(n_half) / (N * dt)     # bin spacing = 1 / record length
    return freqs, amp


# ---------------------------------------------------------------------------
# Self-test: the FFT must agree with the DFT for many lengths.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for N in [1, 2, 3, 7, 8, 12, 64, 97, 100, 128, 210, 1000, 1024]:
        x = rng.standard_normal(N) + 1j * rng.standard_normal(N)
        err = np.max(np.abs(fft(x) - dft(x)))
        print(f"N = {N:5d}   max |FFT - DFT| = {err:.2e}")
