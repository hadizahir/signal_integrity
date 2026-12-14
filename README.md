# signal_integrity

Small Python experiments for learning signal integrity and spectral analysis.

## FFT from scratch

`fft_from_scratch.py` implements the Fourier transform without `numpy.fft` or `scipy.fft`:

- `dft(x)`: the textbook DFT sum, O(N²), used as a reference.
- `fft(x)`: a recursive mixed-radix Cooley–Tukey FFT that works for any length N.
- `hann(N)`: the Hann window.
- `single_sided_amplitude(x, dt, window)`: turns the FFT into a physical amplitude spectrum.

Check that the FFT matches the DFT:

```bash
python fft_from_scratch.py
```

## Sine playground

`sine_fft_playground.py` samples `sin(ωt)` with N points over α periods and plots the samples and the spectrum.

```bash
python sine_fft_playground.py                                  # N=64, α = 1 and 1.3
python sine_fft_playground.py --N 64 --alpha 1 1.3 2.5         # compare several α
python sine_fft_playground.py --N 256 --alpha 10.5 --window hann --db
python sine_fft_playground.py --alpha 3 3.5 --db --save leakage.png
python sine_fft_playground.py --N 256 --alpha 10 10.5 --window both --db   # no window vs Hann, side by side
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--N` | number of samples | 64 |
| `--alpha` | record length in periods (one or more values) | 1.0 1.3 |
| `--freq` | sine frequency | 1.0 |
| `--amp` | sine amplitude | 1.0 |
| `--window` | `none`, `hann`, or `both` (side-by-side comparison) | none |
| `--db` | amplitude in dB | off |
| `--fmax` | show spectrum up to fmax × f | 5 |
| `--save` | save the figure instead of showing it | – |

What to look for:

- **Integer α:** one clean line at the true frequency with the correct amplitude.
- **Non-integer α:** spectral leakage. The peak reads too low and energy spreads into neighbouring bins.
- **Bin spacing is f/α:** a longer record gives finer bins. Increasing N at fixed α only raises the sampling rate.
- **Hann window:** much less leakage far from the line, at the cost of a wider peak.

## Square wave from harmonics, with random phases

`square_from_harmonics.py` builds a 50 % duty-cycle square wave by adding its odd harmonics, 4/(nπ)·sin(2πnft + φₙ), one at a time (the inverse Fourier transform done by hand, as in Bogatin). It then gives each harmonic a random Gaussian phase φₙ ~ N(0, σ) to show how phase shapes the waveform.

```bash
python square_from_harmonics.py                                   # 15 harmonics, σ = 0, 10, 30, 90 degrees
python square_from_harmonics.py --harmonics 25 --sigma 0 5 20 60 180
python square_from_harmonics.py --seed 7 --save square            # saves square_buildup.png and square_phases.png
```

What to look for: the amplitude spectrum stays exactly 4/(nπ) for every σ, but the waveform loses its flat tops and sharp edges as the phases scatter, and its peaks grow. The phase carries the shape.

## Requirements

```bash
pip install -r requirements.txt
```
