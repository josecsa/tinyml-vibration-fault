"""Log band energies of a Hann-windowed FFT. Mirrored exactly in c/vibfault.c."""

from __future__ import annotations

import numpy as np

from .data import WINDOW

N_BANDS = 64
BINS_PER_BAND = (WINDOW // 2) // N_BANDS  # 8 bins of 11.7 Hz each
EPS = 1e-10


def hann(n: int = WINDOW) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)


def extract(x: np.ndarray) -> np.ndarray:
    """(n, WINDOW) raw windows -> (n, N_BANDS) float32 log10 band power."""
    x = np.atleast_2d(x).astype(np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(x * hann(), axis=1)[:, 1 : WINDOW // 2 + 1]  # drop DC, keep 512 bins
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    bands = power.reshape(len(x), N_BANDS, BINS_PER_BAND).mean(axis=2)
    return np.log10(bands + EPS).astype(np.float32)
