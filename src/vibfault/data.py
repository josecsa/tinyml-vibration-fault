"""CWRU bearing data: download, load and cut into windows.

Drive-end accelerometer, 12 kHz fault recordings, 10 classes (normal plus three fault
types at three fault diameters), four motor loads (0 to 3 hp). The normal baseline is
recorded at 48 kHz, so it is decimated by 4 to match the fault files.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

FS = 12_000
WINDOW = 1024

# class name -> CWRU file id for loads 0, 1, 2, 3 hp
FILES: dict[str, tuple[int, int, int, int]] = {
    "normal": (97, 98, 99, 100),
    "ball_007": (118, 119, 120, 121),
    "ball_014": (185, 186, 187, 188),
    "ball_021": (222, 223, 224, 225),
    "inner_007": (105, 106, 107, 108),
    "inner_014": (169, 170, 171, 172),
    "inner_021": (209, 210, 211, 212),
    "outer_007": (130, 131, 132, 133),
    "outer_014": (197, 198, 199, 200),
    "outer_021": (234, 235, 236, 237),
}
CLASSES = list(FILES)
OFFICIAL_URL = "https://engineering.case.edu/sites/default/files/{id}.mat"


def download(dest: Path, base_url: str = OFFICIAL_URL) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for ids in FILES.values():
        for fid in ids:
            path = dest / f"{fid}.mat"
            if path.exists():
                continue
            print(f"fetching {fid}.mat")
            urllib.request.urlretrieve(base_url.format(id=fid), path)


def load_signal(path: Path, fid: int) -> np.ndarray:
    mat = loadmat(path)
    key = next(k for k in mat if k.endswith("_DE_time") and k.startswith(f"X{fid:03d}"))
    x = mat[key].ravel().astype(np.float64)
    if fid in FILES["normal"]:
        x = resample_poly(x, 1, 4)  # 48 kHz -> 12 kHz
    return x.astype(np.float32)


def windows(x: np.ndarray, hop: int) -> np.ndarray:
    n = 1 + (len(x) - WINDOW) // hop
    idx = np.arange(WINDOW)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


@dataclass
class Dataset:
    x: np.ndarray  # (n, WINDOW) float32, raw acceleration in g
    y: np.ndarray  # (n,) int class index
    load: np.ndarray  # (n,) motor load in hp


def build(data_dir: Path, hop: int = 512) -> Dataset:
    xs, ys, loads = [], [], []
    for c, ids in enumerate(FILES.values()):
        for load, fid in enumerate(ids):
            w = windows(load_signal(data_dir / f"{fid}.mat", fid), hop)
            xs.append(w)
            ys.append(np.full(len(w), c))
            loads.append(np.full(len(w), load))
    return Dataset(np.concatenate(xs), np.concatenate(ys), np.concatenate(loads))
