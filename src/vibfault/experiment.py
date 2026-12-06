"""Evaluation protocols, deployment export and the results report."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from . import data, features, model, quant
from .export import write_fft_tables, write_model

SEEDS = (0, 1, 2)
SNR_DB = (None, 20, 10, 5, 0)


def _split_time(y, load, frac=0.8):
    """Per recording: first 80 % of windows train, last 20 % test. One window is dropped at
    the cut because hop-512 windows overlap their neighbour."""
    tr = np.zeros(len(y), bool)
    te = np.zeros(len(y), bool)
    for c in np.unique(y):
        for ld in np.unique(load):
            idx = np.flatnonzero((y == c) & (load == ld))
            cut = int(len(idx) * frac)
            tr[idx[:cut]] = True
            te[idx[cut + 1 :]] = True
    return tr, te


def fit_eval(f_tr, y_tr, f_te, y_te, seed):
    ws, bs = model.train(f_tr, y_tr, len(data.CLASSES), seed=seed)
    qm = quant.quantize(ws, bs, f_tr, model.forward_float)
    pf = model.forward_float(f_te, ws, bs).argmax(1)
    pi = quant.predict_int(f_te, qm)
    return (pf == y_te).mean(), (pi == y_te).mean(), ws, bs, qm, pi


def add_noise(x, snr_db, rng):
    if snr_db is None:
        return x
    p = (x**2).mean(axis=1, keepdims=True)
    return x + rng.normal(size=x.shape).astype(np.float32) * np.sqrt(p / 10 ** (snr_db / 10))


def augment(x, y, rng, copies=2, snr_range=(0.0, 30.0)):
    """Clean windows plus `copies` noisy copies at a random SNR per window."""
    xs, ys = [x], [y]
    for _ in range(copies):
        snr = rng.uniform(*snr_range, size=(len(x), 1))
        p = (x**2).mean(axis=1, keepdims=True)
        noise = rng.normal(size=x.shape).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))
        xs.append((x + noise).astype(np.float32))
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def run(data_dir: Path, out: Path, c_dir: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    ds = data.build(data_dir, hop=512)
    F = features.extract(ds.x)
    rows = []

    def protocol(name, tr, te):
        accs = []
        for s in SEEDS:
            a_float, a_int8 = fit_eval(F[tr], ds.y[tr], F[te], ds.y[te], s)[:2]
            xa, ya = augment(ds.x[tr], ds.y[tr], np.random.default_rng(100 + s))
            a_aug = fit_eval(features.extract(xa), ya, F[te], ds.y[te], s)[1]
            accs.append((a_float, a_int8, a_aug))
        accs = np.array(accs)
        rows.append(
            {
                "protocol": name,
                "train_windows": int(tr.sum()),
                "test_windows": int(te.sum()),
                "float_mean": float(accs[:, 0].mean()),
                "float_std": float(accs[:, 0].std()),
                "int8_mean": float(accs[:, 1].mean()),
                "int8_std": float(accs[:, 1].std()),
                "int8_aug_mean": float(accs[:, 2].mean()),
                "int8_aug_std": float(accs[:, 2].std()),
            }
        )
        print(rows[-1])

    tr, te = _split_time(ds.y, ds.load)
    protocol("Same loads, time split (80/20 per recording)", tr, te)
    for ld in range(4):
        protocol(
            f"Unseen load: train on the other loads, test {ld} hp", ds.load != ld, ds.load == ld
        )
    protocol("One load only: train 0 hp, test 1 to 3 hp", ds.load == 0, ds.load != 0)

    # deployment model: trained on 0-2 hp, tested on 3 hp, seed 0
    tr, te = ds.load != 3, ds.load == 3
    _, _, ws0, bs0, qm0, _ = fit_eval(F[tr], ds.y[tr], F[te], ds.y[te], 0)
    xa, ya = augment(ds.x[tr], ds.y[tr], np.random.default_rng(100))
    fa = features.extract(xa)
    _, _, ws, bs, qm, pi = fit_eval(fa, ya, F[te], ds.y[te], 0)
    rng = np.random.default_rng(0)
    noise = []
    for snr in SNR_DB:
        fx = features.extract(add_noise(ds.x[te], snr, rng))
        noise.append(
            {
                "snr_db": snr,
                "int8_baseline": float((quant.predict_int(fx, qm0) == ds.y[te]).mean()),
                "float_augmented": float(
                    (model.forward_float(fx, ws, bs).argmax(1) == ds.y[te]).mean()
                ),
                "int8_augmented": float((quant.predict_int(fx, qm) == ds.y[te]).mean()),
            }
        )
    print(noise)

    c_dir.mkdir(parents=True, exist_ok=True)
    write_model(qm, c_dir / "model_data.h")
    write_fft_tables(c_dir / "fft_tables.h")
    write_vectors(out / "vectors.bin", fa, ds.x[te], F[te], ds.y[te], pi, qm)
    k = np.arange(0, te.sum(), 40)  # 60 windows spread over all classes, kept in git for CI
    write_vectors(
        out / "vectors_small.bin", fa, ds.x[te][k], F[te][k], ds.y[te][k], pi[k], qm, n_core=300
    )

    cm = np.zeros((10, 10), int)
    np.add.at(cm, (ds.y[te], pi), 1)
    res = {
        "dataset": {"windows": int(len(ds.y)), "per_class": np.bincount(ds.y).tolist()},
        "protocols": rows,
        "noise": noise,
        "confusion_int8_load3": cm.tolist(),
        "classes": data.CLASSES,
        "model": {
            "layers": [list(L.w.shape[::-1]) for L in qm.layers],
            "params": int(sum(L.w.size + L.b.size for L in qm.layers)),
            **quant.model_bytes(qm),
        },
    }
    (out / "results.json").write_text(json.dumps(res, indent=2))
    return res


def write_vectors(path, f_calib, x_te, f_te, y_te, py_pred, qm, n_core=1000):
    rng = np.random.default_rng(1)
    q_core = quant.quantize_act(np.concatenate([f_calib, f_te]), qm.inp)
    q_core = q_core[rng.choice(len(q_core), min(n_core, len(q_core)), replace=False)]
    logits = quant.forward_int(q_core, qm)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<ii", len(q_core), len(x_te)))
        for q, lg in zip(q_core, logits):
            fh.write(q.astype(np.int8).tobytes() + lg.astype(np.int8).tobytes())
        for x, f, y, p in zip(x_te, f_te, y_te, py_pred):
            fh.write(x.astype("<f4").tobytes() + f.astype("<f4").tobytes())
            fh.write(struct.pack("<ii", int(y), int(p)))
