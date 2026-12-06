"""Post-training int8 quantisation and a bit-exact integer reference of the C engine.

Weights: int8, symmetric, one scale per output channel.
Activations: int8, asymmetric (scale, zero point), calibrated on training features.
Bias: int32 at scale s_in * s_w. Requantisation: (acc * m + 2^(n-1)) >> n with a
31-bit multiplier m, so Python and C agree to the last bit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class QParams:
    scale: float
    zero: int


@dataclass
class QLayer:
    w: np.ndarray  # (out, in) int8
    b: np.ndarray  # (out,) int32
    mult: np.ndarray  # (out,) int64, in [2^30, 2^31)
    shift: np.ndarray  # (out,) int64 total right shift
    in_zero: int
    out_zero: int
    relu: bool


@dataclass
class QModel:
    inp: QParams
    layers: list[QLayer] = field(default_factory=list)
    out: QParams | None = None


def act_qparams(lo: float, hi: float) -> QParams:
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    scale = (hi - lo) / 255.0 or 1.0
    zero = int(np.clip(round(-128 - lo / scale), -128, 127))
    return QParams(scale, zero)


def quantize_act(x: np.ndarray, q: QParams) -> np.ndarray:
    return np.clip(np.round(x / q.scale) + q.zero, -128, 127).astype(np.int8)


def _multiplier(real: float) -> tuple[int, int]:
    """real ~= m / 2^n, m in [2^30, 2^31)."""
    mant, exp = np.frexp(real)  # real = mant * 2^exp, mant in [0.5, 1)
    m = int(round(mant * (1 << 31)))
    if m == 1 << 31:
        m //= 2
        exp += 1
    return m, 31 - int(exp)


def quantize(ws, bs, calib: np.ndarray, forward_float) -> QModel:
    """calib: float input features used to pick activation ranges."""
    acts = [calib.astype(np.float64)]
    a = acts[0]
    for i, (w, b) in enumerate(zip(ws, bs)):
        a = a @ w.T + b
        if i < len(ws) - 1:
            a = np.maximum(a, 0)
        acts.append(a)
    qp = [act_qparams(np.percentile(x, 0.01), np.percentile(x, 99.99)) for x in acts]
    model = QModel(inp=qp[0], out=qp[-1])
    for i, (w, b) in enumerate(zip(ws, bs)):
        s_in, s_out = qp[i].scale, qp[i + 1].scale
        s_w = np.maximum(np.abs(w).max(axis=1), 1e-12) / 127.0
        qw = np.clip(np.round(w / s_w[:, None]), -127, 127).astype(np.int8)
        qb = np.round(b / (s_in * s_w)).astype(np.int32)
        mults, shifts = zip(*(_multiplier(s_in * sw / s_out) for sw in s_w))
        model.layers.append(
            QLayer(
                w=qw,
                b=qb,
                mult=np.array(mults, dtype=np.int64),
                shift=np.array(shifts, dtype=np.int64),
                in_zero=qp[i].zero,
                out_zero=qp[i + 1].zero,
                relu=i < len(ws) - 1,
            )
        )
    return model


def forward_int(q_in: np.ndarray, model: QModel) -> np.ndarray:
    """int8 input (n, in) -> int8 logits (n, classes). Same arithmetic as c/vibfault.c."""
    a = np.atleast_2d(q_in).astype(np.int64)
    for L in model.layers:
        acc = (a - L.in_zero) @ L.w.astype(np.int64).T + L.b.astype(np.int64)
        out = ((acc * L.mult + (np.int64(1) << (L.shift - 1))) >> L.shift) + L.out_zero
        lo = L.out_zero if L.relu else -128
        a = np.clip(out, lo, 127)
    return a.astype(np.int8)


def predict_int(f: np.ndarray, model: QModel) -> np.ndarray:
    return forward_int(quantize_act(f, model.inp), model).argmax(axis=1)


def model_bytes(model: QModel) -> dict[str, int]:
    w = sum(L.w.size for L in model.layers)
    b = sum(L.b.size * 4 + L.mult.size * 4 + L.shift.size for L in model.layers)
    return {"weights_int8": w, "bias_and_requant": b}
