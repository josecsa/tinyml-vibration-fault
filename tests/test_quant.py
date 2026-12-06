import numpy as np

from vibfault import model, quant


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(600, 8)).astype(np.float32)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int) + 2 * (x[:, 2] > 0.5).astype(int)
    return x, y


def test_multiplier_is_accurate():
    for real in [1e-4, 3.3e-3, 0.0421, 0.5, 0.99999]:
        m, n = quant._multiplier(real)
        assert 1 << 30 <= m < 1 << 31
        assert abs(m / 2**n - real) / real < 1e-8


def test_act_qparams_cover_range_and_zero():
    q = quant.act_qparams(-1.0, 3.0)
    assert np.round(-1.0 / q.scale) + q.zero >= -128
    assert np.round(3.0 / q.scale) + q.zero <= 127
    assert -128 <= q.zero <= 127


def test_int8_tracks_float():
    x, y = _toy()
    ws, bs = model.train(x, y, 4, epochs=30)
    qm = quant.quantize(ws, bs, x, model.forward_float)
    pf = model.forward_float(x, ws, bs).argmax(1)
    pi = quant.predict_int(x, qm)
    assert (pf == y).mean() > 0.9
    assert (pf == pi).mean() > 0.97


def test_forward_int_relu_and_range():
    x, y = _toy(1)
    ws, bs = model.train(x, y, 4, epochs=5)
    qm = quant.quantize(ws, bs, x, model.forward_float)
    out = quant.forward_int(quant.quantize_act(x, qm.inp), qm)
    assert out.dtype == np.int8 and out.shape == (len(x), 4)
