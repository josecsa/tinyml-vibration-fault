import numpy as np

from vibfault import data, features


def test_shape_and_dtype():
    x = np.random.default_rng(0).normal(size=(3, data.WINDOW)).astype(np.float32)
    f = features.extract(x)
    assert f.shape == (3, features.N_BANDS) and f.dtype == np.float32


def test_tone_lands_in_its_band():
    t = np.arange(data.WINDOW) / data.FS
    freq = 3000.0  # bin 256 -> band (256 - 1) // 8 = 31
    f = features.extract(np.sin(2 * np.pi * freq * t)[None, :])[0]
    assert int(np.argmax(f)) == (int(freq / (data.FS / data.WINDOW)) - 1) // features.BINS_PER_BAND


def test_dc_offset_is_ignored():
    x = np.random.default_rng(1).normal(size=(1, data.WINDOW)).astype(np.float32)
    np.testing.assert_allclose(features.extract(x), features.extract(x + 5.0), atol=1e-3)


def test_windows_hop():
    w = data.windows(np.arange(4096, dtype=np.float32), hop=512)
    assert w.shape == (7, data.WINDOW) and w[1, 0] == 512
