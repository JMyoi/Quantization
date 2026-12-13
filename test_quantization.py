"""Sanity checks for quantization.py.  Run: python test_quantization.py
(also works with pytest)."""

from quantization import (DATA, my_round, symmetric_quantize,
                          symmetric_dequantize, asymmetric_quantize,
                          asymmetric_dequantize, error_metrics)


def test_round_half_away_from_zero():
    assert [my_round(v) for v in (0.5, 1.5, 2.5, -0.5, -2.5, 0.49, -0.51)] \
        == [1, 2, 3, -1, -3, 0, -1]


def test_symmetric_error_bounded_by_half_step():
    for b in (2, 3, 4, 8):
        q, p = symmetric_quantize(DATA, b)
        xh = symmetric_dequantize(q, p)
        # No clipping happens, so every error is at most s/2.
        assert error_metrics(DATA, xh)["MaxAE"] <= p["scale"] / 2 + 1e-12
        assert max(q) <= p["qmax"] and min(q) >= -p["qmax"]
        # max |x| = 12.0 is represented exactly.
        assert abs(xh[DATA.index(12.0)] - 12.0) < 1e-12


def test_symmetric_lecture_example():
    # Notes 2.3: s = 0.01, x = 0.537 -> q = 54, x_hat = 0.54.
    s = 0.01
    assert my_round(0.537 / s) == 54
    assert abs(54 * s - 0.54) < 1e-12


def test_asymmetric_zero_exact_and_bounded():
    for b in (2, 3, 4, 8):
        q, p = asymmetric_quantize(DATA, b)
        xh = asymmetric_dequantize(q, p)
        assert 0 <= min(q) and max(q) <= 2 ** b - 1
        # 0.0 maps to the zero point and reconstructs to exactly 0.
        q0, _ = asymmetric_quantize([0.0] + DATA, b)
        assert q0[0] == p["zero_point"]
        # Rounding z can push the ends of the range by up to s/2, so the
        # bound is one full step, not half.
        assert error_metrics(DATA, xh)["MaxAE"] <= p["scale"] + 1e-12


def test_clipping():
    q, p = symmetric_quantize(DATA, 4, clip=1.0)
    xh = symmetric_dequantize(q, p)
    assert p["scale"] == 1.0 / 7
    # 12.0 is clipped to 1.0, so its error is 11.0.
    assert abs(xh[DATA.index(12.0)] - 1.0) < 1e-12
    assert abs(error_metrics(DATA, xh)["MaxAE"] - 11.0) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
