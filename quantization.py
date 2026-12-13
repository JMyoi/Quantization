"""
HW7: Uniform quantization by hand (symmetric, asymmetric, clipped symmetric).

No libraries are used (not even `math`): rounding, clamping, min/max and the
error metrics are all written out below.

Formulas follow the lecture notes (quantization1.pdf, section 2.6):

  Symmetric (signed ints):  s = alpha / qmax,  qmax = 2^(b-1) - 1
                            q = clip(round(x / s), -qmax, qmax)
                            x_hat = s * q
                            alpha = max|x|          (plain symmetric)
                            alpha = c               (clipping to [-c, c])

  Asymmetric (unsigned ints, qmin = 0, qmax = 2^b - 1):
                            s = (x_max - x_min) / (qmax - qmin)
                            z = round(qmin - x_min / s)      (zero point)
                            q = clip(round(x / s) + z, qmin, qmax)
                            x_hat = s * (q - z)

Errors are always measured against the ORIGINAL (unclipped) values.

Run:  python quantization.py
Writes output/results.txt, output/results.csv and output/reconstructions.csv.
"""

import os

# ---------------------------------------------------------------- input data
DATA = [
    0.12, -0.34, 0.56, 0.08, -0.19, 0.42, -0.67, 0.23, 0.91, -0.11,
    0.03, -0.05, 0.14, -0.28, 0.37, -0.44, 0.62, -0.73, 0.18, -0.09,
    0.31, -0.52, 0.77, -0.16, 0.04, 0.25, -0.38, 0.49, -0.81, 0.13,
    0.07, -0.22, 0.45, -0.61, 0.86, -0.31, 0.17, -0.04, 0.68, -0.93,
    0.21, -0.47, 0.33, -0.12, 0.58, -0.26, 0.09, -0.39, 0.72, -0.15,
    0.41, -0.64, 0.19, -0.08, 0.53, -0.29, 0.11, -0.56, 0.84, -0.18,
    0.27, -0.43, 0.65, -0.21, 0.05, -0.33, 0.48, -0.76, 0.15, -0.06,
    0.36, -0.51, 0.79, -0.13, 0.24, -0.41, 0.59, -0.87, 0.10, -0.17,
    0.02, -0.02, 0.06, -0.07, 0.01, -0.01, 0.04, -0.03, 0.08, -0.09,
    12.0, -9.0, 7.5, -6.0, 4.5, -3.5, 2.8, -2.2, 1.7, -1.3,
]

BITS = [2, 3, 4, 8]
CLIP_RANGES = [1.0, 2.0, 4.0]
CLIP_BITS = 4


# ----------------------------------------------------------- small helpers
def my_abs(x):
    return -x if x < 0 else x


def my_max(xs):
    best = xs[0]
    for x in xs:
        if x > best:
            best = x
    return best


def my_min(xs):
    best = xs[0]
    for x in xs:
        if x < best:
            best = x
    return best


def my_round(x):
    """Round half away from zero (0.5 -> 1, -0.5 -> -1, 2.5 -> 3).

    Python's built-in round() uses banker's rounding (2.5 -> 2), so it is
    written by hand. int() truncates toward zero, which gives the floor for
    the non-negative value it is applied to.
    """
    if x >= 0:
        return int(x + 0.5)
    return -int(-x + 0.5)


def clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


# ------------------------------------------------------------ quantizers
def symmetric_quantize(xs, bits, clip=None):
    """Symmetric signed quantization.

    clip=None: the range is [-max|x|, max|x|].
    clip=c:    values are clipped to [-c, c] first and the range is [-c, c].

    Returns (q_list, params) where params holds the scale and integer range.
    """
    qmax = 2 ** (bits - 1) - 1          # e.g. 4 bits -> 7, range -7..7
    if clip is None:
        alpha = my_max([my_abs(x) for x in xs])
    else:
        alpha = clip
    s = alpha / qmax

    q = []
    for x in xs:
        if clip is not None:
            x = clamp(x, -clip, clip)   # step 1: clip the float
        q.append(clamp(my_round(x / s), -qmax, qmax))
    return q, {"scale": s, "zero_point": 0, "qmin": -qmax, "qmax": qmax,
               "range": (-alpha, alpha)}


def symmetric_dequantize(q, params):
    s = params["scale"]
    return [s * qi for qi in q]


def asymmetric_quantize(xs, bits):
    """Asymmetric (affine) quantization to unsigned ints 0..2^b - 1."""
    qmin, qmax = 0, 2 ** bits - 1
    x_min, x_max = my_min(xs), my_max(xs)
    s = (x_max - x_min) / (qmax - qmin)
    z = clamp(my_round(qmin - x_min / s), qmin, qmax)   # int that means 0.0

    q = [clamp(my_round(x / s) + z, qmin, qmax) for x in xs]
    return q, {"scale": s, "zero_point": z, "qmin": qmin, "qmax": qmax,
               "range": (x_min, x_max)}


def asymmetric_dequantize(q, params):
    s, z = params["scale"], params["zero_point"]
    return [s * (qi - z) for qi in q]


# ---------------------------------------------------------------- metrics
def error_metrics(xs, xs_hat):
    n = len(xs)
    abs_sum = sq_sum = 0.0
    max_err = 0.0
    for x, xh in zip(xs, xs_hat):
        e = my_abs(x - xh)
        abs_sum += e
        sq_sum += e * e
        if e > max_err:
            max_err = e
    return {"MAE": abs_sum / n, "MSE": sq_sum / n, "MaxAE": max_err}


# ------------------------------------------------------------- experiments
def run_all(xs=DATA):
    """Runs every experiment. Returns a list of result dicts."""
    # Split used only for analysis: the first 90 values are "normal"
    # (|x| < 1), the last 10 are the large outliers.
    normal_idx = [i for i, x in enumerate(xs) if my_abs(x) < 1.0]
    outlier_idx = [i for i, x in enumerate(xs) if my_abs(x) >= 1.0]

    experiments = []
    for b in BITS:
        experiments.append(("Symmetric", f"{b}-bit", b, None))
    for b in BITS:
        experiments.append(("Asymmetric", f"{b}-bit", b, None))
    for c in CLIP_RANGES:
        experiments.append(("Clipped symmetric", f"4-bit, [-{c:g},{c:g}]",
                            CLIP_BITS, c))

    results = []
    for method, label, bits, clip in experiments:
        if method == "Asymmetric":
            q, p = asymmetric_quantize(xs, bits)
            xh = asymmetric_dequantize(q, p)
        else:
            q, p = symmetric_quantize(xs, bits, clip)
            xh = symmetric_dequantize(q, p)

        m = error_metrics(xs, xh)
        m_norm = error_metrics([xs[i] for i in normal_idx],
                               [xh[i] for i in normal_idx])
        m_out = error_metrics([xs[i] for i in outlier_idx],
                              [xh[i] for i in outlier_idx])
        levels_used = len(set(q))
        zeroed = sum(1 for x, v in zip(xs, xh) if x != 0 and v == 0)

        results.append({
            "method": method, "label": label, "bits": bits, "clip": clip,
            "params": p, "q": q, "x_hat": xh, **m,
            "MAE_normal": m_norm["MAE"], "MAE_outliers": m_out["MAE"],
            "levels_used": levels_used, "zeroed": zeroed,
        })
    return results


# ---------------------------------------------------------------- output
def fmt_table(results):
    head = (f"{'Method':<18} {'Setting':<17} {'Scale s':>9} {'z':>4} "
            f"{'Int range':>11} {'MAE':>9} {'MSE':>10} {'MaxAE':>8} "
            f"{'MAE|x|<1':>9} {'MAE out':>8} {'Lvls':>5} {'->0':>4}")
    lines = [head, "-" * len(head)]
    for r in results:
        p = r["params"]
        rng = f"[{p['qmin']},{p['qmax']}]"
        lines.append(
            f"{r['method']:<18} {r['label']:<17} {p['scale']:>9.5f} "
            f"{p['zero_point']:>4} {rng:>11} {r['MAE']:>9.5f} "
            f"{r['MSE']:>10.5f} {r['MaxAE']:>8.4f} {r['MAE_normal']:>9.5f} "
            f"{r['MAE_outliers']:>8.4f} {r['levels_used']:>5} "
            f"{r['zeroed']:>4}")
    return "\n".join(lines)


def main():
    results = run_all()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "output")
    os.makedirs(out_dir, exist_ok=True)

    table = fmt_table(results)
    notes = (
        "Columns: Scale s and zero point z of the quantizer; Int range = the\n"
        "integers used for storage; MAE / MSE / MaxAE over all 100 values;\n"
        "MAE|x|<1 = MAE over the 90 small values; MAE out = MAE over the 10\n"
        "outliers (|x| >= 1); Lvls = distinct integers actually used;\n"
        "->0 = nonzero inputs reconstructed as exactly 0.\n")
    text = (f"HW7 quantization results  (n = {len(DATA)}, min = "
            f"{my_min(DATA)}, max = {my_max(DATA)})\n\n{table}\n\n{notes}")
    print(text)
    with open(os.path.join(out_dir, "results.txt"), "w") as f:
        f.write(text)

    with open(os.path.join(out_dir, "results.csv"), "w") as f:
        f.write("method,setting,bits,clip,scale,zero_point,qmin,qmax,"
                "MAE,MSE,MaxAE,MAE_small,MAE_outliers,levels_used,zeroed\n")
        for r in results:
            p = r["params"]
            clip = "" if r["clip"] is None else r["clip"]
            f.write(f"{r['method']},\"{r['label']}\",{r['bits']},{clip},"
                    f"{p['scale']:.8f},{p['zero_point']},{p['qmin']},"
                    f"{p['qmax']},{r['MAE']:.8f},{r['MSE']:.8f},"
                    f"{r['MaxAE']:.8f},{r['MAE_normal']:.8f},"
                    f"{r['MAE_outliers']:.8f},{r['levels_used']},"
                    f"{r['zeroed']}\n")

    # Every value, its integer code and reconstruction for every experiment.
    with open(os.path.join(out_dir, "reconstructions.csv"), "w") as f:
        cols = []
        for r in results:
            tag = f"{r['method']} {r['label']}".replace(",", "")
            cols += [f"q[{tag}]", f"x_hat[{tag}]"]
        f.write("i,x," + ",".join(f"\"{c}\"" for c in cols) + "\n")
        for i, x in enumerate(DATA):
            row = [str(i), f"{x:g}"]
            for r in results:
                row += [str(r["q"][i]), f"{r['x_hat'][i]:.6f}"]
            f.write(",".join(row) + "\n")

    sweep = clip_sweep()
    print(sweep)
    with open(os.path.join(out_dir, "clip_sweep.txt"), "w") as f:
        f.write(sweep)

    print(f"Wrote {out_dir}\\results.txt, results.csv, reconstructions.csv, "
          "clip_sweep.txt")


def clip_sweep(xs=DATA, bits=CLIP_BITS):
    """Extra (beyond the HW): 4-bit symmetric with clip c = 0.5, 1.0, ...,
    12.0, to see which threshold minimizes MAE and which minimizes MSE."""
    rows = []
    for k in range(1, 25):
        c = k * 0.5
        q, p = symmetric_quantize(xs, bits, c)
        rows.append((c, error_metrics(xs, symmetric_dequantize(q, p))))
    best_mae = min(rows, key=lambda r: r[1]["MAE"])[0]
    best_mse = min(rows, key=lambda r: r[1]["MSE"])[0]
    lines = [f"Extra: clip sweep, {bits}-bit symmetric",
             f"{'clip c':>7} {'MAE':>9} {'MSE':>9} {'MaxAE':>8}"]
    for c, m in rows:
        mark = ("  <- lowest MAE" if c == best_mae else "") + \
               ("  <- lowest MSE" if c == best_mse else "")
        lines.append(f"{c:>7.1f} {m['MAE']:>9.5f} {m['MSE']:>9.5f} "
                     f"{m['MaxAE']:>8.4f}{mark}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
