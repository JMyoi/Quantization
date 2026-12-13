# HW7: Uniform quantization by hand

CISC 7412X (Artificial Intelligence II), Homework 7:

> Using the 100 floating-point values provided, implement and compare several
> quantization techniques (try not to use libraries, hand-write the code).
> 1. Symmetric uniform quantization (signed ints, scale from max |x|): 2, 3, 4, 8 bits.
> 2. Asymmetric uniform quantization (range from min and max): same experiments.
> 3. Clipping: clip to [-1,1], [-2,2], [-4,4], then symmetric 4-bit.
>
> For each experiment, reconstruct the original values and compute MAE, MSE
> and maximum absolute error.

Everything is in [`quantization.py`](quantization.py), in plain Python with
**no imports except `os`** (used only to write the output files). Rounding,
clamping, min/max and the metrics are all written by hand.

```
python quantization.py        # runs every experiment, writes output/
python test_quantization.py   # sanity checks (also runs under pytest)
```

## The data

100 values from −9.0 to 12.0. **90 of them are small** (|x| < 1, mean |x| =
0.33). The last **10 are outliers**: 12.0, −9.0, 7.5, −6.0, 4.5, −3.5, 2.8,
−2.2, 1.7, −1.3. That mix drives almost every result below.

## Formulas (from the lecture notes, `quantization1.pdf` §2.6)

| | Symmetric | Asymmetric |
|---|---|---|
| Integers | signed, −qmax … qmax, qmax = 2^(b−1) − 1 | unsigned, 0 … 2^b − 1 |
| Scale | s = max\|x\| / qmax (with clipping: s = c / qmax) | s = (max − min) / (2^b − 1) |
| Zero point | z = 0 | z = round(−min / s) |
| Quantize | q = clip(round(x / s), −qmax, qmax) | q = clip(round(x / s) + z, 0, 2^b − 1) |
| Reconstruct | x̂ = s · q | x̂ = s · (q − z) |

* `round` is round-half-away-from-zero, written by hand. Python's `round()`
  uses banker's rounding (2.5 → 2), so it is not used.
* For clipping, each value is clamped to [−c, c] before quantizing. **The
  errors are still measured against the original, unclipped values.**
* MAE = mean |x − x̂|, MSE = mean (x − x̂)², MaxAE = max |x − x̂|.

## Results

All 100 values. The extra columns split the MAE into the 90 small values and
the 10 outliers, and **→0** counts the nonzero inputs that came back as
exactly 0.

### 1. Symmetric

| Bits | Scale s | Ints | MAE | MSE | Max abs err | MAE, small 90 | MAE, 10 outliers | →0 |
|---|---|---|---|---|---|---|---|---|
| 2 | 12.0000 | −1…1 | 0.5940 | 1.30971 | 6.0000 | 0.3322 | 2.9500 | 96 |
| 3 | 4.0000 | −3…3 | 0.4040 | 0.30971 | 2.0000 | 0.3322 | 1.0500 | 92 |
| 4 | 1.7143 | −7…7 | 0.3380 | 0.18029 | 0.8571 | 0.3291 | 0.4186 | 86 |
| 8 | 0.0945 | −127…127 | **0.0236** | **0.00075** | **0.0472** | 0.0236 | 0.0231 | 9 |

### 2. Asymmetric

| Bits | Scale s | Zero point z | Ints | MAE | MSE | Max abs err | MAE, small 90 | MAE, 10 outliers | →0 |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 7.0000 | 1 | 0…3 | 0.4940 | 0.60971 | 3.5000 | 0.3322 | 1.9500 | 94 |
| 3 | 3.0000 | 3 | 0…7 | 0.3700 | 0.24771 | 1.5000 | 0.3322 | 0.7100 | 91 |
| 4 | 1.4000 | 6 | 0…15 | 0.3142 | 0.14519 | 0.7000 | 0.3036 | 0.4100 | 79 |
| 8 | 0.0824 | 109 | 0…255 | **0.0203** | **0.00055** | **0.0412** | 0.0203 | 0.0206 | 9 |

### 3. Clipping, then symmetric 4-bit

| Clip range | Scale s | MAE | MSE | Max abs err | MAE, small 90 | MAE, 10 outliers | →0 |
|---|---|---|---|---|---|---|---|
| none (from part 1) | 1.7143 | 0.3380 | **0.18029** | **0.8571** | 0.3291 | **0.4186** | 86 |
| [−1, 1] | 0.1429 | 0.4381 | 2.76170 | 11.0000 | **0.0368** | 4.0500 | 15 |
| [−2, 2] | 0.2857 | 0.3812 | 2.05059 | 10.0000 | 0.0719 | 3.1643 | 29 |
| [−4, 4] | 0.5714 | **0.3168** | 1.07815 | 8.0000 | 0.1366 | 1.9386 | 47 |

Every value's integer code and reconstruction, for every experiment, is in
[`output/reconstructions.csv`](output/reconstructions.csv).

## Analysis

**More bits, less error, but low bit widths can't see the small values.**
Each extra bit roughly halves the step size s, so MSE should drop about 4×
per bit. From 4 to 8 bits it drops 240× (the prediction is 4⁴ = 256×). From
2 to 4 bits, though, nearly all of the improvement is on the 10 outliers. At
2, 3 and 4 bits the step (12, 4, 1.71) is bigger than every small value, so
86 to 96 of the 100 values are reconstructed as **0**. The MAE on the 90
small values stays at 0.33, which is exactly their mean |x|: no information
about them survives. Only at 8 bits (s = 0.094) are the small values actually
represented. 8-bit is close to lossless here: the average error is 0.02 and
no value is off by more than 0.05.

**Asymmetric beats symmetric at every bit width**, for two reasons:
1. Its range is [−9, 12] (width 21) instead of [−12, 12] (width 24), because
   the symmetric range has to stretch to ±12 even though nothing goes below
   −9.
2. It uses all 2^b integers. Symmetric uses only 2^b − 1, because −2^(b−1)
   is left out to keep the grid centered. At 2 bits that is a big loss:
   symmetric has only 3 levels (−12, 0, 12) where asymmetric has 4.

The gain is modest here (MSE 0.145 vs 0.180 at 4 bits, 0.00055 vs 0.00075 at
8 bits) because the data is already almost centered on zero. For one-sided
data, such as ReLU outputs that are all positive, symmetric would waste half
its range and asymmetric would win by much more. One cost: the zero point
must be an integer, so rounding it shifts the grid off the true ends. At 2
bits the levels are −7, 0, 7, 14, so 12 comes back as **14** and −9 as **−7**.

**Clipping is a trade: the small values get precise, the outliers get
destroyed.** Clipping to [−1, 1] makes the 90 small values about **9× more
accurate** (MAE 0.037 vs 0.329), and only 15 values collapse to 0 instead of
86. But 12.0 comes back as 1.0, an error of 11. Which choice "wins" depends
on the metric:

* **MSE is worse for all three clip ranges** (1.08 to 2.76 vs 0.18). Squaring
  makes the few huge outlier errors dominate.
* **MAE is better only at [−4, 4]** (0.317 vs 0.338), where the gain on the
  90 small values outweighs the loss on the 10 outliers.
* **Max error is always far worse**: it equals 12 − c, the clipped part of
  the largest value.

**Extra: sweeping the clip value.** [`output/clip_sweep.txt`](output/clip_sweep.txt)
tries c = 0.5, 1.0, …, 12.0 at 4 bits. MAE is lowest at **c = 6.0** (0.288,
15% better than no clipping). MSE is lowest at **c = 11.0** (0.165, 8%
better), which is barely below the max. A metric that cares about typical
values wants aggressive clipping. A metric that punishes big misses wants
almost none.

**Takeaway.** With one scale for all 100 numbers, 10 outliers decide the
grid, and at 4 bits or fewer that grid is too coarse for the other 90. This
is the outlier problem from the notes (§2.12: one value of 100 among values
in [−1, 1]). Clipping only moves the error from the many to the few. Whether
that is acceptable depends on whether the outliers matter, and in LLMs they
often do. That is why real methods use per-channel or per-group scales, keep
outliers in higher precision, or rescale them away (SmoothQuant, AWQ).

## Files

| File | Contents |
|---|---|
| [`quantization.py`](quantization.py) | Quantizers, dequantizers, metrics, experiments, output |
| [`test_quantization.py`](test_quantization.py) | Checks rounding, error bounds (≤ s/2 symmetric, ≤ s asymmetric), zero point, clipping, and the notes' worked example (0.537 → 54 → 0.54) |
| [`output/results.txt`](output/results.txt) / [`results.csv`](output/results.csv) | The results tables |
| [`output/reconstructions.csv`](output/reconstructions.csv) | x, q and x̂ for every value and every experiment |
| [`output/clip_sweep.txt`](output/clip_sweep.txt) | The extra clip sweep |
