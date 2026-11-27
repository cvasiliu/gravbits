# How gravbits works, step by step

The full path from a csv row to an alert, with the function that does each step. Running
example: 3 metrics (cpu, mem, net) on a system that switches between state A (cpu low, mem
high) and state B (cpu high, mem low).

## 0. Input

A table of `T` rows (time steps) × `C` columns (metrics), as floats.

## 1. Numbers become bytes: `Detector.to_bytes` (`tsbad.quantize` for the benchmark)

For each channel:

```
z = (x − μ) / σ                  μ, σ from the training rows (a flat channel gets σ = 1 → 128)
z = clip(z, −4, +4)
byte = round((z + 4) / 8 · 255)  → 0..255
```

Each row becomes a point in a C-dimensional cube of bytes. That is the decomposition: a
moment in time becomes a position in space, and the physics works on those positions.

## 2. Training: `Detector.fit` → `OnlineGravity.step(batch)`, over 64-row batches

`fit` holds back the last 20% of the training rows for calibration (step 5). The first 80%
stream through `step()`. Each step does two things.

**2a. `code(batch)`** computes the batch's cost in bits under the current model (section 3).
While training, the result is not used. The first batch costs a raw 8 bits per channel,
because there are no wells yet.

**2b. `_learn(batch)`** updates the "universe":

1. **Length scales.** `scale` is the batch's RMS spread around its centre, smoothed over
   batches (90% old, 10% new).
   - `ε = 0.05·scale` is the softening: forces never blow up at short range.
   - `λ = 0.25·scale` is the screening range: beyond it, gravity fades exponentially.
2. **Novel points.** `nearest(x, centres)` assigns each point its closest well. Points
   farther than `λ` from every well are novel: the model has no state for them yet.
3. **Spawn wells: `gravity(novel_points, k = free slots)`.**
   - Identical points are merged (`np.unique`); each one's mass is its count.
   - 512 probes start on random data points.
   - `settle()` is gravitational mean shift. Each probe moves to the weighted average of
     all points:

     ```
     x ← Σ wⱼ pⱼ / Σ wⱼ ,        s = √(|pⱼ − x|² + ε²)
     wⱼ = mⱼ · e^(−s/λ) · (1/s³ + 1/(λ·s²))        Plummer-softened, Yukawa-screened gravity
     ```

     It repeats until the probe moves less than `10⁻⁴·ε`: it has fallen to the bottom of a
     well. `CpuBackend.sums` computes Σw and Σw·p. This N-body sum is what the optional CUDA
     kernel accelerates.
   - `merge(…, ε/2)`: probes that landed together become one well.
   - The heaviest wells, by the data mass each owns, fill the free slots. New wells start
     with mass 0.
4. **Wells drift.** `settle(centres, field = batch points + the wells' remembered mass,
   5 iterations)` slides each well toward where the data now is, so the model follows a
   slowly changing system.
5. **Merge, decay, prune.**
   - Wells that drifted together merge, and their masses add up.
   - Every well's mass decays by 0.9999 per row seen and gains the rows that chose it.
   - Only the 64 heaviest survive (`k_max`): wells nobody visits fade out.
6. **`WellModel.remap`** carries the learned counts through merges and drops pruned wells.
7. **`WellModel.update`** learns two kinds of counts per row:
   - **Transitions:** `trans[previous well, this well] += 1`. These are the system's habits
     in time, e.g. "B usually follows A".
   - **Residuals:** `resid[well, channel, bucket of previous byte, residual] += 1`, with
     residual = `(byte − round(centre)) mod 256` and bucket = previous byte ÷ 16. This is the
     typical noise inside each state, given where that channel just was.

After training, the example has wells at about A = (cpu 97, mem 159, …) and B = (cpu 159,
mem 92, …). It also has transition counts between them, and residual tables such as "in B,
mem is within ±3 of 92".

## 3. Scoring a row: `Detector.score` → `OnlineGravity.code` → `WellModel.bits`

The model is now **frozen**: it no longer learns. For each row:

1. `idx = nearest(row, centres)`: which state is this?
2. **Transition cost:** `−log₂ P(well | previous well)`, with the Krichevsky–Trofimov
   estimate `(count + ½) / (row total + ½·wells)`. An unseen transition is expensive, never
   impossible.
3. **Residual cost, per channel:** `−log₂ P(residual | well, channel, previous-byte bucket)`.
   A rarely seen bucket backs off to the well's overall residual distribution
   (Witten–Bell, `_resid_p`).
4. **Total** = transition + Σ channel costs. This is the size an arithmetic coder would need
   to store the row given the model: **surprise = code length**.
5. `follow(batch)` advances the context (previous well, previous bytes) without learning.

**Example: cpu high *and* mem high.** Each value is normal for some state, but not together.
- The nearest well is B, so the transition cost is ordinary.
- cpu fits B's residuals and costs about 3–4 bits.
- mem is about 67 bytes above B's centre, a residual B has never seen, and costs about
  12 bits.
- In total that is about 17 bits, against about 12 for a normal row.

## 4. Post-processing: `Detector._smooth` and the per-channel parts

- **Smoothing:** a trailing average over `smooth` rows (default 100). One noisy row does not
  alarm; a sustained odd period does. The benchmark uses a centred average.
- **Explanation:** each channel's bits are compared with its level on the calibration rows,
  `z = (bits − mean) / std`. `top` is the channel with the highest `z`; in the example, mem.

## 5. The threshold, set in `fit`

The held-out 20% of the training rows are scored by the frozen model and smoothed, and the
threshold is their 0.999 quantile. The model never learned those rows, so the threshold
reflects how *new* normal data scores. A threshold set on rows the model had learned gave
10% false alarms in testing; holding them out gave 1.1%.

## 6. Output: `Result`

| Field | Meaning |
|---|---|
| `score` | smoothed bits per row (surprise) |
| `alert` | `score > threshold` |
| `top`, `top_z` | the most surprising metric, and by how many standard deviations |
| `parts` | per-metric bits |

`gravbits score` writes these as csv columns. `Detector.save()` stores wells, masses,
transition and residual counts, scaling and threshold as plain numpy arrays.

## Why scoring does not learn

If the model kept learning while scoring, it would absorb an anomaly within one 64-row batch:
a new well appears and the anomaly's cost falls to about 0.1 bits. On the built-in demo,
online learning reaches AUC 0.70 and frozen scoring 0.95. That is why the benchmark's best
setting learns from the training part first, then only scores.

## A note on reproducibility

The detector is deterministic on a given machine. Across platforms (numpy on Linux vs
macOS), floating-point results can differ in the last bit. TSB-AD's VUS-PR is sensitive to
that on series whose smoothed scores have long flat stretches (SMAP, MSL, TAO, MITDB): one
series moved by up to ±0.03. Over all 180 TSB-AD-M series the mean was 0.3395 on Linux and
0.3392 on macOS, with the same rank.
