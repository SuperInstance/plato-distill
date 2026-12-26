# Changelog

## 0.2.0

- Licence is MIT, as the LICENSE file says. Cargo.toml said Apache-2.0.
- KL divergence is infinite, not 0, when the student misses what the teacher gives.
- `temperature_scale` no longer returns NaN for large logits.
- `compute_loss` divides by characters, not bytes. Two empty texts give NaN.
- An unmeasured loss blocks promotion and is shown as NaN or Degrading.
- Promotion uses the mean of the last `min_samples` records, not the best one.
- `accuracy_gain` is first loss minus latest loss.
- `stats.loss_trend` is updated.
