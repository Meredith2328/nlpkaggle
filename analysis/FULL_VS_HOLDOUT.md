# Full-Data vs Holdout Training: The Trade-off

## The Pattern

Across two models (ProphetNet + R-Drop, BART-xsum), training on 100% data without a
validation holdout produces a consistent pattern:

| Metric | Effect |
|---|---|
| Public score | ↓ -0.001 to -0.005 |
| Private score | ↑ +0.002 to +0.003 |

## Data

### ProphetNet + R-Drop

| Data | Samples | Public | Private |
|---|---|---|---|
| 95% (holdout 5%) | 24,834 | **0.4393** | 0.4380 |
| 100% (no holdout) | 26,141 | 0.4382 | **0.4407** |
| Δ (full - 95%) | +1,307 | **-0.0011** | **+0.0027** |

### BART-xsum

| Data | Samples | Public | Private |
|---|---|---|---|
| 95% (no R-Drop) | 24,834 | **0.4388** | 0.4314 |
| 100% (R-Drop) | 26,141 | 0.4343 | 0.4316 |

Note: BART-xsum comparison is confounded by R-Drop (100% used R-Drop, 95% didn't).
The R-Drop effect on BART is negative (~-0.005), so the pure full-vs-95% effect
is harder to isolate. But the direction is consistent with ProphetNet.

## Why This Happens

### Hypothesis: Holdout as Implicit Regularization

The 5% holdout isn't just for validation — it changes the training dynamics:

1. **Early stopping**: With a holdout set, we monitor validation ROUGE and can detect
   overfitting. On 100% data, we train blindly for 5 epochs with no signal to stop early.

2. **Distribution mismatch**: The public and private test sets may have slightly
   different distributions. The holdout set is sampled from the training distribution,
   so models that validate well on it may generalize better to public test data.

3. **Full-data overfitting**: The extra 1,307 samples (5%) add marginal training
   signal but the model may overfit to training-data-specific patterns that don't
   appear in the public test set.

4. **Private set is more similar to training**: If the private test set's distribution
   is closer to the full training distribution, full-data training would help private
   while holdout-based early stopping would help public.

## MBR Amplifies the Trade-off

| MBR Checkpoints | Public | Private |
|---|---|---|
| 95% models | **0.4485** | 0.4437 |
| 100% models | 0.4455 | **0.4466** |
| Δ | -0.0030 | +0.0029 |

The MBR ensemble preserves and slightly amplifies the single-model trade-off.

## Practical Advice

**For public leaderboard**: Use 95% data with holdout validation. The implicit
regularization helps public generalization. This is what produced our 0.4485
(> top-1 0.4477).

**For private leaderboard**: Use 100% data, train for fixed epochs. Private score
is consistently higher. This produced our 0.4466 (best private).

**For both**: You can't have it both ways with this approach. The 0.45 threshold
wasn't reached because public and private moved in opposite directions. To break
the trade-off, you'd need a fundamentally different regularization strategy
(e.g., a 3rd diverse model, different data augmentation, or R-Drop on a model
that actually benefits from it).
