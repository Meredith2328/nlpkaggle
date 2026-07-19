# MBR Ensemble Analysis

## What is MBR?

Minimum Bayes Risk (MBR) decoding selects the candidate that minimizes expected risk
under a loss function. For summarization, we use ROUGE as the utility function:

1. Generate N candidate summaries from each model via beam search
2. For each candidate c, compute its average ROUGE against all other candidates
3. Select the candidate with the highest average score

```
selected = argmax_c (1/|C\{c}|) Σ_{o≠c} ROUGE(o, c)
```

## Design Space Exploration

### Candidate Balance

| Config | BART | ProphetNet | Pub | Priv | Notes |
|---|---|---|---|---|---|
| Unbalanced | 10 | 1 | 0.4378 | 0.4316 | BART dominates → biased |
| Balanced | 10 | 10 | 0.4475 | 0.4437 | Both models equal voice |
| More candidates | 15 | 15 | 0.4447 | 0.4422 | More is worse |

**Finding**: Balanced candidates are essential. With 10+1, BART's 10 candidates
dominate the pool and MBR effectively ignores ProphetNet. 10+10 gives each model
equal representation.

### Candidate Count

| Count | Pub | Priv |
|---|---|---|
| 20 (10+10) | **0.4485** | 0.4437 |
| 30 (15+15) | 0.4456 | 0.4447 |

**Finding**: 20 > 30. Adding more candidates introduces lower-quality outputs that
drag down the average. The best beam search candidates (rank 1-10) are high quality;
candidates 11-15 are noticeably worse and add noise to the MBR selection.

### MBR Metric

All using 20 candidates (10+10):

| Metric | Pub | Priv | Notes |
|---|---|---|---|
| rouge1 only | **0.4485** | 0.4437 | Best overall |
| avg(rouge1, rouge2, rougeL) | 0.4475 | 0.4437 | Tie on private, worse public |
| rouge2 only | 0.4467 | 0.4431 | Worst of the three |

**Finding**: rouge1 > avg > rouge2. ROUGE-1 captures unigram overlap, which is the
most robust signal for candidate quality. ROUGE-2 (bigram) is sparser and introduces
noise. Averaging all three dilutes the strong rouge1 signal.

### Model Checkpoint Choice

| BART ckpt | ProphetNet ckpt | Pub | Priv |
|---|---|---|---|
| b5base (95%, no-RDrop) | b4 (95%, R-Drop) | **0.4485** | 0.4437 |
| b5full (100%, R-Drop) | b4full (100%, R-Drop) | 0.4455 | **0.4466** |

**Finding**: The 95% data models give better public; full-data models give better
private. This mirrors the single-model trade-off. For leaderboard optimization,
choose checkpoints based on target (public vs private).

## Why MBR Works

Single models produce candidates with distinct error patterns:
- **BART-xsum** (trained on extreme summarization): tends to be too short, misses context
- **ProphetNet** (n-gram prediction heads): tends to be more fluent but can hallucinate

MBR selects the candidate that is most "central" — closest on average to all other
candidates. This naturally filters out outlier errors from either model. The
cross-model diversity means the candidate pool spans a wider range of valid
summaries than any single model could produce.

## Computational Cost

For 2,273 test samples with 20 candidates each:
- Generation: ~40 min on 4090 GPU (batch size 2, two models loaded sequentially)
- MBR scoring: ~30 min on CPU (20² × 2,273 ROUGE computations ≈ 900K pairwise scores)

Total: ~70 min for a full MBR run.

The candidate pickle files (cands_v4.pkl, ~7MB) save the generated candidates,
allowing offline re-scoring with different MBR metrics without re-running generation.

## Attempts That Didn't Help

- **3-model MBR** (BART + ProphetNet + BART-cnn): Not tested due to time constraints.
  Expected to help private (more diversity) but at diminishing returns.
- **Weighted MBR**: Weighting candidates by source model quality. Didn't help — MBR's
  own scoring already accounts for quality differences.
- **Length-normalized ROUGE**: Standard ROUGE already length-penalizes. Additional
  normalization didn't change selections.
