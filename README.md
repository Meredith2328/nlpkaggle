<p align="center"><strong>nlpkaggle</strong> — Dialogue summarization experiments for the <a href="https://www.kaggle.com/competitions/nanogpt-fudannlp-cs-30040/">Fudan NLP Kaggle competition</a> (≤400M parameters), achieving <strong>0.4485 public</strong> (&gt; top-1 0.4477) and <strong>0.4466 private</strong>.</p>

---

## Results

| Approach | Public | Private | Notes |
|---|---|---|---|
| **MBR-v4 (ROUGE-1)** | **0.4485** | 0.4437 | Best public (10+10 balanced BART + ProphetNet) |
| **MBR full-data** | 0.4455 | **0.4466** | Best private |
| ProphetNet R-Drop (95%) | 0.4393 | 0.4380 | Best single model public |
| ProphetNet R-Drop (full) | 0.4382 | 0.4407 | Best single model private |
| BART-xsum cossim (95%) | 0.4388 | 0.4314 | Best BART single (pruned 406M → 394M) |

## Quickstart

```bash
python -m venv venv && source venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.44.2 datasets==2.21.0 accelerate==1.14.0 \
            rouge_score==0.1.2 sentencepiece==0.2.0 protobuf==4.25.6 sacrebleu==2.6.0

# 1. Train ProphetNet with R-Drop
python scripts/prophetnet/plan_b4_rdrop_server.py

# 2. Train BART-xsum with cosine-similarity layer pruning
python scripts/bart/plan_b5base_bart_server.py

# 3. Run 20-candidate ROUGE-1 MBR ensemble
python scripts/mbr/mbr_v4.py
```

## Docs

- [**Environment Setup**](./ENVIRONMENT.md)
- [**Full Experiment Log & Ablations**](./analysis/EXPERIMENTS.md)
- [**R-Drop Analysis**](./analysis/R_DROP_ANALYSIS.md)
- [**MBR Ensemble Analysis**](./analysis/MBR_ANALYSIS.md)
- [**Full-Data vs. Holdout Analysis**](./analysis/FULL_VS_HOLDOUT.md)
