# Environment Reproduction Guide

> **Disclaimer**: This documents how the experiments were run on one specific 4090 server.
> It is a reference, not a guaranteed recipe. GPU, CUDA version, Python version, and OS
> differences will require adjustments.

## Original Server Specs

| Item | Detail |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 (24G VRAM, sm_89) |
| Driver | 550.142 |
| CUDA | 12.4 (torch 2.5.1+cu124, cudnn 9.1.0) |
| Python | 3.12.8 (miniforge3) |
| OS | Ubuntu |

## What Actually Matters

The experiments need:
- A GPU with ≥16G VRAM (24G used on 4090; fp16 models ~1.5G, batch size 2)
- Python ≥3.10
- CUDA ≥12.1 (or ≥11.8 with older torch; see note below)
- Disk: ~5G for checkpoints + ~2G for HF cache, per model

VRAM peak observed: ~17G during generation (two models loaded simultaneously for MBR).
Training peak: ~14G (fp16 ProphetNet) or ~8.5G (fp32 BART with gradient accumulation).

## Standalone pip requirements

The original server used a venv with `--system-site-packages` to piggyback on a
pre-installed torch. For a clean environment, install everything from scratch:

### Option A: CUDA 12.x GPU (4090, A100, A6000, L40S, etc.)

```bash
python -m venv venv
source venv/bin/activate

# torch with CUDA 12.4 support
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# experiment dependencies
pip install \
  transformers==4.44.2 \
  datasets==2.21.0 \
  accelerate==1.14.0 \
  rouge_score==0.1.2 \
  sentencepiece==0.2.0 \
  protobuf==4.25.6 \
  sacrebleu==2.6.0
```

### Option B: CUDA 11.8 GPU (P100, V100, older T4, etc.)

```bash
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
# rest same as above
```

> **Note**: Kaggle P100 (sm_60) specifically needed torch 2.4.1+cu121 because
> torch 2.5+ dropped sm_60 support. See HANDOFF.md §4.1 for details.

### Exact versions used (pip list --local from the original venv)

```
accelerate==1.14.0
datasets==2.21.0
rouge_score==0.1.2
sacrebleu==2.6.0
sentencepiece==0.2.0
tokenizers==0.19.1
transformers==4.44.2
protobuf==4.25.6
```

These are the only packages that were explicitly installed in the venv.
All others (torch, numpy, pandas, scipy, etc.) came from the base conda environment
via `--system-site-packages` and would be installed automatically as dependencies
in a clean pip install.

## HF Model Download

The original server could not reach huggingface.co. Models were downloaded via
hf-mirror.com and then used offline:

```bash
export HF_ENDPOINT=https://hf-mirror.com

# ProphetNet-large (~1.5G)
python -c "
from transformers import ProphetNetTokenizer, ProphetNetForConditionalGeneration
ProphetNetForConditionalGeneration.from_pretrained('microsoft/prophetnet-large-uncased')
ProphetNetTokenizer.from_pretrained('microsoft/prophetnet-large-uncased')
"

# BART-large-xsum (~1.6G)
python -c "
from transformers import BartTokenizer, BartForConditionalGeneration
BartForConditionalGeneration.from_pretrained('facebook/bart-large-xsum')
BartTokenizer.from_pretrained('facebook/bart-large-xsum')
"
```

All training scripts set `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` before imports,
so they work without internet once models are cached.

If your server can reach huggingface.co directly, skip the `HF_ENDPOINT` step.

## pip Mirror

The original server used Tsinghua mirror because pypi.org timed out:
```
-i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60
```

On servers with direct internet access, omit this.

## Known Compatibility Issues

1. **transformers 5.0+** (default on Kaggle) changed/removed some APIs.
   The scripts pin `transformers==4.44.2`.
2. **torch 2.5+/2.6+** dropped sm_60 (P100). Use `torch==2.4.1+cu121` for P100.
3. **`length_penalty`** is a `generate()` parameter, NOT a `Seq2SeqTrainingArguments`
   parameter — putting it in TrainingArguments will error.
4. **Disk space**: Trainer default checkpoints include optimizer state (~3.9G each).
   Scripts use `save_only_model=True` (~1.5G each). Two full checkpoints can fill a
   39G disk. `save_strategy='no'` on full-data training to save space.

## Launcher Pattern

Long-running jobs MUST use launcher scripts. Direct `nohup`/`setsid` via paramiko
SSH channels gets killed when the channel closes:

```bash
#!/bin/bash
cd /home/ubuntu/nlpkaggle
rm -f train_xxx.log
nohup /path/to/venv/bin/python -u plan_xxx.py > train_xxx.log 2>&1 < /dev/null &
echo $! > /home/ubuntu/nlpkaggle/xxx.pid
disown
echo "launcher_done pid=$(cat /home/ubuntu/nlpkaggle/xxx.pid)"
```

Run via: `bash run_xxx.sh`
