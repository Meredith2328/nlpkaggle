# -*- coding: utf-8 -*-
"""Plan A2 — 改进版 BART-large 对话摘要 (目标超越 ProphetNet 0.4349 基线).

相对 plan_a 的改进点：
  1) 只剪 1 个 encoder 层 (406M -> ~393M)，质量损失更小，仍满足 <400M 硬要求。
  2) 训练 3 epoch、lr 2e-5 + cosine，更充分。
  3) 生成用 beam=6、no_repeat_ngram_size=3、min_length=11。
  4) 借鉴榜单 rank#2 (0.4472) 的 trick：对“被截断的摘要”做二次修复生成
     (max_length 翻倍、length_penalty=2.0、beam=10)，再做 clean_summary 后处理
     (去重复句、规范空格与标点)。这是把 BART 推到榜单前列的关键。

运行环境：Kaggle Notebook (GPU)。路径与超参集中在 CONFIG。
"""
import os
# ---- 数据挂载早检查（自建数据集挂载偶发失败，先确认再继续）----
import time as _time
_DATA_CANDIDATES = ["/kaggle/input/nanogpt-cs30040-data2", "/kaggle/input/nanogpt-fudan-cs30040-data", "/kaggle/input/nanogpt-fudannlp-cs-30040"]
_DATA_DIR = None
for _attempt in range(24):
    _DATA_DIR = next((_c for _c in _DATA_CANDIDATES if os.path.exists(os.path.join(_c, "train.csv"))), None)
    if _DATA_DIR is not None:
        break
    _time.sleep(5)
if _DATA_DIR is None:
    try:
        print("[diag] /kaggle/input contents:", os.listdir("/kaggle/input"))
        for _c in _DATA_CANDIDATES:
            print("[diag]", _c, "exists=", os.path.exists(_c), "contents=", os.listdir(_c) if os.path.exists(_c) else "N/A")
    except Exception as _e:
        print("[diag] err", _e)
    raise SystemExit("[ERROR] data not mounted after retry; re-push kernel")
print("[data] mounted at", _DATA_DIR)

# ---- torch 兼容性引导：Kaggle 默认 torch 2.10 不支持 P100(sm_60) ----
import sys as _sys
try:
    import torch as _torch
    _need_old_torch = _torch.cuda.is_available() and _torch.cuda.get_device_capability(0)[0] < 7
except Exception:
    _need_old_torch = False
if _need_old_torch and os.environ.get("_TORCH_FIXED") != "1":
    import subprocess as _sp
    print("[bootstrap] GPU sm<7 (P100) detected -> installing torch 2.4.1+cu121 ...")
    _sp.check_call([_sys.executable, "-m", "pip", "install", "-q", "torch==2.4.1",
                    "--index-url", "https://download.pytorch.org/whl/cu121"])
    os.environ["_TORCH_FIXED"] = "1"
    os.execv(_sys.executable, [_sys.executable] + _sys.argv)

if not os.path.exists("/kaggle/input"):
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # 仅本地用镜像；Kaggle 直连

# ---- 依赖版本固定 ----
os.system("pip install -q transformers==4.44.2 datasets==2.21.0 rouge-score sentencepiece protobuf 2>&1 | tail -1")

# ============================================================
# 1. 配置区
# ============================================================
class CONFIG:
    train_csv = os.path.join(_DATA_DIR, "train.csv")
    test_csv  = os.path.join(_DATA_DIR, "test.csv")
    out_dir   = "/kaggle/working/bartlarge_a2_ckpt"
    sub_path  = "/kaggle/working/submission.csv"

    model_name       = "facebook/bart-large"     # 406M
    prune_enc_layers = 1                         # 剪 1 个 encoder 层 -> ~393M
    max_param_m      = 400

    val_ratio        = 0.05
    eval_subset      = 500                        # 每 epoch 只在 500 条上选最优，省时间
    max_input_length = 512
    max_target_length = 128
    epochs           = 3
    per_device_bs    = 2
    per_device_eval_bs = 4
    grad_accum       = 8
    lr               = 2e-5
    warmup_ratio     = 0.06
    weight_decay     = 0.01
    seed             = 42

    num_beams        = 6
    gen_max_length   = 128
    min_length       = 11
    no_repeat_ngram  = 3
    length_penalty   = 1.0

# ============================================================
# 2. 工具
# ============================================================
import re
import numpy as np
import pandas as pd
import torch
import transformers
from datasets import Dataset
from transformers import (BartTokenizerFast, BartForConditionalGeneration,
                          DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, get_cosine_schedule_with_warmup)
from torch.optim import AdamW
from rouge_score import rouge_scorer

SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

def compute_rouge(preds, labels):
    r1 = r2 = rl = 0.0
    for p, g in zip(preds, labels):
        s = SCORER.score(g, p)
        r1 += s["rouge1"].fmeasure; r2 += s["rouge2"].fmeasure; rl += s["rougeL"].fmeasure
    n = max(len(preds), 1)
    return {"rouge1": r1/n, "rouge2": r2/n, "rougeL": rl/n}

def prune_encoder_layers(model, n):
    if n <= 0:
        return model
    layers = model.model.encoder.layers
    del layers[-n:]
    model.config.encoder_layers = len(layers)
    return model

def build_datasets(tok):
    df = pd.read_csv(CONFIG.train_csv)
    df = df.sample(frac=1, random_state=CONFIG.seed).reset_index(drop=True)
    n_val = int(len(df) * CONFIG.val_ratio)
    val_df, train_df = df.iloc[:n_val], df.iloc[n_val:]
    def to_ds(d):
        return Dataset.from_dict({"input": d.dialogue.tolist(), "target": d.summary.tolist()})
    raw = {"train": to_ds(train_df), "val": to_ds(val_df)}
    def map_fn(ex):
        m = tok(ex["input"], max_length=CONFIG.max_input_length, truncation=True)
        with tok.as_target_tokenizer():
            lab = tok(ex["target"], max_length=CONFIG.max_target_length, truncation=True)
        m["labels"] = lab["input_ids"]
        return m
    tokenized = {k: v.map(map_fn, remove_columns=["input", "target"]) for k, v in raw.items()}
    eval_subset = tokenized["val"].select(range(min(CONFIG.eval_subset, len(tokenized["val"]))))
    return tokenized, eval_subset, val_df

# ---- 榜单 rank#2 的截断修复 + 清洗后处理 ----
VALID_ENDS = ('.', '!', '?', '...', '。', '！', '？', '…')
QUOTES = ('"', "'", '\u201d', '\u2019')

def is_truncated(s):
    if not s:
        return True
    s = s.strip()
    while s and s[-1] in QUOTES:
        s = s[:-1].strip()
    if not s:
        return True
    return not s.endswith(VALID_ENDS)

def clean_summary(text):
    if not isinstance(text, str) or not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\s+([.,!?])', r'\1', text)
    text = re.sub(r'\.+', '.', text)
    text = re.sub(r',+', ',', text)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    unique, seen = [], set()
    for s in sentences:
        key = s.lower()
        if key not in seen:
            seen.add(key); unique.append(s)
    return ' '.join(unique)

@torch.no_grad()
def generate_batch(model, tok, texts, max_length, min_length, num_beams, length_penalty, no_repeat_ngram, device):
    enc = tok(texts, return_tensors="pt", max_length=CONFIG.max_input_length,
              truncation=True, padding=True).to(device)
    ids = model.generate(**enc, num_beams=num_beams, max_length=max_length,
                          min_length=min_length, no_repeat_ngram_size=no_repeat_ngram,
                          length_penalty=length_penalty, early_stopping=True)
    return tok.batch_decode(ids, skip_special_tokens=True)

# ============================================================
# 3. 主流程
# ============================================================
def main():
    print("[env] torch", torch.__version__, "| gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "| transformers", transformers.__version__)
    os.makedirs(CONFIG.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BartTokenizerFast.from_pretrained(CONFIG.model_name)
    model = BartForConditionalGeneration.from_pretrained(CONFIG.model_name)
    before = sum(p.numel() for p in model.parameters())
    model = prune_encoder_layers(model, CONFIG.prune_enc_layers)
    after = sum(p.numel() for p in model.parameters())
    print(f"[prune] {before/1e6:.2f}M -> {after/1e6:.2f}M (剪掉 {CONFIG.prune_enc_layers} enc layer)")
    assert after < CONFIG.max_param_m * 1e6, f"参数 {after/1e6:.2f}M 超 {CONFIG.max_param_m}M！"

    tokenized, eval_subset, val_df = build_datasets(tok)
    collator = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)

    def metrics(ev):
        preds, labels = ev
        preds = np.where(preds != -100, preds, tok.pad_token_id)
        labels = np.where(labels != -100, labels, tok.pad_token_id)
        return compute_rouge(tok.batch_decode(preds, skip_special_tokens=True),
                              tok.batch_decode(labels, skip_special_tokens=True))

    args = Seq2SeqTrainingArguments(
        output_dir=CONFIG.out_dir,
        num_train_epochs=CONFIG.epochs,
        per_device_train_batch_size=CONFIG.per_device_bs,
        per_device_eval_batch_size=CONFIG.per_device_eval_bs,
        gradient_accumulation_steps=CONFIG.grad_accum,
        learning_rate=CONFIG.lr, warmup_ratio=CONFIG.warmup_ratio,
        weight_decay=CONFIG.weight_decay, seed=CONFIG.seed,
        lr_scheduler_type="cosine",
        evaluation_strategy="epoch", save_strategy="epoch",
        predict_with_generate=True, generation_max_length=CONFIG.gen_max_length,
        generation_num_beams=CONFIG.num_beams,
        load_best_model_at_end=True, metric_for_best_model="rouge1",
        greater_is_better=True, save_total_limit=1,
        fp16=torch.cuda.is_available(), report_to="none",
    )
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=tokenized["train"],
                            eval_dataset=eval_subset, data_collator=collator,
                            compute_metrics=metrics, tokenizer=tok)
    trainer.train()
    trainer.save_model(os.path.join(CONFIG.out_dir, "best_model"))

    # ---- 全量验证集 ROUGE ----
    val_texts = val_df.dialogue.tolist()
    val_refs = val_df.summary.tolist()
    model.eval().to(device)
    val_preds = []
    for i in range(0, len(val_texts), 16):
        val_preds += generate_batch(model, tok, val_texts[i:i+16], CONFIG.gen_max_length,
                                    CONFIG.min_length, CONFIG.num_beams, CONFIG.length_penalty,
                                    CONFIG.no_repeat_ngram, device)
    val_preds = [clean_summary(p) for p in val_preds]
    vr = compute_rouge(val_preds, val_refs)
    print("[VAL ROUGE full]", {k: round(v, 4) for k, v in vr.items()})

    # ---- 测试集生成 ----
    test_df = pd.read_csv(CONFIG.test_csv)
    texts = test_df.dialogue.tolist()
    preds = []
    for i in range(0, len(texts), 16):
        preds += generate_batch(model, tok, texts[i:i+16], CONFIG.gen_max_length,
                                CONFIG.min_length, CONFIG.num_beams, CONFIG.length_penalty,
                                CONFIG.no_repeat_ngram, device)
    preds = [p.strip() for p in preds]

    # ---- 截断摘要修复 (rank#2 trick) ----
    fix_idx = [i for i, p in enumerate(preds) if is_truncated(p)]
    print(f"[repair] {len(fix_idx)}/{len(preds)} 条疑似截断，二次生成...")
    if fix_idx:
        for i in range(0, len(fix_idx), 4):
            batch_idx = fix_idx[i:i+4]
            batch_texts = [texts[j] for j in batch_idx]
            repaired = generate_batch(model, tok, batch_texts, 128, CONFIG.min_length,
                                      10, 2.0, CONFIG.no_repeat_ngram, device)
            for j, r in zip(batch_idx, repaired):
                preds[j] = r
    preds = [clean_summary(p) for p in preds]
    pd.DataFrame({"id": test_df.id, "summary": preds}).to_csv(CONFIG.sub_path, index=False)
    print("[DONE] submission ->", CONFIG.sub_path)

if __name__ == "__main__":
    main()
