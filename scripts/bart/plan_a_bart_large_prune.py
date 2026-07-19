# -*- coding: utf-8 -*-
"""Plan A — BART-large 监督微调 + 编码器层剪枝 (剪枝后 <400M，满足硬要求).

方案说明：
  facebook/bart-large 加载后约 406M，略超 400M 硬要求。
  做法：剪掉末尾若干个 encoder 层（每层约 12.6M 参数），把总参数压到 400M 以下。
  这是榜单前列同学的核心方案（rank #2 0.4472、rank #7 0.4461 均用 BART-large），
  他们用 fairseq + 更细致的 cosine-similarity 剪枝；这里用等价的 HF 层裁剪实现，
  代码更简洁、可直接用 transformers Trainer 训练，并内置参数量断言。

运行环境：Kaggle Notebook (GPU)。路径与超参集中在 CONFIG。
"""
import os
# ---- torch 兼容性引导：Kaggle 默认 torch 2.10 不支持 P100(sm_60)，需安装支持 sm_60 的旧版 torch ----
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
if not os.path.exists("/kaggle/input"): os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # 仅本地用镜像；Kaggle 直连 huggingface.co

# ---- 依赖版本固定（保证 Kaggle 环境可复现）----
os.system("pip install -q transformers==4.44.2 datasets==2.21.0 rouge-score sentencepiece protobuf 2>&1 | tail -1")

# ============================================================
# 1. 配置区
# ============================================================
class CONFIG:
    # ---- 数据路径 ----
    train_csv = "/kaggle/input/nanogpt-fudan-cs30040-data/train.csv"
    test_csv  = "/kaggle/input/nanogpt-fudan-cs30040-data/test.csv"
    out_dir   = "/kaggle/working/bartlarge_prune_ckpt"
    sub_path  = "/kaggle/working/submission.csv"

    # ---- 模型与剪枝 ----
    model_name      = "facebook/bart-large"     # 加载约 406M
    prune_enc_layers = 2                        # 剪掉末尾 N 个 encoder 层 -> 约 380M
    max_param_m     = 400                       # 硬上限 (M)

    # ---- 训练 ----
    val_ratio        = 0.05
    max_input_length = 512
    max_target_length = 128
    epochs           = 2
    per_device_bs    = 2
    grad_accum       = 8
    lr               = 3e-5
    warmup_ratio     = 0.05
    weight_decay     = 0.01
    seed             = 42

    # ---- 生成 ----
    num_beams        = 6
    gen_max_length   = 128
    min_length       = 11
    no_repeat_ngram  = 3
    length_penalty   = 1.0

# ============================================================
# 2. 工具
# ============================================================
import numpy as np
import pandas as pd
import torch
import transformers
from datasets import Dataset
from transformers import (BartTokenizerFast, BartForConditionalGeneration,
                          DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments)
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
    """裁剪 BART encoder 末尾 n 层，并同步修改 config。"""
    if n <= 0:
        return model
    layers = model.model.encoder.layers
    del layers[-n:]                      # 丢弃末尾 n 层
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
    return {k: v.map(map_fn, remove_columns=["input", "target"]) for k, v in raw.items()}, val_df

# ============================================================
# 3. 主流程
# ============================================================
def main():
    print("[env] torch", torch.__version__, "| gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "| transformers", transformers.__version__)
    os.makedirs(CONFIG.out_dir, exist_ok=True)
    tok = BartTokenizerFast.from_pretrained(CONFIG.model_name)
    model = BartForConditionalGeneration.from_pretrained(CONFIG.model_name)
    before = sum(p.numel() for p in model.parameters())
    model = prune_encoder_layers(model, CONFIG.prune_enc_layers)
    after = sum(p.numel() for p in model.parameters())
    print(f"[prune] {before/1e6:.2f}M -> {after/1e6:.2f}M (剪掉 {CONFIG.prune_enc_layers} enc layers)")
    assert after < CONFIG.max_param_m * 1e6, f"参数 {after/1e6:.2f}M 超 {CONFIG.max_param_m}M！"

    ds, val_df = build_datasets(tok)
    collator = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)

    def metrics(ev):
        preds, labels = ev
        preds = np.where(preds != -100, preds, tok.pad_token_id)
        labels = np.where(labels != -100, labels, tok.pad_token_id)
        dec_p = tok.batch_decode(preds, skip_special_tokens=True)
        dec_g = tok.batch_decode(labels, skip_special_tokens=True)
        return compute_rouge(dec_p, dec_g)

    args = Seq2SeqTrainingArguments(
        output_dir=CONFIG.out_dir,
        num_train_epochs=CONFIG.epochs,
        per_device_train_batch_size=CONFIG.per_device_bs,
        per_device_eval_batch_size=CONFIG.per_device_bs,
        gradient_accumulation_steps=CONFIG.grad_accum,
        learning_rate=CONFIG.lr, warmup_ratio=CONFIG.warmup_ratio,
        weight_decay=CONFIG.weight_decay, seed=CONFIG.seed,
        evaluation_strategy="epoch", save_strategy="epoch",
        predict_with_generate=True, generation_max_length=CONFIG.gen_max_length,
        generation_num_beams=CONFIG.num_beams,
        load_best_model_at_end=True, metric_for_best_model="rouge1",
        greater_is_better=True, save_total_limit=1,
        fp16=torch.cuda.is_available(), report_to="none",
    )
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds["train"],
                            eval_dataset=ds["val"], data_collator=collator,
                            compute_metrics=metrics, tokenizer=tok)
    trainer.train()
    trainer.save_model(os.path.join(CONFIG.out_dir, "best_model"))
    print("[VAL ROUGE]", {k: round(v, 4) for k, v in trainer.evaluate().items()})

    # ---- 测试集生成提交 ----
    test_df = pd.read_csv(CONFIG.test_csv)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    preds, bs = [], 8
    for i in range(0, len(test_df), bs):
        batch = test_df.dialogue.iloc[i:i+bs].tolist()
        enc = tok(batch, return_tensors="pt", max_length=CONFIG.max_input_length,
                  truncation=True, padding=True).to(model.device)
        ids = model.generate(**enc, num_beams=CONFIG.num_beams,
                             max_length=CONFIG.gen_max_length, min_length=CONFIG.min_length,
                             no_repeat_ngram_size=CONFIG.no_repeat_ngram,
                             length_penalty=CONFIG.length_penalty, early_stopping=True)
        preds.extend(tok.batch_decode(ids, skip_special_tokens=True))
    pd.DataFrame({"id": test_df.id, "summary": preds}).to_csv(CONFIG.sub_path, index=False)
    print("[DONE] submission ->", CONFIG.sub_path)

if __name__ == "__main__":
    main()
