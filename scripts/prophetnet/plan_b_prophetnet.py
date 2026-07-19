# -*- coding: utf-8 -*-
"""Plan B — ProphetNet 监督微调对话摘要 (约 300M 参数，满足 <400M 硬要求).

方案说明：
  microsoft/prophetnet-large-uncased-cnndm 为 CNN-DM 摘要预训练的 seq2seq 模型，
  加载后约 300M 参数，天然低于 400M 硬要求，无需剪枝。
  该模型在 xsum/cnndm 风格摘要上表现强，榜单同学与本人历史提交均采用过
  (本人 meredith10pi 用 prophetnet 5 epochs lr 3e-5 cosine 得到 private 0.4349)。
  这里整理为干净的 HF Trainer 版本，含验证集 ROUGE 与测试提交。

运行环境：Kaggle Notebook (GPU)。路径与超参集中在 CONFIG。
"""
import os
# ---- 数据挂载早检查（Kaggle 数据集挂载偶发失败，先确认再继续，避免白跑 torch 安装）----
import time as _time
_DATA_CANDIDATES = ["/kaggle/input/nanogpt-cs30040-data2", "/kaggle/input/nanogpt-fudan-cs30040-data", "/kaggle/input/nanogpt-fudannlp-cs-30040"]
_DATA_DIR = None
for _attempt in range(24):
    _DATA_DIR = next((_c for _c in _DATA_CANDIDATES if os.path.exists(os.path.join(_c, "train.csv"))), None)
    if _DATA_DIR is not None:
        break
    _time.sleep(5)
if _DATA_DIR is None:
    raise SystemExit("[ERROR] data not mounted after retry; re-push kernel")
print("[data] mounted at", _DATA_DIR)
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
    out_dir   = "/kaggle/working/prophetnet_ckpt"
    sub_path  = "/kaggle/working/submission.csv"

    # ---- 模型 ----
    model_name = "microsoft/prophetnet-large-uncased-cnndm"   # ~300M

    # ---- 训练 ----
    val_ratio        = 0.05
    max_input_length = 512
    max_target_length = 128
    epochs           = 3
    per_device_bs    = 2
    per_device_eval_bs = 8   # 评估用更大 batch，避免生成评估过慢
    grad_accum       = 8
    lr               = 3e-5
    warmup_ratio     = 0.06
    weight_decay     = 0.01
    seed             = 42

    # ---- 生成 ----
    num_beams        = 5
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
from transformers import (ProphetNetTokenizer, ProphetNetForConditionalGeneration,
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
    # ---- data dir auto-resolve ----
    _data_dir = _DATA_DIR  # 已在脚本顶部确认
    CONFIG.train_csv = os.path.join(_data_dir, "train.csv")
    CONFIG.test_csv = os.path.join(_data_dir, "test.csv")
    print("[data] using", _data_dir)
    os.makedirs(CONFIG.out_dir, exist_ok=True)
    tok = ProphetNetTokenizer.from_pretrained(CONFIG.model_name)
    model = ProphetNetForConditionalGeneration.from_pretrained(CONFIG.model_name)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[param check] {n_params/1e6:.2f}M -> {'OK <400M' if n_params<400e6 else 'OVER 400M!'}")
    assert n_params < 400e6, "参数量超 400M！"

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
        per_device_eval_batch_size=CONFIG.per_device_eval_bs,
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
