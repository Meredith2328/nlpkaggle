# -*- coding: utf-8 -*-
"""Plan B5 — BART-large-xsum + cosine-similarity encoder 层剪枝 + R-Drop + beam13 解码.
目标：探索 BART 策略，超越榜单 top1(0.4477)。基于 plan_b4 的 R-Drop，换 BART + cossim 剪枝。
参考：reference/23307140104.py(fairseq BART cossim0.3, top方法)、23307140010.py(BART beam13 lp0.6 解码).
"""
import os, sys, time, re
os.environ["HF_ENDPOINT"]="https://hf-mirror.com"
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
import numpy as np, pandas as pd, torch
from torch.nn import functional as F
import transformers
from datasets import Dataset
from transformers import (BartTokenizer, BartForConditionalGeneration,
                          DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments)
from rouge_score import rouge_scorer
if not os.path.exists("/kaggle/input"):
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ---- 数据挂载早检查 ----
_DATA_CANDIDATES = ["/home/ubuntu/nlpkaggle/data", "/kaggle/input/nanogpt-cs30040-data2"]
_DATA_DIR = None
for _ in range(24):
    _DATA_DIR = next((_c for _c in _DATA_CANDIDATES if os.path.exists(os.path.join(_c, "train.csv"))), None)
    if _DATA_DIR is not None: break
    time.sleep(5)
if _DATA_DIR is None: raise SystemExit("[ERROR] data not mounted")
print("[data]", _DATA_DIR)
os.system(sys.executable + " -m pip install -q transformers==4.44.2 datasets==2.21.0 rouge-score sentencepiece protobuf 2>&1 | tail -1")

class CONFIG:
    train_csv = os.path.join(_DATA_DIR, "train.csv")
    test_csv  = os.path.join(_DATA_DIR, "test.csv")
    out_dir   = "/home/ubuntu/nlpkaggle/ckpt_b6"
    sub_path  = "/home/ubuntu/nlpkaggle/submission_b6.csv"
    model_name = "facebook/bart-large-xsum"     # 406M -> 剪1层 ~394M
    prune_n   = 1                                # 按 cossim 剪掉的 encoder 层数
    val_ratio = 0.05; eval_subset = 500
    max_input_length = 512; max_target_length = 128
    epochs = 5; per_device_bs = 2; per_device_eval_bs = 8; grad_accum = 8
    lr = 1e-5; warmup_ratio = 0.06; weight_decay = 0.01; seed = 42
    # 训练中 per-epoch eval 解码(快)
    eval_beams = 6; eval_max_len = 100
    # 最终 test/val 解码(BART 推理配方 beam13 lp0.6)
    test_beams = 13; test_length_penalty = 0.6; test_max_len = 100; test_min_len = 5
    no_repeat_ngram = 3
    rdrop_alpha = 1.0

SCORER = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
def compute_rouge(preds, labels):
    r1=r2=rl=0.0
    for p,g in zip(preds,labels):
        s=SCORER.score(g,p); r1+=s["rouge1"].fmeasure; r2+=s["rouge2"].fmeasure; rl+=s["rougeL"].fmeasure
    n=max(len(preds),1); return {"rouge1":r1/n,"rouge2":r2/n,"rougeL":rl/n}

VALID_ENDS=('.','!','?','...','。','！','？','…'); QUOTES=('"',"'","\u201d","\u2019")
def is_truncated(s):
    if not s: return True
    s=s.strip()
    while s and s[-1] in QUOTES: s=s[:-1].strip()
    if not s: return True
    return not s.endswith(VALID_ENDS)
def clean_summary(text):
    if not isinstance(text,str) or not text: return ""
    text=re.sub(r'\s+',' ',text).strip()
    text=re.sub(r'\s+([.,!?])',r'\1',text)
    text=re.sub(r'\.+','.',text); text=re.sub(r',+',',',text)
    sentences=re.split(r'(?<=[.!?])\s+',text)
    unique,seen=[],set()
    for s in sentences:
        k=s.lower()
        if k not in seen: seen.add(k); unique.append(s)
    return ' '.join(unique)

def build_datasets(tok):
    df=pd.read_csv(CONFIG.train_csv).sample(frac=1,random_state=CONFIG.seed).reset_index(drop=True)
    n_val=int(len(df)*CONFIG.val_ratio); val_df,train_df=df.iloc[:n_val],df.iloc[n_val:]
    raw={"train":Dataset.from_dict({"input":train_df.dialogue.tolist(),"target":train_df.summary.tolist()}),
         "val":Dataset.from_dict({"input":val_df.dialogue.tolist(),"target":val_df.summary.tolist()})}
    def map_fn(ex):
        m=tok(ex["input"],max_length=CONFIG.max_input_length,truncation=True)
        with tok.as_target_tokenizer(): lab=tok(ex["target"],max_length=CONFIG.max_target_length,truncation=True)
        m["labels"]=lab["input_ids"]; return m
    tokenized={k:v.map(map_fn,remove_columns=["input","target"]) for k,v in raw.items()}
    return tokenized,tokenized["val"].select(range(min(CONFIG.eval_subset,len(tokenized["val"])))),val_df

@torch.no_grad()
def cossim_select_prune(model, tok, texts, drop_n, device):
    """对 encoder 每层输出 vs 上一层输出算余弦相似度，丢掉最冗余的 drop_n 层(保留第0层)。用 hook 抓层输出。"""
    model.eval().to(device)
    enc = model.model.encoder
    n_layers = len(enc.layers)
    acts = {}
    def mk_hook(li):
        def hook(module, inp, out):
            acts[li] = out[0] if isinstance(out, tuple) else out
        return hook
    hs_handles = [enc.layers[k].register_forward_hook(mk_hook(k)) for k in range(n_layers)]
    sims = np.zeros(n_layers)  # sims[i] = cos(layer i 输出, layer i-1 输出); sims[0] 保留为0(不评估第0层冗余)
    cnt = 0
    for i in range(0, min(len(texts), 256), 8):
        batch = texts[i:i+8]
        eo = tok(batch, max_length=CONFIG.max_input_length, truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            enc(input_ids=eo.input_ids, attention_mask=eo.attention_mask)
        for li in range(1, n_layers):
            a = acts[li].float().reshape(-1, acts[li].size(-1))
            b = acts[li-1].float().reshape(-1, acts[li-1].size(-1))
            sims[li] += float(F.cosine_similarity(a, b, dim=-1).mean().item())
        cnt += 1
    for h in hs_handles: h.remove()
    sims = sims / max(cnt,1)
    print("[cossim] per-encoder-layer sim-to-prev (0=skip):", [round(float(x),4) for x in sims])
    order = sorted(range(1, n_layers), key=lambda i: -sims[i])
    drop = sorted(order[:drop_n])
    print("[cossim] drop encoder layers:", drop)
    enc.layers = torch.nn.ModuleList([l for k,l in enumerate(enc.layers) if k not in drop])
    model.config.encoder_layers = n_layers - len(drop)
    return drop

class RDropTrainer(Seq2SeqTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels", None)
        out1 = model(**inputs); out2 = model(**inputs)
        ce = 0.5*(out1.loss + out2.loss)
        lp1 = F.log_softmax(out1.logits.float(), dim=-1); lp2 = F.log_softmax(out2.logits.float(), dim=-1)
        kl = 0.5*(F.kl_div(lp1, lp2.exp(), reduction="none").sum(-1) + F.kl_div(lp2, lp1.exp(), reduction="none").sum(-1))
        mask = (labels != -100).float()
        kl = (kl*mask).sum()/mask.sum().clamp(min=1.0)
        loss = ce + CONFIG.rdrop_alpha*kl
        return (loss, out1) if return_outputs else loss

@torch.no_grad()
def generate_batch(model, tok, texts, max_length, min_length, num_beams, length_penalty, no_repeat_ngram, device):
    enc=tok(texts,return_tensors="pt",max_length=CONFIG.max_input_length,truncation=True,padding=True).to(device)
    ids=model.generate(**enc,num_beams=num_beams,max_length=max_length,min_length=min_length,
                       no_repeat_ngram_size=no_repeat_ngram,length_penalty=length_penalty,early_stopping=True)
    return tok.batch_decode(ids,skip_special_tokens=True)

def main():
    print("[env] torch",torch.__version__,"gpu",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none","tf",transformers.__version__)
    os.makedirs(CONFIG.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BartTokenizer.from_pretrained(CONFIG.model_name)
    model = BartForConditionalGeneration.from_pretrained(CONFIG.model_name)
    n0 = sum(p.numel() for p in model.parameters())
    print(f"[param check pre-prune] {n0/1e6:.2f}M")
    df_full = pd.read_csv(CONFIG.train_csv)
    cossim_select_prune(model, tok, df_full.dialogue.tolist(), CONFIG.prune_n, device)
    n = sum(p.numel() for p in model.parameters())
    print(f"[param check post-prune] {n/1e6:.2f}M -> {'OK <400M' if n<400e6 else 'OVER 400M!'}")
    assert n < 400e6, "参数量超 400M！"

    tokenized, eval_subset, val_df = build_datasets(tok)
    collator = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)
    def metrics(ev):
        preds,labels = ev
        preds = np.where(preds != -100, preds, tok.pad_token_id)
        labels = np.where(labels != -100, labels, tok.pad_token_id)
        return compute_rouge(tok.batch_decode(preds, skip_special_tokens=True), tok.batch_decode(labels, skip_special_tokens=True))
    args = Seq2SeqTrainingArguments(
        output_dir=CONFIG.out_dir, num_train_epochs=CONFIG.epochs,
        per_device_train_batch_size=CONFIG.per_device_bs, per_device_eval_batch_size=CONFIG.per_device_eval_bs,
        gradient_accumulation_steps=CONFIG.grad_accum, learning_rate=CONFIG.lr, warmup_ratio=CONFIG.warmup_ratio,
        weight_decay=CONFIG.weight_decay, seed=CONFIG.seed, lr_scheduler_type="cosine",
        evaluation_strategy="epoch", save_strategy="epoch", predict_with_generate=True,
        generation_max_length=CONFIG.eval_max_len, generation_num_beams=CONFIG.eval_beams,
        load_best_model_at_end=True, metric_for_best_model="rouge1", greater_is_better=True,
        save_total_limit=1, save_only_model=True, fp16=False, bf16=False, max_grad_norm=0.5, report_to="none")
    trainer = RDropTrainer(model=model, args=args, train_dataset=tokenized["train"],
                           eval_dataset=eval_subset, data_collator=collator, compute_metrics=metrics, tokenizer=tok)
    trainer.train()
    trainer.save_model(os.path.join(CONFIG.out_dir, "best_model"))
    model.eval().to(device)

    val_texts=val_df.dialogue.tolist(); val_refs=val_df.summary.tolist()
    vp=[]
    for i in range(0,len(val_texts),16):
        vp += generate_batch(model,tok,val_texts[i:i+16],CONFIG.test_max_len,CONFIG.test_min_len,
                             CONFIG.test_beams,CONFIG.test_length_penalty,CONFIG.no_repeat_ngram,device)
    vp=[clean_summary(p) for p in vp]
    vr=compute_rouge(vp,val_refs); print("[VAL ROUGE full]", {k:round(v,4) for k,v in vr.items()})

    test_df=pd.read_csv(CONFIG.test_csv); texts=test_df.dialogue.tolist(); preds=[]
    for i in range(0,len(texts),16):
        preds += generate_batch(model,tok,texts[i:i+16],CONFIG.test_max_len,CONFIG.test_min_len,
                                CONFIG.test_beams,CONFIG.test_length_penalty,CONFIG.no_repeat_ngram,device)
    preds=[p.strip() for p in preds]
    fix_idx=[i for i,p in enumerate(preds) if is_truncated(p)]
    print(f"[repair] {len(fix_idx)}/{len(preds)} 条疑似截断，二次生成...")
    if fix_idx:
        for i in range(0,len(fix_idx),4):
            bi=fix_idx[i:i+4]; bt=[texts[j] for j in bi]
            repaired=generate_batch(model,tok,bt,128,CONFIG.test_min_len,10,2.0,CONFIG.no_repeat_ngram,device)
            for j,r in zip(bi,repaired): preds[j]=r
    preds=[clean_summary(p) for p in preds]
    pd.DataFrame({"id":test_df.id,"summary":preds}).to_csv(CONFIG.sub_path,index=False)
    print("[DONE] submission ->", CONFIG.sub_path)

if __name__=="__main__":
    main()
