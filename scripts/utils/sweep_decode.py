# -*- coding: utf-8 -*-
"""Decoding sweep on the saved plan_b2 best_model (no retraining).
Reproduces plan_b2's val split (seed 42) and evaluates several decoding
configs on a 500-sample val subset. Tests clean vs raw post-processing.
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import re, numpy as np, pandas as pd, torch, transformers
from transformers import ProphetNetTokenizer, ProphetNetForConditionalGeneration
from rouge_score import rouge_scorer

MODEL_DIR = "/home/ubuntu/nlpkaggle/ckpt/best_model"
TRAIN_CSV = "/home/ubuntu/nlpkaggle/data/train.csv"
SEED = 42
VAL_RATIO = 0.05
NSUB = 500
MAX_IN = 512
DEV = "cuda"

SCORER = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)

def compute_rouge(preds, labels):
    r1=r2=rl=0.0
    for p,g in zip(preds,labels):
        s=SCORER.score(g,p); r1+=s["rouge1"].fmeasure; r2+=s["rouge2"].fmeasure; rl+=s["rougeL"].fmeasure
    n=max(len(preds),1); return {"rouge1":r1/n,"rouge2":r2/n,"rougeL":rl/n}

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

@torch.no_grad()
def gen(model, tok, texts, num_beams, min_length, length_penalty, ngram):
    enc=tok(texts,return_tensors="pt",max_length=MAX_IN,truncation=True,padding=True).to(DEV)
    ids=model.generate(**enc,num_beams=num_beams,max_length=128,min_length=min_length,
                       no_repeat_ngram_size=ngram,length_penalty=length_penalty,early_stopping=True)
    return tok.batch_decode(ids,skip_special_tokens=True)

def main():
    print("[env] torch",torch.__version__,"tf",transformers.__version__)
    df=pd.read_csv(TRAIN_CSV).sample(frac=1,random_state=SEED).reset_index(drop=True)
    n_val=int(len(df)*VAL_RATIO); val_df=df.iloc[:n_val]
    sub=val_df.iloc[:NSUB]
    texts=sub.dialogue.tolist(); refs=sub.summary.tolist()
    print("[data] val",len(val_df),"subset",len(texts))
    tok=ProphetNetTokenizer.from_pretrained(MODEL_DIR)
    model=ProphetNetForConditionalGeneration.from_pretrained(MODEL_DIR).to(DEV).eval()
    print("[model] loaded from",MODEL_DIR)
    configs=[
        ("A beam6 min11 lp1.0 ngram3", 6,11,1.0,3),
        ("B beam5 min11 lp1.0 ngram3", 5,11,1.0,3),
        ("C beam6 min8  lp1.0 ngram3", 6, 8,1.0,3),
        ("D beam6 min11 lp1.2 ngram3", 6,11,1.2,3),
        ("E beam6 min11 lp1.0 ngram0", 6,11,1.0,0),
        ("F beam6 min15 lp1.0 ngram3", 6,15,1.0,3),
    ]
    print(f"{'config':32s} {'clean':5s} rouge1  rouge2  rougeL")
    for name,nb,ml,lp,ng in configs:
        preds=[]
        for i in range(0,len(texts),16):
            preds+=gen(model,tok,texts[i:i+16],nb,ml,lp,ng)
        for do_clean,label in [(True,"yes"),(False,"no")]:
            pp=[clean_summary(p) if do_clean else (p.strip() if isinstance(p,str) else "") for p in preds]
            r=compute_rouge(pp,refs)
            print(f"{name:32s} {label:5s} {r['rouge1']:.4f}  {r['rouge2']:.4f}  {r['rougeL']:.4f}")
        torch.cuda.empty_cache()
    print("SWEEP DONE")

if __name__=="__main__":
    main()