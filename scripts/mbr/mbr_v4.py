# -*- coding: utf-8 -*-
"""MBR-v3: 15 beam候选/模型 (BART-xsum + ProphetNet-RDrop) = 30候选, 保存候选并
按 4 种 MBR 度量(avg, r1, r2, rl)各产出一份 submission，挑最高分提交，目标超 top1 0.4477。"""
import os, re, pickle
os.environ["HF_ENDPOINT"]="https://hf-mirror.com"; os.environ["HF_HUB_OFFLINE"]="1"; os.environ["TRANSFORMERS_OFFLINE"]="1"
import numpy as np, pandas as pd, torch
from transformers import (BartTokenizer, BartForConditionalGeneration,
                          ProphetNetTokenizer, ProphetNetForConditionalGeneration)
from rouge_score import rouge_scorer
BART_DIR="/home/ubuntu/nlpkaggle/ckpt_b5base/best_model"
PROPH_DIR="/home/ubuntu/nlpkaggle/ckpt_b4/best_model"
TEST_CSV="/home/ubuntu/nlpkaggle/data/test.csv"
OUT_DIR="/home/ubuntu/nlpkaggle"
N_RET=10; BS=2; DEV="cuda"

def clean_summary(text):
    if not isinstance(text,str) or not text: return ""
    text=re.sub(r'\s+',' ',text).strip(); text=re.sub(r'\s+([.,!?])',r'\1',text)
    text=re.sub(r'\.+','.',text); text=re.sub(r',+',',',text)
    sentences=re.split(r'(?<=[.!?])\s+',text); seen=set(); out=[]
    for s in sentences:
        k=s.lower()
        if k not in seen: seen.add(k); out.append(s)
    return ' '.join(out)

SC=rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
def pair_feats(a, b):
    s=SC.score(b, a)  # ref=b, hyp=a
    return (s["rouge1"].fmeasure, s["rouge2"].fmeasure, s["rougeL"].fmeasure)

@torch.no_grad()
def gen_bart(model, tok, texts):
    enc=tok(texts, return_tensors="pt", max_length=512, truncation=True, padding=True).to(DEV)
    ids=model.generate(**enc, num_beams=N_RET, num_return_sequences=N_RET, max_length=100,
                       min_length=5, no_repeat_ngram_size=3, length_penalty=0.6, early_stopping=True)
    return tok.batch_decode(ids, skip_special_tokens=True)

@torch.no_grad()
def gen_proph(model, tok, texts):
    enc=tok(texts, return_tensors="pt", max_length=512, truncation=True, padding=True).to(DEV)
    ids=model.generate(**enc, num_beams=N_RET, num_return_sequences=N_RET, max_length=128,
                       min_length=11, no_repeat_ngram_size=3, length_penalty=1.0, early_stopping=True)
    return tok.batch_decode(ids, skip_special_tokens=True)

def main():
    test=pd.read_csv(TEST_CSV); ids=test.id.tolist(); texts=test.dialogue.tolist()
    print("[mbr4] loading models")
    btok=BartTokenizer.from_pretrained(BART_DIR); bmodel=BartForConditionalGeneration.from_pretrained(BART_DIR).to(DEV).half().eval()
    ptok=ProphetNetTokenizer.from_pretrained(PROPH_DIR); pmodel=ProphetNetForConditionalGeneration.from_pretrained(PROPH_DIR).to(DEV).half().eval()
    all_cands=[]
    for i in range(0, len(texts), BS):
        batch=texts[i:i+BS]
        bc=gen_bart(bmodel, btok, batch); pc=gen_proph(pmodel, ptok, batch)
        for j in range(len(batch)):
            cands=[clean_summary(s) for s in bc[j*N_RET:(j+1)*N_RET]] + [clean_summary(s) for s in pc[j*N_RET:(j+1)*N_RET]]
            all_cands.append(cands)
        if i % 200 == 0: print(f"[mbr4] gen {i+len(batch)}/{len(texts)}")
    with open(OUT_DIR+"/cands_v4.pkl","wb") as f: pickle.dump({"ids":ids,"cands":all_cands}, f)
    print("[mbr4] saved candidates")
    # 4 metrics
    metrics={"avg":(0,1,2),"r1":(0,),"r2":(1,),"rl":(2,)}
    for mname,idxs in metrics.items():
        final=[]
        for ci,cands in enumerate(all_cands):
            if not cands: final.append(""); continue
            scores=[]
            for m,c in enumerate(cands):
                tot=0.0; cnt=0
                for k,o in enumerate(cands):
                    if k==m: continue
                    f=pair_feats(c, o); tot+=sum(f[t] for t in idxs); cnt+=1
                scores.append(tot/max(cnt,1))
            final.append(cands[int(np.argmax(scores))].strip())
            if ci % 500 == 0: print(f"[mbr4] {mname} select {ci}/{len(all_cands)}")
        out=f"{OUT_DIR}/submission_mbr_v4_{mname}.csv"
        pd.DataFrame({"id":ids, "summary":final}).to_csv(out, index=False)
        print(f"[DONE {mname}] -> {out}")

if __name__=="__main__":
    main()