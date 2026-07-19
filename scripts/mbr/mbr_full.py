# -*- coding: utf-8 -*-
import os, re
os.environ["HF_ENDPOINT"]="https://hf-mirror.com"; os.environ["HF_HUB_OFFLINE"]="1"; os.environ["TRANSFORMERS_OFFLINE"]="1"
import numpy as np, pandas as pd, torch
from transformers import (BartTokenizer, BartForConditionalGeneration,
                          ProphetNetTokenizer, ProphetNetForConditionalGeneration)
from rouge_score import rouge_scorer
BART_DIR="/home/ubuntu/nlpkaggle/ckpt_b5full/best_model"
PROPH_DIR="/home/ubuntu/nlpkaggle/ckpt_b4full/best_model"
TEST_CSV="/home/ubuntu/nlpkaggle/data/test.csv"
OUT_CSV="/home/ubuntu/nlpkaggle/submission_mbr_full.csv"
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

SC=rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
def mbr_score_rouge1(cand, others):
    tot=0.0
    for o in others:
        s=SC.score(o, cand)
        tot += s["rouge1"].fmeasure
    return tot/max(len(others),1)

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
    print("[mbr_full] loading BART(b5full) + ProphetNet(b4full)")
    btok=BartTokenizer.from_pretrained(BART_DIR); bmodel=BartForConditionalGeneration.from_pretrained(BART_DIR).to(DEV).half().eval()
    ptok=ProphetNetTokenizer.from_pretrained(PROPH_DIR); pmodel=ProphetNetForConditionalGeneration.from_pretrained(PROPH_DIR).to(DEV).half().eval()
    all_cands=[None]*len(texts)
    for i in range(0, len(texts), BS):
        batch=texts[i:i+BS]
        bc=gen_bart(bmodel, btok, batch); pc=gen_proph(pmodel, ptok, batch)
        for j in range(len(batch)):
            cands=[clean_summary(s) for s in bc[j*N_RET:(j+1)*N_RET]] + [clean_summary(s) for s in pc[j*N_RET:(j+1)*N_RET]]
            all_cands[i+j]=cands
        if i % 200 == 0: print(f"[mbr_full] gen {i+len(batch)}/{len(texts)}")
    print("[mbr_full] MBR scoring (rouge1 only)...")
    final=[]
    for ci,cands in enumerate(all_cands):
        if not cands: final.append(""); continue
        scores=[mbr_score_rouge1(c, [o for k,o in enumerate(cands) if k!=m]) for m,c in enumerate(cands)]
        final.append(cands[int(np.argmax(scores))].strip())
        if ci % 500 == 0: print(f"[mbr_full] select {ci}/{len(all_cands)}")
    pd.DataFrame({"id":ids, "summary":final}).to_csv(OUT_CSV, index=False)
    print("[DONE] ->", OUT_CSV)

if __name__=="__main__":
    main()
