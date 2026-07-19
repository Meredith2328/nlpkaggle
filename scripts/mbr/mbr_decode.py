# -*- coding: utf-8 -*-
"""MBR 集成解码：BART-xsum 的 N 条 beam 候选 + ProphetNet-R-Drop 单条候选，
对每个测试样本在候选间算平均 ROUGE(R1+R2+RL)/3，选最稳的一条。目标超 top1 0.4477。"""
import os, sys, re, csv
os.environ["HF_ENDPOINT"]="https://hf-mirror.com"; os.environ["HF_HUB_OFFLINE"]="1"; os.environ["TRANSFORMERS_OFFLINE"]="1"
import numpy as np, pandas as pd, torch
from transformers import BartTokenizer, BartForConditionalGeneration
from rouge_score import rouge_scorer
BART_DIR="/home/ubuntu/nlpkaggle/ckpt_b5base/best_model"
PROPH_CSV="/home/ubuntu/nlpkaggle/submission_b4.csv"
TEST_CSV="/home/ubuntu/nlpkaggle/data/test.csv"
OUT_CSV="/home/ubuntu/nlpkaggle/submission_mbr.csv"
N_BEAMS=10; N_RET=10; MAXLEN=100; MINLEN=5; NG=3; LP=0.6; BS=2; DEV="cuda"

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
def mbr_score(cand, others):
    # 平均 (R1+R2+RL)/3 与其他候选
    tot=0.0
    for o in others:
        s=SC.score(o, cand)  # reference=o, hypothesis=cand
        tot += (s["rouge1"].fmeasure + s["rouge2"].fmeasure + s["rougeL"].fmeasure)/3.0
    return tot/max(len(others),1)

def main():
    print("[mbr] loading BART from", BART_DIR)
    tok=BartTokenizer.from_pretrained(BART_DIR)
    model=BartForConditionalGeneration.from_pretrained(BART_DIR).to(DEV).half().eval()
    test=pd.read_csv(TEST_CSV); ids=test.id.tolist(); texts=test.dialogue.tolist()
    proph={}
    with open(PROPH_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f): proph[str(row["id"])]=row["summary"]
    print("[mbr] test", len(texts), "| prophetnet cands", len(proph))
    all_cands=[None]*len(texts)
    for i in range(0, len(texts), BS):
        batch=texts[i:i+BS]
        enc=tok(batch, return_tensors="pt", max_length=512, truncation=True, padding=True).to(DEV)
        with torch.no_grad():
            ids_g=model.generate(**enc, num_beams=N_BEAMS, num_return_sequences=N_RET,
                                 max_length=MAXLEN, min_length=MINLEN, no_repeat_ngram_size=NG,
                                 length_penalty=LP, early_stopping=True)
        # ids_g: (BS*N_RET, len)
        dec=tok.batch_decode(ids_g, skip_special_tokens=True)
        for j in range(len(batch)):
            cands=[clean_summary(s) for s in dec[j*N_RET:(j+1)*N_RET]]
            pid=str(ids[i+j])
            if pid in proph and proph[pid].strip():
                cands.append(proph[pid].strip())
            all_cands[i+j]=cands
        if i % 200 == 0: print(f"[mbr] gen {i+len(batch)}/{len(texts)}")
    print("[mbr] scoring MBR ...")
    final=[]
    for i,cands in enumerate(all_cands):
        if not cands: final.append(""); continue
        scores=[mbr_score(c, [o for k,o in enumerate(cands) if k!=m]) for m,c in enumerate(cands)]
        best=int(np.argmax(scores)); final.append(cands[best].strip())
        if i % 300 == 0: print(f"[mbr] select {i}/{len(all_cands)}")
    pd.DataFrame({"id":ids, "summary":final}).to_csv(OUT_CSV, index=False)
    print("[DONE] ->", OUT_CSV)

if __name__=="__main__":
    main()